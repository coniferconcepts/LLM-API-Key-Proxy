"""Per-credential included capacity. Never count purchased balances as included."""

import asyncio
from collections.abc import Collection, Sequence
from functools import cached_property
import math
import os
import time

import httpx

from .error_handler import NoAvailableKeysError
from .go_usage.client import DEFAULT_BASE, fetch_usage
from .go_usage.schema import parse_resets_at

GO = ("opencode_go", "opencode_go_messages")
CLOUD = "ollama_cloud"


def number(value, maximum=100):
    if type(value) not in (int, float) or not 0 <= value <= maximum or not math.isfinite(value):
        raise ValueError("invalid balance")
    return value


def normalize(family, data, now):
    windows = {}

    def add(name, remaining, reset):
        end = parse_resets_at(reset).timestamp()
        if end <= now:
            raise ValueError("expired window")
        windows[name] = {"remaining": number(remaining), "reset": end}

    if family == "go":
        for name in ("rolling", "weekly", "monthly"):
            row = data["usage"][name]
            if row["status"] not in ("ok", "rate-limited"):
                raise ValueError("unknown status")
            left = 100 - number(row["percent"])
            add(name, left if row["status"] == "ok" else 0, row["resetsAt"])
    else:
        included = data["included"]
        if "session" in included or "weekly" in included:
            if "balance_usd" in included:
                raise ValueError("ambiguous plan")
            for name in ("session", "weekly"):
                row = included[name]
                add(name, row["remaining_percent"], row["resets_at"])
        else:
            period = included["period"]
            if parse_resets_at(period["from"]).timestamp() > now:
                raise ValueError("future period")
            allowance = number(included["allowance_usd"], math.inf)
            balance = number(included["balance_usd"], allowance)
            if not allowance:
                raise ValueError("zero allowance")
            add("monthly", 100 * (balance / allowance), period["until"])
            windows["monthly"]["start"] = parse_resets_at(period["from"]).timestamp()
    return windows


class IncludedCapacity:
    def __init__(self, client, mode=None):
        self.client = client
        self.mode = mode if mode is not None else os.getenv("INCLUDED_CAPACITY_MODE", "off")
        if self.mode not in ("off", "observe", "enforce"):
            raise ValueError("invalid INCLUDED_CAPACITY_MODE")
        self.cache = {}
        self.locks = {}

    async def _read(self, family, key):
        if family == "go":
            result = await fetch_usage(self.client, base=DEFAULT_BASE, api_key=key, timeout=4)
            if not result["ok"]:
                raise ValueError("usage unavailable")
            return result["snapshot"]
        response = await self.client.get(
            "https://ollama.com/api/balance",
            headers={"Authorization": "Bearer " + key},
            follow_redirects=False,
            timeout=4,
        )
        if response.status_code != 200 or len(response.content) > 65536:
            raise ValueError("balance unavailable")
        return response.json()

    async def lookup(self, family, key):
        identity = (family, key)
        async with self.locks.setdefault(identity, asyncio.Lock()):
            now = time.time()
            cached = self.cache.get(identity)
            if cached and cached["observed"] <= now < cached["expires"]:
                return cached
            try:
                data = await asyncio.wait_for(self._read(family, key), 5)
                windows = normalize(family, data, time.time())
                expires = min(now + 60, *(v["reset"] for v in windows.values()))
                state = "available" if all(v["remaining"] > 0 for v in windows.values()) else "held"
            except (httpx.HTTPError, TimeoutError, ValueError, TypeError, KeyError, OverflowError):
                windows, expires, state = {}, now + 15, "unknown"
            result = dict(observed=now, expires=expires, state=state, windows=windows)
            self.cache[identity] = result
            return result

    async def filter(
        self, provider: str, keys: list[str], deadline: float, *, full_pool: bool = False
    ) -> list[str]:
        if self.mode == "off" or provider not in (*GO, CLOUD) or not keys:
            return keys
        family = "go" if provider in GO else "ollama"
        try:
            rows = await asyncio.wait_for(
                asyncio.gather(*(self.lookup(family, key) for key in keys)),
                max(0, deadline - time.time()),
            )
        except TimeoutError:
            rows = []
        if self.mode == "observe":
            return keys
        eligible = [
            key
            for key, row in zip(keys, rows)
            if row["state"] == "available" and time.time() < row["expires"]
        ]
        if not eligible:
            # Only a fresh, unanimous reading for the complete Go pool may
            # activate the legacy quota-only route to Cloud.
            exhausted = (
                full_pool
                and family == "go"
                and len(rows) == len(keys)
                and all(r["state"] == "held" and time.time() < r["expires"] for r in rows)
            )
            raise NoAvailableKeysError(
                "Included capacity unavailable",
                code="included_capacity_hold",
                category="proxy_all_credentials_exhausted" if exhausted else "proxy_busy",
            )
        return eligible

    async def snapshot(self, keys):
        result = {"mode": self.mode}
        for family, providers in (("go", GO), ("ollama", (CLOUD,))):
            unique = dict.fromkeys(k for p in providers for k in keys.get(p, []) if k)
            result[family] = await asyncio.gather(*(self.lookup(family, k) for k in unique))
        return result


class IncludedCapacityMixin:
    """Capacity gate glue for RotatingClient, kept out of the client module."""

    all_credentials: dict[str, list[str]]

    @cached_property
    def included(self) -> IncludedCapacity:
        return IncludedCapacity(getattr(self, "http_client", None))

    async def untried_included_credentials(
        self,
        provider: str,
        pool: Sequence[str],
        tried: Collection[str],
        deadline: float,
        acquire_deadline: float,
    ) -> list[str]:
        untried = [credential for credential in pool if credential not in tried]
        return await self.included.filter(
            provider,
            untried,
            min(deadline, acquire_deadline),
            full_pool=set(untried) == set(self.all_credentials[provider]),
        )


def hold_rotatable(
    error: NoAvailableKeysError, key_acquired: bool, pool: Sequence[str], tried: Collection[str]
) -> bool:
    """Only a hold found after acquisition, with another key untried, may rotate."""
    return (
        error.code == "included_capacity_hold"
        and key_acquired
        and bool(set(pool).difference(tried))
    )


def t3_limits(snapshot, keys):
    """Stable opaque account IDs let T3 deduplicate identical keys across hosts."""
    import hashlib
    from datetime import datetime, timezone

    accounts = []
    for family, providers in (("go", GO), ("ollama", (CLOUD,))):
        unique = dict.fromkeys(k for p in providers for k in keys.get(p, []) if k)
        for key, row in zip(unique, snapshot[family], strict=True):
            if row["state"] == "unknown" or row["expires"] <= time.time():
                continue
            tag = hashlib.sha256(("t3-usage-v1:" + family + ":" + key).encode()).hexdigest()[:16]
            windows = []
            for name, window in row["windows"].items():
                windows.append(
                    dict(
                        id=name,
                        kind="session" if name == "rolling" else name,
                        label=name.title(),
                        usedPercent=100 - window["remaining"],
                        resetsAt=datetime.fromtimestamp(window["reset"], timezone.utc)
                        .isoformat()
                        .replace("+00:00", "Z"),
                    )
                )
            label = "OpenCode Go" if family == "go" else "Ollama Cloud"
            accounts.append(
                dict(
                    id=family + "-" + tag,
                    label=label + " " + tag[:4],
                    providerInstanceId="opencode",
                    windows=windows,
                )
            )
    return {"version": 1, "accounts": accounts}
