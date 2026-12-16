"""Rejoin disjoint usage records created by legacy restarts."""

from collections.abc import Iterable
from typing import Any

from .usage_persistence import _credential_fingerprint

_TOTALS = (
    "success_count",
    "prompt_tokens",
    "prompt_tokens_cached",
    "completion_tokens",
    "approx_cost",
)
_WINDOW = (*_TOTALS, "request_count", "failure_count")


def _add(target: dict[str, Any], stats: dict[str, Any], fields: tuple[str, ...]) -> None:
    for field in fields:
        if field in stats:
            target[field] = target.get(field, 0) + stats[field]


def _merge(new: dict[str, Any], old: dict[str, Any]) -> None:
    """Keep the newest operational state, archiving earlier accounting periods."""
    archive = new.setdefault("global", {}).setdefault("models", {})
    for model, stats in old.get("global", {}).get("models", {}).items():
        _add(archive.setdefault(model, {}), stats, _TOTALS)

    if "daily" in old:
        daily = new.setdefault("daily", {"date": old["daily"].get("date"), "models": {}})
        target = daily["models"] if daily.get("date") == old["daily"].get("date") else archive
        for model, stats in old["daily"]["models"].items():
            _add(target.setdefault(model, {}), stats, _TOTALS)

    for model, stats in old.get("models", {}).items():
        current = new.setdefault("models", {}).setdefault(model, stats)
        if current is stats:
            continue
        reset = stats.get("quota_reset_ts")
        start = current.get("window_start_ts")
        if reset and start and reset <= start:
            _add(archive.setdefault(model, {}), stats, _TOTALS)
        else:
            _add(current, stats, _WINDOW)
            if stats.get("window_start_ts"):
                current["window_start_ts"] = stats["window_start_ts"]
            if reset and not current.get("quota_reset_ts"):
                current["quota_reset_ts"] = reset

    for field in ("last_used_ts", "last_daily_reset"):
        if old.get(field) and not new.get(field):
            new[field] = old[field]
    for field in ("key_cooldown_until", "go_usage_cooldown_until", "failures", "model_cooldowns"):
        if field in old:
            new.setdefault(field, old[field])


def restore_usage(data: dict[str, Any], credentials: Iterable[str]) -> dict[str, Any]:
    """Resolve only configured credentials. Unknown IDs remain opaque on disk.

    Each old restart hashed every existing ID once, even when that key saw no
    traffic. Search across gaps, newest first, with bounded work per credential.
    """
    exhausted = [
        cycle["exhausted"]
        for tiers in data.get("__fair_cycle__", {}).values()
        if isinstance(tiers, dict)
        for groups in tiers.values()
        if isinstance(groups, dict)
        for cycle in groups.values()
        if isinstance(cycle, dict) and isinstance(cycle.get("exhausted"), list)
    ]
    pending = set(data) - {"__fair_cycle__"}
    for items in exhausted:
        pending.update(items)
    for key in set(credentials):
        if not pending:
            break
        alias = key
        for _ in range(4096):
            alias = _credential_fingerprint(alias)
            if alias not in pending:
                continue
            pending.remove(alias)
            if alias in data:
                record = data.pop(alias)
                if key in data:
                    _merge(data[key], record)
                else:
                    data[key] = record
            for items in exhausted:
                if alias in items:
                    items[:] = dict.fromkeys(key if item == alias else item for item in items)
            if not pending:
                break
    return data
