import asyncio
import json
import time

import httpx
import pytest

from rotator_library.included import IncludedCapacity, normalize
from rotator_library.error_handler import NoAvailableKeysError

END = "2099-01-01T00:00:00Z"
GO = {
    "usage": {
        name: dict(percent=20, status="ok", resetsAt=END)
        for name in ("rolling", "weekly", "monthly")
    }
}
LEGACY = {
    "included": {name: dict(remaining_percent=80, resets_at=END) for name in ("session", "weekly")}
}
MONTH = {
    "included": dict(
        balance_usd=0, allowance_usd=60, period={"from": "2020-01-01T00:00:00Z", "until": END}
    ),
    "purchased": {"balance_usd": 100},
}


def test_plans():
    now = time.time()
    assert normalize("ollama", MONTH, now)["monthly"]["remaining"] == 0
    assert normalize("ollama", LEGACY, now)["weekly"]["remaining"] == 80
    for amount in (True, float("nan"), -1, 61):
        with pytest.raises(ValueError):
            normalize("ollama", {"included": dict(MONTH["included"], balance_usd=amount)}, now)
    with pytest.raises(ValueError):
        normalize("ollama", LEGACY, 5000000000)


@pytest.mark.asyncio
async def test_rotation_and_reset(monkeypatch):
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    calls = []

    def request(req):
        calls.append(req.url.host)
        if req.url.host == "ollama.com":
            return httpx.Response(200, json=MONTH)
        limited = dict(GO["usage"]["weekly"], status="rate-limited", percent=92)
        data = {"usage": dict(GO["usage"], weekly=limited)}
        return httpx.Response(
            200, json=data if req.headers["authorization"].endswith("held") else GO
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(request)) as client:
        guard = IncludedCapacity(client, "enforce")
        keys = ["secret-held", "secret-open"]

        async def select(provider):
            return await guard.filter(provider, keys, now + 10)

        assert (
            await asyncio.gather(select("opencode_go"), select("opencode_go_messages"))
            == [[keys[1]]] * 2
        )
        assert calls == ["opencode.ai"] * 2
        snap = await guard.snapshot({"opencode_go": keys, "opencode_go_messages": keys})
        assert len(snap["go"]) == 2 and "secret" not in json.dumps(snap)
        with pytest.raises(NoAvailableKeysError):
            await select("ollama_cloud")
        now += 61
        await select("opencode_go")
        assert len(calls) == 6


@pytest.mark.asyncio
async def test_unknown_and_disabled():
    def fail(req):
        return httpx.Response(302, headers={"location": "https://example.org"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail)) as client:
        guard = IncludedCapacity(client, "off")
        for mode in ("off", "observe", "enforce"):
            guard.mode = mode
            assert await guard.filter("other", ["a"], time.time() + 10) == ["a"]
            if mode == "enforce":
                with pytest.raises(NoAvailableKeysError):
                    await guard.filter("ollama_cloud", ["a"], time.time() + 10)
            else:
                assert await guard.filter("ollama_cloud", ["a"], time.time() + 10) == ["a"]
        assert len(guard.cache) == 1


def test_t3_stable_per_key_no_labels_from_credentials():
    from rotator_library.included import t3_limits

    row = dict(
        state="available", expires=time.time() + 30, windows=normalize("go", GO, time.time())
    )
    snapshot = dict(go=[row, row], ollama=[])
    view = t3_limits(snapshot, {"opencode_go": ["secret1", "secret2"]})
    reverse = t3_limits(snapshot, {"opencode_go_messages": ["secret2", "secret1"]})
    assert view["version"] == 1 and len(view["accounts"]) == 2
    assert view["accounts"] == reverse["accounts"][::-1]
    assert "secret" not in json.dumps(view)
    assert view["accounts"][0]["windows"][0]["kind"] == "session"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["opencode_go", "opencode_go_messages", "ollama_cloud"])
async def test_held_credentials_never_acquired(provider, tmp_path):
    from credential_admission_contract_support import make_client
    from unittest.mock import AsyncMock

    client, manager = make_client(tmp_path, acquire_timeout=2)
    client.all_credentials = {provider: ["synthetic-credential"]}
    manager.acquire_key = AsyncMock()
    guard = IncludedCapacity(None, "enforce")
    guard._read = AsyncMock(side_effect=ValueError("unavailable"))
    client.included = guard
    model = provider + "/deepseek-v4.1-flash"
    api = AsyncMock()
    with pytest.raises(NoAvailableKeysError):
        await client._execute_with_retry(api, request=None, model=model, messages=[])
    parts = [
        chunk
        async for chunk in client._streaming_acompletion_with_retry(
            request=None, model=model, messages=[]
        )
    ]
    assert "proxy_busy" in parts[0] and "synthetic" not in parts[0]
    manager.acquire_key.assert_not_awaited()
    api.assert_not_awaited()


@pytest.mark.asyncio
async def test_only_confirmed_full_go_exhaustion_activates_quota_overflow():
    guard = IncludedCapacity(None, "enforce")
    from unittest.mock import AsyncMock
    from rotator_library.credential_failures import build_public_stream_error

    limited = dict(GO["usage"]["weekly"], status="rate-limited")
    guard._read = AsyncMock(return_value={"usage": dict(GO["usage"], weekly=limited)})
    for full, expected in [(True, "proxy_all_credentials_exhausted"), (False, "proxy_busy")]:
        with pytest.raises(NoAvailableKeysError) as err:
            await guard.filter("opencode_go", ["a", "b"], time.time() + 5, full_pool=full)
        assert build_public_stream_error(err.value.category)["error"]["type"] == expected
    guard._read.side_effect = ValueError("unavailable")
    with pytest.raises(NoAvailableKeysError) as err:
        await guard.filter("opencode_go", ["a", "c"], time.time() + 5, full_pool=True)
    assert err.value.category == "proxy_busy"


def test_invalid_mode_at_startup(monkeypatch, tmp_path):
    from rotator_library.client import RotatingClient

    monkeypatch.setenv("INCLUDED_CAPACITY_MODE", "typo")
    with pytest.raises(ValueError, match="INCLUDED_CAPACITY_MODE"):
        RotatingClient(
            api_keys={"synthetic": ["x"]},
            oauth_credentials={},
            configure_logging=False,
            usage_file_path=str(tmp_path / "usage.json"),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_recheck_rotates_and_releases(tmp_path, stream):
    from credential_admission_contract_support import make_client
    from unittest.mock import AsyncMock

    client, manager = make_client(tmp_path, acquire_timeout=2)
    client.all_credentials = {"opencode_go": ["a", "b"]}
    manager.acquire_key = AsyncMock(side_effect=["a", "b"])
    manager.release_key = AsyncMock()
    guard = IncludedCapacity(None, "enforce")

    async def check(provider, keys, deadline, **kwargs):
        if "full_pool" not in kwargs:
            raise NoAvailableKeysError("held", code="included_capacity_hold")
        return keys

    guard.filter = check
    client.included = guard
    model = "opencode_go/deepseek-v4.1-flash"
    if stream:
        chunks = [
            c
            async for c in client._streaming_acompletion_with_retry(
                request=None, model=model, messages=[]
            )
        ]
        assert "proxy_busy" in chunks[0]
    else:
        with pytest.raises(NoAvailableKeysError):
            await client._execute_with_retry(AsyncMock(), request=None, model=model, messages=[])
    assert [call.args[0] for call in manager.release_key.await_args_list] == ["a", "b"]
    assert manager.acquire_key.await_args_list[1].kwargs["available_keys"] == ["b"]


def test_capacity_routes_keep_auth_safe_mode_and_off_contract():
    from types import SimpleNamespace

    from fastapi import FastAPI, HTTPException
    from fastapi.testclient import TestClient
    from proxy_app.capacity_routes import build_capacity_router

    state = SimpleNamespace(authorized=True, safe_mode=False)

    async def verify():
        if not state.authorized:
            raise HTTPException(status_code=401)

    def reject():
        if state.safe_mode:
            raise HTTPException(status_code=409)

    proxy = SimpleNamespace(included=IncludedCapacity(None, "off"), api_keys={})
    app = FastAPI()
    app.include_router(build_capacity_router(verify, lambda: proxy, reject))
    http = TestClient(app)
    paths = ("/v1/included-capacity", "/v1/t3-limits")

    off = http.get(paths[0])
    assert off.json() == {"mode": "off", "go": [], "ollama": []}
    assert http.get(paths[1]).status_code == 503
    proxy.included.mode = "observe"
    assert http.get(paths[0]).json() == {"mode": "observe", "go": [], "ollama": []}
    assert http.get(paths[1]).json() == {"version": 1, "accounts": []}
    state.safe_mode = True
    assert [http.get(path).status_code for path in paths] == [409, 409]
    state.authorized = False
    assert [http.get(path).status_code for path in paths] == [401, 401]
    assert http.get("/v1/go-usage-eligibility").status_code == 401


@pytest.mark.parametrize(
    "code, acquired, tried, expected",
    [
        ("included_capacity_hold", True, {"a"}, True),
        ("included_capacity_hold", True, {"a", "b"}, False),
        ("included_capacity_hold", False, {"a"}, False),
        ("acquisition_timeout", True, {"a"}, False),
    ],
)
def test_hold_rotatable(code, acquired, tried, expected):
    from rotator_library.included import hold_rotatable

    error = NoAvailableKeysError("held", code=code)
    assert hold_rotatable(error, acquired, ["a", "b"], tried) is expected


def test_availability_summary_matches_log_format():
    from rotator_library.usage_selection import summarize_availability

    stats = {"available": 2, "on_cooldown": 0, "fair_cycle_excluded": 0}
    assert summarize_availability(stats, 3) == "2(3)"
    stats.update(on_cooldown=1)
    assert summarize_availability(stats, 3) == "2(3,cd:1)"
    stats.update(fair_cycle_excluded=4)
    assert summarize_availability(stats, 3) == "2(3,cd:1,fc:4)"
