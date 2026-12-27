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
