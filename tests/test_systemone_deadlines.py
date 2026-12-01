"""Clef-only POST /v1/systemone (cos#1603), deadlines, key release and shared error bodies: fakes only, no network, no real keys."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
import pytest
from systemone_fakes import (
    CLEF_ANSWER,
    FAKE_CREDENTIAL,
    FakeRotatingClient,
    FakeUsageManager,
    _forward,
    _recording_upstream,
)


def test_transport_failure_releases_credential_and_does_not_retry() -> None:
    from rotator_library.systemone import SystemoneError

    attempts: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        raise httpx.ConnectError("boom", request=request)

    client = FakeRotatingClient(handler)
    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert (error.value.status, error.value.code) == (502, "upstream_unavailable")
    assert len(attempts) == 1
    assert client.usage_manager.released == [(FAKE_CREDENTIAL, "ollama_cloud/clef")]


def test_slow_key_acquisition_leaves_no_extra_upstream_budget() -> None:
    from rotator_library.systemone import SystemoneError

    class SlowAcquire(FakeUsageManager):
        async def acquire_key(self, **kwargs: Any) -> str:
            await asyncio.sleep(0.75)
            return await super().acquire_key(**kwargs)

    async def body():
        await asyncio.sleep(0.55)
        yield json.dumps(CLEF_ANSWER).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body())

    client = FakeRotatingClient(handler)
    client.usage_manager = SlowAcquire()
    client.global_timeout = 1
    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert (error.value.status, error.value.code) == (504, "gateway_timeout")
    assert client.usage_manager.successes == []
    assert len(client.usage_manager.released) == 1


def test_key_acquisition_is_bounded_by_the_global_deadline() -> None:
    client = FakeRotatingClient(lambda request: httpx.Response(200, json=CLEF_ANSWER))
    client.global_timeout = 1
    client.acquire_timeout = 10
    started = time.time()
    _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    acquired = client.usage_manager.acquired[0]
    assert acquired["acquire_deadline"] <= acquired["deadline"] <= started + 1.5


def test_budget_spent_on_acquisition_starts_no_upstream_call(
    recwarn: pytest.WarningsRecorder,
) -> None:
    from rotator_library.systemone import SystemoneError, forward_systemone

    class ExpiredAcquire(FakeUsageManager):
        async def acquire_key(self, **kwargs: Any) -> str:
            await asyncio.sleep(1.1)
            return await super().acquire_key(**kwargs)

    calls, handler = _recording_upstream(200, CLEF_ANSWER)
    client = FakeRotatingClient(handler)
    client.usage_manager = ExpiredAcquire()
    client.global_timeout = 1

    async def scenario() -> SystemoneError:
        with pytest.raises(SystemoneError) as error:
            await forward_systemone(client, {"model": "clef", "state": "s", "questions": {"q": {}}})
        await asyncio.sleep(0.5)  # the pool hands out the key late; it must go back
        return error.value

    error = asyncio.run(scenario())
    assert (error.status, error.code) == (504, "gateway_timeout")
    assert calls == []
    assert len(client.usage_manager.released) == 1
    assert not [w for w in recwarn if "never awaited" in str(w.message)]


def test_a_stalled_pool_cannot_outlast_the_deadline_and_a_late_key_is_released() -> None:
    from rotator_library.systemone import SystemoneError, forward_systemone

    class StalledAcquire(FakeUsageManager):
        async def acquire_key(self, **kwargs: Any) -> str:
            # Like the pool's init lock: waits without looking at any deadline.
            await asyncio.sleep(0.3)
            return await super().acquire_key(**kwargs)

    calls, handler = _recording_upstream(200, CLEF_ANSWER)
    client = FakeRotatingClient(handler)
    client.usage_manager = StalledAcquire()
    client.global_timeout = 0.05

    async def scenario() -> float:
        started = time.monotonic()
        with pytest.raises(SystemoneError) as error:
            await forward_systemone(client, {"model": "clef", "state": "s", "questions": {}})
        elapsed = time.monotonic() - started
        assert (error.value.status, error.value.code) == (504, "gateway_timeout")
        await asyncio.sleep(0.5)
        return elapsed

    elapsed = asyncio.run(scenario())
    assert elapsed < 0.2
    assert calls == []
    assert client.usage_manager.released == [(FAKE_CREDENTIAL, "ollama_cloud/clef")]


def test_slow_drip_answer_is_bounded_by_the_global_timeout() -> None:
    from rotator_library.systemone import SystemoneError

    drips: list[int] = []

    async def body():
        # Each read is fast enough for a per-read timeout; only a total budget stops it.
        while True:
            if len(drips) >= 20:
                raise AssertionError("no overall deadline")
            drips.append(1)
            yield b" "
            await asyncio.sleep(0.25)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body())

    client = FakeRotatingClient(handler)
    client.global_timeout = 1
    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert (error.value.status, error.value.code) == (504, "gateway_timeout")
    assert len(drips) < 10
    assert client.usage_manager.released == [(FAKE_CREDENTIAL, "ollama_cloud/clef")]


@pytest.mark.parametrize("status", [402, 403, 413])
def test_shared_public_errors_are_unchanged_by_systemone(status: int) -> None:
    """Systemone keeps its own messages; other routes' sanitized errors stay as before."""
    from proxy_app.safe_errors import anthropic_error_content, public_error_detail

    fallback = "The proxy could not complete the request."
    assert public_error_detail(status)["message"] == fallback
    assert anthropic_error_content(status)["error"]["message"] == fallback
