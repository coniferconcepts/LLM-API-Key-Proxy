"""Clef-only POST /v1/systemone (cos#1603): fakes only, no network, no real keys."""

from __future__ import annotations

import asyncio
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.testclient import TestClient

from test_local_transport_safe_mode import _block_catalog_fetches, _import_proxy_main

FAKE_CREDENTIAL = "fake-ollama-cloud-credential"
CLEF_ANSWER = {
    "model": "clef",
    "answers": {"ok": {"type": "choice", "choice": "yes"}},
    "usage": {"input_tokens": 12, "output_tokens": 3},
}


def _request(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": "ollama_cloud/clef",
        "state": "the build is green",
        "questions": {"ok": {"type": "choice", "choices": ["yes", "no"]}},
    }
    body.update(overrides)
    return body


class FakeUsageManager:
    def __init__(self) -> None:
        self.acquired: list[dict[str, Any]] = []
        self.released: list[tuple[str, str]] = []
        self.successes: list[tuple[str, str]] = []

    async def acquire_key(self, **kwargs: Any) -> str:
        self.acquired.append(kwargs)
        return kwargs["available_keys"][0]

    async def release_key(self, key: str, model: str) -> None:
        self.released.append((key, model))

    async def record_success(self, key: str, model: str, completion_response: Any = None) -> None:
        self.successes.append((key, model))


class FakeProviderConfig:
    def __init__(self, base: str | None) -> None:
        self.base = base

    def get_api_base(self, provider: str) -> str | None:
        return self.base if provider == "ollama_cloud" else None


class FakeRotatingClient:
    def __init__(
        self,
        handler,
        *,
        base: str | None = "https://ollama.com/v1",
        keys=None,
        follow_redirects: bool = False,
    ) -> None:
        self.api_keys = {"ollama_cloud": [FAKE_CREDENTIAL, "fake-second"] if keys is None else keys}
        self.provider_config = FakeProviderConfig(base)
        self.usage_manager = FakeUsageManager()
        self.http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), follow_redirects=follow_redirects
        )
        self.global_timeout = 30
        self.acquire_timeout = 5
        self.max_concurrent_requests_per_key = {"ollama_cloud": 3}


def _recording_upstream(status: int = 200, payload: Any = None, *, raw: bytes | None = None):
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if raw is not None:
            return httpx.Response(status, content=raw)
        return httpx.Response(status, json=CLEF_ANSWER if payload is None else payload)

    return calls, handler


def _forward(client: FakeRotatingClient, body: dict[str, Any]) -> bytes:
    from rotator_library.systemone import forward_systemone

    return asyncio.run(forward_systemone(client, body))


# --- request validation -------------------------------------------------------


def test_validate_accepts_only_clef_and_rebuilds_body() -> None:
    from rotator_library.systemone import validate_systemone_request

    upstream = validate_systemone_request(_request())

    assert upstream == {
        "model": "clef",
        "state": "the build is green",
        "questions": {"ok": {"type": "choice", "choices": ["yes", "no"]}},
    }


@pytest.mark.parametrize(
    "model",
    ["ollama_cloud/glm-5", "clef", "clef-shadow", "openrouter/clef", "OLLAMA_CLOUD/clef", None, 7],
)
def test_validate_refuses_every_other_model(model: Any) -> None:
    from rotator_library.systemone import SystemoneError, validate_systemone_request

    with pytest.raises(SystemoneError) as error:
        validate_systemone_request(_request(model=model))

    assert (error.value.status, error.value.code) == (400, "systemone_model_not_allowed")


@pytest.mark.parametrize(
    "payload",
    [
        [],
        _request(images=["aGk="]),
        _request(keep_alive="5m"),
        _request(api_base="https://evil.invalid"),
        _request(questions={}),
        _request(questions={f"q{i}": {"type": "noul"} for i in range(65)}),
        _request(questions=["not", "an", "object"]),
        _request(state=None),
        {k: v for k, v in _request().items() if k != "state"},
    ],
)
def test_validate_refuses_bad_shapes(payload: Any) -> None:
    from rotator_library.systemone import SystemoneError, validate_systemone_request

    with pytest.raises(SystemoneError) as error:
        validate_systemone_request(payload)

    assert (error.value.status, error.value.code) == (400, "systemone_request_invalid")


def test_body_cap_matches_65536_tokens_at_4_bytes_each() -> None:
    from rotator_library.systemone import SYSTEMONE_MAX_BODY_BYTES

    assert SYSTEMONE_MAX_BODY_BYTES == 65_536 * 4


# --- upstream forwarding -------------------------------------------------------


def test_forward_posts_once_to_ollama_cloud_systemone_and_passes_bytes_through() -> None:
    raw = json.dumps(CLEF_ANSWER, separators=(",", ":")).encode() + b"  "
    calls, handler = _recording_upstream(raw=raw)
    client = FakeRotatingClient(handler)

    result = _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert result == raw
    assert len(calls) == 1
    sent = calls[0]
    assert str(sent.url) == "https://ollama.com/v1/systemone"
    assert sent.method == "POST"
    assert sent.headers["authorization"] == f"Bearer {FAKE_CREDENTIAL}"
    assert json.loads(sent.content) == {"model": "clef", "state": "s", "questions": {"q": {}}}
    manager = client.usage_manager
    assert [call["model"] for call in manager.acquired] == ["ollama_cloud/clef"]
    assert manager.acquired[0]["available_keys"] == [FAKE_CREDENTIAL, "fake-second"]
    assert manager.released == [(FAKE_CREDENTIAL, "ollama_cloud/clef")]
    assert manager.successes == [(FAKE_CREDENTIAL, "ollama_cloud/clef")]


@pytest.mark.parametrize(
    ("upstream_status", "status", "code"),
    [
        (400, 400, "systemone_request_invalid"),
        (401, 502, "systemone_provider_auth"),
        (402, 402, "systemone_plan_required"),
        (403, 502, "systemone_provider_auth"),
        (404, 502, "upstream_unavailable"),
        (413, 413, "systemone_input_too_large"),
        (429, 429, "rate_limited"),
        (500, 502, "upstream_unavailable"),
    ],
)
def test_upstream_errors_are_terminal_single_attempt_and_sanitized(
    upstream_status: int, status: int, code: str
) -> None:
    from rotator_library.systemone import SystemoneError

    leaked = f"upstream said {FAKE_CREDENTIAL}"
    calls, handler = _recording_upstream(upstream_status, {"error": leaked})
    client = FakeRotatingClient(handler)

    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert (error.value.status, error.value.code) == (status, code)
    assert leaked not in str(error.value)
    assert len(calls) == 1, "no rotation to a second credential"
    assert len(client.usage_manager.acquired) == 1
    assert client.usage_manager.released == [(FAKE_CREDENTIAL, "ollama_cloud/clef")]
    assert client.usage_manager.successes == []


@pytest.mark.parametrize(
    "answer",
    [
        {**CLEF_ANSWER, "model": "glm-5"},
        {"answers": {}},
        ["not", "an", "object"],
        {**CLEF_ANSWER, "model": []},
        {**CLEF_ANSWER, "model": {"id": "clef"}},
    ],
)
def test_answer_from_another_model_is_rejected(answer: Any) -> None:
    from rotator_library.systemone import SystemoneError

    _calls, handler = _recording_upstream(200, answer)
    client = FakeRotatingClient(handler)

    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert (error.value.status, error.value.code) == (502, "systemone_identity_mismatch")
    assert client.usage_manager.successes == []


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


def test_redirect_is_not_followed() -> None:
    from rotator_library.systemone import SystemoneError

    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(307, headers={"Location": "https://ollama.com/v1/elsewhere"})

    # The pooled client follows redirects; only the per-request guard stops it.
    client = FakeRotatingClient(handler, follow_redirects=True)

    with pytest.raises(SystemoneError):
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert len(calls) == 1


@pytest.mark.parametrize(
    "base", ["http://ollama.com/v1", "https://user:pw@ollama.com/v1", "ftp://ollama.com", ""]
)
def test_non_https_base_is_refused_before_any_credential_is_acquired(base: str) -> None:
    from rotator_library.systemone import SystemoneError

    calls, handler = _recording_upstream()
    client = FakeRotatingClient(handler, base=base)

    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert error.value.status == 503
    assert calls == []
    assert client.usage_manager.acquired == []


def test_missing_ollama_cloud_credentials_never_falls_back() -> None:
    from rotator_library.systemone import SystemoneError

    calls, handler = _recording_upstream()
    client = FakeRotatingClient(handler, keys=[])
    client.api_keys["openrouter"] = ["fake-openrouter"]

    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert (error.value.status, error.value.code) == (503, "systemone_unavailable")
    assert calls == []


def _endless_body(chunks_sent: list[int], chunk: bytes = b"x" * 65_536, limit: int = 64):
    async def body():
        while True:
            if len(chunks_sent) >= limit:
                raise AssertionError("read far past the cap")
            chunks_sent.append(len(chunk))
            yield chunk

    return body()


def test_oversized_answer_stops_reading_at_the_cap() -> None:
    from rotator_library.systemone import SYSTEMONE_MAX_RESPONSE_BYTES, SystemoneError

    chunks_sent: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=_endless_body(chunks_sent))

    client = FakeRotatingClient(handler)
    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert (error.value.status, error.value.code) == (502, "upstream_unavailable")
    assert sum(chunks_sent) <= SYSTEMONE_MAX_RESPONSE_BYTES + 2 * 65_536
    assert client.usage_manager.successes == []
    assert client.usage_manager.released == [(FAKE_CREDENTIAL, "ollama_cloud/clef")]


def test_error_status_body_is_never_read() -> None:
    from rotator_library.systemone import SystemoneError

    chunks_sent: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, content=_endless_body(chunks_sent))

    client = FakeRotatingClient(handler)
    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert (error.value.status, error.value.code) == (402, "systemone_plan_required")
    assert chunks_sent == []


def test_compressed_answer_is_refused_and_identity_is_requested() -> None:
    from rotator_library.systemone import SystemoneError

    async def unread():
        raise AssertionError("compressed body was read")
        yield b""

    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, headers={"Content-Encoding": "gzip"}, content=unread())

    client = FakeRotatingClient(handler)
    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert (error.value.status, error.value.code) == (502, "upstream_unavailable")
    assert calls[0].headers["accept-encoding"] == "identity"
    assert client.usage_manager.successes == []


@pytest.mark.parametrize(
    "answer",
    [
        {**CLEF_ANSWER, "note": f"echo Bearer {FAKE_CREDENTIAL}"},
        {**CLEF_ANSWER, "error": {"message": "upstream failure"}},
        {"model": "clef", "message": "upstream internal diagnostic"},
        {"model": "clef", "answers": ["not", "a", "map"]},
        {**CLEF_ANSWER, "debug": "extra field"},
        {**CLEF_ANSWER, "usage": "not a map"},
        {"model": "clef", "answers": {}, "usage": {"message": "upstream diagnostic"}},
        {**CLEF_ANSWER, "usage": {"input_tokens": "12"}},
        {**CLEF_ANSWER, "usage": {"input_tokens": True}},
    ],
)
def test_clef_answer_carrying_an_error_or_the_credential_is_refused(answer: Any) -> None:
    from rotator_library.systemone import SystemoneError

    _calls, handler = _recording_upstream(200, answer)
    client = FakeRotatingClient(handler)

    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert (error.value.status, error.value.code) == (502, "upstream_unavailable")
    assert FAKE_CREDENTIAL not in str(error.value)
    assert client.usage_manager.successes == []


def test_json_escaped_credential_in_an_answer_is_refused() -> None:
    from rotator_library.systemone import SystemoneError

    escaped = "".join(f"\\u{ord(char):04x}" for char in FAKE_CREDENTIAL)
    raw = ('{"model":"clef","answers":{"q":{"choice":"' + escaped + '"}}}').encode()
    assert FAKE_CREDENTIAL.encode() not in raw
    assert FAKE_CREDENTIAL in json.dumps(json.loads(raw))
    _calls, handler = _recording_upstream(raw=raw)
    client = FakeRotatingClient(handler)

    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert (error.value.status, error.value.code) == (502, "upstream_unavailable")
    assert client.usage_manager.successes == []


def test_duplicate_members_cannot_hide_an_escaped_credential() -> None:
    from rotator_library.systemone import SystemoneError

    escaped = "".join(f"\\u{ord(char):04x}" for char in FAKE_CREDENTIAL)
    raw = (
        '{"model":"clef","answers":{"q":"' + escaped + '","q":"ok"},'
        '"usage":{"input_tokens":1,"output_tokens":1}}'
    ).encode()
    assert FAKE_CREDENTIAL not in json.dumps(json.loads(raw))
    _calls, handler = _recording_upstream(raw=raw)
    client = FakeRotatingClient(handler)

    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert error.value.status == 502
    assert client.usage_manager.successes == []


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


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_non_standard_json_constants_are_refused(constant: str) -> None:
    from rotator_library.systemone import SystemoneError

    raw = ('{"model":"clef","answers":{"q":' + constant + "}}").encode()
    _calls, handler = _recording_upstream(raw=raw)
    client = FakeRotatingClient(handler)

    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert error.value.status == 502
    assert client.usage_manager.successes == []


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


def test_any_pooled_credential_in_an_answer_is_refused() -> None:
    from rotator_library.systemone import SystemoneError

    answer = {**CLEF_ANSWER, "answers": {"ok": {"type": "choice", "choice": "fake-second"}}}
    _calls, handler = _recording_upstream(200, answer)
    client = FakeRotatingClient(handler)

    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert (error.value.status, error.value.code) == (502, "upstream_unavailable")
    assert client.usage_manager.successes == []


def test_deeply_nested_answer_is_a_sanitized_502() -> None:
    from rotator_library.systemone import SystemoneError

    raw = b'{"model":"clef","answers":{"q":' + b"[" * 50_000 + b"]" * 50_000 + b"}}"
    _calls, handler = _recording_upstream(raw=raw)
    client = FakeRotatingClient(handler)

    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert error.value.status == 502


def test_answer_too_deep_to_screen_is_a_sanitized_502(monkeypatch: pytest.MonkeyPatch) -> None:
    from rotator_library import systemone
    from rotator_library.systemone import SystemoneError

    def too_deep(*_args: Any, **_kwargs: Any) -> str:
        raise RecursionError

    # Parsing can succeed just below the limit where re-serializing for screening fails.
    monkeypatch.setattr(systemone, "json", types.SimpleNamespace(loads=json.loads, dumps=too_deep))
    _calls, handler = _recording_upstream(200, CLEF_ANSWER)
    client = FakeRotatingClient(handler)

    with pytest.raises(SystemoneError) as error:
        _forward(client, {"model": "clef", "state": "s", "questions": {"q": {}}})

    assert (error.value.status, error.value.code) == (502, "upstream_unavailable")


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


# --- HTTP route --------------------------------------------------------------


HEADERS = {"Authorization": "Bearer proxy-token", "Host": "127.0.0.1"}


@pytest.fixture
def proxy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    module = _import_proxy_main(monkeypatch, tmp_path, "http://127.0.0.1:2465/v1", safe_mode=False)
    _block_catalog_fetches(monkeypatch)
    forwarded: list[dict[str, Any]] = []

    async def fake_forward(_client: Any, body: dict[str, Any]) -> bytes:
        forwarded.append(body)
        return b'{"model":"clef","answers":{},"usage":{"input_tokens":1,"output_tokens":1}} '

    # The module main.py loaded (the import helper reloads proxy_app).
    systemone_route = sys.modules["proxy_app.systemone_route"]
    monkeypatch.setattr(systemone_route, "forward_systemone", fake_forward)
    with TestClient(module.app, base_url="http://127.0.0.1") as client:
        yield client, forwarded


def test_route_requires_the_proxy_key(proxy) -> None:
    client, forwarded = proxy

    response = client.post("/v1/systemone", headers={"Host": "127.0.0.1"}, json=_request())

    assert response.status_code == 401
    assert forwarded == []


def test_route_forwards_clef_and_returns_upstream_bytes(proxy) -> None:
    client, forwarded = proxy

    response = client.post("/v1/systemone", headers=HEADERS, json=_request())

    assert response.status_code == 200
    assert response.content == (
        b'{"model":"clef","answers":{},"usage":{"input_tokens":1,"output_tokens":1}} '
    )
    assert response.headers["content-type"].startswith("application/json")
    assert forwarded == [
        {
            "model": "clef",
            "state": "the build is green",
            "questions": {"ok": {"type": "choice", "choices": ["yes", "no"]}},
        }
    ]


def test_route_refuses_other_models_before_forwarding(proxy) -> None:
    client, forwarded = proxy

    response = client.post(
        "/v1/systemone", headers=HEADERS, json=_request(model="ollama_cloud/glm-5")
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "systemone_model_not_allowed"
    assert forwarded == []


def test_route_refuses_oversized_body_before_forwarding(proxy) -> None:
    client, forwarded = proxy
    body = json.dumps(_request(state="x" * (65_536 * 4))).encode()

    response = client.post(
        "/v1/systemone",
        headers={**HEADERS, "Content-Type": "application/json"},
        content=body,
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "systemone_input_too_large"
    assert forwarded == []


@pytest.mark.parametrize(
    "override",
    [{"api_key": "client-supplied"}, {"metadata": {"api_base": "https://evil.invalid"}}],
)
def test_route_refuses_client_overrides(proxy, override: dict[str, Any]) -> None:
    client, forwarded = proxy

    response = client.post("/v1/systemone", headers=HEADERS, json=_request(**override))

    assert response.status_code == 400
    assert forwarded == []


def test_route_refuses_bounded_campaign_headers(proxy) -> None:
    client, forwarded = proxy

    response = client.post(
        "/v1/systemone",
        headers={**HEADERS, "X-Opencode-Bounded-Attempt": "1"},
        json=_request(),
    )

    assert response.status_code == 403
    assert forwarded == []


def test_route_is_disabled_in_local_transport_safe_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = _import_proxy_main(monkeypatch, tmp_path, "http://127.0.0.1:2465/v1", safe_mode=True)
    _block_catalog_fetches(monkeypatch)
    forwarded: list[Any] = []

    async def fake_forward(*args: Any) -> bytes:
        forwarded.append(args)
        return b"{}"

    # The module main.py loaded (the import helper reloads proxy_app).
    systemone_route = sys.modules["proxy_app.systemone_route"]
    monkeypatch.setattr(systemone_route, "forward_systemone", fake_forward)
    with TestClient(module.app, base_url="http://127.0.0.1") as client:
        response = client.post("/v1/systemone", headers=HEADERS, json=_request())

    assert response.status_code == 409
    assert forwarded == []


@pytest.mark.parametrize(
    ("root_path", "path"),
    [("", "/v1/systemone"), ("/proxy", "/proxy/v1/systemone"), ("/", "/v1/systemone")],
)
def test_mounted_route_keeps_the_json_boundary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, root_path: str, path: str
) -> None:
    """A mounted path gets the same structure checks as the plain path."""
    module = _import_proxy_main(monkeypatch, tmp_path, "http://127.0.0.1:2465/v1", safe_mode=False)
    _block_catalog_fetches(monkeypatch)
    state: Any = "leaf"
    for _ in range(70):
        state = [state]
    body = json.dumps(_request(state=state)).encode()
    sent: list[dict[str, Any]] = []
    delivered = False

    async def receive() -> dict[str, Any]:
        nonlocal delivered
        if delivered:
            raise AssertionError("body read twice")
        delivered = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": root_path,
        "headers": [
            (b"host", b"127.0.0.1"),
            (b"authorization", b"Bearer proxy-token"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }
    with TestClient(module.app, base_url="http://127.0.0.1"):
        asyncio.run(module.app(scope, receive, send))

    start = next(message for message in sent if message["type"] == "http.response.start")
    reply = b"".join(
        message.get("body", b"") for message in sent if message["type"] == "http.response.body"
    )
    assert start["status"] == 400
    assert json.loads(reply)["detail"]["code"] == "json_too_deep"


@pytest.mark.parametrize("root_path", ["", "/proxy"])
def test_route_stops_reading_a_chunked_body_at_the_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, root_path: str
) -> None:
    """The body bound applies while reading, before the route sees any bytes."""
    module = _import_proxy_main(monkeypatch, tmp_path, "http://127.0.0.1:2465/v1", safe_mode=False)
    _block_catalog_fetches(monkeypatch)
    from rotator_library.systemone import SYSTEMONE_MAX_BODY_BYTES

    chunk = b"x" * 16_384
    received: list[int] = []
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        if sum(received) > 4 * SYSTEMONE_MAX_BODY_BYTES:
            raise AssertionError("read far past the cap")
        received.append(len(chunk))
        return {"type": "http.request", "body": chunk, "more_body": True}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"{root_path}/v1/systemone",
        "raw_path": f"{root_path}/v1/systemone".encode(),
        "query_string": b"",
        "root_path": root_path,
        "headers": [
            (b"host", b"127.0.0.1"),
            (b"authorization", b"Bearer proxy-token"),
            (b"content-type", b"application/json"),
            (b"transfer-encoding", b"chunked"),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }
    with TestClient(module.app, base_url="http://127.0.0.1"):
        asyncio.run(module.app(scope, receive, send))

    start = next(message for message in sent if message["type"] == "http.response.start")
    body = b"".join(
        message.get("body", b"") for message in sent if message["type"] == "http.response.body"
    )
    assert start["status"] == 413
    assert json.loads(body)["detail"]["code"] == "systemone_input_too_large"
    assert sum(received) <= SYSTEMONE_MAX_BODY_BYTES + len(chunk)
