"""Clef-only POST /v1/systemone (cos#1603), request validation and the single forwarded call: fakes only, no network, no real keys."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from systemone_fakes import (
    CLEF_ANSWER,
    FAKE_CREDENTIAL,
    FakeRotatingClient,
    _forward,
    _recording_upstream,
    _request,
)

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
