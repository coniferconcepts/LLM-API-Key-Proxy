"""Clef-only POST /v1/systemone (cos#1603), what an upstream answer may contain: fakes only, no network, no real keys."""

from __future__ import annotations

import json
import types
from typing import Any

import httpx
import pytest
from systemone_fakes import (
    CLEF_ANSWER,
    FAKE_CREDENTIAL,
    FakeRotatingClient,
    _endless_body,
    _forward,
    _recording_upstream,
)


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


@pytest.mark.parametrize(("nesting", "relayed"), [(62, True), (63, False), (2_000, False)])
def test_answer_depth_is_capped_on_every_runtime(nesting: int, relayed: bool) -> None:
    from rotator_library.systemone import SystemoneError

    # Root object and answers map are levels 1 and 2; the cap is 64 levels, as for requests.
    raw = b'{"model":"clef","answers":{"q":' + b"[" * nesting + b"]" * nesting + b"}}"
    _calls, handler = _recording_upstream(raw=raw)
    client = FakeRotatingClient(handler)
    request = {"model": "clef", "state": "s", "questions": {"q": {}}}

    if relayed:
        assert _forward(client, request) == raw
        return
    with pytest.raises(SystemoneError) as error:
        _forward(client, request)
    assert (error.value.status, error.value.code) == (502, "upstream_unavailable")
