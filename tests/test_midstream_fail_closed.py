from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest

from credential_admission_contract_support import _MODEL, make_client
import rotator_library.client as client_module


@pytest.fixture(params=[False, True], ids=["litellm", "custom-provider"])
def streaming_client(request, tmp_path, monkeypatch):
    client, _ = make_client(tmp_path, acquire_timeout=1.0)
    client.all_credentials = {"synthetic": ["first-credential", "second-credential"]}
    client.http_client = object()
    client.usage_manager = SimpleNamespace(
        get_credential_availability_stats=AsyncMock(
            return_value={"available": 2, "on_cooldown": 0, "fair_cycle_excluded": 0}
        ),
        acquire_key=AsyncMock(side_effect=["first-credential", "second-credential"]),
        release_key=AsyncMock(),
        record_failure=AsyncMock(),
        record_success=AsyncMock(),
    )
    upstream = AsyncMock()
    if request.param:
        plugin = SimpleNamespace(has_custom_logic=lambda: True, acompletion=upstream)
        client._get_provider_instance = lambda _provider: plugin
    else:
        client._get_provider_instance = lambda _provider: None
        monkeypatch.setattr(client_module.litellm, "acompletion", upstream)
    monkeypatch.setattr(client_module.random, "shuffle", lambda _items: None)
    return client, upstream


def content(index):
    return {"choices": [{"index": 0, "delta": {"content": f"part-{index}"}}]}


async def response(count, error=None):
    for index in range(count):
        yield content(index)
    if error is not None:
        raise error


def server_error():
    return client_module.litellm.InternalServerError(
        message="private-provider-detail", llm_provider="synthetic", model=_MODEL
    )


async def collect(client):
    return [
        chunk
        async for chunk in client._streaming_acompletion_with_retry(
            None, model=_MODEL, messages=[], stream=True
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("failure", ["server", "quota"])
async def test_midstream_error_stops_without_replaying(streaming_client, count, failure):
    client, upstream = streaming_client
    error = (
        server_error()
        if failure == "server"
        else client_module.litellm.RateLimitError(
            message="private-provider-detail quota exceeded",
            llm_provider="synthetic",
            model=_MODEL,
        )
    )
    upstream.side_effect = [response(count, error), response(1)]

    chunks = await collect(client)

    assert len(chunks) == count + 2
    for index, chunk in enumerate(chunks[:count]):
        assert json.loads(chunk.removeprefix("data: "))["choices"][0]["delta"] == {
            "content": f"part-{index}"
        }
    terminal = json.loads(chunks[-2].removeprefix("data: "))
    assert terminal == client_module.build_public_stream_error("internal_error")
    assert terminal["error"]["type"] == "proxy_internal_error"
    assert terminal["error"]["status"] == 500
    assert chunks[-1] == "data: [DONE]\n\n"
    assert "quota_exceeded" not in "".join(chunks)
    assert "private-provider-detail" not in "".join(chunks)
    upstream.assert_awaited_once()
    client.usage_manager.acquire_key.assert_awaited_once()
    client.usage_manager.record_failure.assert_awaited_once()
    args, kwargs = client.usage_manager.record_failure.await_args
    assert args[:2] == ("first-credential", _MODEL)
    assert args[2].original_exception is error
    assert args[2].error_type == ("server_error" if failure == "server" else "quota_exceeded")
    assert kwargs.get("increment_consecutive_failures", True) is (failure != "server")
    client.usage_manager.release_key.assert_awaited_once_with("first-credential", _MODEL)


@pytest.mark.asyncio
async def test_error_before_first_chunk_still_rotates(streaming_client):
    client, upstream = streaming_client
    upstream.side_effect = [response(0, server_error()), response(1)]

    chunks = await collect(client)

    assert len(chunks) == 2
    assert json.loads(chunks[0].removeprefix("data: "))["choices"][0]["delta"] == {
        "content": "part-0"
    }
    assert chunks[1] == "data: [DONE]\n\n"
    assert upstream.await_count == 2
    assert client.usage_manager.acquire_key.await_count == 2
    assert [
        args.kwargs.get("credential_identifier", args.kwargs.get("api_key"))
        for args in upstream.await_args_list
    ] == ["first-credential", "second-credential"]
    client.usage_manager.record_failure.assert_awaited_once()
    assert client.usage_manager.release_key.await_args_list == [
        call("first-credential", _MODEL),
        call("second-credential", _MODEL),
    ]


@pytest.mark.asyncio
async def test_midstream_cancellation_propagates_and_releases_key(streaming_client):
    client, upstream = streaming_client
    upstream.return_value = response(1, asyncio.CancelledError())
    stream = client._streaming_acompletion_with_retry(None, model=_MODEL, messages=[])
    assert "part-0" in await anext(stream)
    with pytest.raises(asyncio.CancelledError):
        await anext(stream)
    upstream.assert_awaited_once()
    client.usage_manager.record_failure.assert_not_awaited()
    client.usage_manager.release_key.assert_awaited_once_with("first-credential", _MODEL)


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["classify", "record"])
async def test_midstream_bookkeeping_failure_still_stops_without_replaying(
    streaming_client, broken
):
    client, upstream = streaming_client
    if broken == "classify":
        # retry_after_parse raises OverflowError on this value during classification.
        error = client_module.litellm.RateLimitError(
            message="private-provider-detail retry after: " + "9" * 400,
            llm_provider="synthetic",
            model=_MODEL,
        )
    else:
        error = server_error()
        client.usage_manager.record_failure.side_effect = RuntimeError("usage store down")
    upstream.side_effect = [response(1, error), response(1)]

    chunks = await collect(client)

    assert len(chunks) == 3
    assert "part-0" in chunks[0]
    terminal = json.loads(chunks[1].removeprefix("data: "))
    assert terminal == client_module.build_public_stream_error("internal_error")
    assert chunks[2] == "data: [DONE]\n\n"
    assert "private-provider-detail" not in "".join(chunks)
    upstream.assert_awaited_once()
    client.usage_manager.acquire_key.assert_awaited_once()
    assert client.usage_manager.record_failure.await_count == (1 if broken == "record" else 0)
    client.usage_manager.release_key.assert_awaited_once_with("first-credential", _MODEL)


def context_window_error():
    request = client_module.httpx.Request("POST", "https://synthetic.invalid/v1/chat")
    upstream_response = client_module.httpx.Response(
        400,
        request=request,
        text='{"error":{"message":"private-provider-detail context_length exceeded"}}',
    )
    return client_module.httpx.HTTPStatusError("400", request=request, response=upstream_response)


def assert_terminated_after_first_chunk(chunks):
    assert len(chunks) == 3
    assert "part-0" in chunks[0]
    terminal = json.loads(chunks[1].removeprefix("data: "))
    assert terminal == client_module.build_public_stream_error("internal_error")
    assert chunks[2] == "data: [DONE]\n\n"
    assert "private-provider-detail" not in "".join(chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("make_error", "error_type"),
    [
        (
            lambda: client_module.litellm.BadRequestError(
                message="private-provider-detail bad request",
                llm_provider="synthetic",
                model=_MODEL,
            ),
            "invalid_request",
        ),
        (context_window_error, "context_window_exceeded"),
    ],
    ids=["invalid_request", "context_window_exceeded"],
)
async def test_midstream_non_rotatable_error_leaves_key_healthy(
    streaming_client, monkeypatch, make_error, error_type
):
    # A bad client request after the first chunk is not the key's fault (opencode-router#56 r4).
    client, upstream = streaming_client
    error = make_error()
    assert client_module.classify_error(error, provider="synthetic").error_type == error_type
    cooldown = AsyncMock(return_value=False)
    monkeypatch.setattr(client, "_maybe_start_provider_cooldown_on_rate_limit", cooldown)
    upstream.side_effect = [response(1, error), response(1)]

    chunks = await collect(client)

    assert_terminated_after_first_chunk(chunks)
    upstream.assert_awaited_once()
    client.usage_manager.record_failure.assert_not_awaited()
    cooldown.assert_not_awaited()
    client.usage_manager.release_key.assert_awaited_once_with("first-credential", _MODEL)


@pytest.mark.asyncio
async def test_midstream_quota_error_goes_through_provider_cooldown(streaming_client, monkeypatch):
    client, upstream = streaming_client
    error = client_module.litellm.RateLimitError(
        message="private-provider-detail quota exceeded", llm_provider="synthetic", model=_MODEL
    )
    cooldown = AsyncMock(return_value=False)
    monkeypatch.setattr(client, "_maybe_start_provider_cooldown_on_rate_limit", cooldown)
    upstream.side_effect = [response(1, error), response(1)]

    chunks = await collect(client)

    assert_terminated_after_first_chunk(chunks)
    upstream.assert_awaited_once()
    cooldown.assert_awaited_once()
    kwargs = cooldown.await_args.kwargs
    assert kwargs["provider"] == "synthetic"
    assert kwargs["credentials_for_provider"] == ["first-credential", "second-credential"]
    assert set(kwargs["tried_creds"]) == {"first-credential"}
    assert kwargs["classified_error"].error_type == "quota_exceeded"
    assert kwargs["classified_error"].original_exception is error
    client.usage_manager.record_failure.assert_awaited_once()


@pytest.mark.asyncio
async def test_midstream_rate_limit_on_last_key_starts_provider_cooldown(
    streaming_client, monkeypatch
):
    client, upstream = streaming_client
    client.all_credentials = {"synthetic": ["first-credential"]}
    client.usage_manager.acquire_key.side_effect = ["first-credential"]
    start_cooldown = AsyncMock()
    # The admission fixture's cooldown manager never cools; add the call we assert on.
    monkeypatch.setattr(client.cooldown_manager, "start_cooldown", start_cooldown, raising=False)
    error = client_module.litellm.RateLimitError(
        message="private-provider-detail slow down", llm_provider="synthetic", model=_MODEL
    )
    assert client_module.classify_error(error, provider="synthetic").error_type == "rate_limit"
    upstream.side_effect = [response(1, error)]

    chunks = await collect(client)

    assert_terminated_after_first_chunk(chunks)
    upstream.assert_awaited_once()
    start_cooldown.assert_awaited_once_with("synthetic", 60)
    client.usage_manager.record_failure.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "status"), [(400, "INVALID_ARGUMENT"), (429, "RESOURCE_EXHAUSTED")]
)
async def test_reassembled_error_preserves_key_health(streaming_client, monkeypatch, code, status):
    client, upstream = streaming_client
    cooldown = AsyncMock(return_value=False)
    monkeypatch.setattr(client, "_maybe_start_provider_cooldown_on_rate_limit", cooldown)
    detail = {"code": code, "status": status, "message": "private-provider-detail"}
    error = ValueError("Received chunk: " + json.dumps({"error": detail}))
    upstream.side_effect = [response(1, error), response(1)]

    assert_terminated_after_first_chunk(await collect(client))
    upstream.assert_awaited_once()
    client.usage_manager.release_key.assert_awaited_once_with("first-credential", _MODEL)
    if code == 400:
        client.usage_manager.record_failure.assert_not_awaited()
        cooldown.assert_not_awaited()
    else:
        cooldown.assert_awaited_once()
        classified = cooldown.await_args.kwargs["classified_error"]
        assert (classified.status_code, classified.error_type) == (429, "quota_exceeded")
        client.usage_manager.record_failure.assert_awaited_once()
        assert client.usage_manager.record_failure.await_args.args[2] is classified
