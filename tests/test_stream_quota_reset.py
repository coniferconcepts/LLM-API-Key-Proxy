"""Keep provider reset timing when a streamed error is reassembled from JSON."""

import json

import pytest

from rotator_library.client_stream_guard import StreamedAPIError
from rotator_library.stream_fail_closed import classify_stream_failure
import test_midstream_fail_closed as streams

quota_client = streams.streaming_client


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks", [0, 1], ids=["before-output", "after-output"])
async def test_quota_reset_delay_reaches_credential_accounting(quota_client, chunks):
    client, upstream = quota_client
    detail = {
        "code": 429,
        "status": "RESOURCE_EXHAUSTED",
        "message": "Your quota will reset after 156h14m36s.",
    }
    error = ValueError("Received chunk: " + json.dumps({"error": detail}))
    upstream.side_effect = [streams.response(chunks, error), streams.response(1)]
    result = await streams.collect(client)

    client.usage_manager.record_failure.assert_awaited_once()
    recorded = client.usage_manager.record_failure.await_args.args[2]
    assert recorded.error_type == "quota_exceeded"
    assert recorded.retry_after == 562476
    assert upstream.await_count == (1 if chunks else 2)
    assert client.usage_manager.release_key.await_count == upstream.await_count
    assert "156h14m36s" not in "".join(result)


@pytest.mark.parametrize(
    "detail",
    [
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "90s"},
        {
            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
            "metadata": {"quotaResetDelay": "1m30s"},
        },
    ],
)
def test_gemini_quota_metadata_survives_reassembly(detail):
    body = {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": [detail]}
    error = StreamedAPIError("Provider error", data={"error": body})
    result = classify_stream_failure(error, "gemini_cli")
    assert result.retry_after == 90
    assert result.original_exception is error
