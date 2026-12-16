"""Fail closed after a streaming response has yielded a chunk."""

import functools
import json
import logging
from contextlib import aclosing

import litellm
from litellm.exceptions import APIConnectionError

from .error_handler import build_public_stream_error, classify_error, should_rotate_on_error

lib_logger = logging.getLogger("rotator_library")


async def _record_midstream_failure(
    error, credential, model, provider, usage_manager, on_rotatable_error=None
):
    """Record the failure; a bookkeeping error must not reach the caller's retry handlers.

    Mirrors the pre-first-chunk handlers: a non-rotatable error (a bad client request)
    is not the key's fault, so the key stays healthy; a rotatable error first gets the
    caller's peer-aware cooldown check, then a credential failure record.
    """
    original_exc = getattr(error, "data", error)
    try:
        classified_error = classify_error(original_exc, provider=provider)
        if not should_rotate_on_error(classified_error):
            lib_logger.warning(
                "Streaming request failed after a chunk category=%s status=%s "
                "(non-rotatable; key not marked failed); terminating.",
                classified_error.error_type,
                classified_error.status_code,
            )
            return
        if on_rotatable_error is not None:
            await on_rotatable_error(classified_error=classified_error)
        await usage_manager.record_failure(
            credential,
            model,
            classified_error,
            increment_consecutive_failures=not isinstance(
                original_exc,
                (
                    APIConnectionError,
                    litellm.InternalServerError,
                    litellm.ServiceUnavailableError,
                ),
            ),
        )
    except Exception as bookkeeping_error:
        lib_logger.warning(
            "Streaming request failed after a chunk; failure bookkeeping raised %s; terminating.",
            type(bookkeeping_error).__name__,
        )
        return
    lib_logger.warning(
        "Streaming request failed after a chunk category=%s status=%s; terminating.",
        classified_error.error_type,
        classified_error.status_code,
    )


async def fail_closed_stream(
    stream, credential, model, provider, usage_manager, on_rotatable_error=None
):
    yielded_chunk = False
    try:
        async with aclosing(stream):
            async for chunk in stream:
                yielded_chunk = True
                yield chunk
    except Exception as e:
        if not yielded_chunk:
            raise
        await _record_midstream_failure(
            e, credential, model, provider, usage_manager, on_rotatable_error
        )
        yield f"data: {json.dumps(build_public_stream_error('internal_error'))}\n\n"
        yield "data: [DONE]\n\n"


def midstream_guard(client, provider, credentials_for_provider, tried_creds):
    """Bind fail_closed_stream to one request: the client's usage manager and its
    peer-aware provider cooldown for this request's credentials and tried set."""

    async def cooldown(classified_error):
        await client._maybe_start_provider_cooldown_on_rate_limit(
            provider=provider,
            credentials_for_provider=credentials_for_provider,
            tried_creds=tried_creds,
            classified_error=classified_error,
        )

    return functools.partial(
        fail_closed_stream,
        provider=provider,
        usage_manager=client.usage_manager,
        on_rotatable_error=cooldown,
    )
