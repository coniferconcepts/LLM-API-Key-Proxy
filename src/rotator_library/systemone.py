"""Clef-only Ollama Cloud ``POST /v1/systemone`` forwarding (coniferconcepts/cos#1603).

One model, one provider, one attempt: no routing policy, no credential rotation,
no fallback. The provider credential never leaves this module except as the
upstream ``Authorization`` header.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

SYSTEMONE_ROUTE = "/v1/systemone"
SYSTEMONE_MODEL = "ollama_cloud/clef"
SYSTEMONE_PROVIDER = "ollama_cloud"
SYSTEMONE_UPSTREAM_MODEL = "clef"
# Clef accepts at most 65,536 input tokens. A byte cap at ~4 bytes/token rejects far
# over-limit input before upstream; Ollama's own 400/413 remains the exact token check.
SYSTEMONE_MAX_BODY_BYTES = 65_536 * 4
SYSTEMONE_MAX_QUESTIONS = 64
SYSTEMONE_MAX_RESPONSE_BYTES = 1_048_576
_ANSWER_MODELS = frozenset({"clef", "clef:cloud"})
# Ollama's documented systemone answer: {model, answers{...}, usage{...}}; nothing else.
_ANSWER_FIELDS = frozenset({"model", "answers", "usage"})
_USAGE_FIELDS = frozenset({"input_tokens", "output_tokens"})
_MAX_ANSWER_DEPTH = 64  # same nesting cap as requests (request_boundary.MAX_JSON_DEPTH)
_REQUEST_FIELDS = frozenset({"model", "state", "questions"})
_UPSTREAM_ERRORS: dict[int, tuple[int, str]] = {
    400: (400, "systemone_request_invalid"),
    401: (502, "systemone_provider_auth"),
    402: (402, "systemone_plan_required"),
    403: (502, "systemone_provider_auth"),
    413: (413, "systemone_input_too_large"),
    429: (429, "rate_limited"),
}


_ERROR_MESSAGES = {
    400: "The request is invalid.",
    402: "The upstream plan does not allow this request.",
    403: "The request is not allowed.",
    413: "The request is too large.",
    429: "The upstream service rate limited the request.",
    502: "The upstream service returned an invalid response.",
    503: "The upstream service is unavailable.",
    504: "The upstream service timed out.",
}


def systemone_error_detail(status: int, code: str) -> dict[str, Any]:
    """Public error body for this route; kept apart from the shared proxy error table."""
    message = _ERROR_MESSAGES.get(status, "The proxy could not complete the request.")
    return {"type": "systemone_error", "code": code, "status": status, "message": message}


class SystemoneError(Exception):
    """A sanitized refusal: carries a status and a public code, never upstream text."""

    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


def validate_systemone_request(payload: Any) -> dict[str, Any]:
    """Return the upstream body for a valid Clef request, or raise SystemoneError."""
    if not isinstance(payload, dict):
        raise SystemoneError(400, "systemone_request_invalid")
    if payload.get("model") != SYSTEMONE_MODEL:
        raise SystemoneError(400, "systemone_model_not_allowed")
    if set(payload) != _REQUEST_FIELDS:
        # Images, keep_alive and every routing or credential override are refused.
        raise SystemoneError(400, "systemone_request_invalid")
    state = payload["state"]
    questions = payload["questions"]
    if not isinstance(state, (str, dict, list)):
        raise SystemoneError(400, "systemone_request_invalid")
    if not isinstance(questions, dict) or not 1 <= len(questions) <= SYSTEMONE_MAX_QUESTIONS:
        raise SystemoneError(400, "systemone_request_invalid")
    return {"model": SYSTEMONE_UPSTREAM_MODEL, "state": state, "questions": questions}


def _systemone_url(api_base: str | None) -> str:
    base = api_base or ""
    parts = urlsplit(base)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise SystemoneError(503, "systemone_unavailable")
    return f"{base.rstrip('/')}/systemone"


def _unique_members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # A repeated member could hide a value from screening while the raw bytes still carry it.
    members = dict(pairs)
    if len(members) != len(pairs):
        raise SystemoneError(502, "upstream_unavailable")
    return members


def _reject_constant(_constant: str) -> None:
    # NaN and Infinity are not JSON; strict clients would reject the relayed body.
    raise SystemoneError(502, "upstream_unavailable")


def _valid_usage(usage: Any) -> bool:
    return (
        isinstance(usage, dict)
        and set(usage) <= _USAGE_FIELDS
        and all(type(count) is int and count >= 0 for count in usage.values())
    )


def _within_depth(value: Any) -> bool:
    # Explicit cap: recursion limits differ across runtimes (3.14 parses far deeper).
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, (dict, list)):
            if depth > _MAX_ANSWER_DEPTH:
                return False
            children = item.values() if isinstance(item, dict) else item
            stack.extend((child, depth + 1) for child in children)
    return True


def _require_clef_answer(body: bytes, credentials: list[str]) -> None:
    try:
        answer = json.loads(
            body, object_pairs_hook=_unique_members, parse_constant=_reject_constant
        )
    except (ValueError, UnicodeDecodeError, RecursionError):
        raise SystemoneError(502, "systemone_identity_mismatch") from None
    model = answer.get("model") if isinstance(answer, dict) else None
    if not isinstance(model, str) or model not in _ANSWER_MODELS:
        raise SystemoneError(502, "systemone_identity_mismatch")
    if (
        not set(answer) <= _ANSWER_FIELDS
        or not isinstance(answer.get("answers"), dict)
        or not _valid_usage(answer.get("usage", {}))
        or not _within_depth(answer)
    ):
        # Errors, diagnostics and unknown fields are never relayed as a success.
        raise SystemoneError(502, "upstream_unavailable")
    try:
        decoded = json.dumps(answer, ensure_ascii=False)
    except RecursionError:
        raise SystemoneError(502, "upstream_unavailable") from None
    for credential in credentials:
        # Every pooled key, in raw or JSON-escaped form, not only the one used.
        if credential.encode() in body or credential in decoded:
            raise SystemoneError(502, "upstream_unavailable")


async def _read_capped(response: httpx.Response) -> bytes:
    if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
        raise SystemoneError(502, "upstream_unavailable")
    chunks: list[bytes] = []
    size = 0
    # Encoding is identity (checked above), so decoded bytes are the wire bytes.
    async for chunk in response.aiter_bytes():
        size += len(chunk)
        if size > SYSTEMONE_MAX_RESPONSE_BYTES:
            raise SystemoneError(502, "upstream_unavailable")
        chunks.append(chunk)
    return b"".join(chunks)


def _remaining(deadline: float) -> float:
    # No floor: time spent waiting for a key comes out of the same budget.
    remaining = deadline - time.time()
    if remaining <= 0:
        raise SystemoneError(504, "gateway_timeout")
    return remaining


async def _post_once(
    http_client: Any, url: str, upstream_body: dict[str, Any], credential: str, deadline: float
) -> bytes:
    # Streamed so neither an error body nor an oversized answer is buffered.
    async with http_client.stream(
        "POST",
        url,
        json=upstream_body,
        headers={"Authorization": f"Bearer {credential}", "Accept-Encoding": "identity"},
        timeout=_remaining(deadline),
        follow_redirects=False,
    ) as response:
        if response.status_code != 200:
            status, code = _UPSTREAM_ERRORS.get(response.status_code, (502, "upstream_unavailable"))
            raise SystemoneError(status, code)
        return await _read_capped(response)


_LATE_RELEASES: set[asyncio.Future[Any]] = set()


def _release_when_acquired(acquiring: asyncio.Future[Any], usage_manager: Any) -> None:
    def release(done: asyncio.Future[Any]) -> None:
        if done.cancelled() or done.exception() is not None:
            return
        releasing = asyncio.ensure_future(usage_manager.release_key(done.result(), SYSTEMONE_MODEL))
        _LATE_RELEASES.add(releasing)
        releasing.add_done_callback(_LATE_RELEASES.discard)

    acquiring.add_done_callback(release)


async def _acquire_within(usage_manager: Any, **acquire: Any) -> str:
    """Wait for a key no longer than the deadline; a key that arrives later is released."""
    budget = _remaining(acquire["deadline"])
    # Not cancelled on timeout: the pool may hold internal locks mid-acquire, so it is
    # left to finish and any key it hands out is returned to the pool.
    acquiring = asyncio.ensure_future(usage_manager.acquire_key(**acquire))
    try:
        return await asyncio.wait_for(asyncio.shield(acquiring), timeout=budget)
    except asyncio.TimeoutError:
        _release_when_acquired(acquiring, usage_manager)
        raise SystemoneError(504, "gateway_timeout") from None
    except asyncio.CancelledError:
        _release_when_acquired(acquiring, usage_manager)
        raise


async def forward_systemone(client: Any, upstream_body: dict[str, Any]) -> bytes:
    """POST once to Ollama Cloud with one pooled credential; return the body unchanged."""
    credentials = list(client.api_keys.get(SYSTEMONE_PROVIDER) or ())
    if not credentials:
        raise SystemoneError(503, "systemone_unavailable")
    url = _systemone_url(client.provider_config.get_api_base(SYSTEMONE_PROVIDER))
    started = time.time()
    deadline = started + client.global_timeout
    credential = await _acquire_within(
        client.usage_manager,
        available_keys=credentials,
        model=SYSTEMONE_MODEL,
        deadline=deadline,
        acquire_deadline=min(deadline, started + client.acquire_timeout),
        max_concurrent=client.max_concurrent_requests_per_key.get(SYSTEMONE_PROVIDER, 1),
        all_provider_credentials=credentials,
    )
    try:
        try:
            # One total budget covers connect, headers and every body read; httpx's own
            # timeout applies per read only.
            budget = _remaining(deadline)
            body = await asyncio.wait_for(
                _post_once(client.http_client, url, upstream_body, credential, deadline),
                timeout=budget,
            )
        except (httpx.TimeoutException, asyncio.TimeoutError):
            raise SystemoneError(504, "gateway_timeout") from None
        except httpx.HTTPError:
            raise SystemoneError(502, "upstream_unavailable") from None
        _require_clef_answer(body, credentials)
        await client.usage_manager.record_success(credential, SYSTEMONE_MODEL)
        return body
    finally:
        await client.usage_manager.release_key(credential, SYSTEMONE_MODEL)
