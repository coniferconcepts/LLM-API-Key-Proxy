"""Clef-only Ollama Cloud ``POST /v1/systemone`` forwarding (coniferconcepts/cos#1603).

One model, one provider, one attempt: no routing policy, no credential rotation,
no fallback. The provider credential never leaves this module except as the
upstream ``Authorization`` header.
"""

from __future__ import annotations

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
_REQUEST_FIELDS = frozenset({"model", "state", "questions"})
_UPSTREAM_ERRORS: dict[int, tuple[int, str]] = {
    400: (400, "systemone_request_invalid"),
    401: (502, "systemone_provider_auth"),
    402: (402, "systemone_plan_required"),
    403: (502, "systemone_provider_auth"),
    413: (413, "systemone_input_too_large"),
    429: (429, "rate_limited"),
}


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
    parts = urlsplit(api_base or "")
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise SystemoneError(503, "systemone_unavailable")
    return f"{api_base.rstrip('/')}/systemone"


def _require_clef_answer(body: bytes, credential: str) -> None:
    try:
        answer = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        raise SystemoneError(502, "systemone_identity_mismatch") from None
    model = answer.get("model") if isinstance(answer, dict) else None
    if not isinstance(model, str) or model not in _ANSWER_MODELS:
        raise SystemoneError(502, "systemone_identity_mismatch")
    if "error" in answer or credential.encode() in body:
        # Never relay an upstream error or an echoed credential as a success.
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


async def forward_systemone(client: Any, upstream_body: dict[str, Any]) -> bytes:
    """POST once to Ollama Cloud with one pooled credential; return the body unchanged."""
    credentials = list(client.api_keys.get(SYSTEMONE_PROVIDER) or ())
    if not credentials:
        raise SystemoneError(503, "systemone_unavailable")
    url = _systemone_url(client.provider_config.get_api_base(SYSTEMONE_PROVIDER))
    started = time.time()
    deadline = started + client.global_timeout
    credential = await client.usage_manager.acquire_key(
        available_keys=credentials,
        model=SYSTEMONE_MODEL,
        deadline=deadline,
        acquire_deadline=started + client.acquire_timeout,
        max_concurrent=client.max_concurrent_requests_per_key.get(SYSTEMONE_PROVIDER, 1),
        all_provider_credentials=credentials,
    )
    try:
        try:
            # Streamed so neither an error body nor an oversized answer is buffered.
            async with client.http_client.stream(
                "POST",
                url,
                json=upstream_body,
                headers={"Authorization": f"Bearer {credential}", "Accept-Encoding": "identity"},
                timeout=max(1.0, deadline - time.time()),
                follow_redirects=False,
            ) as response:
                if response.status_code != 200:
                    status, code = _UPSTREAM_ERRORS.get(
                        response.status_code, (502, "upstream_unavailable")
                    )
                    raise SystemoneError(status, code)
                body = await _read_capped(response)
        except httpx.TimeoutException:
            raise SystemoneError(504, "gateway_timeout") from None
        except httpx.HTTPError:
            raise SystemoneError(502, "upstream_unavailable") from None
        _require_clef_answer(body, credential)
        await client.usage_manager.record_success(credential, SYSTEMONE_MODEL)
        return body
    finally:
        await client.usage_manager.release_key(credential, SYSTEMONE_MODEL)
