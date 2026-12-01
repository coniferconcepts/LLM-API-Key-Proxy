"""POST /v1/systemone: Clef-only Ollama Cloud structured decisions, relayed unchanged."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import Response

from proxy_app.safe_errors import log_safe_exception, public_error_detail
from rotator_library.bounded_campaign import BoundedCampaignError, validate_internal_request
from rotator_library.error_handler import NoAvailableKeysError
from rotator_library.systemone import (
    SYSTEMONE_MAX_BODY_BYTES,
    SYSTEMONE_ROUTE,
    SystemoneError,
    forward_systemone,
    systemone_error_detail,
    validate_systemone_request,
)


async def _read_capped_body(request: Request) -> bytes:
    # Capped while reading, so the bound holds even if the body middleware is bypassed.
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > SYSTEMONE_MAX_BODY_BYTES:
            raise SystemoneError(413, "systemone_input_too_large")
        chunks.append(chunk)
    return b"".join(chunks)


async def _answer(request: Request) -> bytes:
    try:
        payload = json.loads(await _read_capped_body(request))
    except (ValueError, UnicodeDecodeError):
        raise SystemoneError(400, "systemone_request_invalid") from None
    headers = {name.lower(): value for name, value in request.headers.items()}
    try:
        bounded = validate_internal_request(headers, payload, method="POST", path=SYSTEMONE_ROUTE)
    except BoundedCampaignError:
        raise SystemoneError(403, "bounded_request_rejected") from None
    if bounded is not None:
        # No bounded campaign covers this route.
        raise SystemoneError(403, "bounded_request_rejected")
    upstream_body = validate_systemone_request(payload)
    return await forward_systemone(request.app.state.rotating_client, upstream_body)


def systemone_router(*dependencies: Callable[..., Any]) -> APIRouter:
    """The route behind the same dependencies (auth, safe-mode guard) as chat."""
    router = APIRouter(dependencies=[Depends(dependency) for dependency in dependencies])

    @router.post(SYSTEMONE_ROUTE)
    async def systemone(request: Request) -> Response:
        try:
            answer = await _answer(request)
        except NoAvailableKeysError as error:
            log_safe_exception("Systemone request", error, 503)
            # Same public body as the chat routes for an exhausted pool.
            raise HTTPException(status_code=503, detail=public_error_detail(503)) from None
        except SystemoneError as error:
            raise HTTPException(
                status_code=error.status, detail=systemone_error_detail(error.status, error.code)
            ) from None
        return Response(content=answer, status_code=200, media_type="application/json")

    return router
