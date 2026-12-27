"""Authenticated read-only views of per-credential capacity."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request


def build_capacity_router(
    verify_api_key: Callable[[Request], Awaitable[str | None]],
    get_rotating_client: Callable[[Request], Any],
    reject_in_safe_mode: Callable[[], None],
) -> APIRouter:
    router = APIRouter()

    @router.get("/v1/included-capacity")
    async def included_capacity(
        _=Depends(verify_api_key),
        client=Depends(get_rotating_client),
    ):
        reject_in_safe_mode()
        if client.included.mode == "off":
            return {"mode": "off", "go": [], "ollama": []}
        return await client.included.snapshot(client.api_keys)

    @router.get("/v1/t3-limits")
    async def t3_limits_view(
        _=Depends(verify_api_key),
        client=Depends(get_rotating_client),
    ):
        from rotator_library.included import t3_limits

        snapshot = await included_capacity(_, client)
        if snapshot["mode"] == "off":
            raise HTTPException(status_code=503)
        return t3_limits(snapshot, client.api_keys)

    @router.get("/v1/go-usage-eligibility")
    async def go_usage_eligibility(
        _=Depends(verify_api_key),
        client=Depends(get_rotating_client),
    ):
        from rotator_library.go_usage.eligibility import collect_go_credentials

        credentials = collect_go_credentials(client.api_keys)
        return await client.usage_manager.go_usage_eligibility(credentials)

    return router
