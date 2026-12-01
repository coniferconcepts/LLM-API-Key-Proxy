"""Shared fakes for the systemone tests (cos#1603): no network, no real keys."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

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


def _endless_body(chunks_sent: list[int], chunk: bytes = b"x" * 65_536, limit: int = 64):
    async def body():
        while True:
            if len(chunks_sent) >= limit:
                raise AssertionError("read far past the cap")
            chunks_sent.append(len(chunk))
            yield chunk

    return body()
