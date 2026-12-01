"""Clef-only POST /v1/systemone (cos#1603), the FastAPI route: fakes only, no network, no real keys."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient
from systemone_fakes import (
    _request,
)
from test_local_transport_safe_mode import _block_catalog_fetches, _import_proxy_main

# --- HTTP route --------------------------------------------------------------


HEADERS = {"Authorization": "Bearer proxy-token", "Host": "127.0.0.1"}


@pytest.fixture
def proxy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    module = _import_proxy_main(monkeypatch, tmp_path, "http://127.0.0.1:2465/v1", safe_mode=False)
    _block_catalog_fetches(monkeypatch)
    forwarded: list[dict[str, Any]] = []

    async def fake_forward(_client: Any, body: dict[str, Any]) -> bytes:
        forwarded.append(body)
        return b'{"model":"clef","answers":{},"usage":{"input_tokens":1,"output_tokens":1}} '

    # The module main.py loaded (the import helper reloads proxy_app).
    systemone_route = sys.modules["proxy_app.systemone_route"]
    monkeypatch.setattr(systemone_route, "forward_systemone", fake_forward)
    with TestClient(module.app, base_url="http://127.0.0.1") as client:
        yield client, forwarded


def test_route_requires_the_proxy_key(proxy) -> None:
    client, forwarded = proxy

    response = client.post("/v1/systemone", headers={"Host": "127.0.0.1"}, json=_request())

    assert response.status_code == 401
    assert forwarded == []


def test_route_forwards_clef_and_returns_upstream_bytes(proxy) -> None:
    client, forwarded = proxy

    response = client.post("/v1/systemone", headers=HEADERS, json=_request())

    assert response.status_code == 200
    assert response.content == (
        b'{"model":"clef","answers":{},"usage":{"input_tokens":1,"output_tokens":1}} '
    )
    assert response.headers["content-type"].startswith("application/json")
    assert forwarded == [
        {
            "model": "clef",
            "state": "the build is green",
            "questions": {"ok": {"type": "choice", "choices": ["yes", "no"]}},
        }
    ]


def test_route_refuses_other_models_before_forwarding(proxy) -> None:
    client, forwarded = proxy

    response = client.post(
        "/v1/systemone", headers=HEADERS, json=_request(model="ollama_cloud/glm-5")
    )

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "systemone_model_not_allowed"
    assert forwarded == []


def test_route_refuses_oversized_body_before_forwarding(proxy) -> None:
    client, forwarded = proxy
    body = json.dumps(_request(state="x" * (65_536 * 4))).encode()

    response = client.post(
        "/v1/systemone",
        headers={**HEADERS, "Content-Type": "application/json"},
        content=body,
    )

    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "systemone_input_too_large"
    assert forwarded == []


@pytest.mark.parametrize(
    "override",
    [{"api_key": "client-supplied"}, {"metadata": {"api_base": "https://evil.invalid"}}],
)
def test_route_refuses_client_overrides(proxy, override: dict[str, Any]) -> None:
    client, forwarded = proxy

    response = client.post("/v1/systemone", headers=HEADERS, json=_request(**override))

    assert response.status_code == 400
    assert forwarded == []


def test_route_refuses_bounded_campaign_headers(proxy) -> None:
    client, forwarded = proxy

    response = client.post(
        "/v1/systemone",
        headers={**HEADERS, "X-Opencode-Bounded-Attempt": "1"},
        json=_request(),
    )

    assert response.status_code == 403
    assert forwarded == []


def test_route_is_disabled_in_local_transport_safe_mode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = _import_proxy_main(monkeypatch, tmp_path, "http://127.0.0.1:2465/v1", safe_mode=True)
    _block_catalog_fetches(monkeypatch)
    forwarded: list[Any] = []

    async def fake_forward(*args: Any) -> bytes:
        forwarded.append(args)
        return b"{}"

    # The module main.py loaded (the import helper reloads proxy_app).
    systemone_route = sys.modules["proxy_app.systemone_route"]
    monkeypatch.setattr(systemone_route, "forward_systemone", fake_forward)
    with TestClient(module.app, base_url="http://127.0.0.1") as client:
        response = client.post("/v1/systemone", headers=HEADERS, json=_request())

    assert response.status_code == 409
    assert forwarded == []


@pytest.mark.parametrize(
    ("root_path", "path"),
    [("", "/v1/systemone"), ("/proxy", "/proxy/v1/systemone"), ("/", "/v1/systemone")],
)
def test_mounted_route_keeps_the_json_boundary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, root_path: str, path: str
) -> None:
    """A mounted path gets the same structure checks as the plain path."""
    module = _import_proxy_main(monkeypatch, tmp_path, "http://127.0.0.1:2465/v1", safe_mode=False)
    _block_catalog_fetches(monkeypatch)
    state: Any = "leaf"
    for _ in range(70):
        state = [state]
    body = json.dumps(_request(state=state)).encode()
    sent: list[dict[str, Any]] = []
    delivered = False

    async def receive() -> dict[str, Any]:
        nonlocal delivered
        if delivered:
            raise AssertionError("body read twice")
        delivered = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": root_path,
        "headers": [
            (b"host", b"127.0.0.1"),
            (b"authorization", b"Bearer proxy-token"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }
    with TestClient(module.app, base_url="http://127.0.0.1"):
        asyncio.run(module.app(scope, receive, send))

    start = next(message for message in sent if message["type"] == "http.response.start")
    reply = b"".join(
        message.get("body", b"") for message in sent if message["type"] == "http.response.body"
    )
    assert start["status"] == 400
    assert json.loads(reply)["detail"]["code"] == "json_too_deep"


@pytest.mark.parametrize("root_path", ["", "/proxy"])
def test_route_stops_reading_a_chunked_body_at_the_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, root_path: str
) -> None:
    """The body bound applies while reading, before the route sees any bytes."""
    module = _import_proxy_main(monkeypatch, tmp_path, "http://127.0.0.1:2465/v1", safe_mode=False)
    _block_catalog_fetches(monkeypatch)
    from rotator_library.systemone import SYSTEMONE_MAX_BODY_BYTES

    chunk = b"x" * 16_384
    received: list[int] = []
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        if sum(received) > 4 * SYSTEMONE_MAX_BODY_BYTES:
            raise AssertionError("read far past the cap")
        received.append(len(chunk))
        return {"type": "http.request", "body": chunk, "more_body": True}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"{root_path}/v1/systemone",
        "raw_path": f"{root_path}/v1/systemone".encode(),
        "query_string": b"",
        "root_path": root_path,
        "headers": [
            (b"host", b"127.0.0.1"),
            (b"authorization", b"Bearer proxy-token"),
            (b"content-type", b"application/json"),
            (b"transfer-encoding", b"chunked"),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }
    with TestClient(module.app, base_url="http://127.0.0.1"):
        asyncio.run(module.app(scope, receive, send))

    start = next(message for message in sent if message["type"] == "http.response.start")
    body = b"".join(
        message.get("body", b"") for message in sent if message["type"] == "http.response.body"
    )
    assert start["status"] == 413
    assert json.loads(body)["detail"]["code"] == "systemone_input_too_large"
    assert sum(received) <= SYSTEMONE_MAX_BODY_BYTES + len(chunk)


def test_pool_exhaustion_keeps_the_shared_503_body(proxy, monkeypatch: pytest.MonkeyPatch) -> None:
    client, _forwarded = proxy
    error_handler = sys.modules["rotator_library.error_handler"]
    safe_errors = sys.modules["proxy_app.safe_errors"]

    async def exhausted(*_args: Any) -> bytes:
        raise error_handler.NoAvailableKeysError("fake pool exhausted")

    monkeypatch.setattr(sys.modules["proxy_app.systemone_route"], "forward_systemone", exhausted)
    response = client.post("/v1/systemone", headers=HEADERS, json=_request())

    assert response.status_code == 503
    assert response.json()["detail"] == safe_errors.public_error_detail(503)
    assert "fake pool exhausted" not in response.text
