"""The provider/model rule at dispatch, in the catalog and over HTTP."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from proxy_app.safe_errors import anthropic_error_content
from rotator_library.client import RotatingClient
from rotator_library.upstream_model_policy import (
    OPENROUTER_ENABLE_ENV,
    UpstreamModelDenied,
    require_request_allowed,
)
from test_fireworks_admission import _bare_dispatch_client, _dispatch
from test_local_transport_safe_mode import _block_catalog_fetches, _import_proxy_main


@pytest.mark.parametrize("surface", ["completion_nonstream", "completion_stream", "embedding"])
@pytest.mark.parametrize(
    ("model", "enabled", "code"),
    [
        ("opencode_go/gpt-6-luna", "", "closed_model_on_third_party"),
        ("ollama_cloud/anthropic/Claude-Opus-5", "", "closed_model_on_third_party"),
        ("openrouter_zdr/google/gemini-3-pro", "1", "closed_model_on_third_party"),
        ("openrouter_zdr/x-ai/grok-4.3", "", "openrouter_disabled"),
        ("openrouter_zdr/x-ai/grok-4.3", "true", "openrouter_disabled"),
        ("openrouter/openrouter/auto", "1", "openrouter_auto_model"),
        ("openrouter//auto", "1", "openrouter_auto_model"),
        ("openrouter/free", "1", "openrouter_auto_model"),
        ("antigravity/claude-opus-4-5", "", "closed_model_wrong_vendor"),
        ("vertex_ai/anthropic/claude-opus-4-5", "", "closed_model_wrong_vendor"),
        ("antigravity/gemini-3-pro", "", None),
        ("openrouter_zdr/x-ai/grok-4.3", "1", None),
        ("opencode_go/glm-5.3", "", None),
        ("ollama_cloud/gemma4:31b", "", None),
        ("openai/gpt-6-luna", "", None),
    ],
)
@pytest.mark.asyncio
async def test_dispatch_enforces_policy(monkeypatch, model, enabled, code, surface) -> None:
    monkeypatch.setenv(OPENROUTER_ENABLE_ENV, enabled)
    client, calls = _bare_dispatch_client()
    if code is None:
        result = _dispatch(client, surface, model)
        if inspect.isawaitable(result):
            await result
    else:
        with pytest.raises(UpstreamModelDenied) as denied:
            _dispatch(client, surface, model)
        assert denied.value.code == code
    assert sum(calls.values()) == int(code is None)


@pytest.mark.parametrize(
    "request_body", [{"models": ["openai/gpt-6"]}, {"extra_body": {"models": ["openai/gpt-6"]}}]
)
def test_openrouter_native_fallback_list_is_checked(monkeypatch, request_body) -> None:
    monkeypatch.setenv(OPENROUTER_ENABLE_ENV, "1")
    with pytest.raises(UpstreamModelDenied):
        require_request_allowed("openrouter/x-ai/grok-4.3", request_body)


def test_configured_model_id_cannot_alias_to_a_closed_model() -> None:
    client = object.__new__(RotatingClient)
    client._get_provider_instance = lambda _provider: None

    class Definitions:
        def get_model_id(self, _provider: str, _name: str) -> str:
            return "gpt-6-luna"

    client.model_definitions = Definitions()
    with pytest.raises(UpstreamModelDenied):
        client._resolve_model_id("opencode_go/house-model", "opencode_go")
    assert client._resolve_model_id("openai/house-model", "openai") == "openai/gpt-6-luna"


@pytest.mark.parametrize(
    ("provider", "expected"),
    [("opencode_go", ["opencode_go/glm-5.3"]), ("openrouter_zdr", [])],
)
@pytest.mark.asyncio
async def test_catalog_hides_denied_models(monkeypatch, provider, expected) -> None:
    monkeypatch.delenv(OPENROUTER_ENABLE_ENV, raising=False)

    class Provider:
        async def get_models(self, _credential: str, _client) -> list[str]:
            names = ["glm-5.3", "gpt-6-luna", "claude-opus-5", "house-model"]
            return [f"{provider}/{name}" for name in names]

    class Definitions:
        def get_model_id(self, _provider: str, name: str) -> str:
            return "gpt-6-luna" if name == "house-model" else name

    client = object.__new__(RotatingClient)
    client.model_definitions = Definitions()
    client._model_list_cache = {}
    client.all_credentials = {provider: ["credential"]}
    client.http_client = None
    client.whitelist_models = {}
    client.ignore_models = {}
    client._get_provider_instance = lambda _provider: Provider()
    assert await client.get_available_models(provider) == expected


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/chat/completions", {"stream": False}),
        ("/v1/chat/completions", {"stream": True}),
        ("/v1/messages", {"max_tokens": 8}),
        ("/v1/messages", {"max_tokens": 8, "stream": True}),
        ("/v1/embeddings", {"input": "policy"}),
    ],
)
def test_http_denial_is_a_clear_400_with_no_side_effects(
    monkeypatch, tmp_path: Path, path: str, body: dict
) -> None:
    module = _import_proxy_main(monkeypatch, tmp_path, "http://127.0.0.1:2465/v1", safe_mode=False)
    _block_catalog_fetches(monkeypatch)
    side_effects: list[str] = []
    with TestClient(module.app, base_url="http://127.0.0.1") as client:
        rotating_client = module.app.state.rotating_client

        async def forbidden(*_args, **_kwargs):
            side_effects.append("upstream")
            raise AssertionError("no credential or upstream work may run")

        monkeypatch.setattr(rotating_client.usage_manager, "acquire_key", forbidden)
        monkeypatch.setattr(module.litellm, "acompletion", forbidden)
        monkeypatch.setattr(module.litellm, "aembedding", forbidden)
        response = client.post(
            path,
            headers={"Authorization": "Bearer proxy-token", "Host": "127.0.0.1"},
            json={
                "model": "opencode_go/gpt-6-luna",
                "messages": [{"role": "user", "content": "policy"}],
                **body,
            },
        )
    assert response.status_code == 400, response.text
    assert "not permitted on third-party upstreams" in response.text
    assert side_effects == []


def test_anthropic_errors_keep_other_details_private() -> None:
    content = anthropic_error_content(400, {"code": "invalid_request", "message": "private"})
    assert "private" not in str(content)
