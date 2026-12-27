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
    evaluate,
    is_stealth_model,
    require_request_allowed,
)
from test_fireworks_admission import _bare_dispatch_client, _dispatch
from test_local_transport_safe_mode import _block_catalog_fetches, _import_proxy_main

THIRD_PARTY = [
    "opencode_go",
    "opencode_go_messages",
    "ollama_cloud",
    "opencode_zen",
    "opencode",
    "fireworks",
    "chutes",
    "openrouter",
    "openrouter_zdr",
    "openrouter_non_zdr",
    "openrouter_free",
    "a_future_aggregator",
]
CLOSED = [
    "gpt-6-luna",
    "GPT-5.6-Sol",
    "gpt-4o",
    "openai/gpt-6",
    "OpenAI/ChatGPT-4o-latest",
    "vendor/openai/o3-mini",
    "o1",
    "gpt-5.3-codex",
    "codex-mini-latest",
    "claude-opus-5-6",
    "anthropic/Claude-Sonnet-5.6",
    "~anthropic/claude-haiku-latest",
    "us.anthropic.claude-sonnet-4-v1:0",
    "opus-5",
    "gemini-3-pro-preview",
    "google/GEMINI-3-flash",
    "accounts/google/models/gemini-3-pro",
    "google/veo-3",
    "imagen-4",
    "google/lyria-3",
    "openai/sora-2",
    "openai/an-unreleased-name",
    "openai.an-unreleased-name",
    "openai-o3",
]
OPEN_OR_OTHER_VENDOR = [
    "gemma4:31b",
    "google/gemma-4-31b-it",
    "gpt-oss:120b-cloud",
    "openai/gpt-oss-120b",
    "deepseek-v4.1-flash",
    "deepseek/deepseek-v4",
    "glm-5.3",
    "accounts/fireworks/models/glm-5p3-flash",
    "kimi-k3",
    "moonshotai/kimi-k3",
    "minimax-m3",
    "x-ai/grok-4.3",
    "grok-4.5",
    "qwen3-max",
    "marco-o1",
    "openai-primary",
]


@pytest.mark.parametrize("provider", THIRD_PARTY)
@pytest.mark.parametrize("model", CLOSED)
@pytest.mark.parametrize("allow_openrouter", [False, True])
def test_closed_models_are_denied_on_every_third_party(provider, model, allow_openrouter) -> None:
    for name in (model, model.upper(), f"{provider}/{model}"):
        decision = evaluate(provider, name, allow_openrouter=allow_openrouter)
        assert (decision.allowed, decision.code) == (False, "closed_model_on_third_party"), name


@pytest.mark.parametrize("provider", THIRD_PARTY)
@pytest.mark.parametrize("model", OPEN_OR_OTHER_VENDOR)
def test_open_weight_and_other_vendor_models_stay_allowed(provider, model) -> None:
    assert evaluate(provider, model, allow_openrouter=True).allowed
    default = evaluate(provider, model)
    assert default.allowed is not provider.startswith("openrouter")


@pytest.mark.parametrize("provider", ["openai", "openai_chatgpt", "anthropic", "gemini"])
@pytest.mark.parametrize("model", CLOSED)
def test_first_party_upstreams_are_unrestricted(provider, model) -> None:
    assert evaluate(provider, model).code == "first_party"


@pytest.mark.parametrize("name", ["big-pickle", "Big_Pickle", "opencode/iceman-1"])
def test_stealth_names_are_recognized_but_not_denied(name) -> None:
    assert is_stealth_model(name)
    assert evaluate("opencode_go", name).allowed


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
            return [f"{provider}/glm-5.3", f"{provider}/gpt-6-luna", f"{provider}/claude-opus-5"]

    client = object.__new__(RotatingClient)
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
