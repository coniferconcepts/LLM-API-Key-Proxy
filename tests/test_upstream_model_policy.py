"""The pure provider/model rule."""

from __future__ import annotations

import pytest

from rotator_library.upstream_model_policy import (
    OPENROUTER_ENABLE_ENV,
    evaluate,
    is_stealth_model,
    is_target_allowed,
)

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
    "openai-primary",
    "openai-unreleased",
    "openai_unreleased",
    "openai unreleased",
    "anthropic-next",
    "vendor/google-next",
    "o10",
    "openai/o12-mini",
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
    "o200k-tokenizer",
    "yolo10",
    "openaix-7b",
    "openai_gpt-oss-20b",
    "google-gemma-4",
    "vertex-primary",
]
FIRST_PARTY = {
    "openai": "openai",
    "openai_chatgpt": "openai",
    "anthropic": "anthropic",
    "gemini": "google",
    "gemini_cli": "google",
    "gemini_cli_oauth": "google",
    "antigravity": "google",
    "antigravity_oauth": "google",
    "vertex_ai": "google",
}
CLOSED_BY_VENDOR = {
    "openai": ["gpt-6-luna", "o10", "codex-mini-latest", "openai/sora-2", "text-embedding-3-large"],
    "anthropic": ["claude-opus-4-5", "Anthropic/Claude-Opus-5", "opus-5", "anthropic-next"],
    "google": ["gemini-3-pro", "publishers/google/models/veo-3", "text-embedding-005", "imagen-4"],
}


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


@pytest.mark.parametrize(("provider", "own_vendor"), FIRST_PARTY.items())
@pytest.mark.parametrize("vendor", CLOSED_BY_VENDOR)
def test_first_party_upstreams_serve_only_their_own_closed_models(
    provider, own_vendor, vendor
) -> None:
    expected = "first_party" if vendor == own_vendor else "closed_model_wrong_vendor"
    for model in CLOSED_BY_VENDOR[vendor]:
        for name in (model, model.upper(), f"{provider}/{model}"):
            decision = evaluate(provider, name)
            assert (decision.allowed, decision.code) == (vendor == own_vendor, expected), name


@pytest.mark.parametrize("provider", FIRST_PARTY)
@pytest.mark.parametrize("model", OPEN_OR_OTHER_VENDOR)
def test_first_party_upstreams_still_serve_other_models(provider, model) -> None:
    assert evaluate(provider, model).code == "first_party"


@pytest.mark.parametrize(
    "target",
    ["codex_lb/gpt-6-luna", "google/gemini-3-pro", "vertex_ai_beta/gemini-3-pro"],
)
def test_names_that_are_not_registered_providers_stay_third_party(target) -> None:
    assert evaluate(*target.split("/", 1)).code == "closed_model_on_third_party"


@pytest.mark.parametrize("provider", ["openrouter", "openrouter_zdr"])
@pytest.mark.parametrize(
    "model",
    [
        "auto",
        "/auto",
        " AUTO:online",
        "openrouter/auto",
        "openrouter/openrouter/auto",
        "openrouter/auto-beta",
        "openrouter/free",
        "/free",
        "openrouter/fusion",
        "openrouter/pareto-code",
        "openrouter/bodybuilder",
        "typesafe/jev-router",
        "nvidia/switchyard",
        "~unbiased/pareto-latest",
        "@preset/house",
        "x-ai/grok-4.3@preset/my-preset",
        "x-ai/grok-4.3@PRESET/my-preset",
        "typesafe/jev-router:nitro",
        "openrouter/openrouter/hunter-alpha",
    ],
)
def test_openrouter_meta_routers_are_denied_even_when_enabled(provider, model) -> None:
    decision = evaluate(provider, model, allow_openrouter=True)
    assert (decision.allowed, decision.code) == (False, "openrouter_auto_model")
    assert not evaluate(provider, model).allowed


@pytest.mark.parametrize("provider", ["openrouter", "openrouter_zdr"])
@pytest.mark.parametrize(
    "model",
    [
        "z-ai/autoglm-phone",
        "x-ai/grok-4.3",
        "x/y:free",
        "qwen/qwen3-router-7b",
        "nvidia/switchyard-8b",
        "some-lab/pareto-coder",
        "router-labs/some-model",
        "fusion-labs/some-model",
        "~moonshotai/kimi-latest",
    ],
)
def test_named_openrouter_models_are_not_mistaken_for_routers(monkeypatch, provider, model) -> None:
    monkeypatch.setenv(OPENROUTER_ENABLE_ENV, "1")
    assert evaluate(provider, model, allow_openrouter=True).allowed
    assert is_target_allowed(f"{provider}/{model}")


@pytest.mark.parametrize(
    "target",
    [
        "openrouter/hunter-alpha",  # LiteLLM sends this unchanged, as OpenRouter's own ID.
        "openrouter/openrouter/hunter-alpha",
        "OpenRouter/OpenRouter/hunter-alpha",
        "openrouter//openrouter/hunter-alpha",
        "openrouter/openrouter/x-ai/grok-4.3",
        "openrouter_zdr/openrouter/hunter-alpha",
        "openrouter/x-ai/grok-4.3@preset/my-preset",
    ],
)
def test_the_provider_prefix_is_removed_only_once(monkeypatch, target) -> None:
    monkeypatch.setenv(OPENROUTER_ENABLE_ENV, "1")
    assert not is_target_allowed(target)


@pytest.mark.parametrize("name", ["big-pickle", "Big_Pickle", "opencode/iceman-1"])
def test_stealth_names_are_recognized_but_not_denied(name) -> None:
    assert is_stealth_model(name)
    assert evaluate("opencode_go", name).allowed
