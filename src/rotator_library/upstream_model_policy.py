# SPDX-License-Identifier: LGPL-3.0-only
# Copyright (c) 2026 Mirrowel

"""Owner rules for which upstream may serve which model (2026-12-27).

``evaluate`` is pure. The only environment read is ``openrouter_enabled``.
opencode-router vendors this file byte for byte as
``router_runtime/upstream_model_policy.py``; change both together.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import os
import re
from typing import Any, Final
import unicodedata

OPENROUTER_ENABLE_ENV: Final = "ALLOW_METERED_OPENROUTER"
DENIAL_CODES: Final = frozenset(
    {"closed_model_on_third_party", "openrouter_disabled", "openrouter_auto_model"}
)

# Direct sign-ins and vendor APIs. Every other provider name is third party, so
# a newly configured aggregator is restricted until it is listed here.
FIRST_PARTY_PROVIDERS: Final = frozenset(
    {"openai", "openai_chatgpt", "anthropic", "gemini", "gemini_cli", "antigravity", "vertex_ai"}
)

_CLOSED_VENDORS: Final = r"(?:openai|anthropic|google-ai-studio|google-ai|google|vertex-ai|vertex)"
_VENDOR_SEGMENT: Final = re.compile(rf"^{_CLOSED_VENDORS}$")
# "openai.gpt-5", "us.anthropic.claude-...", "anthropic--claude-..."
_VENDOR_PREFIX: Final = re.compile(rf"^(?:[a-z]{{2,6}}\.)?{_CLOSED_VENDORS}([.:-]+)")

# These family names identify the vendor wherever they appear in a name.
_CLOSED_FAMILY: Final = re.compile(
    r"(?<![a-z])(?:gpt(?!-oss(?![a-z0-9]))|chatgpt|codex|claude|gemini)(?![a-z])"
)
# These are ambiguous elsewhere ("marco-o1", "open-sora"), so match at the start.
_CLOSED_PREFIX: Final = re.compile(
    r"^(?:o[1-9](?![0-9a-z])|(?:opus|sonnet|haiku|fable)-?[0-9]|dall-?e(?![a-z])|sora(?![a-z])"
    r"|tts-1|whisper-1(?![0-9])|text-embedding-(?:3|ada|0[0-9]{2}|gecko)|(?:text|omni)-moderation-"
    r"|computer-use-|(?:text-)?(?:davinci|babbage)-"
    r"|(?:imagen|veo|lyria|chirp|learnlm|nano-banana|(?:text-|chat-|code-)?bison)(?![a-z]))"
)
_OPEN_WEIGHT: Final = re.compile(
    r"^(?:(?:code|data|embedding|function|med|pali|shield|t5|translate|vault)?gemma(?![a-z])"
    r"|gpt-oss(?![a-z0-9]))"
)
_OPENROUTER_AUTO: Final = re.compile(r"^(?:openrouter/)?auto(?![a-z])")
_STEALTH: Final = re.compile(r"(?<![a-z])(?:big-?pickle|iceman)(?![a-z])")


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    code: str
    reason: str


class UpstreamModelDenied(ValueError):
    """The request names a provider/model pair that the owner's rules forbid."""

    def __init__(self, decision: PolicyDecision) -> None:
        super().__init__(decision.reason)
        self.code = decision.code


def _segments(name: str) -> list[str]:
    folded = unicodedata.normalize("NFKC", name).casefold()
    folded = re.sub(r"[\s_]+", "-", folded.strip())
    return [part.strip("-~@") for part in folded.split("/") if part.strip("-~@")]


def is_openrouter(provider: str) -> bool:
    return provider.strip().casefold().startswith("openrouter")


def is_closed_vendor_model(model: str) -> bool:
    """True for a closed OpenAI, Anthropic or Google model, however it is nested."""
    segments = _segments(model)
    if not segments:
        return False
    if any(_CLOSED_FAMILY.search(segment) for segment in segments):
        return True
    vendor = _VENDOR_PREFIX.match(segments[-1])
    name = segments[-1][vendor.end() :] if vendor else segments[-1]
    if _OPEN_WEIGHT.match(name):
        return False
    if _CLOSED_PREFIX.match(name):
        return True
    # An unrecognized model from one of these vendors is closed until listed. A single
    # hyphen is not a vendor qualifier: "openai-primary" may be any deployment label.
    qualified = vendor is not None and vendor.group(1) != "-"
    return qualified or any(_VENDOR_SEGMENT.match(part) for part in segments[:-1])


def is_stealth_model(model: str) -> bool:
    """True for a model whose vendor is undisclosed: explicit requests only."""
    return any(_STEALTH.search(segment) for segment in _segments(model))


def evaluate(provider: str, model: str, *, allow_openrouter: bool = False) -> PolicyDecision:
    """Decide whether ``provider`` may serve ``model`` (a provider prefix is optional)."""
    provider_key = provider.strip().casefold().replace("-", "_")
    if provider_key in FIRST_PARTY_PROVIDERS:
        return PolicyDecision(True, "first_party", "Direct first-party upstream.")
    head, _, rest = model.strip().partition("/")
    if rest and head.casefold().replace("-", "_") == provider_key:
        model = rest
    if is_closed_vendor_model(model):
        return PolicyDecision(
            False,
            "closed_model_on_third_party",
            "Closed OpenAI, Anthropic and Google models are not permitted on third-party "
            "upstreams. Use the vendor's direct upstream.",
        )
    if is_openrouter(provider) and not allow_openrouter:
        return PolicyDecision(
            False,
            "openrouter_disabled",
            "OpenRouter is metered and disabled by default. "
            f"The operator can enable it with {OPENROUTER_ENABLE_ENV}=1.",
        )
    if is_openrouter(provider) and _OPENROUTER_AUTO.match(model.strip().casefold()):
        return PolicyDecision(
            False,
            "openrouter_auto_model",
            "OpenRouter automatic model selection can pick a closed model. Name a model.",
        )
    return PolicyDecision(True, "allowed", "Permitted on this upstream.")


def openrouter_enabled(env: Mapping[str, str] | None = None) -> bool:
    return (os.environ if env is None else env).get(OPENROUTER_ENABLE_ENV, "") == "1"


def is_target_allowed(target: str) -> bool:
    provider, _, model = target.partition("/")
    return evaluate(provider, model, allow_openrouter=openrouter_enabled()).allowed


def require_target_allowed(target: str) -> str:
    provider, separator, model = target.partition("/")
    if separator:
        decision = evaluate(provider, model, allow_openrouter=openrouter_enabled())
        if not decision.allowed:
            raise UpstreamModelDenied(decision)
    return target


def _requested_fallbacks(request: Mapping[str, Any]) -> Iterator[str]:
    """Models that OpenRouter itself would try after the requested one."""
    extra_body = request.get("extra_body")
    for container in (request, extra_body if isinstance(extra_body, Mapping) else {}):
        models = container.get("models")
        if isinstance(models, list):
            yield from (model for model in models if isinstance(model, str))


def require_request_allowed(target: str, request: Mapping[str, Any]) -> None:
    require_target_allowed(target)
    provider = target.partition("/")[0]
    if is_openrouter(provider):
        for model in _requested_fallbacks(request):
            require_target_allowed(f"{provider}/{model}")
