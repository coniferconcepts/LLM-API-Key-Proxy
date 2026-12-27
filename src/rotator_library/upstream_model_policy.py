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
    {
        "closed_model_on_third_party",
        "closed_model_wrong_vendor",
        "openrouter_disabled",
        "openrouter_auto_model",
    }
)

# Direct sign-ins and vendor APIs, and the one vendor whose closed models each may
# serve. ``openai`` includes the local Codex sidecar. The client accepts an ``_oauth``
# suffix on the Google sign-ins. Every other provider name is third party, so a newly
# configured aggregator is restricted until it is listed here.
FIRST_PARTY_VENDORS: Final[Mapping[str, str]] = {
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

_VENDOR_NAMES: Final = {"openai": "OpenAI", "anthropic": "Anthropic", "google": "Google"}

# A vendor label at the start of a path segment: "openai", "openai-next",
# "us.anthropic.claude-...". "vertex-primary" may be any deployment name, so Vertex
# needs an explicit separator. The other three labels always name the vendor.
_VENDOR_LABEL: Final = re.compile(
    r"^(?:[a-z]{2,6}\.)?(?:(?P<vendor>openai|anthropic|google)(?:-ai(?:-studio)?)?(?![a-z0-9])"
    r"|vertex(?:-ai)?(?=$|[.:]|--))[.:-]*"
)
# These family names identify the vendor wherever they appear in a name.
_CLOSED_FAMILY: Final[Mapping[str, re.Pattern[str]]] = {
    "openai": re.compile(r"(?<![a-z])(?:gpt(?!-oss(?![a-z0-9]))|chatgpt|codex)(?![a-z])"),
    "anthropic": re.compile(r"(?<![a-z])claude(?![a-z])"),
    "google": re.compile(r"(?<![a-z])gemini(?![a-z])"),
}
# These are ambiguous elsewhere ("marco-o1", "open-sora"), so match at the start.
_CLOSED_PREFIX: Final[Mapping[str, re.Pattern[str]]] = {
    "openai": re.compile(
        r"^(?:o[0-9]+(?![0-9a-z])|dall-?e(?![a-z])|sora(?![a-z])|tts-1|whisper-1(?![0-9])"
        r"|text-embedding-(?:3|ada)|(?:text|omni)-moderation-|computer-use-"
        r"|(?:text-)?(?:davinci|babbage)-)"
    ),
    "anthropic": re.compile(r"^(?:opus|sonnet|haiku|fable)-?[0-9]"),
    "google": re.compile(
        r"^(?:text-embedding-(?:0[0-9]{2}|gecko)"
        r"|(?:imagen|veo|lyria|chirp|learnlm|nano-banana|(?:text-|chat-|code-)?bison)(?![a-z]))"
    ),
}
_OPEN_WEIGHT: Final = re.compile(
    r"^(?:(?:code|data|embedding|function|med|pali|shield|t5|translate|vault)?gemma(?![a-z])"
    r"|gpt-oss(?![a-z0-9]))"
)
# Names under "openrouter/" are OpenRouter's own routers. These also pick a model.
_OPENROUTER_META: Final = re.compile(
    r"^(?:auto|free|fusion|bodybuilder|preset)(?![a-z])"
    r"|(?<![a-z])(?:router|pareto|switchyard)(?![a-z])"
)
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


def _is_openrouter_meta(model: str) -> bool:
    """True for a router or preset that chooses the model, however it is written."""
    segments = _segments(model)
    named = [part for part in segments if part != "openrouter"]
    if len(named) < 2 and (len(named) < len(segments) or not named):
        return True
    return _OPENROUTER_META.search("/".join(named)) is not None


def closed_model_vendors(model: str) -> frozenset[str]:
    """Which of OpenAI, Anthropic and Google own this closed model, however it is nested."""
    segments = _segments(model)
    if not segments:
        return frozenset()
    families = {
        vendor
        for vendor, pattern in _CLOSED_FAMILY.items()
        if any(pattern.search(segment) for segment in segments)
    }
    if families:
        return frozenset(families)
    labels = [_VENDOR_LABEL.match(segment) for segment in segments]
    name = segments[-1][labels[-1].end() :] if labels[-1] else segments[-1]
    if _OPEN_WEIGHT.match(name):
        return frozenset()
    prefixes = {vendor for vendor, pattern in _CLOSED_PREFIX.items() if pattern.match(name)}
    # An unrecognized model from one of these vendors is closed until listed.
    return frozenset(prefixes or {label["vendor"] or "google" for label in labels if label})


def is_stealth_model(model: str) -> bool:
    """True for a model whose vendor is undisclosed: explicit requests only."""
    return any(_STEALTH.search(segment) for segment in _segments(model))


def evaluate(provider: str, model: str, *, allow_openrouter: bool = False) -> PolicyDecision:
    """Decide whether ``provider`` may serve ``model`` (a provider prefix is optional)."""
    provider_key = provider.strip().casefold().replace("-", "_")
    head, _, rest = model.strip().partition("/")
    if rest and head.casefold().replace("-", "_") == provider_key:
        model = rest
    vendors = closed_model_vendors(model)
    own_vendor = FIRST_PARTY_VENDORS.get(provider_key)
    if own_vendor is not None:
        if vendors <= {own_vendor}:
            return PolicyDecision(True, "first_party", "Direct first-party upstream.")
        names = " and ".join(_VENDOR_NAMES[vendor] for vendor in sorted(vendors - {own_vendor}))
        return PolicyDecision(
            False,
            "closed_model_wrong_vendor",
            f"Closed {names} models are served only by {names} directly, "
            f"not by {_VENDOR_NAMES[own_vendor]} upstreams.",
        )
    if vendors:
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
    if is_openrouter(provider) and _is_openrouter_meta(model):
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
