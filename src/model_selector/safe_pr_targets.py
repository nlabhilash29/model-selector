"""Where a recommended model is served, and what code needs in order to call it there."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

LABELS = {
    "openrouter": "OpenRouter",
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "groq": "Groq",
    "litellm": "your LiteLLM proxy",
    "openai-compatible": "your own model server",
}
# Base addresses as each SDK expects them. The Anthropic SDK adds "/v1/messages" itself.
CHAT_BASES = {
    "openrouter": "https://openrouter.ai/api/v1",
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
}
MESSAGES_BASES = {"openrouter": "https://openrouter.ai/api", "anthropic": "https://api.anthropic.com"}
KEYS = {
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "groq": "GROQ_API_KEY",
}
HOSTS = {
    "openrouter.ai": "openrouter",
    "api.openai.com": "openai",
    "api.anthropic.com": "anthropic",
    "api.groq.com": "groq",
}
LITELLM_PREFIXES = {"openrouter": "openrouter", "openai": "openai", "anthropic": "anthropic", "groq": "groq"}


class LeaveOut(Exception):
    """This change is not safe to make. The message is the plain reason shown to the person."""


class NotACall(Exception):
    """The scanner reported a line that is not a model call, such as an import."""


@dataclass
class Target:
    provider: str
    model: str

    @property
    def label(self) -> str:
        return LABELS.get(self.provider, self.provider)

    @property
    def key_env(self) -> str:
        return KEYS[self.provider]


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    text: str


@dataclass
class SiteChange:
    """The edits for one call, and the request the edited code will send."""

    edits: list[Edit]
    old_model: str
    new_model: str
    old_routing: str
    new_routing: str
    env_vars: list[str]
    request: dict[str, Any] = field(default_factory=dict)


def target_for(pick: dict[str, Any]) -> Target:
    from model_selector.modelcheck import is_decision_candidate
    from model_selector.models import Candidate
    from model_selector.providers.model_ids import native_model_id

    provider = str(pick.get("provider") or "").strip().lower()
    model = str(pick.get("model") or "")
    candidate = Candidate(id=str(pick.get("candidate_id") or ""), tier=str(pick.get("tier") or ""), model=model, provider=provider)
    if is_decision_candidate(candidate):
        raise LeaveOut(
            "The recommended model answers yes/no and pick-one questions through a different kind of request, "
            "so this call would have to be rewritten by hand."
        )
    if provider not in KEYS:
        where = LABELS.get(provider) or provider or "a service that was not recorded"
        raise LeaveOut(f"The model was tested through {where}, and the tool cannot write that connection into your code.")
    return Target(provider, native_model_id(model, provider))


def litellm_model(target: Target) -> str:
    prefix = LITELLM_PREFIXES[target.provider]
    return target.model if target.model.startswith(prefix + "/") and prefix != "openrouter" else f"{prefix}/{target.model}"


def litellm_route(model: str) -> str:
    """The service litellm picks from the start of a model name."""
    head = model.split("/", 1)[0].lower()
    if "/" not in model:
        return "anthropic" if head.startswith("claude") else "openai"
    return head


def host_route(url: str) -> str | None:
    return HOSTS.get((urlparse(url).hostname or "").lower())


def chat_request(target: Target, body: dict[str, Any]) -> dict[str, Any]:
    if target.provider not in CHAT_BASES:
        raise LeaveOut(f"This code uses OpenAI's library, and the recommended model was tested directly with {target.label}.")
    return {
        "shape": "chat",
        "provider": target.provider,
        "url": CHAT_BASES[target.provider] + "/chat/completions",
        "key_env": target.key_env,
        "body": {"model": target.model, **body},
    }


def messages_request(target: Target, body: dict[str, Any]) -> dict[str, Any]:
    if target.provider not in MESSAGES_BASES:
        raise LeaveOut(f"This code uses Anthropic's library, which cannot call models at {target.label}.")
    return {
        "shape": "messages",
        "provider": target.provider,
        "url": MESSAGES_BASES[target.provider] + "/v1/messages",
        "key_env": target.key_env,
        "body": {"model": target.model, **body},
    }


def request_key(request: dict[str, Any]) -> str:
    return json.dumps(request, sort_keys=True, default=str)

