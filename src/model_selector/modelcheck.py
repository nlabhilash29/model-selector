"""Drop candidate model ids the gateway does not list, before any spend gate."""

from __future__ import annotations

import sys
from typing import Any, Callable

from model_selector.models import Candidate
from model_selector.providers.model_ids import native_model_id

Lister = Callable[[str], list[str] | None]


def gateway_model_ids(provider: str) -> list[str] | None:
    """Return ids from the gateway list. None means the list could not be read."""
    name = str(provider or "").strip().lower()
    if name in {"mock", "code", ""}:
        return None
    try:
        if name in {"openrouter-decisions", "decisions"}:
            return _openrouter_decision_ids()
        if name in {"openrouter", "litellm", "router", "auto"}:
            return _openrouter_ids()
        from model_selector.providers.registry import get_plugin

        plugin = get_plugin(name)
        return [str(row.get("id")) for row in plugin.list_models() if row.get("id")]
    except Exception:
        return None


def is_decision_candidate(cand: Candidate) -> bool:
    model = str(cand.model or "")
    ident = str(cand.id or "")
    if cand.tier == "decision" or cand.supports_decisions:
        return True
    if model.startswith("decision-") or ident.startswith("decision-"):
        return True
    if cand.provider in {"openrouter-decisions", "decisions"}:
        return True
    from model_selector.providers.model_ids import OPENROUTER_IDS

    mapped = native_model_id(model, cand.provider or "openrouter")
    decision_slugs = set(OPENROUTER_IDS.values())
    return mapped in decision_slugs or model in decision_slugs


def filter_listed_candidates(
    candidates: list[Candidate],
    *,
    offline: bool,
    list_ids: Lister | None = None,
) -> tuple[list[Candidate], list[str]]:
    """Keep candidates whose mapped model id is on the gateway list.

    Offline and mock candidates are left unchanged. A candidate whose gateway
    list was read and does not contain the id is dropped with a clear message.
    """
    if offline:
        return list(candidates), []
    lookup = list_ids or gateway_model_ids
    kept: list[Candidate] = []
    messages: list[str] = []
    cache: dict[str, list[str] | None] = {}
    for cand in candidates:
        if cand.provider in {"mock", "code"} or cand.tier == "code" or str(cand.model).startswith("mock-"):
            kept.append(cand)
            continue
        mapped = native_model_id(cand.model, cand.provider)
        if mapped != cand.model:
            cand.model = mapped
        provider = cand.provider or ""
        if not provider:
            messages.append(f"{cand.model}: no provider is set. Nothing is chosen for you.")
            continue
        list_provider = provider
        decision = is_decision_candidate(cand)
        if decision and provider in {"", "openrouter", "openrouter-decisions", "litellm", "router", "auto", "decisions"}:
            list_provider = "openrouter-decisions"
        if list_provider not in cache:
            cache[list_provider] = lookup(list_provider)
        listed = cache[list_provider]
        if listed is None:
            kept.append(cand)
            if not any("availability not checked" in msg for msg in messages):
                label = _gateway_label(list_provider or provider)
                messages.append(f"{label}: availability not checked (model list could not be read).")
            continue
        known = set(listed)
        short = {item.split("/")[-1] for item in known}
        aliases = {native_model_id(cand.id, provider), native_model_id(str(cand.id).split(":", 1)[-1], provider)}
        ids_ok = {mapped, cand.model, str(cand.id), str(cand.id).split(":", 1)[-1]} | aliases
        if any(item in known or item.split("/")[-1] in short for item in ids_ok if item):
            kept.append(cand)
            continue
        messages.append(
            f"Dropped candidate {cand.id} ({mapped}): not on the {provider} model list."
        )
    return kept, messages


def announce(messages: list[str]) -> None:
    for message in messages:
        print(message, file=sys.stderr)


def _gateway_label(provider: str) -> str:
    name = str(provider or "").strip().lower()
    if name in {"openrouter-decisions", "decisions"}:
        return "OpenRouter decisions"
    if name == "openrouter":
        return "OpenRouter"
    return provider or "gateway"


def _openrouter_ids() -> list[str]:
    from model_selector.providers.hosts import OpenRouterPlugin

    return [str(row.get("id")) for row in OpenRouterPlugin().list_models() if row.get("id")]


def _openrouter_decision_ids() -> list[str]:
    from model_selector.providers.http_util import env_key, get_json

    headers = {}
    key = env_key("OPENROUTER_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = get_json("https://openrouter.ai/api/v1/models?output_modalities=decisions", headers)
    return [str(row.get("id")) for row in data.get("data") or [] if row.get("id")]


def apply_model_ids(candidates: list[Candidate]) -> list[Candidate]:
    for cand in candidates:
        cand.model = native_model_id(cand.model, cand.provider)
    return candidates
