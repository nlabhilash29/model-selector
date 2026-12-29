"""Anthropic as the only key, and a LiteLLM proxy's own model list."""

from __future__ import annotations

from model_selector import modelcheck, modes
from model_selector.models import Candidate


def test_catalog_claude_models_move_to_anthropic(monkeypatch):
    monkeypatch.setattr(modes, "_reachable_providers", lambda: {"anthropic", "mock", "code"})
    catalog = {"models": [{"model": "anthropic/claude-haiku-4.5", "provider": "openrouter"}, {"model": "openai/gpt-4o-mini", "provider": "openrouter"}]}
    kept, dropped = modes._filter_catalog_to_reachable(catalog)
    assert [(row["model"], row["provider"]) for row in kept["models"]] == [("anthropic/claude-haiku-4.5", "anthropic")]
    assert [row["model"] for row in dropped] == ["openai/gpt-4o-mini"]
    mapped = modes._map_suggestions_to_keyed_gateways([{"candidate": {"model": "anthropic/claude-haiku-4.5", "provider": "litellm"}}], {})
    assert mapped[0]["candidate"]["provider"] == "anthropic"


def test_dated_anthropic_ids_count_as_listed():
    cand = Candidate(id="a:small", tier="small", model="anthropic/claude-haiku-4.5", provider="anthropic")
    kept, messages = modelcheck.filter_listed_candidates([cand], offline=False, list_ids=lambda _p: ["claude-haiku-4-5-20251001"])
    assert kept and not messages


def test_a_renamed_model_is_not_reported_as_unlisted(monkeypatch):
    monkeypatch.setattr(modelcheck, "gateway_model_ids", lambda _p: ["claude-haiku-4-5-20251001"])
    suggestion = {"candidate": {"id": "a:small", "model": "anthropic/claude-haiku-4.5", "provider": "anthropic", "tier": "small"}}
    kept, dropped, _messages = modes._drop_unlisted_models([suggestion], offline=False)
    assert kept and not dropped
