"""OpenRouter-only runs keep models that OpenRouter actually offers."""

from __future__ import annotations

from pathlib import Path

import pytest

from model_selector.models import TaskSpec
from model_selector.modes import (
    _confirm_steps_have_models,
    _ensure_case_counts,
    _map_suggestions_to_keyed_gateways,
    _run_plan_screen,
)


OPENROUTER_LIST = {
    "openai/gpt-4o-mini": {"prompt": 0.00000015, "completion": 0.0000006, "modality": "text", "context_length": 128000},
    "anthropic/claude-haiku-4.5": {"prompt": 0.0000008, "completion": 0.000004, "modality": "text", "context_length": 200000},
    "anthropic/claude-sonnet-5.6": {"prompt": 0.000003, "completion": 0.000015, "modality": "text", "context_length": 200000},
}


@pytest.fixture
def openrouter_only(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    for name in ("LITELLM_BASE_URL", "GROQ_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("model_selector.catalog.load.public_openrouter_models", lambda: OPENROUTER_LIST)
    monkeypatch.setattr("model_selector.catalog.load._OPENROUTER_CACHE", OPENROUTER_LIST)


def test_catalog_models_map_to_openrouter_and_the_plan_says_so(openrouter_only):
    suggestions = _map_suggestions_to_keyed_gateways(
        [
            {"candidate": {"model": "openai/gpt-4o-mini", "provider": "litellm"}},
            {"candidate": {"model": "openai/gpt-oss-20b", "provider": "groq"}},
        ],
        {},
    )
    assert suggestions[0]["candidate"]["provider"] == "openrouter"
    assert suggestions[0]["mapped_from"] == "litellm"
    assert suggestions[1]["candidate"]["provider"] == "groq"
    screen, _total = _run_plan_screen(
        {"budget_usd": 2.0, "provider": "openrouter"},
        [TaskSpec(id="classify", name="classify", task_type="pick_one")],
        {"tasks": [{"task_id": "classify", "suggestions": suggestions[:1]}]},
        {},
    )
    assert "openai/gpt-4o-mini via OpenRouter" in screen
    assert "listed under LiteLLM, runs via OpenRouter" in screen


def test_openrouter_only_run_uses_more_than_one_case(openrouter_only):
    task = TaskSpec(id="classify", name="classify", task_type="pick_one")
    filled = _ensure_case_counts([task], {"classify": []}, {})
    assert len(filled["classify"]) > 1
    assert len(filled["classify"]) == 20


def test_step_with_no_model_says_so_plainly(openrouter_only):
    with pytest.raises(RuntimeError, match="No model can be tested"):
        _confirm_steps_have_models(
            {"tasks": [{"task_id": "classify", "suggestions": [{"candidate": {"model": "code", "provider": "code"}}]}]},
            [TaskSpec(id="classify", name="classify", task_type="pick_one")],
        )


def test_reasoning_model_price_comes_from_the_openrouter_list(openrouter_only):
    from model_selector.firstrun import _planning_cost_fields

    fields = _planning_cost_fields("anthropic/claude-sonnet-5.6")
    assert fields["planning_price_unknown"] is False
    assert fields["planning_cost_usd"] > 0
