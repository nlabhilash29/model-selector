"""Regressions from the live OpenRouter audit."""

from __future__ import annotations

from model_selector.catalog.load import openrouter_chat_models
from model_selector.firstrun import _strength, reasoning_options
from model_selector.live_catalog import short_catalog
from model_selector.modes import _is_placeholder, _plain_step_name
from model_selector.models import EvalCase
from model_selector.reasoned_flow import _flow_label


def test_music_models_are_not_offered(monkeypatch):
    monkeypatch.setattr(
        "model_selector.catalog.load.public_openrouter_models",
        lambda: {
            "google/lyria-4": {"prompt": 0.0, "completion": 0.0, "modality": "text", "context_length": 32000},
            "anthropic/claude-sonnet-5.6": {"prompt": 0.000002, "completion": 0.00001, "modality": "text", "context_length": 200000},
            "anthropic/claude-sonnet-4.6": {"prompt": 0.000003, "completion": 0.000015, "modality": "text", "context_length": 200000},
        },
    )
    ids = [row["id"] for row in openrouter_chat_models()]
    assert "google/lyria-4" not in ids
    strongest = max(
        [{"model": "anthropic/claude-sonnet-4.6", "planning_cost_usd": 0.09}, {"model": "anthropic/claude-sonnet-5.6", "planning_cost_usd": 0.06}],
        key=_strength,
    )
    assert strongest["model"] == "anthropic/claude-sonnet-5.6"


def test_short_list_keeps_more_than_the_cheapest_tier():
    models = []
    for index in range(12):
        models.append({"model": f"openai/small-{index}", "provider": "openrouter", "live_output_cost_per_mtok": 0.2, "context_window": 8000})
    models.append({"model": "anthropic/claude-sonnet-5.6", "provider": "openrouter", "live_output_cost_per_mtok": 10, "context_window": 200000})
    ids = [row["id"] for row in short_catalog({"models": models})]
    assert "anthropic/claude-sonnet-5.6" in ids


def test_placeholder_cases_are_rejected():
    case = EvalCase(id="a", task_id="root", input="x", expected="placeholder expected output", source="synthetic")
    assert _is_placeholder(case)


def test_step_names_are_plain():
    assert _plain_step_name("step_5_root_cause") == "Step 5: Root cause"
    assert _flow_label("step_1_anchor_extraction") == "Anchor extraction"
