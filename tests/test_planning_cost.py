"""Planning calls stay short, single, and inside the budget."""

from __future__ import annotations

from pathlib import Path

import pytest

from model_selector.callguard import authorize_call, call_estimate, record_approval, set_spend_cap
from model_selector.firstrun import planning_estimate_usd
from model_selector.live_catalog import short_catalog
from model_selector.models import TaskSpec
from model_selector.reasoner import ProviderReasoner, _suggest_all_prompt


def _big_catalog(count: int = 400) -> dict:
    models = []
    for index in range(count):
        models.append(
            {
                "id": f"openai/model-{index}",
                "model": f"openai/model-{index}",
                "provider": "openrouter",
                "class": "small",
                "context_window": 128000,
                "live_input_cost_per_mtok": 0.15,
                "live_output_cost_per_mtok": 0.60,
            }
        )
    return {"models": models}


def test_suggestion_prompt_stays_under_8k_tokens_for_a_large_list():
    tasks = [TaskSpec(id=f"step-{index}", name=f"step-{index}", task_type="pick_one") for index in range(6)]
    limits = {task.id: {"task_type": task.task_type} for task in tasks}
    prompt = _suggest_all_prompt(tasks, _big_catalog(), limits)
    assert len(short_catalog(_big_catalog())) <= 30
    assert (len(prompt) + 3) // 4 < 8000
    assert prompt.count("openai/model-") <= 30


def test_six_steps_make_one_suggestion_call(monkeypatch):
    calls = []

    class _Out:
        text = ""
        error = None
        cost_usd = 0.0
        parsed = None

    def fake_complete(self, prompt, *, purpose):
        calls.append(purpose)
        steps = []
        for index in range(6):
            steps.append(
                {
                    "id": f"step-{index}",
                    "candidates": [{"model": "openai/model-0", "provider": "openrouter", "why": "A short cheap model for this step."}],
                }
            )
        return {"steps": steps}

    monkeypatch.setattr(ProviderReasoner, "_complete_json", fake_complete)
    reasoner = ProviderReasoner(model="mock-reasoner", provider="mock", cfg={})
    tasks = [TaskSpec(id=f"step-{index}", name=f"step-{index}", task_type="pick_one") for index in range(6)]
    grouped = reasoner.suggest_candidates_for_steps(tasks, _big_catalog(3), {task.id: {} for task in tasks})
    assert calls == ["candidate suggestion"]
    assert len(grouped) == 6


def test_call_over_the_cap_is_refused_before_sending():
    set_spend_cap(0.01)
    record_approval("flow-send", {})
    with call_estimate(0.05):
        with pytest.raises(RuntimeError, match="Nothing was sent"):
            authorize_call(model="openai/gpt-4o", provider="openrouter", purpose="candidate suggestion")


def test_summary_estimate_covers_logged_reasoning_spend(tmp_path: Path, monkeypatch):
    from model_selector.reasoned_flow import _live_draft

    prices = {
        "anthropic/claude-sonnet-5.6": {
            "prompt": 0.000003,
            "completion": 0.000015,
            "modality": "text",
            "context_length": 200000,
        }
    }
    monkeypatch.setattr("model_selector.catalog.load.public_openrouter_models", lambda: prices)
    monkeypatch.setattr("model_selector.catalog.load._OPENROUTER_CACHE", prices)

    class _Out:
        parsed = {"steps": [{"id": "choose", "task_type": "pick_one"}]}
        text = ""
        error = None
        cost_usd = 0.01

    class _Router:
        def complete(self, candidate, task, case_input, prompt):
            return _Out()

    monkeypatch.setattr("model_selector.providers.registry.RouterProvider", _Router)
    cfg = {
        "reasoning_model": "anthropic/claude-sonnet-5.6",
        "reasoning_provider": "openrouter",
        "_out_dir": str(tmp_path),
    }
    _live_draft([], cfg, None)
    logged = 0.0
    for line in (tmp_path / "reasoning-calls.jsonl").read_text(encoding="utf-8").splitlines():
        logged += float(__import__("json").loads(line)["cost_usd"])
    estimate = planning_estimate_usd("anthropic/claude-sonnet-5.6", "openrouter")
    assert estimate >= logged
    assert estimate > 0
