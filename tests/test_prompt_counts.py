"""Exact prompt counts for first run, repeat run, and preapproved runs."""

from __future__ import annotations

from pathlib import Path

from model_selector.firstrun import confirm_setup
from model_selector.gates import configure, require
from model_selector.models import TaskSpec
from model_selector.modes import _approve_run_plan
from model_selector.reasoned_flow import approve_flow


def _record(monkeypatch, answers):
    prompts = []
    replies = iter(answers)

    def fake_ask(prompt, optional=False):
        prompts.append(prompt)
        return next(replies)

    monkeypatch.setattr("model_selector.interactive.ask", fake_ask)
    monkeypatch.setattr("model_selector.interactive.stdin_is_interactive", lambda: True)
    return prompts


def _flow(tmp_path: Path, step_id: str = "route") -> Path:
    out = tmp_path / "out"
    out.mkdir()
    (out / "flow.yaml").write_text(
        f"steps:\n  - id: {step_id}\n    task_type: classification\nlinks: []\n",
        encoding="utf-8",
    )
    return out


def _plan_args(cfg):
    return dict(
        offline=False,
        tasks=[TaskSpec(id="route", name="route", task_type="classification")],
        test_plan={
            "tasks": [
                {
                    "task_id": "route",
                    "suggestions": [{"candidate": {"model": "mock-small", "provider": "mock", "cost_per_request": 0.01}}],
                }
            ]
        },
        cases_by_task={},
    )


def test_first_run_asks_six_prompts_required_before_testing(tmp_path: Path, monkeypatch):
    prompts = _record(monkeypatch, ["2.0", "", "y", "y", "y", "y"])
    configure(flags=set())
    cfg = {"provider": "mock"}
    confirm_setup(cfg, repos=[], offline=True, design=None, interactive=True, config_path=tmp_path / "model-selector.yaml")
    require("flow-send", {"providers": ["mock"]})
    approve_flow(_flow(tmp_path))
    _approve_run_plan({**cfg, "budget_usd": 2.0, "reasoning_model": "mock-frontier", "reasoning_provider": "mock"}, **_plan_args(cfg))
    require("pr", {"merge": False})
    assert len(prompts) == 6
    assert prompts[0].startswith("Test budget")
    assert prompts[1].startswith("Accept summary")
    assert "flow-send" in prompts[2]
    assert prompts[3].startswith("Approve flow")
    assert prompts[4].startswith("Approve run plan")
    assert prompts[5].startswith("Approve pr")


def test_repeat_run_asks_three_prompts_required_before_testing(tmp_path: Path, monkeypatch):
    prompts = _record(monkeypatch, ["y", "y", "y"])
    configure(flags=set())
    cfg = {
        "budget_usd": 2.0,
        "reasoning_model": "mock-frontier",
        "reasoning_provider": "mock",
        "targets": {"default": {"accuracy": 0.8, "latency_ms": 2000}},
        "ranking": {"priority": "accuracy", "limits": {"accuracy": "must_meet", "cost": "must_meet", "latency": "must_meet"}},
        "provider": "mock",
    }
    confirm_setup(cfg, repos=[], offline=False, design=None, interactive=False, config_path=tmp_path / "model-selector.yaml")
    require("flow-send", {"providers": ["mock"]})
    approve_flow(_flow(tmp_path), previous=["route"])
    _approve_run_plan(cfg, **_plan_args(cfg))
    require("pr", {"merge": False})
    assert len(prompts) == 3
    assert "flow-send" in prompts[0]
    assert prompts[1].startswith("Approve run plan")
    assert prompts[2].startswith("Approve pr")


def test_flow_review_is_asked_when_steps_change_required_before_testing(tmp_path: Path, monkeypatch):
    prompts = _record(monkeypatch, ["y"])
    configure(flags=set())
    approve_flow(_flow(tmp_path, "route"), previous=["other"])
    assert len(prompts) == 1
    assert prompts[0].startswith("Approve flow")


def test_flow_review_skipped_when_unchanged_required_before_testing(tmp_path: Path, monkeypatch):
    prompts = _record(monkeypatch, [])
    configure(flags=set())
    approve_flow(_flow(tmp_path, "route"), previous=["route"])
    assert prompts == []


def test_preapproved_run_asks_zero_prompts(tmp_path: Path, monkeypatch):
    prompts = _record(monkeypatch, [])
    configure(flags={"flow-send", "flow", "plan", "pr"})
    cfg = {
        "budget_usd": 2.0,
        "reasoning_model": "mock-frontier",
        "reasoning_provider": "mock",
        "targets": {"default": {"accuracy": 0.8, "latency_ms": 2000}},
        "ranking": {"priority": "accuracy", "limits": {"accuracy": "must_meet"}},
    }
    confirm_setup(cfg, repos=[], offline=False, design=None, interactive=False)
    require("flow-send", {"providers": ["mock"]})
    approve_flow(_flow(tmp_path))
    require("plan", {"tasks": ["route"]})
    require("pr", {"merge": False})
    assert prompts == []


def test_live_run_pauses_when_estimate_exceeds_budget():
    import pytest

    with pytest.raises(RuntimeError, match="over the test budget"):
        _approve_run_plan(
            {"budget_usd": 0.001, "reasoning_model": "mock-frontier", "reasoning_provider": "mock"},
            offline=False,
            tasks=[TaskSpec(id="route", name="route", task_type="classification")],
            test_plan={"tasks": [{"task_id": "route", "suggestions": [{"candidate": {"model": "mock-small", "provider": "mock", "cost_per_request": 1.0}}]}]},
            cases_by_task={},
        )


def test_unreachable_candidate_is_listed(monkeypatch):
    from model_selector.modes import _drop_unreachable

    monkeypatch.setattr("model_selector.firstrun.found_gateways", lambda: [{"provider": "openrouter"}])
    kept, dropped = _drop_unreachable(
        [
            {"candidate": {"model": "a", "provider": "openrouter"}},
            {"candidate": {"model": "b", "provider": "litellm"}},
        ]
    )
    assert [row["candidate"]["model"] for row in kept] == ["a"]
    assert dropped[0]["model"] == "b"
    assert "litellm" in dropped[0]["reason"]
