"""Exact prompt counts for first run, repeat run, and preapproved runs."""

from __future__ import annotations

from pathlib import Path

import yaml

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
    prompts = _record(monkeypatch, ["2.0", "y", "y", "y", "y", "y", "y", "y"])
    configure(flags=set())
    cfg = {"provider": "mock"}
    confirm_setup(cfg, repos=[], offline=True, design=None, interactive=True, config_path=tmp_path / "model-selector.yaml")
    require("flow-send", {"providers": ["mock"]})
    approve_flow(_flow(tmp_path))
    _approve_run_plan({**cfg, "budget_usd": 2.0, "reasoning_model": "mock-frontier", "reasoning_provider": "mock"}, **_plan_args(cfg))
    require("pr", {"merge": False})
    assert len(prompts) == 8
    assert "US dollars" in prompts[0]
    assert prompts[1] == "Your choice: "
    assert prompts[4] == "Your choice: "
    assert prompts[5] == "Your choice: "
    assert prompts[6] == "Your choice: "
    assert prompts[7] == "Your choice: "


def test_repeat_run_asks_three_prompts_required_before_testing(tmp_path: Path, monkeypatch):
    # Steps with no recorded calls have no list to show, so a repeat run still asks three things.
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
    assert prompts[0] == "Your choice: "
    assert prompts[1] == "Your choice: "
    assert prompts[2] == "Your choice: "


def test_flow_review_is_asked_when_steps_change_required_before_testing(tmp_path: Path, monkeypatch):
    prompts = _record(monkeypatch, ["y"])
    configure(flags=set())
    approve_flow(_flow(tmp_path, "route"), previous=["other"])
    assert len(prompts) == 1
    assert prompts[0] == "Your choice: "


def test_an_unchanged_list_is_still_shown_when_someone_can_answer_required_before_testing(tmp_path: Path, monkeypatch, capsys):
    path = _flow(tmp_path, "route")
    flow = yaml.safe_load((path / "flow.yaml").read_text(encoding="utf-8"))
    flow["groups"] = [{"name": "Route", "calls": [{"file": "a.py", "agent": "app"}]}]
    (path / "flow.yaml").write_text(yaml.safe_dump(flow), encoding="utf-8")
    prompts = _record(monkeypatch, ["y"])
    configure(flags=set())
    approve_flow(path, previous=["route"])
    assert len(prompts) == 1
    out = capsys.readouterr().out
    assert "Question 6 of 8" in out and "These are the same steps you accepted last time." in out and "Route" in out


def test_flow_review_skipped_when_unchanged_and_nothing_to_list_required_before_testing(tmp_path: Path, monkeypatch):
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
            cases_by_task={"route": [__import__("model_selector.models", fromlist=["EvalCase"]).EvalCase(id="a", task_id="route", input="x", expected="y")]},
        )


def test_run_plan_total_includes_synthetic_and_judge_costs():
    from model_selector.models import EvalCase
    from model_selector.modes import _run_plan_screen

    task = TaskSpec(id="write", name="write", task_type="writing")
    cases = [
        EvalCase(id="write-1", task_id="write", input="hello", expected="hi", source="design"),
        EvalCase(id="write-syn-1", task_id="write", input="hello again", expected="hi", source="synthetic"),
    ]
    screen, total = _run_plan_screen(
        {
            "budget_usd": 2.0,
            "provider": "openrouter",
            "generator_model": "openai/gpt-4o-mini",
            "judge_model": "openai/gpt-4o-mini",
            "repeats": 1,
        },
        [task],
        {"tasks": [{"task_id": "write", "suggestions": [{"candidate": {"model": "openai/gpt-4o", "provider": "openrouter", "cost_per_request": 0.10}}]}]},
        {"write": cases},
    )
    from model_selector.report.render import plain_model_name

    assert plain_model_name("openai/gpt-4o") in screen
    assert "Write" in screen
    # 2 cases * $0.10 benchmark, plus one synthetic generator call and judge calls.
    assert total > 0.20
    assert "This test could cost up to $" in screen
    assert "Type 'y' to" in screen


def test_unknown_price_is_counted_conservatively_and_flagged():
    from model_selector.firstrun import summary_lines
    from model_selector.modes import _run_plan_screen

    screen, total = _run_plan_screen(
        {"budget_usd": 2.0, "provider": "openrouter", "offline": True},
        [TaskSpec(id="route", name="route", task_type="classification")],
        {"tasks": [{"task_id": "route", "suggestions": [{"candidate": {"model": "vendor/unknown-model", "provider": "openrouter"}}]}]},
        {"route": [__import__("model_selector.models", fromlist=["EvalCase"]).EvalCase(id="a", task_id="route", input="x", expected="y")]},
    )
    assert "Unknown Model" in screen
    assert total > 0
    text = "\n".join(
        summary_lines(
            {
                "budget_usd": 2.0,
                "_reasoning_options": [
                    {
                        "role": "strongest",
                        "model": "vendor/unknown-model",
                        "provider": "openrouter",
                        "planning_cost_usd": 0.01,
                        "planning_cost_note": "price unknown; counted as the $0.01 planning assumption",
                    }
                ],
            },
            repos=[],
            offline=False,
            design=None,
        )
    )
    assert "price unknown; counted as the $0.01 planning assumption" in text


def test_config_model_without_provider_is_rejected(tmp_path: Path, monkeypatch):
    import pytest

    from model_selector.catalog.load import load_catalog

    (tmp_path / "model-selector.yaml").write_text(
        "models:\n  - model: local-only\n    class: small\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="Config model local-only has no gateway"):
        load_catalog(live=False)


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
    assert "not available on a gateway you have a key for" in dropped[0]["reason"]
