"""Problems found running the tool as a first-time user."""

from __future__ import annotations

from model_selector import callguard, interactive, modes, runstate
from model_selector.budget import estimate_run
from model_selector.engine import run_eval
from model_selector.firstrun import SUGGESTED_RANKING
from model_selector.models import Candidate, EvalCase, TaskSpec
from model_selector.report.render import render_markdown


def _case(step, n, expected="a"):
    return EvalCase(id=f"{step}-{n}", task_id=step, input=f"input {n}", expected=expected, source="synthetic", approved=True)


def test_speed_is_preferred_by_default():
    assert SUGGESTED_RANKING["limits"]["latency"] == "preferred"


def test_an_interactive_run_can_raise_the_budget(monkeypatch):
    callguard.reset_calls()
    monkeypatch.setattr(interactive, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr(interactive, "ask", lambda *a, **k: "0.20")
    callguard.set_spend_cap(0.01)
    assert callguard._offer_to_raise(0.05)
    callguard.set_spend_cap(0.01)
    assert callguard.raised_cap() == 0.20 and callguard._CAP == 0.20
    callguard.reset_calls()


def test_a_budget_is_never_raised_without_a_big_enough_answer(monkeypatch):
    for answer in ("n", "", "0.02", "inf", "nan"):
        callguard.reset_calls()
        monkeypatch.setattr(interactive, "stdin_is_interactive", lambda: True)
        monkeypatch.setattr(interactive, "ask", lambda *a, **k: answer)
        callguard.set_spend_cap(0.01)
        assert not callguard._offer_to_raise(0.05), answer
        assert callguard._CAP == 0.01
    callguard.reset_calls()


def test_free_text_is_priced_at_the_reply_limit():
    cand = Candidate(id="c", tier="frontier", model="v/m", provider="openrouter", max_tokens=1024, input_cost_per_mtok=2.0, output_cost_per_mtok=10.0)
    task = TaskSpec(id="d", name="Diagnose", task_type="diagnosis")
    plan = estimate_run([task], {"d": [_case("d", 1)]}, [cand], 1, 1.0, judge_calls=False)
    assert plan.breakdown[0]["output_tokens"] == 1024


def test_a_step_with_no_cases_is_named_and_not_scored(tmp_path):
    tasks = [
        TaskSpec(id="has", name="Has cases", task_type="pick_one", choices=["a", "b"], quality_bar=0.8),
        TaskSpec(id="none", name="No cases", task_type="pick_one", choices=["a", "b"], quality_bar=0.8),
    ]
    cfg = {"budget_usd": 1.0, "repeats": 1, "checkpoint_path": str(tmp_path / "c.json"), "candidates": [{"id": "s", "tier": "small", "model": "mock-slm", "provider": "mock"}]}
    run = run_eval(tasks, {"has": [_case("has", 1), _case("has", 2, "b")], "none": []}, cfg, offline=True)
    assert [row["step"] for row in run["not_tested"]] == ["No cases"]
    empty = next(d for d in run["decisions"] if d["task_id"] == "none")
    assert empty["why"].startswith("Not tested") and not (empty["pick"] or {}).get("model")
    report = render_markdown(run, title="t")
    assert "## Not tested" in report and "No cases" in report
    assert run["decisions"][0]["evidence"]["candidates"][0]["model"] == "mock-slm"


def test_a_heading_inside_an_answer_does_not_become_a_heading():
    run = {"decisions": [{"task_id": "d", "evidence": {}, "pick": {}, "tested_with": [{"input": "x", "expected": "y", "from": "z", "answers": [{"model": "m", "answer": "one\n## Not a section"}]}]}]}
    assert "\n## Not a section" not in render_markdown(run, title="t")


def test_last_answers_are_offered_again(tmp_path, monkeypatch):
    runstate.persist_settings(tmp_path, {"budget_usd": 0.3, "reasoning_model": "v/m", "targets": {"default": {"accuracy": 0.8, "latency_ms": 2000}}})
    monkeypatch.setattr(interactive, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr(interactive, "ask", lambda *a, **k: "")
    assert runstate._reuse_last_answers(tmp_path, True)["budget_usd"] == 0.3
    monkeypatch.setattr(interactive, "ask", lambda *a, **k: "n")
    assert runstate._reuse_last_answers(tmp_path, True) == {}
    assert runstate._reuse_last_answers(tmp_path, False) == {}


def test_the_cheaper_plan_keeps_two_models_per_step():
    task = TaskSpec(id="d", name="Diagnose", task_type="diagnosis")
    suggestions = [{"candidate": {"model": f"v/{n}", "provider": "openrouter", "cost_per_request": price}} for n, price in (("a", 0.5), ("b", 0.01), ("c", 0.02))]
    plan = {"tasks": [{"task_id": "d", "suggestions": suggestions}]}
    kept, total = modes._cheaper_plan({"budget_usd": 0.01, "repeats": 1}, [task], plan, {"d": [_case("d", 1)]})
    assert [s["candidate"]["model"] for s in kept["d"]] == ["v/b", "v/c"]
    assert total < 0.1
