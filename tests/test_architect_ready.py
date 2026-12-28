"""Live-run fixes, accuracy-first ranking, and the results table."""

from __future__ import annotations

from pathlib import Path

from model_selector.engine import _score_case, decide_task
from model_selector.loop import decide_against_targets
from model_selector.models import Candidate, CandidateResult, EvalCase, ModelOutput, TaskSpec
from model_selector.pii import reset_catalog_terms, scrub_text
from model_selector.report.render import render_markdown
from model_selector.runtime.plugin import load_plugin
from model_selector.budget import SpendTracker

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "examples" / "acme-service-desk"


class _Judge:
    def complete(self, candidate, task, case_input, prompt):
        return ModelOutput(text='{"score": 0.91, "pass": true, "reason": "covers the expected points"}')


def test_successful_judge_result_is_not_marked_invalid():
    task = TaskSpec(id="summary", name="summary", task_type="writing", grader="llm_judge")
    case = EvalCase(id="c1", task_id="summary", input="notes", expected="A short handover summary.")
    from model_selector.callguard import record_approval

    record_approval("plan", {})
    record_approval("spend", {})
    score = _score_case(
        task,
        case,
        ModelOutput(text="A short handover summary."),
        _Judge(),
        {
            "judge_family": "anthropic",
            "generator_family": "openai",
            "judge_model": "anthropic/claude-haiku-4.5",
            "provider": "openrouter",
        },
        offline=False,
        tracker=SpendTracker(5.0),
    )
    assert score.passed is True
    assert score.score == 0.91
    assert score.detail.get("judge_failed") is not True
    assert isinstance(score.detail.get("judge"), dict)


def test_allowlisted_first_names_and_catalog_terms_stay_readable():
    reset_catalog_terms()
    plugin = load_plugin(RUNTIME, allow_plugin=True)
    plugin.cases()
    try:
        assert scrub_text("Jordan needs Figma admin access") == "Jordan needs Figma admin access"
        assert "[NAME]" not in scrub_text("Add Jordan Hale to Figma Admins")
        assert scrub_text("Taylor Brooks asked for access") == "[NAME] asked for access"
    finally:
        reset_catalog_terms()


def test_runtime_cases_carry_step_context_and_signed_in_requester():
    cases = load_plugin(RUNTIME, allow_plugin=True).cases()
    extract = next(case for case in cases["anchor-extract"] if case.input.get("signed_in_requester"))
    assert extract.input["signed_in_requester"]["name"]
    root = cases["root-cause"][0]
    assert "signals" in root.input
    action = cases["playbook-action"][0]
    assert "Jordan" in str(action.input.get("text")) or "Riley" in str(action.input.get("text")) or action.input.get("text")
    anchor = cases["anchor-object"][0]
    assert "choices_hint" not in anchor.input
    assert anchor.input.get("options")


def test_chained_extraction_reads_fenced_json():
    import sys

    sys.path.insert(0, str(RUNTIME))
    from sim.simulator import _value

    task = TaskSpec(id="anchor-extract", name="anchor-extract", task_type="extraction")
    output = ModelOutput(text='```json\n{"person": "Jordan Hale", "app": "Figma"}\n```')
    assert _value(task, output)["person"] == "Jordan Hale"


def test_accuracy_first_prefers_higher_accuracy_then_cost():
    task = TaskSpec(id="classify", name="classify", task_type="pick_one", quality_bar=0.8, latency_budget_ms=400)
    slower = CandidateResult(
        candidate_id="accurate",
        task_id=task.id,
        quality=0.97,
        pass_hat_k=0.97,
        cost_usd=0.01,
        latency_p50_ms=500,
        latency_p95_ms=504,
        n_cases=2,
        n_repeats=1,
        clears_bar=True,
    )
    cheaper = CandidateResult(
        candidate_id="cheap",
        task_id=task.id,
        quality=0.90,
        pass_hat_k=0.90,
        cost_usd=0.001,
        latency_p50_ms=100,
        latency_p95_ms=120,
        n_cases=2,
        n_repeats=1,
        clears_bar=True,
    )
    decision = decide_task(
        task,
        [cheaper, slower],
        {
            "ranking": {"priority": "accuracy", "limits": {"accuracy": "hard", "cost": "hard", "latency": "soft"}},
            "weights": {"quality": 0.55, "cost": 0.25, "latency": 0.2},
            "quality_bar": 0.8,
        },
        candidates=[
            Candidate(id="accurate", tier="small", model="google/gemma-4-31b", provider="mock"),
            Candidate(id="cheap", tier="small", model="openai/gpt-4o-mini", provider="mock"),
        ],
    )
    assert decision.pick["candidate_id"] == "accurate"
    assert "slower than the 400 ms limit" in decision.why


def test_per_step_cost_no_longer_blocks_a_primary():
    step = {
        "accuracy_target": 0.80,
        "max_latency_ms": 500,
        "ranking": {"priority": "accuracy", "limits": {"accuracy": "hard", "cost": "hard", "latency": "soft"}},
    }
    cand = Candidate(id="costly", tier="frontier", model="mock-frontier", provider="mock")
    decision = decide_against_targets(
        step,
        [{"candidate_id": "costly", "quality": 0.99, "cost_usd": 0.05, "latency_p95_ms": 100, "invalid": False}],
        [cand],
    )
    assert decision["pick"]["model"] == "mock-frontier"
    assert decision["status"] == "met"


def test_report_shows_targets_above_the_results_table():
    report = render_markdown(
        {
            "decisions": [
                {
                    "task_id": "classify-ticket",
                    "task_type": "pick_one",
                    "pick": {"model": "openai/gpt-4o-mini", "tier": "small", "candidate_id": "small"},
                    "fallback": {"model": "anthropic/claude-haiku-4.5", "tier": "small"},
                    "why": "GPT-4o mini met the accuracy target.",
                    "evidence": {
                        "quality_bar": 0.8,
                        "latency_budget_ms": 400,
                        "candidates": [{"candidate_id": "small", "model": "openai/gpt-4o-mini", "quality": 0.95}],
                    },
                }
            ]
        },
        title="Plan report",
    )
    assert report.index("accuracy target 0.8") < report.index("| Step | Models suggested and tested |")
    assert "| Step | Models suggested and tested | Primary model | Reason | Secondary model | Reason |" in report
    assert "GPT-4o mini" in report
    assert "openai/gpt-4o-mini" not in report


def test_missing_ranking_is_an_error_not_a_default():
    from model_selector.ranking import RankingRequired, require_ranking

    try:
        require_ranking({})
        assert False, "missing ranking should fail"
    except RankingRequired as exc:
        assert "no default" in str(exc)


def test_scenario_tables_number_every_step_for_each_request_type():
    from model_selector.runtime.plugin import load_plugin
    from model_selector.step_wording import build_scenario_tables

    tables = build_scenario_tables(load_plugin(RUNTIME, allow_plugin=True).scenario_types(), [])
    labels = [table["scenario_type"] for table in tables]
    assert labels == ["Service request", "Incident", "Knowledge question"]
    service = tables[0]
    assert service["request"] == "I need admin access to Figma"
    steps = [row["step"] for row in service["steps"]]
    assert steps[0].startswith("1. ")
    assert any("Pick the group that grants" in step and "Figma" in step for step in steps)
    assert any("Install" in step and "compliant" in step for step in steps)
    assert all(not step.endswith("Invoke agents") for step in steps)
    incident_steps = [row["step"] for row in tables[1]["steps"]]
    assert incident_steps[0].startswith("1. ")
    assert len(incident_steps) >= 8
    assert any("laptop is slow" in step for step in incident_steps)
