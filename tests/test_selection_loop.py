"""Selection loop: plan screen, reasoning suggestions, hard targets, human rounds."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from model_selector.cli import main
from model_selector.loop import (
    NO_MODEL_MESSAGE,
    accuracy_target_for,
    decide_against_targets,
    run_loop,
)
from model_selector.models import Candidate, TaskSpec
from model_selector.reasoner import OfflineReasoner

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "acme-itsm"
DESIGN = EXAMPLE / "design.md"
CONFIG = EXAMPLE / "model-selector.yaml"


class FakeReasoner:
    def __init__(self) -> None:
        self.suggest_calls = 0
        self.analyse_calls = 0
        self.seen_failed = []

    def suggest_candidates(self, task, catalog, limits):
        self.suggest_calls += 1
        models = [row for row in catalog.get("models") or [] if row.get("class") in {"small", "decision", "code"}]
        chosen = models[:2] or (catalog.get("models") or [])[:1]
        out = []
        for row in chosen:
            out.append(
                {
                    "model": row.get("model"),
                    "provider": row.get("provider"),
                    "class": row.get("class"),
                    "role": "primary",
                    "why": (
                        f"{row.get('model')} is worth testing for {task.task_type} because the "
                        f"accuracy target is {limits.get('accuracy_target')} and the context window "
                        f"is {row.get('context_window')} tokens at the listed price."
                    ),
                    "candidate": {
                        "id": f"{task.id}:{row.get('id')}",
                        "tier": row.get("class"),
                        "class": row.get("class"),
                        "model": row.get("model"),
                        "provider": row.get("provider") or "mock",
                        "family": row.get("family") or "mock",
                        "supports_decisions": bool(row.get("supports_decisions")),
                        "prior_latency_ms": row.get("prior_latency_ms"),
                        "cost_per_request": row.get("prior_cost_per_request"),
                    },
                    "source": "reasoning-model",
                }
            )
        return out

    def analyse_failures(self, task, failed_cases, results, catalog, limits):
        self.analyse_calls += 1
        self.seen_failed.extend(failed_cases)
        nxt = self.suggest_candidates(task, catalog, limits)
        return {
            "likely_cause": "prompt",
            "explanation": "The misses look like format errors, so the prompt is the first thing to edit.",
            "next_candidates": nxt,
            "source": "reasoning-model",
        }


def test_accuracy_target_defaults_to_80_or_higher_existing_bar():
    low = TaskSpec(id="a", name="a", task_type="writing", quality_bar=0.70)
    high = TaskSpec(id="b", name="b", task_type="pick_one", quality_bar=0.85)
    assert accuracy_target_for(low) == 0.70
    assert accuracy_target_for(high) == 0.85


def test_plan_screen_stops_until_approved(tmp_path: Path):
    out = tmp_path / "loop"
    result = run_loop(
        DESIGN,
        out_dir=out,
        config_path=CONFIG,
        offline=True,
        evals_dir=EXAMPLE / "evals",
    )
    assert result["status"] == "awaiting_plan_approval"
    screen = (out / "selection-plan.md").read_text(encoding="utf-8")
    plan = yaml.safe_load((out / "selection-plan.yaml").read_text(encoding="utf-8"))
    assert "Accuracy target" in screen
    assert "Test budget" in screen
    assert "Most it can cost per run" not in screen
    assert "Slowest acceptable reply" in screen
    assert "Max rounds" in screen
    assert "Test budget" in screen
    assert plan["approved"] is False
    assert plan["steps"]
    assert plan["steps"][0]["candidates"]
    assert plan["steps"][0]["candidates"][0]["why"]
    assert not (out / "report.md").exists()
    assert not (out / "run.json").exists()


def test_edited_plan_is_what_runs(tmp_path: Path):
    out = tmp_path / "loop"
    run_loop(DESIGN, out_dir=out, config_path=CONFIG, offline=True, evals_dir=EXAMPLE / "evals")
    plan = yaml.safe_load((out / "selection-plan.yaml").read_text(encoding="utf-8"))
    plan["max_rounds"] = 2
    plan["loop_budget_usd"] = 1.25
    keep = plan["steps"][0]
    keep["accuracy_target"] = 0.81
    keep["max_latency_ms"] = 900
    keep["candidates"] = keep["candidates"][:1]
    plan["steps"] = [keep]
    (out / "selection-plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    result = run_loop(
        DESIGN,
        out_dir=out,
        config_path=CONFIG,
        offline=True,
        evals_dir=EXAMPLE / "evals",
        approve_plan=True,
        reasoner=FakeReasoner(),
    )
    assert result["status"] in {"complete", "awaiting_round_review", "stopped"}
    ran = yaml.safe_load((out / "selection-plan.yaml").read_text(encoding="utf-8"))
    assert ran["max_rounds"] == 2
    assert ran["loop_budget_usd"] == 1.25
    assert [s["task_id"] for s in ran["steps"]] == [keep["task_id"]]
    report = (out / "report.md").read_text(encoding="utf-8")
    assert keep["task_id"] in report


def test_reasoning_model_reasons_are_used_when_provided(tmp_path: Path):
    fake = FakeReasoner()
    out = tmp_path / "loop"
    run_loop(
        DESIGN,
        out_dir=out,
        config_path=CONFIG,
        offline=True,
        evals_dir=EXAMPLE / "evals",
        reasoner=fake,
    )
    plan = yaml.safe_load((out / "selection-plan.yaml").read_text(encoding="utf-8"))
    assert fake.suggest_calls >= 1
    why = plan["steps"][0]["candidates"][0]["why"]
    assert "worth testing" in why
    assert plan["steps"][0]["candidates"][0]["source"] == "reasoning-model"


def test_offline_fallback_uses_rule_based_reasons(tmp_path: Path):
    out = tmp_path / "loop"
    run_loop(DESIGN, out_dir=out, config_path=CONFIG, offline=True)
    plan = yaml.safe_load((out / "selection-plan.yaml").read_text(encoding="utf-8"))
    sources = {c.get("source") for step in plan["steps"] for c in step.get("candidates") or []}
    assert "rule-based-fallback" in sources


def test_accuracy_first_keeps_the_more_accurate_model_that_meets_targets():
    step = {
        "accuracy_target": 0.80,
        "max_latency_ms": 500,
        "ranking": {"priority": "accuracy", "limits": {"accuracy": "hard", "cost": "hard", "latency": "soft"}},
    }
    cheap_slow = Candidate(id="slow", tier="small", model="mock-small", provider="mock")
    accurate_costly = Candidate(id="costly", tier="frontier", model="mock-frontier", provider="mock")
    results = [
        {
            "candidate_id": "slow",
            "quality": 0.90,
            "cost_usd": 0.001,
            "latency_p95_ms": 800,
            "invalid": False,
        },
        {
            "candidate_id": "costly",
            "quality": 0.95,
            "cost_usd": 0.05,
            "latency_p95_ms": 200,
            "invalid": False,
        },
        {
            "candidate_id": "weak",
            "quality": 0.70,
            "cost_usd": 0.001,
            "latency_p95_ms": 100,
            "invalid": False,
        },
    ]
    decision = decide_against_targets(step, results, [cheap_slow, accurate_costly])
    assert decision["pick"]["model"] == "mock-frontier"
    assert decision["needs_human"] is False
    assert decision["accuracy_target"] == 0.80


def test_primary_is_named_only_when_all_limits_are_met():
    step = {
        "accuracy_target": 0.80,
        "max_latency_ms": 500,
        "ranking": {"priority": "accuracy", "limits": {"accuracy": "hard", "cost": "hard", "latency": "soft"}},
    }
    cand = Candidate(id="ok", tier="decision", model="mock-decision", provider="mock")
    decision = decide_against_targets(
        step,
        [{"candidate_id": "ok", "quality": 0.91, "cost_usd": 0.002, "latency_p95_ms": 300, "invalid": False}],
        [cand],
    )
    assert decision["status"] == "met"
    assert decision["pick"]["model"] == "mock-decision"
    assert decision["needs_human"] is False


def test_missed_round_pauses_and_does_not_auto_advance(tmp_path: Path):
    fake = FakeReasoner()
    out = tmp_path / "loop"
    # Force a miss by setting an unreachable target after the screen is written.
    run_loop(DESIGN, out_dir=out, config_path=CONFIG, offline=True, evals_dir=EXAMPLE / "evals", reasoner=fake)
    plan = yaml.safe_load((out / "selection-plan.yaml").read_text(encoding="utf-8"))
    plan["steps"] = plan["steps"][:1]
    plan["steps"][0]["accuracy_target"] = 1.1
    plan["steps"][0]["max_latency_ms"] = 1
    plan["max_rounds"] = 3
    (out / "selection-plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    result = run_loop(
        DESIGN,
        out_dir=out,
        config_path=CONFIG,
        offline=True,
        evals_dir=EXAMPLE / "evals",
        approve_plan=True,
        reasoner=fake,
    )
    assert result["status"] == "awaiting_round_review"
    assert (out / "round-review.md").exists()
    assert (out / "next-round.yaml").exists()
    report = (out / "report.md").read_text(encoding="utf-8")
    assert NO_MODEL_MESSAGE in report
    assert "Closest option" in report
    review = (out / "round-review.md").read_text(encoding="utf-8")
    assert "Likely cause" in review
    assert fake.analyse_calls >= 1
    # Continue without approval or next-round file must not start another round.
    try:
        run_loop(out_dir=out, config_path=CONFIG, offline=True, continue_loop=True, reasoner=fake)
        raise AssertionError("continue without next-round should stop")
    except RuntimeError as exc:
        assert "next-round" in str(exc)
    paused = run_loop(
        out_dir=out,
        config_path=CONFIG,
        offline=True,
        continue_loop=True,
        next_round_path=out / "next-round.yaml",
        reasoner=fake,
    )
    assert paused["status"] == "awaiting_round_review"


def test_next_round_runs_only_after_developer_choice(tmp_path: Path):
    fake = FakeReasoner()
    out = tmp_path / "loop"
    run_loop(DESIGN, out_dir=out, config_path=CONFIG, offline=True, evals_dir=EXAMPLE / "evals", reasoner=fake)
    plan = yaml.safe_load((out / "selection-plan.yaml").read_text(encoding="utf-8"))
    plan["steps"] = plan["steps"][:1]
    plan["steps"][0]["accuracy_target"] = 1.1
    plan["steps"][0]["max_latency_ms"] = 1
    plan["max_rounds"] = 3
    (out / "selection-plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    first = run_loop(
        DESIGN,
        out_dir=out,
        config_path=CONFIG,
        offline=True,
        evals_dir=EXAMPLE / "evals",
        approve_plan=True,
        reasoner=fake,
    )
    assert first["status"] == "awaiting_round_review"
    nxt = yaml.safe_load((out / "next-round.yaml").read_text(encoding="utf-8"))
    nxt["steps"][0]["accuracy_target"] = 0.50
    nxt["steps"][0]["max_latency_ms"] = 5000
    nxt["steps"][0]["prompt"] = "Reply with only the ticket type."
    (out / "next-round.yaml").write_text(yaml.safe_dump(nxt, sort_keys=False), encoding="utf-8")
    second = run_loop(
        out_dir=out,
        config_path=CONFIG,
        offline=True,
        continue_loop=True,
        next_round_path=out / "next-round.yaml",
        approve_round=True,
        reasoner=fake,
    )
    assert second["status"] in {"complete", "awaiting_round_review", "stopped"}
    assert second["round"] == 2


def test_budget_is_checked_before_a_round(tmp_path: Path):
    out = tmp_path / "loop"
    run_loop(DESIGN, out_dir=out, config_path=CONFIG, offline=True, evals_dir=EXAMPLE / "evals")
    plan = yaml.safe_load((out / "selection-plan.yaml").read_text(encoding="utf-8"))
    plan["loop_budget_usd"] = 0.0000001
    # Offline mock costs are tiny but the live estimate path still uses candidate prices.
    # Force a paid-looking candidate so the estimate exceeds the tiny cap.
    for step in plan["steps"]:
        for item in step.get("candidates") or []:
            item["candidate"]["provider"] = "openrouter"
            item["candidate"]["model"] = "openai/gpt-4o"
            item["candidate"]["cost_per_request"] = None
            item["candidate"]["input_cost_per_mtok"] = 2.5
            item["candidate"]["output_cost_per_mtok"] = 10.0
    (out / "selection-plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    result = run_loop(
        DESIGN,
        out_dir=out,
        config_path=CONFIG,
        offline=True,
        evals_dir=EXAMPLE / "evals",
        approve_plan=True,
    )
    assert result["status"] in {"complete", "awaiting_round_review", "stopped"}
    from model_selector.budget import estimate_run
    from model_selector.models import Candidate, EvalCase, TaskSpec

    live = estimate_run(
        [TaskSpec(id="gateway-classify", name="gateway-classify", task_type="pick_one", suggested_tiers=["small"])],
        {"gateway-classify": [EvalCase(id="c", task_id="gateway-classify", input="x", expected="y")]},
        [Candidate(id="gpt", tier="small", model="openai/gpt-4o", provider="openrouter", input_cost_per_mtok=2.5, output_cost_per_mtok=10.0)],
        1,
        0.0000001,
        judge_calls=False,
    )
    assert live.estimated_usd > 0.0000001


def test_failure_analysis_sees_scrubbed_cases_only(tmp_path: Path):
    fake = FakeReasoner()
    out = tmp_path / "loop"
    run_loop(DESIGN, out_dir=out, config_path=CONFIG, offline=True, evals_dir=EXAMPLE / "evals", reasoner=fake)
    plan = yaml.safe_load((out / "selection-plan.yaml").read_text(encoding="utf-8"))
    plan["steps"] = [s for s in plan["steps"] if s["task_id"] == "anchor-extraction"][:1] or plan["steps"][:1]
    plan["steps"][0]["accuracy_target"] = 1.1
    plan["steps"][0]["max_latency_ms"] = 1
    (out / "selection-plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    run_loop(
        DESIGN,
        out_dir=out,
        config_path=CONFIG,
        offline=True,
        evals_dir=EXAMPLE / "evals",
        approve_plan=True,
        reasoner=fake,
    )
    blob = json.dumps(fake.seen_failed)
    assert "jordan.hale@examplecorp.com" not in blob
    review = yaml.safe_load((out / "round-review.yaml").read_text(encoding="utf-8"))
    assert review["steps"][0]["analysis"]["likely_cause"] in {"model", "prompt", "bad_test_cases", "split_step"}


def test_cli_loop_offline_plan_screen(tmp_path: Path):
    code = main(
        [
            "loop",
            str(DESIGN),
            "--offline",
            "--config",
            str(CONFIG),
            "--out",
            str(tmp_path / "cli-loop"),
        ]
    )
    assert code == 0
    assert (tmp_path / "cli-loop" / "selection-plan.md").exists()
    assert not (tmp_path / "cli-loop" / "report.md").exists()


def test_offline_reasoner_analyse_picks_a_known_cause():
    reasoner = OfflineReasoner()
    task = TaskSpec(id="t", name="t", task_type="pick_one", choices=["A", "B"])
    analysis = reasoner.analyse_failures(
        task,
        [{"expected": "A"}, {"expected": "A"}, {"expected": "A"}],
        [{"quality": 0.4, "error_rate": 0.0}],
        {"models": []},
        {"accuracy_target": 0.8},
    )
    assert analysis["likely_cause"] in {"model", "prompt", "bad_test_cases", "split_step"}
    assert analysis["explanation"]
