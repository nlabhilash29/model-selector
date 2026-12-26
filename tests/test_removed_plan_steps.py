"""Removing a step from the test plan must skip that step."""

from __future__ import annotations

from pathlib import Path

import yaml

from model_selector.config import load_config
from model_selector.engine import run_eval
from model_selector.models import Candidate, EvalCase, TaskSpec
from model_selector.modes import plan, rerun
from model_selector.suggest import load_test_plan, suggest_for_tasks, write_test_plan

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "acme-itsm"


def _drop_task(plan_path: Path, task_id: str) -> None:
    doc = load_test_plan(plan_path)
    doc["tasks"] = [row for row in doc.get("tasks") or [] if row.get("task_id") != task_id]
    plan_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


def test_plan_skips_step_removed_from_test_plan(tmp_path: Path):
    suggested = tmp_path / "suggest"
    plan(
        EXAMPLE / "design.md",
        out_dir=suggested,
        config_path=EXAMPLE / "model-selector.yaml",
        offline=True,
        suggest_only=True,
    )
    edited = suggested / "test-plan.yaml"
    _drop_task(edited, "root-cause")

    out = tmp_path / "plan"
    result = plan(
        EXAMPLE / "design.md",
        out_dir=out,
        config_path=EXAMPLE / "model-selector.yaml",
        offline=True,
        evals_dir=EXAMPLE / "evals",
        test_plan_path=edited,
    )
    assert result["status"] == "ok"
    assert "root-cause" in result["skipped_tasks"]
    assert "root-cause" not in result["tasks"]
    decision_ids = {row["task_id"] for row in result["run"]["decisions"]}
    assert "root-cause" not in decision_ids
    assert "gateway-classify" in decision_ids
    result_tasks = {row["task_id"] for row in result["run"]["results"]}
    assert "root-cause" not in result_tasks
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "root-cause" in report
    assert "Skipped steps" in report
    assert not (out / "evals" / "root-cause.jsonl").exists()


def test_run_eval_does_not_fall_back_to_default_candidates_for_removed_step(tmp_path: Path):
    kept = TaskSpec(id="kept", name="kept", task_type="yes_no", quality_bar=0.5)
    removed = TaskSpec(id="removed", name="removed", task_type="yes_no", quality_bar=0.5)
    cases = {
        "kept": [EvalCase(id="k1", task_id="kept", input="ok", expected="yes")],
        "removed": [EvalCase(id="r1", task_id="removed", input="ok", expected="yes")],
    }
    cand = Candidate(id="kept:mock", tier="small", model="mock-small", provider="mock", family="openai")
    cfg = load_config(EXAMPLE / "model-selector.yaml", offline=True)
    cfg["checkpoint_path"] = str(tmp_path / "checkpoint.json")
    cfg["repeats"] = 1
    run = run_eval(
        [kept, removed],
        cases,
        cfg,
        offline=True,
        candidates_by_task={"kept": [cand]},
    )
    assert run["skipped_tasks"] == ["removed"]
    assert {row["task_id"] for row in run["decisions"]} == {"kept"}
    assert {row.task_id for row in run["result_objects"]} == {"kept"}


def test_rerun_skips_step_removed_from_test_plan(tmp_path: Path):
    plan_out = tmp_path / "plan"
    plan(
        EXAMPLE / "design.md",
        out_dir=plan_out,
        config_path=EXAMPLE / "model-selector.yaml",
        offline=True,
        evals_dir=EXAMPLE / "evals",
    )
    edited = tmp_path / "edited-plan.yaml"
    edited.write_text((plan_out / "test-plan.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    _drop_task(edited, "handover-summary")
    out = tmp_path / "rerun"
    result = rerun(
        plan_out / "evals",
        out_dir=out,
        config_path=EXAMPLE / "model-selector.yaml",
        offline=True,
        test_plan_path=edited,
    )
    assert "handover-summary" in result["skipped_tasks"]
    decisions = yaml.safe_load((out / "model-decisions.yaml").read_text(encoding="utf-8"))
    ids = {row["task_id"] for row in decisions.get("tasks") or []}
    assert "handover-summary" not in ids
    assert "gateway-classify" in ids


def test_empty_candidate_list_skips_the_step(tmp_path: Path):
    tasks = [
        TaskSpec(id="keep", name="keep", task_type="pick_one", choices=["A", "B"], quality_bar=0.5),
        TaskSpec(id="empty", name="empty", task_type="pick_one", choices=["A", "B"], quality_bar=0.5),
    ]
    plan_doc = suggest_for_tasks(tasks, offline=True, live=False)
    for row in plan_doc["tasks"]:
        if row["task_id"] == "empty":
            row["suggestions"] = []
    write_test_plan(tmp_path, plan_doc)
    # Direct engine check: an empty list must not revive default candidates.
    cfg = load_config(EXAMPLE / "model-selector.yaml", offline=True)
    cfg["checkpoint_path"] = str(tmp_path / "checkpoint.json")
    cfg["repeats"] = 1
    keep_cands = [
        Candidate(id="keep:mock", tier="small", model="mock-small", provider="mock", family="openai")
    ]
    run = run_eval(
        tasks,
        {
            "keep": [EvalCase(id="c1", task_id="keep", input="x", expected="A")],
            "empty": [EvalCase(id="c2", task_id="empty", input="x", expected="A")],
        },
        cfg,
        offline=True,
        candidates_by_task={"keep": keep_cands, "empty": []},
    )
    assert "empty" in run["skipped_tasks"]
    assert {row["task_id"] for row in run["decisions"]} == {"keep"}
