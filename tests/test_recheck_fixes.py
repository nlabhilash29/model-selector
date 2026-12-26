"""Regression tests for eval ids, prompts, paths, scoring, and messy logs."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import yaml

from model_selector.cli import main
from model_selector.gates import configure
from model_selector.logquality import degenerate_reason, looks_truncated, split_scorable
from model_selector.loop import run_loop
from model_selector.models import EvalCase, ModelOutput, TaskSpec
from model_selector.modes import apply, audit, plan
from model_selector.providers.mock import MockProvider
from model_selector.runtime.flow_gates import run_calibration_cli, run_flow
from model_selector.stepmatch import align_cases_to_tasks, same_step, select_expected
from model_selector.targets import ensure_run_settings
from model_selector.taskshape import infer_type_from_answers, refine_task
from model_selector.workspace import load_eval_files, write_eval_files
from model_selector.graders.registry import grade

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "acme-helpdesk-agent"


def test_step_ids_match_across_hyphen_underscore_and_case():
    assert same_step("decide_route", "Decide-Route")
    tasks = [TaskSpec(id="decide_route", name="decide_route", task_type="pick_one")]
    cases = {"decide-route": [EvalCase(id="c1", task_id="decide-route", input="x", expected="run")]}
    aligned = align_cases_to_tasks(tasks, cases)
    assert len(aligned["decide_route"]) == 1
    assert aligned["decide_route"][0].task_id == "decide_route"


def test_eval_files_load_when_names_use_the_other_separator(tmp_path: Path):
    tasks = [
        TaskSpec(id="decide_route", name="decide_route", task_type="pick_one"),
        TaskSpec(id="classify", name="classify", task_type="pick_one"),
    ]
    write_eval_files(
        tmp_path,
        [TaskSpec(id="decide-route", name="decide-route", task_type="pick_one"), tasks[1]],
        {
            "decide-route": [EvalCase(id="d1", task_id="decide-route", input="x", expected="run")],
            "classify": [EvalCase(id="c1", task_id="classify", input="y", expected="incident")],
        },
    )
    loaded_tasks, cases = load_eval_files(tmp_path)
    aligned = align_cases_to_tasks(tasks, cases)
    assert aligned["decide_route"]
    assert aligned["classify"]
    assert loaded_tasks


def test_interactive_prompt_order_and_per_step_no(monkeypatch):
    answers = iter(["2.5", "", "n", "0.8", "2000", "0.9", "400", "0.7", "800"])
    prompts = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    cfg = {"targets": {"default": {}, "steps": {}}}
    tasks = [
        TaskSpec(id="classify", name="classify", task_type="pick_one"),
        TaskSpec(id="extract", name="extract", task_type="extraction"),
    ]
    ensure_run_settings(cfg, tasks=tasks, interactive=True)
    assert prompts[0].startswith("Test budget")
    assert prompts[1].startswith("Optional production cost limit per agent run")
    assert prompts[2].startswith("Use the same accuracy and speed targets")
    assert any(item.startswith("Accuracy target for classify") for item in prompts)
    assert cfg["budget_usd"] == 2.5
    assert cfg["per_run_cost_limit_usd"] is None
    assert cfg["targets"]["steps"]["classify"]["accuracy"] == 0.9
    assert tasks[1].quality_bar == 0.7


def test_noninteractive_missing_budget_fails_clearly():
    try:
        ensure_run_settings({"targets": {"default": {"accuracy": 0.8, "latency_ms": 100}, "steps": {}}}, interactive=False)
        assert False
    except RuntimeError as exc:
        assert "budget_usd" in str(exc)
        assert "no default" in str(exc)


def test_answer_shapes_for_cause_id_and_written_reason():
    assert select_expected({"cause": "Disk is full", "confidence": 0.8, "remediation": "clear_cache"}) == "Disk is full"
    assert select_expected({"id": "emp-1001", "reason": "Only one directory match."}) == "emp-1001"
    assert select_expected({"reason": "Admin access needs manager approval."}) == "Admin access needs manager approval."
    writing = [EvalCase(id="w1", task_id="policy", input="x", expected="Admin access needs manager approval.")]
    assert infer_type_from_answers(writing) == "writing"
    pick = TaskSpec(id="pick", name="pick", task_type="writing")
    refine_task(pick, [EvalCase(id="p1", task_id="pick", input="x", expected="emp-1001")])
    assert pick.task_type == "pick_one"


def test_mock_yes_no_ignores_contractor_outside_the_request():
    task = TaskSpec(id="fuzzy", name="fuzzy", task_type="yes_no")
    case_input = {
        "prompt": "fuzzy_policy",
        "ticket": "Please give me Figma viewer access",
        "hints": ["Contractor asking for production system access"],
    }
    from model_selector.providers.mock import _gold_from_input

    gold = _gold_from_input(task, case_input)
    assert gold["answer"] == "yes"


def test_truncated_and_empty_rankings_are_reported_not_scored():
    assert looks_truncated({"playbooks": '[{"id": "a"}…'})
    empty = EvalCase(id="r1", task_id="rerank", input={"remaining": "[]"}, expected={"ranked": []})
    assert degenerate_reason(empty) == "empty ranking"
    kept, skipped = split_scorable(
        [
            EvalCase(id="ok", task_id="rank", input={"message": "access"}, expected={"ranked": [{"id": "a"}]}),
            empty,
            EvalCase(id="bad", task_id="rank", input={"playbooks": '[{"id": "a"}…'}, expected={"ranked": [{"id": "a"}]}),
        ]
    )
    assert [case.id for case in kept] == ["ok"]
    assert {row["reason"] for row in skipped} == {"empty ranking", "truncated or invalid logged input"}


def test_plan_keeps_design_cases_after_pipeline_exists(tmp_path: Path):
    repo = tmp_path / "app"
    shutil.copytree(FIXTURE, repo)
    run_calibration_cli(repo, approve=True, approver="test", changes=[])
    assert (repo / "pipeline.yaml").exists()
    configure(flags={"plan"}, approver="test", audit_path=tmp_path / "a.jsonl")
    out = tmp_path / "plan"
    result = plan(
        repo / "design.md",
        out_dir=out,
        config_path=repo / "model-selector.yaml",
        offline=True,
    )
    assert result["status"] == "ok"
    tasks = yaml.safe_load((out / "tasks.yaml").read_text(encoding="utf-8"))
    assert tasks["tasks"]
    eval_files = list((out / "evals").glob("*.jsonl"))
    nonempty = [path for path in eval_files if path.read_text(encoding="utf-8").strip()]
    assert nonempty


def test_apply_open_pr_works_from_another_directory(tmp_path: Path, monkeypatch):
    repo = tmp_path / "app"
    shutil.copytree(FIXTURE, repo)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "remote", "add", "origin", "https://origin.cursor.com/example/app.git"], cwd=repo, check=True, capture_output=True)
    decisions = tmp_path / "model-decisions.yaml"
    decisions.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "tasks": [
                    {
                        "task_id": "classify",
                        "pick": {"model": "mock-small", "tier": "small"},
                        "evidence": {
                            "call_sites": [
                                {
                                    "file": "helpdesk/steps/request.py",
                                    "line": 1,
                                    "model": "openai/gpt-4o",
                                    "config_file": "config/models.json",
                                    "config_key": "classify",
                                }
                            ]
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    configure(flags={"write", "pr"}, approver="test", audit_path=tmp_path / "a.jsonl")
    written = apply(decisions, out_dir=Path("apply-pr"), repo=Path("../app"), open_pr=True)
    assert written.get("merged") is False
    worktree = (elsewhere / "apply-pr" / "review-worktree").resolve()
    assert worktree.exists()
    log = subprocess.run(["git", "log", "-1", "--pretty=%s"], cwd=worktree, check=True, capture_output=True, text=True)
    assert "Apply model-selector decisions" in log.stdout


def test_fixture_logs_are_complete_enough_to_score():
    steps = set()
    trunc = 0
    empty = 0
    for line in (FIXTURE / "logs" / "production.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for step in row.get("steps") or []:
            steps.add(step.get("step"))
            playbooks = (step.get("input") or {}).get("playbooks")
            if isinstance(playbooks, str) and playbooks.endswith("…"):
                trunc += 1
            if step.get("step") == "rerank_playbooks" and not (step.get("output") or {}).get("ranked"):
                empty += 1
    assert "match_error" in steps
    assert "rerank_playbooks" in steps
    assert trunc == 0
    assert empty == 0


def test_full_offline_flow_from_fresh_copy(tmp_path: Path):
    repo = tmp_path / "app"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns("pipeline.yaml", "calibration.yaml", "approvals.yaml"))
    configure(
        flags={"calibration", "logs", "plan", "spend", "round", "write", "pr"},
        approver="test",
        audit_path=tmp_path / "a.jsonl",
    )
    run_calibration_cli(repo, approve=True, approver="test", changes=[])
    audit_out = tmp_path / "audit"
    audited = audit(
        repo,
        out_dir=audit_out,
        config_path=repo / "model-selector.yaml",
        offline=True,
        logs=[repo / "logs" / "production.jsonl"],
    )
    assert audited["status"] == "ok"
    loaded_tasks, cases = load_eval_files(audit_out / "evals")
    assert sum(len(rows) for rows in cases.values()) > 20
    loop_out = tmp_path / "loop"
    looped = run_loop(
        repo / "design.md",
        out_dir=loop_out,
        config_path=repo / "model-selector.yaml",
        offline=True,
        evals_dir=audit_out / "evals",
        approve_plan=True,
    )
    assert looped["status"] in {"complete", "awaiting_round_review", "stopped"}
    plan_doc = yaml.safe_load((loop_out / "selection-plan.yaml").read_text(encoding="utf-8"))
    types = {step.get("task_id"): step.get("task_type") for step in plan_doc.get("steps") or []}
    audit_types = {task.id: task.task_type for task in loaded_tasks}
    shared = set(types) & set(audit_types)
    # Hyphen and underscore ids still name the same step.
    if not shared:
        shared = {key for key in types if any(same_step(key, other) for other in audit_types)}
    assert shared
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "remote", "add", "origin", "https://origin.cursor.com/example/app.git"], cwd=repo, check=True, capture_output=True)
    written = apply(Path(audited["decisions"]), out_dir=tmp_path / "apply-pr", repo=repo, open_pr=True)
    assert written.get("merged") is False
    flow = run_flow(
        design_path=None,
        example_dir=repo,
        out_dir=tmp_path / "flow",
        config_path=repo / "model-selector.yaml",
        offline=True,
        budget=2.0,
        logs=[repo / "logs" / "production.jsonl"],
        repo=repo,
        open_pr=False,
    )
    assert flow["status"] == "complete"
    assert main(["apply", str(audited["decisions"]), "--out", str(tmp_path / "cli-apply"), "--repo", str(repo)]) in {0, 1, 2}
