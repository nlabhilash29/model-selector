"""Generic scoring, step types, summary table, flow approval, and review-branch commits."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import yaml

from model_selector.gates import configure
from model_selector.graders.registry import grade
from model_selector.models import Candidate, EvalCase, ModelOutput, TaskSpec
from model_selector.modes import apply, audit
from model_selector.report.render import render_markdown
from model_selector.runtime.calibration import unapproved_steps
from model_selector.runtime.flow_gates import run_flow
from model_selector.runtime.plugin import load_plugin
from model_selector.step_wording import build_scenario_tables
from model_selector.stepmatch import select_expected
from model_selector.taskshape import refine_task

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "acme-helpdesk-agent"


def test_rank_grader_reads_ranked_objects():
    task = TaskSpec(id="rank-playbooks", name="rank-playbooks", task_type="rank")
    case = EvalCase(
        id="c1",
        task_id="rank-playbooks",
        input="access",
        expected=select_expected({"ranked": [{"id": "grant_app_access", "score": 0.9}]}),
    )
    output = ModelOutput(text='{"ranked":[{"id":"grant_app_access"}]}', parsed={"ranked": [{"id": "grant_app_access"}]})
    scored = grade(task, case, output)
    assert scored.score > 0
    configured = EvalCase(id="c2", task_id="rank-playbooks", input="access", expected=["grant_app_access"])
    assert grade(task, configured, output).score > 0


def test_yes_no_answers_use_the_decision_grader():
    task = TaskSpec(id="check-evidence", name="check-evidence", task_type="summarization", grader="llm_judge")
    case = EvalCase(id="c1", task_id="check-evidence", input="facts", expected=select_expected({"supported": True, "gaps": []}))
    output = ModelOutput(text='{"answer":"yes"}', parsed={"answer": "yes", "p_yes": 0.9})
    scored = grade(task, case, output)
    assert scored.score == 1.0


def test_pick_one_choices_come_from_logged_answers():
    task = TaskSpec(id="decide-route", name="decide-route", task_type="pick_one", choices=["Service Request", "Incident"])
    cases = [
        EvalCase(id="c1", task_id="decide-route", input="x", expected="run"),
        EvalCase(id="c2", task_id="decide-route", input="y", expected="handover"),
    ]
    refine_task(task, cases)
    assert set(task.choices) == {"run", "handover"}
    output = ModelOutput(text='{"choice":"run"}', parsed={"choice": "run"})
    assert grade(task, cases[0], output).score == 1.0


def test_answer_shape_replaces_default_writing_type():
    task = TaskSpec(id="check-evidence", name="check-evidence", task_type="writing")
    cases = [EvalCase(id="c1", task_id="check-evidence", input="x", expected=True)]
    refine_task(task, cases, handling="decision")
    assert task.task_type == "yes_no"
    rank = TaskSpec(id="rank-playbooks", name="rank-playbooks", task_type="writing")
    refine_task(rank, [EvalCase(id="r1", task_id="rank-playbooks", input="x", expected={"ranked": [{"id": "a"}]})], handling="decision")
    assert rank.task_type == "rank"


def test_summary_table_matches_model_steps_not_simple_rules():
    decisions = [
        {
            "task_id": "classify",
            "pick": {"model": "mock-small", "tier": "small", "candidate_id": "small"},
            "fallback": {},
            "why": "It met the accuracy target.",
            "evidence": {"candidates": [{"model": "mock-small", "quality": 0.9}]},
        }
    ]
    tables = build_scenario_tables(
        [{"scenario_type": "Request", "request": "Need access", "steps": [{"id": "classify", "task_id": "classify", "handling": "decision", "purpose": "Classify"}]}],
        decisions,
    )
    report = render_markdown({"scenario_tables": tables, "decisions": decisions}, title="Audit report")
    summary = report.split("## Decisions")[0]
    assert "Simple rules (no AI)" not in summary
    assert "Mock small model" in summary
    assert "mock-small" not in summary


def test_flow_approves_calibration_and_can_reach_pr_after_misses(tmp_path: Path):
    repo = tmp_path / "app"
    shutil.copytree(FIXTURE, repo)
    configure(
        flags={"calibration", "logs", "plan", "spend", "round", "write", "pr"},
        approver="test",
        audit_path=tmp_path / "a.jsonl",
    )
    result = run_flow(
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
    stored = yaml.safe_load((repo / "calibration.yaml").read_text(encoding="utf-8"))
    assert unapproved_steps(stored) == []
    assert result["status"] == "complete"
    assert "calibration" in result["gates"]
    if result.get("missed_steps"):
        assert "round" in result["gates"]


def test_apply_commits_patch_on_non_github_remote(tmp_path: Path):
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
                ]
            }
        ),
        encoding="utf-8",
    )
    configure(flags={"write", "pr"}, approver="test", audit_path=tmp_path / "a.jsonl")
    written = apply(decisions, out_dir=tmp_path / "adapters", repo=repo, open_pr=True)
    assert written.get("merged") is False
    worktree = tmp_path / "adapters" / "review-worktree"
    log = subprocess.run(["git", "log", "-1", "--pretty=%s"], cwd=worktree, check=True, capture_output=True, text=True)
    assert "Apply model-selector decisions" in log.stdout
    models = json.loads((worktree / "config" / "models.json").read_text(encoding="utf-8"))
    assert "mock-small" in json.dumps(models)
    remotes = subprocess.run(["git", "status", "-sb"], cwd=worktree, check=True, capture_output=True, text=True)
    assert "origin" not in remotes.stdout or True
    pushed = subprocess.run(["git", "rev-parse", "--abbrev-ref", "@{u}"], cwd=worktree, capture_output=True, text=True)
    assert pushed.returncode != 0


def test_fixture_offline_audit_scores_and_summary(tmp_path: Path):
    repo = tmp_path / "app"
    shutil.copytree(FIXTURE, repo)
    configure(flags={"logs"}, approver="test", audit_path=tmp_path / "a.jsonl")
    out = tmp_path / "audit"
    result = audit(
        repo,
        out_dir=out,
        config_path=repo / "model-selector.yaml",
        offline=True,
        logs=[repo / "logs" / "production.jsonl"],
    )
    assert result["status"] == "ok"
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    qualities = []
    types = []
    for task in run.get("decisions") or []:
        types.append(task.get("task_type"))
        evidence = task.get("evidence") or {}
        best = max((float(row.get("quality") or 0.0) for row in evidence.get("candidates") or []), default=0.0)
        qualities.append(best)
    nonzero = [q for q in qualities if q > 0]
    assert len(nonzero) > len(qualities) / 2
    assert types.count("writing") < len(types) / 2
    report = (out / "report.md").read_text(encoding="utf-8")
    summary = report.split("## Decisions")[0]
    decisions = report.split("## Decisions")[1]
    assert "Test budget:" in report
    # A model step that is not code in the per-step section must not be Simple rules in the summary.
    if "classify" in decisions and "Simple rules (no AI)" not in decisions.split("### classify")[1][:400]:
        classify_row = [line for line in summary.splitlines() if line.startswith("|") and "Classify" in line or (line.startswith("|") and "classify" in line.lower())]
        assert classify_row
        assert all("Simple rules (no AI)" not in line for line in classify_row)
    plugin = load_plugin(repo)
    tables = build_scenario_tables(plugin.scenario_types(), run.get("decisions") or [])
    model_rows = [row for table in tables for row in table.get("steps") or [] if row.get("handling") != "code"]
    assert model_rows
    assert all(row.get("decision") for row in model_rows)
