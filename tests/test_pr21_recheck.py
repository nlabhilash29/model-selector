"""Regressions for ranking mocks, resume, prompts, plan cases, and messy logs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

from model_selector.config import load_config
from model_selector.datasources.files import JsonlSource
from model_selector.gates import configure
from model_selector.loop import run_loop
from model_selector.models import Candidate, EvalCase, TaskSpec
from model_selector.modes import audit, plan
from model_selector.providers.mock import MockProvider, _gold_from_input
from model_selector.runtime.flow_gates import run_calibration_cli
from model_selector.runstate import pick_expected as select_expected
from model_selector.targets import ensure_run_settings
from model_selector.workspace import write_eval_files

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "acme-helpdesk-agent"


def test_rank_mock_reads_a_json_list_and_ranked_shape():
    task = TaskSpec(id="rerank", name="rerank", task_type="rank")
    gold = _gold_from_input(
        task,
        {
            "message": "install the app",
            "options": json.dumps([{"id": "install_app"}, {"id": "reset_mfa"}]),
        },
    )
    assert gold["ranked"]
    assert gold["ranking"]
    assert gold["ranked"][0]["id"] in {"install_app", "reset_mfa"}


def test_knowledge_answer_uses_article_flag_and_reply_shape():
    task = TaskSpec(id="knowledge", name="knowledge", task_type="yes_no")
    gold = _gold_from_input(task, {"message": "help"})
    assert gold["answer"] in {"yes", "no"}
    assert select_expected({"answered": True, "reply": "Reset the password from the portal."}) == "Reset the password from the portal."
    assert select_expected({"answered": False, "reply": ""}) is False


def test_root_cause_typing_stays_diagnosis_when_design_says_so():
    from model_selector.taskshape import refine_task

    task = TaskSpec(id="root-cause", name="root-cause", task_type="diagnosis")
    refine_task(task, [EvalCase(id="c1", task_id="root-cause", input="vpn", expected="Home path is landing on a degraded VPN gateway.")])
    assert task.task_type == "diagnosis"


def test_loop_resume_keeps_evals_and_saved_settings(tmp_path: Path):
    out = tmp_path / "loop"
    out.mkdir()
    tasks = [
        TaskSpec(id="classify", name="classify", task_type="pick_one", quality_bar=0.8, latency_budget_ms=2000),
        TaskSpec(id="extract_anchors", name="extract_anchors", task_type="extraction", quality_bar=0.8, latency_budget_ms=2000),
    ]
    write_eval_files(
        out / "evals",
        tasks,
        {
            "classify": [EvalCase(id="c1", task_id="classify", input="access", expected="service_request")],
            "extract_anchors": [EvalCase(id="e1", task_id="extract_anchors", input="access", expected={"person": "me", "app": "figma"})],
        },
    )
    before = (out / "evals" / "classify.jsonl").read_text(encoding="utf-8")
    (out / "loop-state.json").write_text(json.dumps({"status": "awaiting_round_review", "round": 1, "spent_usd": 0, "design": str(FIXTURE / "design.md")}), encoding="utf-8")
    (out / "selection-plan.yaml").write_text(
        yaml.safe_dump(
            {
                "approved": True,
                "max_rounds": 2,
                "loop_budget_usd": 2.0,
                "targets": {"default": {"accuracy": 0.8, "latency_ms": 2000}, "steps": {}},
                "ranking": {"priority": "accuracy", "limits": {"accuracy": "hard", "cost": "hard", "latency": "soft"}},
                "steps": [
                    {"task_id": "classify", "task_type": "pick_one", "accuracy_target": 0.8, "max_latency_ms": 2000, "status": "missed", "candidates": []},
                    {"task_id": "extract_anchors", "task_type": "extraction", "accuracy_target": 0.8, "max_latency_ms": 2000, "status": "missed", "candidates": []},
                ],
            }
        ),
        encoding="utf-8",
    )
    (out / "next-round.yaml").write_text(yaml.safe_dump({"steps": []}), encoding="utf-8")
    configure(flags={"round", "plan"}, approver="test", audit_path=tmp_path / "a.jsonl")
    result = run_loop(
        None,
        out_dir=out,
        config_path=FIXTURE / "model-selector.yaml",
        offline=True,
        continue_loop=True,
        next_round_path=out / "next-round.yaml",
        approve_round=True,
    )
    assert result["status"] in {"complete", "awaiting_round_review", "stopped"}
    assert (out / "evals" / "classify.jsonl").read_text(encoding="utf-8") == before
    manifest = json.loads((out / "evals" / "manifest.json").read_text(encoding="utf-8"))
    assert {row["id"] for row in manifest["tasks"]} == {"classify", "extract_anchors"}


def test_setup_prompts_are_asked_once(monkeypatch):
    answers = iter(["", "y"])
    prompts = []

    def fake_input(prompt: str) -> str:
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", fake_input)
    cfg = {
        "budget_usd": 2.0,
        "targets": {"default": {"accuracy": 0.8, "latency_ms": 2000}, "steps": {}},
    }
    ensure_run_settings(cfg, interactive=True)
    ensure_run_settings(cfg, tasks=[TaskSpec(id="classify", name="classify", task_type="pick_one")], interactive=True)
    assert sum(1 for item in prompts if item.startswith("Optional production cost limit")) == 1
    assert sum(1 for item in prompts if item.startswith("Use the same accuracy")) == 1


def test_plan_reports_steps_without_cases(tmp_path: Path, capsys):
    repo = tmp_path / "app"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns("pipeline.yaml", "calibration.yaml", "approvals.yaml"))
    run_calibration_cli(repo, approve=True, approver="test", changes=[])
    configure(flags={"plan"}, approver="test", audit_path=tmp_path / "a.jsonl")
    plan(repo / "design.md", out_dir=tmp_path / "plan", config_path=repo / "model-selector.yaml", offline=True)
    err = capsys.readouterr().err
    assert "Steps with no cases:" in err
    assert "does not read logs" in err


def test_malformed_jsonl_names_file_and_line(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"input": "ok", "output": "yes"}\n{nope\n', encoding="utf-8")
    try:
        JsonlSource().fetch(path=path)
        assert False
    except RuntimeError as exc:
        assert "bad.jsonl" in str(exc)
        assert "line 2" in str(exc)


def test_missing_config_says_file_is_missing(tmp_path: Path):
    missing = tmp_path / "nope.yaml"
    try:
        load_config(missing, offline=True)
        assert False
    except FileNotFoundError as exc:
        assert "missing" in str(exc).lower()
        assert "nope.yaml" in str(exc)


def test_missing_output_and_steps_are_warned(tmp_path: Path, capsys):
    path = tmp_path / "partial.jsonl"
    path.write_text(
        json.dumps({"text": "hello", "steps": "nope"}) + "\n" + json.dumps({"step": "classify", "input": "hello"}) + "\n",
        encoding="utf-8",
    )
    JsonlSource().fetch(path=path, mapping={"steps_field": "steps"})
    err = capsys.readouterr().err
    assert "steps list" in err
    assert "missing an output" in err


def test_empty_log_file_fails_clearly(tmp_path: Path):
    repo = tmp_path / "app"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns("pipeline.yaml", "calibration.yaml", "approvals.yaml"))
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    configure(flags={"logs"}, approver="test", audit_path=tmp_path / "a.jsonl")
    try:
        audit(repo, out_dir=tmp_path / "audit", config_path=repo / "model-selector.yaml", offline=True, logs=[empty])
        assert False
    except RuntimeError as exc:
        assert "empty" in str(exc).lower()
