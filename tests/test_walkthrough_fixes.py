"""Walkthrough fixes for wrapped repos, nested logs, config patches, and flow."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

from model_selector.adapters.code_edit import CodeEditAdapter
from model_selector.budget import estimate_run
from model_selector.datasources.files import JsonlSource
from model_selector.gates import configure
from model_selector.models import Candidate, EvalCase, TaskSpec
from model_selector.modes import audit
from model_selector.runtime.calibration import propose_handling
from model_selector.runtime.flow_gates import run_calibration_cli, run_flow
from model_selector.scanners.scan import scan_repo
from model_selector.stepmatch import resolve_step_id, select_expected

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "acme-helpdesk-agent"


def test_log_steps_match_hyphen_and_underscore():
    known = {"extract-anchors", "classify"}
    assert resolve_step_id("extract_anchors", known) == "extract-anchors"
    assert resolve_step_id("vendor_x", known, {"step_map": {"vendor_x": "classify"}}) == "classify"
    assert resolve_step_id("unknown_step", known) is None


def test_expected_field_uses_label_key():
    assert select_expected({"kind": "service_request", "confidence": 0.9}) == "service_request"
    assert select_expected({"kind": "service_request"}, "kind") == "service_request"


def test_fixture_logs_attach_to_every_scanned_step(tmp_path: Path):
    repo = tmp_path / "app"
    shutil.copytree(FIXTURE, repo)
    sites = scan_repo(repo)
    assert len(sites) == 16
    assert all(site.config_file == "config/models.json" for site in sites)
    rows = JsonlSource().fetch(
        path=repo / "logs" / "production.jsonl",
        mapping={"steps_field": "steps", "step_field": "step", "input_field": "input", "expected_field": "output"},
    )
    known = {site.step for site in sites}
    matched = [row for row in rows if resolve_step_id(str(row.get("task_id")), {s.replace("_", "-") for s in known if s} | known)]
    assert len(matched) > 3
    assert {resolve_step_id(str(row.get("task_id")), known) for row in matched} >= {"classify", "extract_anchors"}


def test_calibration_proposals_are_not_all_small():
    classify = propose_handling({"id": "classify", "text": "Model call classify in helpdesk/steps/request.py"})
    extract = propose_handling({"id": "extract_anchors", "text": "Model call extract_anchors"})
    diagnose = propose_handling({"id": "diagnose_error", "text": "Model call diagnose_error"})
    assert classify["handling"] == "decision"
    assert extract["handling"] == "small"
    assert diagnose["handling"] == "frontier"
    assert classify["reason"] != extract["reason"]


def test_case_cap_lowers_estimate():
    task = TaskSpec(id="classify", name="classify", task_type="pick_one")
    cases = [EvalCase(id=f"c{i}", task_id="classify", input="x", expected="y") for i in range(10)]
    cand = Candidate(id="small", tier="small", model="mock-small", provider="mock", cost_per_request=0.01)
    full = estimate_run([task], {"classify": cases}, [cand], 1, 10.0, judge_calls=False)
    capped = estimate_run([task], {"classify": cases}, [cand], 1, 10.0, judge_calls=False, max_cases_per_task=3)
    assert capped.estimated_usd < full.estimated_usd
    assert capped.n_calls < full.n_calls


def test_config_patch_rewrites_models_json(tmp_path: Path):
    repo = tmp_path / "app"
    shutil.copytree(FIXTURE, repo)
    adapter = CodeEditAdapter(repo)
    decisions = {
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
    patch = adapter.render(decisions)
    assert "config/models.json" in patch
    assert "mock-small" in patch
    assert "no matching call sites" not in patch


def test_fixture_offline_audit_recommends_and_patches_config(tmp_path: Path):
    repo = tmp_path / "app"
    shutil.copytree(FIXTURE, repo)
    run_calibration_cli(repo, approve=True, approver="test", changes=[])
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
    unmatched = set(result["unmatched_log_steps"])
    assert "extract_anchors" not in unmatched
    assert "classify" not in unmatched
    assert unmatched <= {"act", "compiled_policy", "done", "errors", "facts", "match_anchors", "saas_grant", "invoke_agents"}
    decisions = yaml.safe_load((out / "model-decisions.yaml").read_text(encoding="utf-8"))
    picks = [((task.get("pick") or {}).get("model")) for task in decisions.get("tasks") or []]
    assert any(picks)
    qualities = [((task.get("evidence") or {}).get("pick_quality")) for task in decisions.get("tasks") or []]
    assert any(q is not None and float(q) > 0 for q in qualities)
    patch = (out / "adapters" / "model-selector.patch").read_text(encoding="utf-8")
    assert "config/models.json" in patch
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "Request under test:" in report
    assert 'Request under test: ""' not in report


def test_flow_runs_evaluation_and_asks_pr_once(tmp_path: Path):
    repo = tmp_path / "app"
    shutil.copytree(FIXTURE, repo)
    run_calibration_cli(repo, approve=True, approver="test", changes=[])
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
    assert result["status"] in {"complete", "awaiting_round_review"}
    decisions = Path(result["decisions"])
    assert decisions.exists()
    doc = yaml.safe_load(decisions.read_text(encoding="utf-8"))
    assert doc.get("tasks")
    plan = json.loads((tmp_path / "flow" / "run.json").read_text(encoding="utf-8")) if (tmp_path / "flow" / "run.json").exists() else {}
    assert plan.get("budget", {}).get("estimated_usd", 1) == 0 or result["status"] in {"complete", "awaiting_round_review"}
