"""Offline end-to-end path on a wrapped help-desk fixture."""

from __future__ import annotations

import json
from pathlib import Path

from model_selector.cli import main
from model_selector.datasources.files import JsonlSource
from model_selector.gates import configure
from model_selector.modes import apply, audit, plan
from model_selector.privacy import safe_error
from model_selector.runtime.flow_gates import run_calibration_cli
from model_selector.scanners.scan import scan_repo

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "acme-helpdesk-agent"
CONFIG = FIXTURE / "model-selector.yaml"


def test_scanner_finds_all_wrapped_call_sites():
    sites = scan_repo(FIXTURE)
    steps = {site.step for site in sites}
    assert len(sites) == 16
    assert "classify" in steps
    assert all(site.model for site in sites)
    assert all(site.prompt_file for site in sites)


def test_nested_logs_split_by_step():
    rows = JsonlSource().fetch(
        path=FIXTURE / "logs" / "production.jsonl",
        mapping={"steps_field": "steps", "step_field": "step", "input_field": "input", "expected_field": "output"},
    )
    assert len(rows) > 3
    assert {row["task_id"] for row in rows} >= {"classify"}


def test_safe_error_keeps_helpdesk_paths():
    message = safe_error(RuntimeError("/tmp/acme-helpdesk-agent has neither plugin.py nor pipeline.yaml"))
    assert "helpdesk" in message
    assert "withheld" not in message


def test_five_minute_plan_keeps_ranking(tmp_path: Path):
    result = plan(
        ROOT / "examples" / "support-ticket-bot" / "design.md",
        out_dir=tmp_path / "plan",
        config_path=ROOT / "examples" / "support-ticket-bot" / "model-selector.yaml",
        offline=True,
    )
    assert result["status"] == "ok"
    report = (tmp_path / "plan" / "report.md").read_text(encoding="utf-8")
    assert "Chosen priority:" in report


def test_architecture_headings_are_not_invented_as_steps(tmp_path: Path):
    result = plan(
        FIXTURE / "docs" / "architecture.md",
        out_dir=tmp_path / "arch",
        config_path=CONFIG,
        offline=True,
    )
    assert result["status"] == "awaiting_step_confirmation"
    assert "runtime" in [h.lower() for h in result["headings"]]


def test_fixture_offline_audit_calibrate_plan_loop_apply(tmp_path: Path):
    import shutil

    repo = tmp_path / "app"
    shutil.copytree(FIXTURE, repo)
    configure(
        flags={"calibration", "logs", "plan", "spend", "send", "judge", "write"},
        approver="test",
        audit_path=tmp_path / "approvals.jsonl",
    )
    out = tmp_path / "audit"
    result = audit(
        repo,
        out_dir=out,
        config_path=repo / "model-selector.yaml",
        offline=True,
        logs=[repo / "logs" / "production.jsonl"],
    )
    assert result["status"] == "ok"
    assert len(result["call_sites"]) == 16
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "Chosen priority:" in report

    cal = run_calibration_cli(repo, approve=True, approver="test", changes=[])
    assert cal["status"] == "approved"
    assert (repo / "pipeline.yaml").exists()

    applied = apply(out / "model-decisions.yaml", out_dir=tmp_path / "apply", repo=repo, open_pr=False)
    assert applied
