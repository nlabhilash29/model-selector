import subprocess
import sys
from pathlib import Path

import pytest

from model_selector.gates import ApprovalRequired, configure, require
from model_selector.modes import apply, audit, watch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "acme-itsm"


def test_cli_exits_when_stdin_stays_open(tmp_path: Path):
    """An open stdin pipe must not leave the CLI waiting for a prompt."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "model_selector.cli", "plan", str(EXAMPLE / "design.md"), "--offline", "--out", str(tmp_path / "out")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise AssertionError("CLI waited on stdin instead of exiting")
    assert proc.returncode != 0
    assert stdout is not None and stderr is not None


def test_gate_blocks_without_explicit_approval(tmp_path: Path):
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    with pytest.raises(ApprovalRequired):
        require("logs", {"sources": ["files"], "record_count_estimate": 2})
    text = (tmp_path / "approvals.jsonl").read_text(encoding="utf-8")
    assert "blocked" in text
    assert "jordan" not in text


def test_gate_records_approver(tmp_path: Path):
    configure(flags={"spend"}, approver="alex", audit_path=tmp_path / "approvals.jsonl")
    require("spend", {"estimated_usd": 0.2, "cap_usd": 2.0})
    text = (tmp_path / "approvals.jsonl").read_text(encoding="utf-8")
    assert "alex" in text
    assert "approved" in text


def test_approvals_file_rejects_bare_true(tmp_path: Path):
    path = tmp_path / "approvals.yaml"
    path.write_text("gates:\n  logs: true\n", encoding="utf-8")
    configure(approvals_file=path, audit_path=tmp_path / "approvals.jsonl")
    with pytest.raises(ApprovalRequired):
        require("logs", {"sources": ["files"]})


def test_dry_run_does_not_pull_logs(tmp_path: Path):
    configure(dry_run=True, audit_path=tmp_path / "approvals.jsonl")
    from model_selector.gates import DryRunComplete

    with pytest.raises(DryRunComplete):
        audit(
            EXAMPLE / "sample-repo",
            out_dir=tmp_path / "audit",
            config_path=EXAMPLE / "model-selector.yaml",
            offline=True,
            logs=[EXAMPLE / "logs" / "requests.jsonl"],
        )


def test_apply_requires_write_gate(tmp_path: Path):
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    decisions = EXAMPLE / "sample-report" / "plan" / "model-decisions.yaml"
    with pytest.raises(ApprovalRequired):
        apply(decisions, out_dir=tmp_path / "adapters")


def test_watch_requires_watch_gate(tmp_path: Path):
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    with pytest.raises(ApprovalRequired):
        watch(
            EXAMPLE / "sample-report" / "plan" / "evals",
            EXAMPLE / "sample-report" / "plan" / "model-decisions.yaml",
            out_dir=tmp_path / "watch",
            offline=True,
        )
