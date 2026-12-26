"""Ordered developer gates are recorded and do not auto-advance or auto-merge."""

from pathlib import Path

import pytest

from model_selector.gates import GATES, ApprovalRequired, configure, require
from model_selector.runtime.flow_gates import ORDER, record_repo_approval, run_flow
from model_selector.runtime.plugin import set_allow_plugin

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "acme-service-desk"


def test_gate_order_matches_owner_flow():
    assert ORDER == ("calibration", "logs", "plan", "spend", "round", "pr")
    for gate in ORDER:
        assert gate in GATES


def test_repo_approval_record_omits_raw_text(tmp_path: Path):
    path = record_repo_approval(tmp_path, "logs", approver="alex", summary={"files": 1, "scrubbed": True, "input": "SECRET"})
    text = path.read_text(encoding="utf-8")
    assert "alex" in text
    assert "SECRET" not in text
    assert "scrubbed" in text


def test_flow_stops_without_calibration_approval(tmp_path: Path):
    configure(flags=set(), audit_path=tmp_path / "a.jsonl")
    set_allow_plugin(True)
    with pytest.raises(ApprovalRequired):
        run_flow(
            design_path=EXAMPLE / "design.md",
            example_dir=EXAMPLE,
            out_dir=tmp_path / "out",
            config_path=None,
            offline=True,
            budget=5.0,
            logs=[],
            repo=None,
            open_pr=False,
        )


def test_spend_gate_still_requires_approval(tmp_path: Path):
    configure(flags={"calibration", "plan"}, audit_path=tmp_path / "a.jsonl")
    with pytest.raises(ApprovalRequired):
        require("spend", {"estimated_usd": 0.2, "cap_usd": 1.0})
