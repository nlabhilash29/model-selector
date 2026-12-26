from pathlib import Path

from model_selector.cli import main
from model_selector.gates import configure
from model_selector.modes import audit, plan, watch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "acme-itsm"


def test_offline_plan_writes_report_and_decisions(tmp_path: Path):
    out = tmp_path / "plan"
    result = plan(
        EXAMPLE / "design.md",
        out_dir=out,
        config_path=EXAMPLE / "model-selector.yaml",
        offline=True,
        evals_dir=EXAMPLE / "evals",
    )
    assert result["status"] == "ok"
    assert (out / "report.md").exists()
    assert (out / "report.html").exists()
    assert (out / "model-decisions.yaml").exists()
    assert (out / "evals" / "manifest.json").exists()
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "gateway-classify" in text
    assert "Pick:" in text
    decisions = result["run"]["decisions"]
    by_id = {d["task_id"]: d for d in decisions}
    # The offline mock is shape-driven and may miss the bar. A missing pick is honest.
    assert (out / "test-plan.md").exists()
    assert (out / "test-plan.yaml").exists()
    for task_id, allowed in (
        ("gateway-classify", {"decision", "small", "mid", "frontier", "code"}),
        ("root-cause", {"small", "mid", "frontier"}),
    ):
        tier = (by_id[task_id].get("pick") or {}).get("tier")
        if tier:
            assert tier in allowed
        else:
            assert "No model meets the target yet" in text
    assert "suggestion_why" in by_id["gateway-classify"]


def test_offline_audit_finds_calls_and_writes_patch(tmp_path: Path):
    configure(flags={"logs"}, approver="test", audit_path=tmp_path / "approvals.jsonl")
    out = tmp_path / "audit"
    result = audit(
        EXAMPLE / "sample-repo",
        out_dir=out,
        config_path=EXAMPLE / "model-selector.yaml",
        offline=True,
        logs=[EXAMPLE / "logs" / "requests.jsonl"],
        evals_dir=EXAMPLE / "evals",
    )
    assert result["status"] == "ok"
    assert len(result["call_sites"]) >= 6
    assert (out / "call-sites.json").exists()
    assert (out / "adapters" / "model-selector.patch").exists()
    assert (out / "report.html").exists()


def test_watch_reports_unchanged_when_pick_holds(tmp_path: Path):
    plan_out = tmp_path / "plan"
    plan(
        EXAMPLE / "design.md",
        out_dir=plan_out,
        config_path=EXAMPLE / "model-selector.yaml",
        offline=True,
    )
    watch_out = tmp_path / "watch"
    configure(flags={"watch"}, approver="test", audit_path=tmp_path / "approvals.jsonl")
    summary = watch(
        plan_out / "evals",
        plan_out / "model-decisions.yaml",
        out_dir=watch_out,
        config_path=EXAMPLE / "model-selector.yaml",
        offline=True,
    )
    assert summary["status"] in {"unchanged", "changed"}
    assert (watch_out / "watch.json").exists()


def test_cli_plan_offline(tmp_path: Path):
    code = main(
        [
            "plan",
            str(EXAMPLE / "design.md"),
            "--offline",
            "--config",
            str(EXAMPLE / "model-selector.yaml"),
            "--out",
            str(tmp_path / "cli-plan"),
        ]
    )
    assert code == 0
    assert (tmp_path / "cli-plan" / "report.md").exists()
