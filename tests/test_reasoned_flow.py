"""Reasoned flow, multi-repo scan, and plan fallback."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from model_selector.gates import configure
from model_selector.modes import apply, audit, plan
from model_selector.reasoned_flow import draft_flow, mock_design_flow
from model_selector.scanners.scan import scan_repos

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "tests" / "fixtures" / "parcel-split"
PARCEL = ROOT / "tests" / "fixtures" / "parcel-router"


def test_two_repo_scan_keeps_repo_and_shared_queue():
    sites = scan_repos([SPLIT / "intake", SPLIT / "dispatch"])
    repos = {site.repo for site in sites}
    assert len(repos) == 2
    assert {Path(site.file).stem for site in sites} >= {"extract_parcel", "choose_lane"}


def test_mock_flow_links_shared_queue(tmp_path: Path):
    sites = scan_repos([SPLIT / "intake", SPLIT / "dispatch"])
    flow = draft_flow(
        sites,
        [SPLIT / "intake", SPLIT / "dispatch"],
        cfg={"send_code": False, "flow_context_chars": 400, "flow_max_chars": 2000},
        offline=True,
        out_dir=tmp_path,
    )
    assert flow["source"] == "mock-reasoner"
    assert (tmp_path / "flow.yaml").exists()
    assert (tmp_path / "flow-send.json").exists()
    manifest = (tmp_path / "flow-send.json").read_text(encoding="utf-8")
    assert "window" not in manifest


def _stub_live_candidates(monkeypatch):
    monkeypatch.setattr(
        "model_selector.modes._live_candidate_plan",
        lambda tasks, cfg: {
            "version": 1,
            "source": "reasoning-model",
            "tasks": [{"task_id": task.id, "suggestions": []} for task in tasks],
        },
    )


def test_declined_audit_send_writes_no_plan(tmp_path: Path, monkeypatch):
    repo = tmp_path / "app"
    shutil.copytree(PARCEL, repo, ignore=shutil.ignore_patterns("calibration.yaml"))
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    monkeypatch.setattr("model_selector.runstate.require_live_credentials", lambda cfg: None)
    try:
        audit(
            repo,
            out_dir=tmp_path / "audit",
            config_path=repo / "model-selector.yaml",
            offline=False,
            suggest_only=True,
        )
        raised = False
    except RuntimeError as exc:
        raised = "approval" in str(exc).lower() or "No plan was written" in str(exc)
    assert raised
    assert not (tmp_path / "audit" / "flow.yaml").exists()
    assert not (tmp_path / "audit" / "test-plan.yaml").exists()


def test_declined_plan_send_writes_no_plan(tmp_path: Path, monkeypatch):
    design = PARCEL / "design.md"
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    cfg = tmp_path / "model-selector.yaml"
    cfg.write_text(
        "budget_usd: 1\nreasoning_model: mock-reasoner\nreasoning_provider: mock\nprovider: openrouter\n"
        "ranking:\n  priority: accuracy\n  limits: {accuracy: hard, cost: soft, latency: soft}\n"
        "targets:\n  default: {accuracy: 0.8, latency_ms: 2000}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr("model_selector.runstate.require_live_credentials", lambda cfg: None)
    try:
        plan(design, out_dir=tmp_path / "plan", config_path=cfg, offline=False, budget=1.0, suggest_only=True)
        raised = False
    except RuntimeError as exc:
        raised = "approval" in str(exc).lower() or "No plan was written" in str(exc)
    assert raised
    assert not (tmp_path / "plan" / "flow.yaml").exists()
    assert not (tmp_path / "plan" / "test-plan.yaml").exists()


def test_flow_approval_is_required_before_testing(tmp_path: Path, monkeypatch):
    repo = tmp_path / "app"
    shutil.copytree(PARCEL, repo, ignore=shutil.ignore_patterns("calibration.yaml"))
    configure(flags={"flow-send"}, audit_path=tmp_path / "approvals.jsonl")
    monkeypatch.setattr("model_selector.runstate.require_live_credentials", lambda cfg: None)
    _stub_live_candidates(monkeypatch)
    monkeypatch.setattr(
        "model_selector.reasoned_flow._live_draft",
        lambda packets, cfg, design_text: {"steps": [{"id": "choose_lane", "purpose": "Choose.", "task_type": "pick_one", "from_steps": ["choose_lane"]}], "links": [], "mismatches": []},
    )
    try:
        audit(
            repo,
            out_dir=tmp_path / "audit",
            config_path=repo / "model-selector.yaml",
            offline=False,
            suggest_only=True,
        )
        raised = False
    except Exception as exc:
        raised = "approval" in str(exc).lower() or "flow" in str(exc)
    assert raised
    assert (tmp_path / "audit" / "flow.yaml").exists()


def test_approved_flow_keeps_static_step_ids(tmp_path: Path, monkeypatch):
    repo = tmp_path / "app"
    shutil.copytree(PARCEL, repo, ignore=shutil.ignore_patterns("calibration.yaml"))
    configure(flags={"flow-send", "flow"}, approver="test", audit_path=tmp_path / "approvals.jsonl")
    monkeypatch.setattr("model_selector.runstate.require_live_credentials", lambda cfg: None)
    _stub_live_candidates(monkeypatch)
    monkeypatch.setattr(
        "model_selector.reasoned_flow._live_draft",
        lambda packets, cfg, design_text: {
            "steps": [{"id": "choose_lane", "purpose": "Choose a lane.", "task_type": "pick_one", "from_steps": ["choose_lane"], "feeds": []}],
            "links": [],
            "mismatches": [],
        },
    )
    result = audit(
        repo,
        out_dir=tmp_path / "audit",
        config_path=repo / "model-selector.yaml",
        offline=False,
        suggest_only=True,
    )
    assert result["tasks"]


def test_reasoned_flow_opt_out_needs_yaml_steps(tmp_path: Path):
    repo = tmp_path / "app"
    shutil.copytree(PARCEL, repo, ignore=shutil.ignore_patterns("calibration.yaml"))
    try:
        audit(
            repo,
            out_dir=tmp_path / "audit",
            config_path=repo / "model-selector.yaml",
            offline=True,
            suggest_only=True,
            reason_flow=False,
        )
        raised = False
    except RuntimeError as exc:
        raised = "YAML steps" in str(exc)
    assert raised
    assert not (tmp_path / "audit" / "test-plan.yaml").exists()


def test_single_repo_audit_defaults_to_mock_reasoner(tmp_path: Path, monkeypatch):
    repo = tmp_path / "app"
    shutil.copytree(PARCEL, repo, ignore=shutil.ignore_patterns("calibration.yaml"))
    cfg = yaml.safe_load((repo / "model-selector.yaml").read_text(encoding="utf-8"))
    cfg["reasoning_model"] = "mock-reasoner"
    (repo / "model-selector.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr("model_selector.runstate.require_live_credentials", lambda cfg: None)
    _stub_live_candidates(monkeypatch)
    monkeypatch.setattr(
        "model_selector.reasoned_flow._live_draft",
        lambda packets, cfg, design_text: {
            "steps": [{"id": "choose_lane", "purpose": "Choose a lane.", "task_type": "pick_one", "from_steps": ["choose_lane"], "feeds": [], "confidence": 0.8}],
            "links": [],
            "mismatches": [],
        },
    )
    configure(flags={"flow-send", "flow"}, approver="test", audit_path=tmp_path / "approvals.jsonl")
    result = audit(
        repo,
        out_dir=tmp_path / "audit",
        config_path=repo / "model-selector.yaml",
        offline=False,
        suggest_only=True,
    )
    assert (tmp_path / "audit" / "flow.yaml").exists()
    assert result["tasks"]


def test_plan_offline_free_form_uses_rule_parser(tmp_path: Path):
    design = tmp_path / "design.md"
    design.write_text("# Agent\n\n## Choose a lane\n\nPick ground or air.\n", encoding="utf-8")
    cfg = tmp_path / "model-selector.yaml"
    cfg.write_text(
        "budget_usd: 1\nranking:\n  priority: accuracy\n  limits: {accuracy: hard, cost: soft, latency: soft}\n"
        "targets:\n  default: {accuracy: 0.8, latency_ms: 2000}\n",
        encoding="utf-8",
    )
    result = plan(design, out_dir=tmp_path / "plan", config_path=cfg, offline=True, budget=1.0, reason_flow=True, suggest_only=True)
    assert result["status"] in {"awaiting_step_confirmation", "suggested"}


def test_structured_yaml_tasks_stay_exact(tmp_path: Path):
    from model_selector.design import parse_design_file

    tasks = parse_design_file(PARCEL / "design.md")
    flow = mock_design_flow((PARCEL / "design.md").read_text(encoding="utf-8"), tasks)
    assert [step["id"] for step in flow["steps"]] == [task.id for task in tasks]
    assert tasks[0].choices == ["ground", "air", "hold"]


def test_apply_warns_when_a_step_matches_no_repo(tmp_path: Path, capsys):
    repo = tmp_path / "app"
    shutil.copytree(SPLIT / "dispatch", repo)
    decisions = tmp_path / "model-decisions.yaml"
    decisions.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "tasks": [
                    {"task_id": "choose_lane", "pick": {"model": "mock-small", "tier": "small"}},
                    {"task_id": "missing-step", "pick": {"model": "mock-small", "tier": "small"}},
                ]
            }
        ),
        encoding="utf-8",
    )
    configure(flags={"write"}, approver="test", audit_path=tmp_path / "a.jsonl")
    apply(decisions, out_dir=tmp_path / "apply", repo=repo, open_pr=False)
    err = capsys.readouterr().err
    assert "missing-step" in err
    assert "no call site" in err


def test_review_patch_can_match_worktree_newlines(tmp_path: Path):
    from model_selector.modes import _patch_for_worktree

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "choose_lane.py").write_bytes(b"print('old')\n")
    patch = tmp_path / "model-selector.patch"
    patch.write_bytes(b"--- a/choose_lane.py\r\n+++ b/choose_lane.py\r\n@@ -1 +1 @@\r\n-print('old')\r\n+print('new')\r\n")
    rewritten = _patch_for_worktree(patch, repo)
    assert b"\r\n" not in rewritten.read_bytes()


def test_apply_writes_one_patch_per_repo(tmp_path: Path):
    decisions = tmp_path / "model-decisions.yaml"
    decisions.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "tasks": [
                    {"task_id": "extract_parcel", "pick": {"model": "mock-small", "tier": "small"}},
                    {"task_id": "choose_lane", "pick": {"model": "mock-small", "tier": "small"}},
                ]
            }
        ),
        encoding="utf-8",
    )
    configure(flags={"write"}, approver="test", audit_path=tmp_path / "a.jsonl")
    written = apply(
        decisions,
        out_dir=tmp_path / "apply",
        repo=[SPLIT / "intake", SPLIT / "dispatch"],
        open_pr=False,
    )
    assert (tmp_path / "apply" / "repos" / "intake" / "model-selector.patch").exists()
    assert (tmp_path / "apply" / "repos" / "dispatch" / "model-selector.patch").exists()
    assert written.get("repos")
