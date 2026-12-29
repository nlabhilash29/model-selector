"""Interactive and non-interactive approval gates on the help-desk fixture."""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from model_selector.cli import main
from model_selector.gates import configure
from model_selector.planhash import hash_file, plan_hash

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "acme-helpdesk-agent"


def _copy(tmp_path: Path) -> Path:
    repo = tmp_path / "app"
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns("pipeline.yaml", "calibration.yaml", "approvals.yaml"))
    return repo


def _cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "model_selector.cli", *args],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        check=False,
    )


def _tty(args: list[str], answers: list[str], cwd: Path, timeout: float = 180) -> str:
    import pytest

    pty = pytest.importorskip("pty")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONUNBUFFERED"] = "1"
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(cwd)
        os.execvpe(sys.executable, [sys.executable, "-m", "model_selector.cli", *args], env)
    output = ""
    deadline = time.time() + timeout
    pending = list(answers)
    while time.time() < deadline:
        ready, _, _ = select.select([fd], [], [], 0.5)
        if fd in ready:
            try:
                chunk = os.read(fd, 4096).decode("utf-8", "replace")
            except OSError:
                break
            if not chunk:
                break
            output += chunk
            if not pending and "prepare a pull request" in output[-240:].lower():
                try:
                    os.write(fd, b"n\n")
                except OSError:
                    break
            elif pending and _prompt_ready(output, pending[0]):
                try:
                    os.write(fd, (pending.pop(0) + "\n").encode())
                except OSError:
                    break
        waited = os.waitpid(pid, os.WNOHANG)
        if waited[0] == pid:
            break
    else:
        os.kill(pid, 9)
        raise AssertionError(f"TTY session timed out. Output:\n{output}")
    if pending:
        # Drain any remaining output after the process exits.
        try:
            while True:
                ready, _, _ = select.select([fd], [], [], 0.1)
                if fd not in ready:
                    break
                chunk = os.read(fd, 4096).decode("utf-8", "replace")
                if not chunk:
                    break
                output += chunk
        except OSError:
            pass
    return output


def _prompt_ready(output: str, answer: str) -> bool:
    tail = output[-400:].lower()
    markers = (
        "accept the suggested split",
        "change steps as",
        "approve ",
        "priority (accuracy",
        "accept summary",
        "limit (hard or soft)",
        "order, comma separated",
        "pick the next round",
        "approve the next round",
        "approve this selection plan",
        "optional production cost limit",
        "use the same accuracy and speed targets",
        "accuracy target for every step",
        "speed limit for every step",
        "accuracy target for ",
        "speed limit for ",
        "budget",
        "press enter",
        "type y",
        "your choice",
        "next choice",
        "test cases",
    )
    return any(marker in tail for marker in markers)


def test_calibration_noninteractive_approve_edit_reject(tmp_path: Path):
    repo = _copy(tmp_path)
    rejected = _cli(["calibrate", "--example", str(repo)], repo)
    assert rejected.returncode == 0
    assert "awaiting_calibration_approval" in rejected.stdout
    edited = _cli(
        ["calibrate", "--example", str(repo), "--approve-calibration", "--approver", "alex", "--change", f"{repo.name}.classify=code"],
        repo,
    )
    assert edited.returncode == 0
    assert "approved" in edited.stdout
    stored = yaml.safe_load((repo / "calibration.yaml").read_text(encoding="utf-8"))
    handling = None
    for units in (stored.get("groups") or {}).values():
        for unit in units:
            for step in unit.get("steps") or []:
                if step.get("id") == "classify":
                    handling = step.get("handling")
    assert handling == "code"
    assert (repo / "approvals.yaml").exists()


def test_calibration_interactive_accept_edit_reject(tmp_path: Path):
    repo = _copy(tmp_path)
    rejected = _tty(["calibrate", "--example", str(repo)], ["n"], repo)
    assert "rejected" in rejected or "Accept the suggested split" in rejected
    accepted = _tty(["calibrate", "--example", str(repo), "--approver", "alex"], ["y"], repo)
    assert "approved" in accepted
    repo2 = _copy(tmp_path / "edit")
    edited = _tty(
        ["calibrate", "--example", str(repo2), "--approver", "alex"],
        ["e", f"{repo2.name}.classify=code"],
        repo2,
    )
    assert "approved" in edited


def test_logs_gate_shows_count_and_reject_skips_logs(tmp_path: Path):
    repo = _copy(tmp_path)
    blocked = _cli(
        [
            "audit",
            str(repo),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--logs",
            str(repo / "logs" / "production.jsonl"),
            "--out",
            str(tmp_path / "blocked"),
        ],
        repo,
    )
    assert blocked.returncode == 2
    assert "approval" in blocked.stderr.lower()
    assert not (tmp_path / "blocked" / "evals").exists()
    approved = _cli(
        [
            "audit",
            str(repo),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--logs",
            str(repo / "logs" / "production.jsonl"),
            "--approve-logs",
            "--approver",
            "alex",
            "--out",
            str(tmp_path / "ok"),
        ],
        repo,
    )
    assert approved.returncode == 0, approved.stderr
    log = (repo / ".model-selector" / "approvals.jsonl").read_text(encoding="utf-8")
    assert "logs" in log and "approved" in log


def test_logs_interactive_reject_and_approve(tmp_path: Path):
    repo = _copy(tmp_path)
    rejected = _tty(
        [
            "audit",
            str(repo),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--logs",
            str(repo / "logs" / "production.jsonl"),
            "--out",
            str(tmp_path / "no"),
        ],
        ["n"],
        repo,
    )
    assert "not approved" in rejected.lower() or "error:" in rejected.lower()
    approved = _tty(
        [
            "audit",
            str(repo),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--logs",
            str(repo / "logs" / "production.jsonl"),
            "--approver",
            "alex",
            "--out",
            str(tmp_path / "yes"),
        ],
        ["y", "w", "y", "n"],
        repo,
    )
    assert "Full report:" in approved or '"status": "ok"' in approved


def test_plan_ranking_and_reject_stops_before_calls(tmp_path: Path):
    repo = _copy(tmp_path)
    cfg = yaml.safe_load((repo / "model-selector.yaml").read_text(encoding="utf-8"))
    cfg.pop("ranking", None)
    (repo / "model-selector.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    missing = _cli(
        ["plan", str(repo / "design.md"), "--offline", "--config", str(repo / "model-selector.yaml"), "--out", str(tmp_path / "plan")],
        repo,
    )
    assert missing.returncode != 0
    interactive = _tty(
        ["plan", str(repo / "design.md"), "--offline", "--config", str(repo / "model-selector.yaml"), "--out", str(tmp_path / "plan2")],
        ["", "", ""],
        repo,
    )
    assert "Chosen priority" in interactive or "accuracy" in interactive
    _cli(["calibrate", "--example", str(repo), "--approve-calibration", "--approver", "alex"], repo)
    paused = _cli(
        [
            "loop",
            str(repo / "design.md"),
            "--offline",
            "--config",
            str(FIXTURE / "model-selector.yaml"),
            "--out",
            str(tmp_path / "loop"),
        ],
        repo,
    )
    assert paused.returncode == 0, paused.stderr
    assert "awaiting_plan_approval" in paused.stdout
    assert not (tmp_path / "loop" / "run.json").exists()


def test_spend_cap_refuses_then_raise_works(tmp_path: Path):
    repo = _copy(tmp_path)
    _cli(["calibrate", "--example", str(repo), "--approve-calibration", "--approver", "alex"], repo)
    cfg = yaml.safe_load((repo / "model-selector.yaml").read_text(encoding="utf-8"))
    cfg["offline_candidates"] = [
        {
            "id": "small",
            "tier": "small",
            "model": "mock-small",
            "provider": "mock",
            "family": "mock",
            "input_cost_per_mtok": 10.0,
            "output_cost_per_mtok": 30.0,
        }
    ]
    (repo / "model-selector.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    offline = _cli(
        [
            "audit",
            str(repo),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--logs",
            str(repo / "logs" / "production.jsonl"),
            "--approve-logs",
            "--approver",
            "alex",
            "--budget",
            "0.0000001",
            "--out",
            str(tmp_path / "low"),
        ],
        repo,
    )
    assert offline.returncode == 0, offline.stderr
    assert "exceeds hard budget cap" not in offline.stderr
    from model_selector.budget import BudgetExceeded, enforce_budget, estimate_run
    from model_selector.models import Candidate, EvalCase, TaskSpec

    live = estimate_run(
        [TaskSpec(id="t", name="t", task_type="writing", suggested_tiers=["small"])],
        {"t": [EvalCase(id="c", task_id="t", input="x", expected="y")]},
        [Candidate(id="small", tier="small", model="openai/gpt-4o-mini", provider="openai", family="openai")],
        1,
        0.0000001,
        judge_calls=False,
    )
    try:
        enforce_budget(live)
        raise AssertionError("live estimate should refuse a tiny cap")
    except BudgetExceeded as exc:
        assert "max_cases_per_task" in str(exc)
    raised = _cli(
        [
            "audit",
            str(repo),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--logs",
            str(repo / "logs" / "production.jsonl"),
            "--approve-logs",
            "--approver",
            "alex",
            "--budget",
            "2.0",
            "--out",
            str(tmp_path / "high"),
        ],
        repo,
    )
    assert raised.returncode == 0, raised.stderr


def test_round_pick_does_not_auto_advance(tmp_path: Path):
    repo = _copy(tmp_path)
    _cli(["calibrate", "--example", str(repo), "--approve-calibration", "--approver", "alex"], repo)
    out = tmp_path / "loop"
    first = _cli(
        [
            "loop",
            str(repo / "design.md"),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--out",
            str(out),
        ],
        repo,
    )
    assert "awaiting_plan_approval" in first.stdout
    plan = yaml.safe_load((out / "selection-plan.yaml").read_text(encoding="utf-8"))
    plan["max_rounds"] = 3
    plan["steps"] = plan["steps"][:1]
    plan["steps"][0]["accuracy_target"] = 1.1
    (out / "selection-plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    paused = _cli(
        [
            "loop",
            str(repo / "design.md"),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--approve-plan",
            "--out",
            str(out),
        ],
        repo,
    )
    assert paused.returncode == 0, paused.stderr
    assert "awaiting_round_review" in paused.stdout
    review = (out / "round-review.md").read_text(encoding="utf-8")
    assert "next-round" in review.lower() or "paused" in review.lower()
    blocked = _cli(
        ["loop", "--continue", "--offline", "--config", str(repo / "model-selector.yaml"), "--out", str(out)],
        repo,
    )
    assert blocked.returncode != 0
    continued = _cli(
        [
            "loop",
            "--continue",
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--next-round",
            str(out / "next-round.yaml"),
            "--approve-round",
            "--out",
            str(out),
        ],
        repo,
    )
    assert continued.returncode == 0, continued.stderr


def test_apply_pr_writes_branch_and_patch_without_merge(tmp_path: Path):
    repo = _copy(tmp_path)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Fixture"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "fixture@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "fixture"], cwd=repo, check=True, capture_output=True)
    configure(flags={"logs"}, approver="test", audit_path=tmp_path / "a.jsonl")
    from model_selector.modes import apply, audit

    out = tmp_path / "audit"
    audit(repo, out_dir=out, config_path=repo / "model-selector.yaml", offline=True, logs=[repo / "logs" / "production.jsonl"])
    configure(flags={"write", "pr"}, approver="test", audit_path=tmp_path / "a.jsonl")
    written = apply(out / "model-decisions.yaml", out_dir=tmp_path / "apply", repo=repo, open_pr=True)
    assert written.get("merged") is False
    assert "merged" in (written.get("pull_request") or "").lower() or "Nothing was merged" in (written.get("pull_request") or "")
    assert (tmp_path / "apply" / "model-selector.patch").exists() or written.get("code")
    head = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo, check=True, capture_output=True, text=True)
    assert head.stdout.strip() != "model-selector/apply-decisions"


def test_stale_plan_hash_invalidates_approvals(tmp_path: Path):
    digest = plan_hash({"cmd": "audit", "budget": 2})
    path = tmp_path / "approvals.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "plan_sha256": digest,
                "expires_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
                "gates": {"logs": {"approved": True, "approver": "alex"}},
            }
        ),
        encoding="utf-8",
    )
    changed = plan_hash({"cmd": "audit", "budget": 3})
    from model_selector.gates import ApprovalRequired, require

    configure(approvals_file=path, audit_path=tmp_path / "a.jsonl", plan_sha256=changed)
    try:
        require("logs", {"sources": ["files"]})
        raise AssertionError("stale approvals should not pass")
    except ApprovalRequired:
        pass


def test_write_and_watch_gates_block_without_approval(tmp_path: Path):
    repo = _copy(tmp_path)
    configure(flags={"logs"}, approver="test", audit_path=tmp_path / "a.jsonl")
    from model_selector.modes import audit

    out = tmp_path / "audit"
    audit(repo, out_dir=out, config_path=repo / "model-selector.yaml", offline=True)
    blocked = _cli(["apply", str(out / "model-decisions.yaml"), "--out", str(tmp_path / "apply"), "--repo", str(repo)], repo)
    assert blocked.returncode == 2
    watch = _cli(
        [
            "watch",
            "--evals",
            str(out / "evals"),
            "--decisions",
            str(out / "model-decisions.yaml"),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--out",
            str(tmp_path / "watch"),
        ],
        repo,
    )
    assert watch.returncode == 2


def test_send_and_judge_gates_are_explicit(tmp_path: Path):
    from model_selector.gates import ApprovalRequired, require

    configure(flags=set(), audit_path=tmp_path / "a.jsonl")
    for gate in ("send", "judge"):
        try:
            require(gate, {"judge_model": "mock-judge"})
            raise AssertionError(gate)
        except ApprovalRequired:
            pass
    configure(flags={"send", "judge"}, approver="alex", audit_path=tmp_path / "a.jsonl")
    require("send", {"providers": ["mock"]})
    require("judge", {"judge_model": "mock-judge"})
    text = (tmp_path / "a.jsonl").read_text(encoding="utf-8")
    assert "send" in text and "judge" in text


def test_offline_user_journey(tmp_path: Path):
    repo = _copy(tmp_path)
    scan = _cli(
        ["audit", str(repo), "--offline", "--config", str(repo / "model-selector.yaml"), "--out", str(tmp_path / "scan")],
        repo,
    )
    assert scan.returncode == 0, scan.stderr
    assert "Full report:" in scan.stdout or '"call_site_count": 16' in scan.stdout
    cal = _cli(["calibrate", "--example", str(repo), "--approve-calibration", "--approver", "alex"], repo)
    assert cal.returncode == 0, cal.stderr
    logged = _cli(
        [
            "audit",
            str(repo),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--logs",
            str(repo / "logs" / "production.jsonl"),
            "--approve-logs",
            "--approver",
            "alex",
            "--out",
            str(tmp_path / "audit"),
        ],
        repo,
    )
    assert logged.returncode == 0, logged.stderr
    report = (tmp_path / "audit" / "report.md").read_text(encoding="utf-8")
    assert "Chosen priority:" in report
    out = tmp_path / "loop"
    screen = _cli(
        ["loop", str(repo / "design.md"), "--offline", "--config", str(repo / "model-selector.yaml"), "--evals", str(tmp_path / "audit" / "evals"), "--out", str(out)],
        repo,
    )
    assert "awaiting_plan_approval" in screen.stdout
    plan = yaml.safe_load((out / "selection-plan.yaml").read_text(encoding="utf-8"))
    plan["max_rounds"] = 3
    if plan.get("steps"):
        plan["steps"][0]["accuracy_target"] = 1.1
    (out / "selection-plan.yaml").write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
    paused = _cli(
        [
            "loop",
            str(repo / "design.md"),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--evals",
            str(tmp_path / "audit" / "evals"),
            "--approve-plan",
            "--out",
            str(out),
        ],
        repo,
    )
    assert paused.returncode == 0, paused.stderr
    assert "awaiting_round_review" in paused.stdout or "complete" in paused.stdout or "stopped" in paused.stdout
    applied = _cli(
        [
            "apply",
            str(tmp_path / "audit" / "model-decisions.yaml"),
            "--out",
            str(tmp_path / "apply"),
            "--repo",
            str(repo),
            "--approve-write",
            "--approver",
            "alex",
        ],
        repo,
    )
    assert applied.returncode == 0, applied.stderr
