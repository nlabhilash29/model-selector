"""Offline acceptance suite for the help-desk fixture.

These checks validate wiring: commands, gates, case loading, resume, and
clear errors. Offline mock scores are not a measure of model quality.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

from model_selector.cli import main
from model_selector.gates import configure
from model_selector.modes import apply, audit, plan
from model_selector.runtime.flow_gates import run_calibration_cli, run_flow
from model_selector.runstate import steps_match as same_step
from model_selector.workspace import load_eval_files

ROOT = Path(__file__).resolve().parents[2]
FIXTURE_NAME = os.environ.get("MODEL_SELECTOR_FIXTURE", "acme-helpdesk-agent")
FIXTURE = ROOT / "tests" / "fixtures" / FIXTURE_NAME
HELPDESK = FIXTURE_NAME == "acme-helpdesk-agent"
LOG_FILE = FIXTURE / "logs" / ("production.jsonl" if HELPDESK else "runs.csv")


def _copy(tmp_path: Path) -> Path:
    repo = tmp_path / "app"
    ignore = ["calibration.yaml", "approvals.yaml", ".git"]
    if HELPDESK:
        ignore.append("pipeline.yaml")
    shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns(*ignore))
    return repo


def _logs(repo: Path) -> Path:
    return repo / "logs" / ("production.jsonl" if HELPDESK else "runs.csv")


def _need_helpdesk() -> None:
    if not HELPDESK:
        import pytest

        pytest.skip("help-desk fixture only")


def _cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    for key in (
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GROQ_API_KEY",
        "LITELLM_BASE_URL",
        "MY_GATEWAY_API_KEY",
    ):
        env.pop(key, None)
    result = subprocess.run(
        [sys.executable, "-m", "model_selector.cli", *args],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    assert "Traceback" not in result.stderr
    assert "Traceback" not in result.stdout
    return result


def test_fixture_logs_match_the_fixed_practice_shape():
    _need_helpdesk()
    steps = set()
    empty_rerank = 0
    truncated = 0
    for line in (FIXTURE / "logs" / "production.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for step in row.get("steps") or []:
            steps.add(step.get("step"))
            playbooks = (step.get("input") or {}).get("playbooks")
            if isinstance(playbooks, str):
                json.loads(playbooks)
                if playbooks.endswith("…"):
                    truncated += 1
            if step.get("step") == "rerank_playbooks" and not (step.get("output") or {}).get("ranked"):
                empty_rerank += 1
    assert "match_error" in steps
    assert truncated == 0
    assert empty_rerank == 0


def test_audit_loop_and_plan_load_cases_and_agree(tmp_path: Path):
    repo = _copy(tmp_path)
    run_calibration_cli(repo, approve=True, approver="accept", changes=[])
    configure(flags={"logs", "plan"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    audit_out = tmp_path / "audit"
    audited = audit(repo, out_dir=audit_out, config_path=repo / "model-selector.yaml", offline=True, logs=[_logs(repo)])
    assert audited["status"] == "ok"
    audit_tasks, audit_cases = load_eval_files(audit_out / "evals")
    logged = [task for task in audit_tasks if audit_cases.get(task.id)]
    assert len(logged) >= (8 if HELPDESK else 3)

    loop_out = tmp_path / "loop"
    looped = __import__("model_selector.loop", fromlist=["run_loop"]).run_loop(
        repo / "design.md",
        out_dir=loop_out,
        config_path=repo / "model-selector.yaml",
        offline=True,
        evals_dir=audit_out / "evals",
        approve_plan=True,
    )
    assert looped["status"] in {"complete", "awaiting_round_review", "stopped"}
    plan_doc = yaml.safe_load((loop_out / "selection-plan.yaml").read_text(encoding="utf-8"))
    audit_types = {task.id: task.task_type for task in audit_tasks}
    for step in plan_doc.get("steps") or []:
        match = next((task_id for task_id in audit_types if same_step(task_id, step.get("task_id"))), None)
        if match and audit_cases.get(match):
            assert step.get("task_type") == audit_types[match]

    plan_out = tmp_path / "plan"
    planned = plan(
        repo / "design.md",
        out_dir=plan_out,
        config_path=repo / "model-selector.yaml",
        offline=True,
        evals_dir=audit_out / "evals",
    )
    assert planned["status"] == "ok"
    _plan_tasks, plan_cases = load_eval_files(plan_out / "evals")
    for task in logged:
        matched = next((key for key in plan_cases if same_step(key, task.id)), None)
        assert matched and plan_cases[matched]

    _assert_summary_matches_decisions(audit_out / "report.md")
    loop_tasks, loop_cases = load_eval_files(loop_out / "evals")
    for task in logged:
        matched = next((key for key in loop_cases if same_step(key, task.id)), None)
        assert matched and loop_cases[matched]
    audit_run = json.loads((audit_out / "run.json").read_text(encoding="utf-8"))
    loop_run = json.loads((loop_out / "run.json").read_text(encoding="utf-8"))
    _assert_same_scores(audit_run, loop_run)


def test_plan_before_and_after_pipeline(tmp_path: Path, capsys):
    repo = _copy(tmp_path)
    configure(flags={"plan"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    before = plan(repo / "design.md", out_dir=tmp_path / "before", config_path=repo / "model-selector.yaml", offline=True)
    assert before["status"] == "ok"
    run_calibration_cli(repo, approve=True, approver="accept", changes=[])
    assert (repo / "pipeline.yaml").exists()
    after = plan(repo / "design.md", out_dir=tmp_path / "after", config_path=repo / "model-selector.yaml", offline=True)
    assert after["status"] == "ok"
    tasks, cases = load_eval_files(tmp_path / "after" / "evals")
    missing = [task.id for task in tasks if not cases.get(task.id)]
    err = capsys.readouterr().err
    if missing:
        assert "Steps with no cases:" in err
        for task_id in missing:
            assert task_id in err
    else:
        assert all(cases.get(task.id) for task in tasks)


def test_commands_offline_from_fresh_copy(tmp_path: Path):
    repo = _copy(tmp_path)
    scan = _cli(["audit", str(repo), "--offline", "--suggest-only", "--config", str(repo / "model-selector.yaml"), "--out", str(tmp_path / "scan")], repo)
    assert scan.returncode == 0, scan.stderr
    cal = _cli(["calibrate", "--example", str(repo), "--approve-calibration", "--approver", "accept"], repo)
    assert cal.returncode == 0, cal.stderr
    configure(flags={"logs"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    audited = audit(repo, out_dir=tmp_path / "audit", config_path=repo / "model-selector.yaml", offline=True, logs=[_logs(repo)])
    assert audited["status"] == "ok"
    watch = _cli(
        ["watch", "--evals", str(tmp_path / "audit" / "evals"), "--decisions", str(tmp_path / "audit" / "model-decisions.yaml"), "--offline", "--config", str(repo / "model-selector.yaml"), "--out", str(tmp_path / "watch"), "--approve-watch", "--approver", "accept"],
        repo,
    )
    assert watch.returncode == 0, watch.stderr
    dry = _cli(["apply", str(tmp_path / "audit" / "model-decisions.yaml"), "--repo", str(repo), "--out", str(tmp_path / "dry"), "--dry-run", "--approve-write", "--approver", "accept"], repo)
    assert dry.returncode == 0, dry.stderr
    configure(flags={"calibration", "logs", "plan", "spend", "round", "write", "pr"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    flow = run_flow(design_path=None, example_dir=repo, out_dir=tmp_path / "flow", config_path=repo / "model-selector.yaml", offline=True, budget=2.0, logs=[_logs(repo)], repo=repo, open_pr=False)
    assert flow["status"] == "complete"


def test_apply_open_pr_inside_outside_and_remotes(tmp_path: Path, monkeypatch):
    decisions = None

    def fake_gh(args, cwd):
        return subprocess.CompletedProcess(args, 0, stdout="https://github.com/example/app/pull/1\n", stderr="")

    monkeypatch.setattr("model_selector.safesubprocess.run_gh", fake_gh)
    for remote in ("https://github.com/example/app.git", "https://origin.cursor.com/example/app.git"):
        repo = _copy(tmp_path / remote.split("/")[2])
        subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Accept"], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "accept@example.com"], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
        subprocess.run(["git", "remote", "add", "origin", remote], cwd=repo, check=True, capture_output=True)
        configure(flags={"logs"}, approver="accept", audit_path=tmp_path / "a.jsonl")
        audited = audit(repo, out_dir=tmp_path / ("audit-" + remote.split("/")[2]), config_path=repo / "model-selector.yaml", offline=True, logs=[_logs(repo)])
        decisions = Path(audited["decisions"])
        configure(flags={"write", "pr"}, approver="accept", audit_path=tmp_path / "a.jsonl")
        out = tmp_path / ("pr-" + remote.split("/")[2])
        written = apply(decisions, out_dir=out, repo=repo, open_pr=True)
        assert written.get("merged") is False
        if "github.com" in remote:
            assert "pull/1" in (written.get("pull_request") or "")
        worktree = out / "review-worktree"
        log = subprocess.run(["git", "log", "-1", "--oneline"], cwd=worktree, check=True, capture_output=True, text=True)
        assert "Apply model-selector decisions" in log.stdout
        changed = subprocess.run(["git", "show", "--name-only", "--pretty=format:", "HEAD"], cwd=worktree, check=True, capture_output=True, text=True)
        assert any(name.endswith((".yaml", ".yml", ".json", ".py")) for name in changed.stdout.splitlines())
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    repo = tmp_path / "origin.cursor.com" / "app"
    subprocess.run(["git", "worktree", "remove", "--force", str(tmp_path / "pr-origin.cursor.com" / "review-worktree")], cwd=repo, check=True, capture_output=True)
    configure(flags={"write", "pr"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    written = apply(decisions, out_dir=Path("outside-pr"), repo=Path("../origin.cursor.com/app"), open_pr=True)
    assert written.get("merged") is False
    assert (elsewhere / "outside-pr" / "review-worktree").exists()


def test_messy_inputs_fail_clearly(tmp_path: Path):
    repo = _copy(tmp_path)
    missing_cfg = _cli(["audit", str(repo), "--offline", "--config", str(tmp_path / "missing.yaml"), "--out", str(tmp_path / "o")], repo)
    assert missing_cfg.returncode != 0
    assert "missing" in (missing_cfg.stderr + missing_cfg.stdout).lower()
    assert "Traceback" not in missing_cfg.stderr

    bad = tmp_path / "bad.jsonl"
    bad.write_text("{nope\n", encoding="utf-8")
    configure(flags={"logs"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    bad_run = _cli(["audit", str(repo), "--offline", "--config", str(repo / "model-selector.yaml"), "--logs", str(bad), "--approve-logs", "--approver", "accept", "--out", str(tmp_path / "bad")], repo)
    assert bad_run.returncode != 0
    assert "bad.jsonl" in bad_run.stderr and "line 1" in bad_run.stderr
    assert "Traceback" not in bad_run.stderr

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    empty_run = _cli(["audit", str(repo), "--offline", "--config", str(repo / "model-selector.yaml"), "--logs", str(empty), "--approve-logs", "--approver", "accept", "--out", str(tmp_path / "empty")], repo)
    assert empty_run.returncode != 0
    assert "empty" in empty_run.stderr.lower()
    assert '"status": "ok"' not in empty_run.stdout

    missing_log = _cli(["audit", str(repo), "--offline", "--config", str(repo / "model-selector.yaml"), "--logs", str(tmp_path / "nope.jsonl"), "--approve-logs", "--approver", "accept", "--out", str(tmp_path / "nolog")], repo)
    assert missing_log.returncode != 0
    assert "missing" in missing_log.stderr.lower()

    bare = tmp_path / "bare.yaml"
    bare.write_text("ranking:\n  priority: accuracy\n  limits: {accuracy: hard, cost: hard, latency: soft}\n", encoding="utf-8")
    no_budget = _cli(["plan", str(repo / "design.md"), "--offline", "--config", str(bare), "--out", str(tmp_path / "nobudget")], repo)
    assert no_budget.returncode != 0
    assert "--budget" in no_budget.stderr or "budget" in no_budget.stderr.lower()


def test_interactive_setup_prompt_order(tmp_path: Path):
    repo = _copy(tmp_path)
    cfg = yaml.safe_load((repo / "model-selector.yaml").read_text(encoding="utf-8"))
    cfg.pop("budget_usd", None)
    cfg.pop("targets", None)
    (repo / "model-selector.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    output = _tty(
        ["plan", str(repo / "design.md"), "--offline", "--config", str(repo / "model-selector.yaml"), "--out", str(tmp_path / "plan")],
        ["2.0", "", "y", "0.8", "2000"],
        repo,
    )
    budget_at = output.find("Test budget")
    per_run_at = output.find("Optional production cost limit")
    same_at = output.find("Use the same accuracy and speed targets")
    assert 0 <= budget_at < per_run_at < same_at
    assert output.count("Optional production cost limit") == 1
    assert output.count("Use the same accuracy and speed targets") == 1


def _step_token(label: str) -> str:
    text = label.strip()
    if "Model call " in text:
        text = text.split("Model call ", 1)[1].split(" ", 1)[0]
    return text.split(" (", 1)[0]


def _assert_summary_matches_decisions(report_path: Path) -> None:
    report = report_path.read_text(encoding="utf-8")
    summary, _, decisions = report.partition("## Decisions")
    table_rows = [line for line in summary.splitlines() if line.startswith("| ") and not line.startswith("| Step") and not line.startswith("| ---")]
    sections = {}
    for block in decisions.split("### "):
        if not block.strip():
            continue
        heading = block.splitlines()[0]
        sections[_step_token(heading)] = block
    assert table_rows
    assert sections
    for row in table_rows:
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        assert len(cells) >= 3
        token = _step_token(cells[0])
        section = next((body for key, body in sections.items() if same_step(key, token)), None)
        assert section, f"summary row {token} has no decision section"
        primary = cells[2]
        pick_line = next((line for line in section.splitlines() if line.startswith("- **Pick:**")), "")
        assert pick_line, f"{token} decision section has no pick"
        code_pick = "Simple rules (no AI)" in pick_line or "`code`" in pick_line or "`mock-code`" in pick_line
        if primary == "Simple rules (no AI)":
            assert code_pick, f"{token} summary says Simple rules but the decision section does not"
        else:
            assert not code_pick
            if "No model meets the target yet" in pick_line:
                assert primary == "No model meets the target yet"
            else:
                model = pick_line.split("`")[1]
                from model_selector.report.render import plain_model_name

                assert primary == plain_model_name(model)


def _scores_by_step(run: dict[str, Any]) -> dict[str, dict[str, float]]:
    scores = {}
    for decision in run.get("decisions") or []:
        task_id = str(decision.get("task_id") or "")
        rows = {}
        for row in (decision.get("evidence") or {}).get("candidates") or decision.get("results") or []:
            raw = str(row.get("candidate_id") or row.get("model") or "")
            key = raw.split(":", 1)[-1] if ":" in raw else raw
            if row.get("quality") is not None:
                rows[key] = float(row["quality"])
        scores[task_id] = rows
    return scores


def _assert_same_scores(audit_run: dict[str, Any], loop_run: dict[str, Any]) -> None:
    audit_scores = _scores_by_step(audit_run)
    loop_scores = _scores_by_step(loop_run)
    audit_picks = {str(row.get("task_id")): (row.get("pick") or {}).get("model") for row in audit_run.get("decisions") or []}
    loop_picks = {str(row.get("task_id")): (row.get("pick") or {}).get("model") for row in loop_run.get("decisions") or []}
    assert audit_scores
    for task_id, rows in audit_scores.items():
        match = next((key for key in loop_scores if same_step(key, task_id)), None)
        assert match, f"loop is missing scores for logged step {task_id}"
        assert rows, f"audit has no candidate scores for {task_id}"
        shared_candidates = [candidate for candidate in rows if candidate in loop_scores[match]]
        assert shared_candidates, f"loop and audit share no scored candidates for {task_id}"
        for candidate in shared_candidates:
            assert loop_scores[match][candidate] == rows[candidate]
        audit_pick = audit_picks.get(task_id)
        loop_pick = next((model for key, model in loop_picks.items() if same_step(key, task_id)), None)
        assert audit_pick == loop_pick


def _pause_loop(repo: Path, out: Path) -> None:
    cal = _cli(["calibrate", "--example", str(repo), "--approve-calibration", "--approver", "accept"], repo)
    assert cal.returncode == 0, cal.stderr
    first = _cli(
        ["loop", str(repo / "design.md"), "--offline", "--config", str(repo / "model-selector.yaml"), "--out", str(out)],
        repo,
    )
    assert first.returncode == 0, first.stderr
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


def test_loop_continue_flag_form_preserves_evals_and_settings(tmp_path: Path):
    repo = _copy(tmp_path)
    out = tmp_path / "loop"
    _pause_loop(repo, out)
    before_files = {path.name: path.read_text(encoding="utf-8") for path in (out / "evals").glob("*.jsonl")}
    manifest = (out / "evals" / "manifest.json").read_text(encoding="utf-8")
    settings = (out / "run-settings.yaml").read_text(encoding="utf-8")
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
    assert "Test budget" not in continued.stderr + continued.stdout
    assert "Optional production cost limit" not in continued.stderr + continued.stdout
    assert "Use the same accuracy and speed targets" not in continued.stderr + continued.stdout
    after_files = {path.name: path.read_text(encoding="utf-8") for path in (out / "evals").glob("*.jsonl")}
    assert after_files == before_files
    assert (out / "evals" / "manifest.json").read_text(encoding="utf-8") == manifest
    assert (out / "run-settings.yaml").read_text(encoding="utf-8") == settings


def test_loop_continue_interactive_does_not_reask_settings(tmp_path: Path):
    repo = _copy(tmp_path)
    out = tmp_path / "loop"
    _pause_loop(repo, out)
    before_files = {path.name: path.read_text(encoding="utf-8") for path in (out / "evals").glob("*.jsonl")}
    manifest = (out / "evals" / "manifest.json").read_text(encoding="utf-8")
    output = _tty(
        ["loop", "--continue", "--offline", "--config", str(repo / "model-selector.yaml"), "--out", str(out)],
        ["pick", "y"],
        repo,
        timeout=180,
    )
    assert "Test budget" not in output
    assert "Optional production cost limit" not in output
    assert "Use the same accuracy and speed targets" not in output
    after_files = {path.name: path.read_text(encoding="utf-8") for path in (out / "evals").glob("*.jsonl")}
    assert after_files == before_files
    assert (out / "evals" / "manifest.json").read_text(encoding="utf-8") == manifest


def test_flow_asks_each_setup_prompt_once_including_per_step(tmp_path: Path):
    repo = _copy(tmp_path)
    cfg = yaml.safe_load((repo / "model-selector.yaml").read_text(encoding="utf-8"))
    cfg.pop("budget_usd", None)
    cfg.pop("targets", None)
    (repo / "model-selector.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    cal = _cli(["calibrate", "--example", str(repo), "--approve-calibration", "--approver", "accept"], repo)
    assert cal.returncode == 0, cal.stderr
    from model_selector.runtime.plugin import load_plugin

    tasks = load_plugin(repo).tasks()
    answers = ["y", "y", "2.0", "", "n", "0.8", "2000"]
    for _task in tasks:
        answers.extend(["0.8", "2000"])
    answers.extend(["y", "y", "y"])
    output = _tty(
        [
            "flow",
            "--example",
            str(repo),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--logs",
            str(_logs(repo)),
            "--out",
            str(tmp_path / "flow"),
        ],
        answers,
        repo,
        timeout=240,
    )
    assert output.count("Test budget") == 1
    assert output.count("Optional production cost limit") == 1
    assert output.count("Use the same accuracy and speed targets") == 1
    for task in tasks:
        from model_selector.runstate import canonical_step_id

        label = canonical_step_id(task.id)
        assert output.count(f"Accuracy target for {label}") == 1
        assert output.count(f"Speed limit for {label}") == 1
        if task.id != label:
            assert output.count(f"Accuracy target for {task.id}") == 0
    assert "flow needs --budget" not in output
    assert "Approve plan" in output or "Approval required [plan]" in output
    assert "Approve spend" in output or "Approval required [spend]" in output
    assert (tmp_path / "flow" / "report.md").exists()
    assert '"status": "complete"' in output or (tmp_path / "flow" / "model-decisions.yaml").exists()


def test_flow_keeps_per_step_targets_when_config_has_defaults(tmp_path: Path):
    repo = _copy(tmp_path)
    cal = _cli(["calibrate", "--example", str(repo), "--approve-calibration", "--approver", "accept"], repo)
    assert cal.returncode == 0, cal.stderr
    from model_selector.runtime.plugin import load_plugin
    from model_selector.runstate import canonical_step_id

    tasks = load_plugin(repo).tasks()
    answers = ["y", "y", "", "n"]
    for index, _task in enumerate(tasks):
        answers.extend(["0.91" if index == 0 else "0.8", "1500" if index == 0 else "2000"])
    answers.extend(["y", "y", "y"])
    output = _tty(
        [
            "flow",
            "--example",
            str(repo),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--logs",
            str(_logs(repo)),
            "--out",
            str(tmp_path / "flow"),
        ],
        answers,
        repo,
        timeout=240,
    )
    for task in tasks:
        label = canonical_step_id(task.id)
        assert output.count(f"Accuracy target for {label}") == 1
        assert output.count(f"Speed limit for {label}") == 1
    assert "Approve plan" in output or "Approval required [plan]" in output
    assert "Approve spend" in output or "Approval required [spend]" in output
    saved = yaml.safe_load((tmp_path / "flow" / "run-settings.yaml").read_text(encoding="utf-8"))
    steps = ((saved.get("targets") or {}).get("steps") or {})
    assert steps
    first = canonical_step_id(tasks[0].id)
    assert float(steps[first]["accuracy"]) == 0.91
    report = (tmp_path / "flow" / "report.md").read_text(encoding="utf-8")
    assert "0.91" in report
    decisions = yaml.safe_load((tmp_path / "flow" / "model-decisions.yaml").read_text(encoding="utf-8"))
    bars = []
    for task in decisions.get("tasks") or []:
        evidence = task.get("evidence") or {}
        if evidence.get("quality_bar") is not None:
            bars.append(float(evidence["quality_bar"]))
    assert 0.91 in bars


def test_per_run_limit_fit_and_no_fit(tmp_path: Path):
    repo = _copy(tmp_path)
    run_calibration_cli(repo, approve=True, approver="accept", changes=[])
    configure(flags={"logs"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    fit = audit(
        repo,
        out_dir=tmp_path / "fit",
        config_path=repo / "model-selector.yaml",
        offline=True,
        logs=[_logs(repo)],
        per_run_cost_limit=1.0,
    )
    assert fit["status"] == "ok"
    fit_report = (tmp_path / "fit" / "report.md").read_text(encoding="utf-8")
    assert "within" in fit_report or "cheaper combination" in fit_report
    configure(flags={"logs"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    no_fit = audit(
        repo,
        out_dir=tmp_path / "nofit",
        config_path=repo / "model-selector.yaml",
        offline=True,
        logs=[_logs(repo)],
        per_run_cost_limit=0.0000001,
    )
    assert no_fit["status"] == "ok"
    no_fit_report = (tmp_path / "nofit" / "report.md").read_text(encoding="utf-8")
    assert "No combination fits" in no_fit_report


def test_legacy_cost_warning_ignores_old_fields(tmp_path: Path):
    repo = _copy(tmp_path)
    cfg = yaml.safe_load((repo / "model-selector.yaml").read_text(encoding="utf-8"))
    cfg["max_cost_usd_per_run"] = 0.01
    cfg["targets"]["steps"] = {"classify": {"accuracy": 0.8, "latency_ms": 2000, "max_cost_usd": 0.001}}
    (repo / "model-selector.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    result = _cli(
        ["plan", str(repo / "design.md"), "--offline", "--config", str(repo / "model-selector.yaml"), "--out", str(tmp_path / "plan")],
        repo,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr.count("Ignoring legacy field max_cost_usd_per_run") == 1
    assert result.stderr.count("Ignoring legacy per-step cost on targets.steps.classify") == 1
    saved = yaml.safe_load((tmp_path / "plan" / "run-settings.yaml").read_text(encoding="utf-8"))
    assert "max_cost_usd_per_run" not in saved
    assert "max_cost_usd" not in json.dumps(saved)


def test_messy_corpus_additions(tmp_path: Path, monkeypatch):
    _need_helpdesk()
    repo = _copy(tmp_path)
    run_calibration_cli(repo, approve=True, approver="accept", changes=[])
    rows = []
    source = (_logs(repo)).read_text(encoding="utf-8").splitlines()
    first = json.loads(source[0])
    missing = json.loads(source[1])
    missing.pop("steps", None)
    truncated = json.loads(source[0])
    for step in truncated["steps"]:
        if step.get("step") == "rank_playbooks":
            step["input"]["playbooks"] = '[{"id": "grant_app_access"'
            step["step"] = "Rank-Playbooks"
    degenerate = json.loads(source[0])
    for step in degenerate["steps"]:
        if step.get("step") == "rank_playbooks":
            step["output"] = {"ranked": []}
        if step.get("step") == "classify":
            step["step"] = "Classify"
        if step.get("step") == "decide_route":
            step["step"] = "decide-route"
    no_output = json.loads(source[2])
    for step in no_output["steps"]:
        if step.get("step") == "classify":
            step.pop("output", None)
    rows.extend([first, missing, truncated, degenerate, no_output])
    messy = tmp_path / "messy.jsonl"
    messy.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    messy_run = _cli(
        [
            "audit",
            str(repo),
            "--offline",
            "--config",
            str(repo / "model-selector.yaml"),
            "--logs",
            str(messy),
            "--approve-logs",
            "--approver",
            "accept",
            "--out",
            str(tmp_path / "messy-out"),
        ],
        repo,
    )
    assert messy_run.returncode == 0, messy_run.stderr
    assert "no usable steps list" in messy_run.stderr
    assert "missing an output" in messy_run.stderr
    assert "truncated" in messy_run.stderr or "Unscored cases" in messy_run.stderr
    assert "empty ranking" in messy_run.stderr or "Unscored cases" in messy_run.stderr
    tasks, cases = load_eval_files(tmp_path / "messy-out" / "evals")
    assert any(cases.get(task.id) for task in tasks if same_step(task.id, "classify"))
    assert any(cases.get(task.id) for task in tasks if same_step(task.id, "decide_route"))

    broken = tmp_path / "broken.yaml"
    broken.write_text("budget_usd: [\n", encoding="utf-8")
    broken_run = _cli(["plan", str(repo / "design.md"), "--offline", "--config", str(broken), "--out", str(tmp_path / "broken")], repo)
    assert broken_run.returncode != 0
    assert "YAML" in broken_run.stderr or "yaml" in broken_run.stderr.lower()

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    other = _cli(
        [
            "audit",
            str(repo),
            "--offline",
            "--suggest-only",
            "--config",
            str(repo / "model-selector.yaml"),
            "--out",
            str(elsewhere / "scan"),
        ],
        elsewhere,
    )
    assert other.returncode == 0, other.stderr

    live_cfg = yaml.safe_load((repo / "model-selector.yaml").read_text(encoding="utf-8"))
    live_cfg["provider"] = "openai"
    (repo / "live.yaml").write_text(yaml.safe_dump(live_cfg), encoding="utf-8")
    live = _cli(
        ["audit", str(repo), "--config", str(repo / "live.yaml"), "--suggest-only", "--out", str(tmp_path / "live")],
        repo,
    )
    assert live.returncode != 0
    assert "API key" in live.stderr
    _ = monkeypatch


def test_audit_without_config_file_does_not_require_config(tmp_path: Path):
    repo = _copy(tmp_path)
    (repo / "model-selector.yaml").unlink()
    output = _tty(
        ["audit", str(repo), "--offline", "--suggest-only", "--budget", "2", "--out", str(tmp_path / "scan")],
        ["", "y", "0.8", "2000", "accuracy", "hard", "hard", "soft"],
        repo,
    )
    assert "Config file is missing" not in output
    assert "Traceback" not in output
    assert (tmp_path / "scan" / "test-plan.yaml").exists()


def test_continue_persists_case_edits(tmp_path: Path):
    repo = _copy(tmp_path)
    out = tmp_path / "loop"
    _pause_loop(repo, out)
    nxt = yaml.safe_load((out / "next-round.yaml").read_text(encoding="utf-8"))
    step = (nxt.get("steps") or [{}])[0]
    task_id = step.get("task_id")
    step["cases"] = [{"id": "edited-1", "task_id": task_id, "input": "edited input", "expected": "edited"}]
    nxt["steps"] = [step]
    (out / "next-round.yaml").write_text(yaml.safe_dump(nxt), encoding="utf-8")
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
    eval_text = (out / "evals" / f"{task_id}.jsonl").read_text(encoding="utf-8")
    assert "edited-1" in eval_text
    assert "edited input" in eval_text


def test_hyphen_step_override_applies(tmp_path: Path):
    from model_selector.models import TaskSpec
    from model_selector.runstate import prepare_tasks

    task = TaskSpec(id="decide_route", name="decide_route", task_type="pick_one")
    cfg = {
        "targets": {
            "default": {"accuracy": 0.8, "latency_ms": 2000},
            "steps": {"decide-route": {"accuracy": 0.91, "latency_ms": 1500}},
        }
    }
    prepare_tasks([task], {"decide_route": []}, cfg)
    assert task.quality_bar == 0.91
    assert task.latency_budget_ms == 1500


def test_flow_twice_on_the_same_copy(tmp_path: Path):
    repo = _copy(tmp_path)
    configure(flags={"calibration", "logs", "plan", "spend", "round", "write", "pr"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    first = run_flow(design_path=None, example_dir=repo, out_dir=tmp_path / "flow1", config_path=repo / "model-selector.yaml", offline=True, budget=2.0, logs=[_logs(repo)], repo=repo, open_pr=False)
    assert first["status"] == "complete"
    assert (repo / "pipeline.yaml").stat().st_size < 1_048_576
    assert not (repo / "log-cases.jsonl").exists()
    assert (tmp_path / "flow1" / "log-cases.jsonl").exists()
    if os.name != "nt":
        assert (tmp_path / "flow1" / "log-cases.jsonl").stat().st_mode & 0o777 == 0o600
    configure(flags={"calibration", "logs", "plan", "spend", "round", "write", "pr"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    second = run_flow(design_path=None, example_dir=repo, out_dir=tmp_path / "flow2", config_path=repo / "model-selector.yaml", offline=True, budget=2.0, logs=[_logs(repo)], repo=repo, open_pr=False)
    assert second["status"] == "complete"
    assert (repo / "pipeline.yaml").stat().st_size < 1_048_576
    assert not (repo / "log-cases.jsonl").exists()
    if os.name != "nt":
        assert (tmp_path / "flow2" / "log-cases.jsonl").stat().st_mode & 0o777 == 0o600


def test_apply_open_pr_without_gh_keeps_the_local_branch(tmp_path: Path, monkeypatch):
    repo = _copy(tmp_path)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Accept"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "accept@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "remote", "add", "origin", "https://github.com/example/app.git"], cwd=repo, check=True, capture_output=True)
    configure(flags={"logs"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    audited = audit(repo, out_dir=tmp_path / "audit", config_path=repo / "model-selector.yaml", offline=True, logs=[_logs(repo)])
    configure(flags={"write", "pr"}, approver="accept", audit_path=tmp_path / "a.jsonl")

    def missing_gh(args, cwd):
        from model_selector.safesubprocess import UnsafeCommand

        raise UnsafeCommand("gh is not installed")

    monkeypatch.setattr("model_selector.safesubprocess.run_gh", missing_gh)
    written = apply(Path(audited["decisions"]), out_dir=tmp_path / "pr", repo=repo, open_pr=True)
    message = written.get("pull_request") or ""
    assert written.get("merged") is False
    assert "gh" in message.lower()
    assert "committed" in message
    assert "Nothing was pushed or merged" in message
    log = subprocess.run(["git", "log", "-1", "--oneline"], cwd=tmp_path / "pr" / "review-worktree", check=True, capture_output=True, text=True)
    assert "Apply model-selector decisions" in log.stdout
    assert (tmp_path / "pr" / "model-selector.patch").exists()
    assert (tmp_path / "pr" / "apply-review.md").exists()


def test_apply_without_git_identity_says_staged_only(tmp_path: Path, monkeypatch):
    repo = _copy(tmp_path)
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Accept"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "accept@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    empty = tmp_path / "empty-gitconfig"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(empty))
    subprocess.run(["git", "config", "--unset", "user.name"], cwd=repo, check=False, capture_output=True)
    subprocess.run(["git", "config", "--unset", "user.email"], cwd=repo, check=False, capture_output=True)
    configure(flags={"logs"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    audited = audit(repo, out_dir=tmp_path / "audit", config_path=repo / "model-selector.yaml", offline=True, logs=[_logs(repo)])
    configure(flags={"write", "pr"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    written = apply(Path(audited["decisions"]), out_dir=tmp_path / "pr", repo=repo, open_pr=True)
    message = written.get("pull_request") or ""
    assert "staged only" in message
    assert "Nothing was pushed or merged" in message
    assert "has the patch committed" not in message
    assert written.get("merged") is False


def test_constant_expected_answer_is_flagged_in_the_report(tmp_path: Path):
    _need_helpdesk()
    repo = _copy(tmp_path)
    run_calibration_cli(repo, approve=True, approver="accept", changes=[])
    configure(flags={"logs"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    audit(repo, out_dir=tmp_path / "audit", config_path=repo / "model-selector.yaml", offline=True, logs=[_logs(repo)])
    report = (tmp_path / "audit" / "report.md").read_text(encoding="utf-8")
    assert "Every case has the same expected answer" in report
    assert "may not reflect model quality" in report
    assert "not input-dependent" not in report
    decisions = yaml.safe_load((tmp_path / "audit" / "model-decisions.yaml").read_text(encoding="utf-8"))
    flagged = []
    for task in decisions.get("tasks") or []:
        evidence = task.get("evidence") or {}
        if evidence.get("constant_expected"):
            flagged.append(str(task.get("task_id") or ""))
    diverse = {"classify", "decide-route", "decide_route", "knowledge-answer", "knowledge_answer", "rank-playbooks", "rank_playbooks"}
    assert not any(same_step(step, name) for step in flagged for name in diverse)
    assert flagged
    for step in flagged:
        eval_path = next((path for path in (tmp_path / "audit" / "evals").glob("*.jsonl") if same_step(path.stem, step)), None)
        assert eval_path, step
        expected = []
        for line in eval_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                expected.append(json.dumps(json.loads(line).get("expected"), sort_keys=True, default=str))
        assert len(expected) >= 2
        assert len(set(expected)) == 1


def _tty(args: list[str], answers: list[str], cwd: Path, timeout: float = 120) -> str:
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
    markers = ("test budget", "optional production cost limit", "use the same accuracy", "approve ")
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
            tail = output[-240:].lower()
            if pending and any(
                tail.rstrip().endswith(marker) or marker in tail.splitlines()[-1]
                for marker in (
                    "test budget",
                    "optional production cost limit",
                    "use the same accuracy",
                    "accuracy target",
                    "speed limit",
                    "approve ",
                    "pick the next round",
                    "priority (",
                    "limit (hard or soft)",
                )
            ):
                os.write(fd, (pending.pop(0) + "\n").encode())
                time.sleep(0.2)
        waited = os.waitpid(pid, os.WNOHANG)
        if waited[0] == pid:
            break
    else:
        os.kill(pid, 9)
        raise AssertionError(output)
    return output


def test_flow_report_labels_match_audit_request_text(tmp_path: Path):
    _need_helpdesk()
    repo = _copy(tmp_path)
    run_calibration_cli(repo, approve=True, approver="accept", changes=[])
    configure(flags={"logs"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    audit(repo, out_dir=tmp_path / "audit", config_path=repo / "model-selector.yaml", offline=True, logs=[_logs(repo)])
    configure(flags={"calibration", "logs", "plan", "spend", "round", "write", "pr"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    flowed = run_flow(
        design_path=None,
        example_dir=repo,
        out_dir=tmp_path / "flow",
        config_path=repo / "model-selector.yaml",
        offline=True,
        budget=2.0,
        logs=[_logs(repo)],
        repo=repo,
        open_pr=False,
    )
    assert flowed["status"] == "complete"
    audit_report = (tmp_path / "audit" / "report.md").read_text(encoding="utf-8")
    flow_report = (tmp_path / "flow" / "report.md").read_text(encoding="utf-8")
    assert 'Request under test: "I need Figma admin access"' in audit_report
    assert 'Request under test: "I need Figma admin access"' in flow_report
    assert "for the request \"I need Figma admin access\"" in flow_report
    assert "pick_group" not in flow_report.split("Request under test:", 1)[1].splitlines()[0]
    assert "{'prompt':" not in flow_report


def test_log_cases_stay_in_the_out_dir_and_off_git_status(tmp_path: Path):
    repo = _copy(tmp_path)
    gitignore = repo / ".gitignore"
    text = gitignore.read_text(encoding="utf-8")
    for name in ("pipeline.yaml", "log-cases.jsonl", "calibration.yaml", "approvals.yaml"):
        text = text.replace(name + "\n", "")
    gitignore.write_text(text, encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Accept"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "accept@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    run_calibration_cli(repo, approve=True, approver="accept", changes=[])
    configure(flags={"calibration", "logs", "plan", "spend", "round", "write", "pr"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    out = tmp_path / "flow"
    result = run_flow(
        design_path=None,
        example_dir=repo,
        out_dir=out,
        config_path=repo / "model-selector.yaml",
        offline=True,
        budget=2.0,
        logs=[_logs(repo)],
        repo=repo,
        open_pr=False,
    )
    assert result["status"] == "complete"
    assert not (repo / "log-cases.jsonl").exists()
    cases = out / "log-cases.jsonl"
    assert cases.exists()
    if os.name != "nt":
        assert cases.stat().st_mode & 0o777 == 0o600
    status = subprocess.run(["git", "status", "--short"], cwd=repo, check=True, capture_output=True, text=True)
    assert "log-cases.jsonl" not in status.stdout


def test_offline_audit_without_config_is_not_refused_on_live_cost(tmp_path: Path):
    repo = _copy(tmp_path)
    (repo / "model-selector.yaml").unlink()
    run_calibration_cli(repo, approve=True, approver="accept", changes=[])
    output = _tty(
        [
            "audit",
            str(repo),
            "--offline",
            "--logs",
            str(_logs(repo)),
            "--out",
            str(tmp_path / "audit"),
            "--approve-logs",
            "--approver",
            "accept",
        ],
        ["2.0", "", "y", "0.8", "2000", "accuracy", "hard", "hard", "soft"],
        repo,
        timeout=300,
    )
    assert "exceeds hard budget cap" not in output, output
    assert "Traceback" not in output, output
    assert (tmp_path / "audit" / "report.md").exists(), output


def test_live_budget_refusal_says_how_to_fit():
    from model_selector.budget import BudgetExceeded, BudgetPlan, enforce_budget

    plan = BudgetPlan(estimated_usd=25.8647, cap_usd=2.0, n_calls=10, breakdown=[], raw_estimated_usd=17.2431, safety_margin=1.5)
    try:
        enforce_budget(plan)
        raised = False
        message = ""
    except BudgetExceeded as exc:
        raised = True
        message = str(exc)
    assert raised
    assert "max_cases_per_task" in message
    assert "--budget" in message or "budget_usd" in message


def _plant_log_sentinel(repo: Path) -> str:
    sentinel = "SENTINEL-RAW-LOG maya.chen@acme.example"
    path = _logs(repo)
    path.write_text(path.read_text(encoding="utf-8") + json.dumps({"text": sentinel, "steps": []}) + "\n", encoding="utf-8")
    (repo / "log-cases.jsonl").write_text(json.dumps({"task_id": "classify", "input": {"message": sentinel}, "expected": "x"}) + "\n", encoding="utf-8")
    return sentinel


def _assert_no_sentinel(sentinel: str, *blobs: str) -> None:
    for blob in blobs:
        assert sentinel not in blob
        assert "maya.chen@acme.example" not in blob


def test_plan_loop_and_audit_without_logs_do_not_read_repo_logs(tmp_path: Path):
    repo = _copy(tmp_path)
    sentinel = _plant_log_sentinel(repo)
    cal = _cli(["calibrate", "--example", str(repo), "--approve-calibration", "--approver", "accept"], repo)
    assert cal.returncode == 0, cal.stderr
    plan = _cli(
        ["plan", str(repo / "design.md"), "--offline", "--config", str(repo / "model-selector.yaml"), "--out", str(tmp_path / "plan"), "--approve-plan", "--approver", "accept"],
        repo,
    )
    assert plan.returncode == 0, plan.stderr
    loop = _cli(
        ["loop", str(repo / "design.md"), "--offline", "--config", str(repo / "model-selector.yaml"), "--out", str(tmp_path / "loop"), "--approve-plan", "--approve-round", "--approver", "accept"],
        repo,
    )
    audit = _cli(
        ["audit", str(repo), "--offline", "--config", str(repo / "model-selector.yaml"), "--out", str(tmp_path / "audit"), "--approver", "accept"],
        repo,
    )
    outputs = [plan.stdout, plan.stderr, loop.stdout, loop.stderr, audit.stdout, audit.stderr]
    for folder in (tmp_path / "plan", tmp_path / "loop", tmp_path / "audit"):
        report = folder / "report.md"
        if report.exists():
            outputs.append(report.read_text(encoding="utf-8"))
    _assert_no_sentinel(sentinel, *outputs)
    assert plan.returncode == 0
    assert "Traceback" not in "".join(outputs)


def test_prompted_step_target_replaces_underscore_config_key(tmp_path: Path):
    from model_selector.models import TaskSpec
    from model_selector.runstate import prepare_tasks, resolve_settings
    from model_selector.targets import ensure_run_settings

    repo = _copy(tmp_path)
    cfg_path = repo / "model-selector.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["targets"]["steps"] = {"decide_route": {"accuracy": 0.5, "latency_ms": 9000}}
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    task = TaskSpec(id="decide_route", name="decide_route", task_type="pick_one")
    other = TaskSpec(id="classify", name="classify", task_type="pick_one")
    answers = iter(["", "n", "0.91", "1500", "0.8", "2000"])

    def fake_input(prompt: str) -> str:
        return next(answers)

    import builtins

    original = builtins.input
    builtins.input = fake_input
    try:
        resolved = resolve_settings(config_path=cfg_path, out_dir=tmp_path / "run", offline=True, interactive=True, tasks=[task, other])
    finally:
        builtins.input = original
    prepare_tasks([task, other], {"decide_route": [], "classify": []}, resolved)
    assert task.quality_bar == 0.91
    assert task.latency_budget_ms == 1500
    steps = ((resolved.get("targets") or {}).get("steps") or {})
    assert "decide_route" not in steps
    assert float(steps["decide-route"]["accuracy"]) == 0.91


def test_saved_run_settings_win_over_config_on_later_stage(tmp_path: Path):
    from model_selector.models import TaskSpec
    from model_selector.runstate import prepare_tasks, resolve_settings

    repo = _copy(tmp_path)
    cfg_path = repo / "model-selector.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["per_run_cost_limit_usd"] = 0.5
    cfg["targets"]["steps"] = {"decide_route": {"accuracy": 0.5, "latency_ms": 9000}}
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    out = tmp_path / "run"
    task = TaskSpec(id="decide_route", name="decide_route", task_type="pick_one")
    first = resolve_settings(
        config_path=cfg_path,
        out_dir=out,
        offline=True,
        interactive=False,
        per_run_cost_limit=1.25,
        tasks=[task],
    )
    first["targets"]["steps"] = {"decide-route": {"accuracy": 0.91, "latency_ms": 1500}}
    first["_ask_per_step"] = True
    from model_selector.runstate import persist_settings

    persist_settings(out, first)
    later = resolve_settings(config_path=cfg_path, out_dir=out, offline=True, interactive=False, resume=True, tasks=[task])
    assert float(later["per_run_cost_limit_usd"]) == 1.25
    prepare_tasks([task], {"decide_route": []}, later)
    assert task.quality_bar == 0.91
    assert task.latency_budget_ms == 1500


def test_reused_out_dir_does_not_override_later_config_edits(tmp_path: Path):
    from model_selector.runstate import persist_settings, resolve_settings

    repo = _copy(tmp_path)
    cfg_path = repo / "model-selector.yaml"
    out = tmp_path / "run"
    persist_settings(
        out,
        {
            "budget_usd": 9.0,
            "per_run_cost_limit_usd": None,
            "targets": {"default": {"accuracy": 0.5, "latency_ms": 9000}, "steps": {}},
            "ranking": {"priority": "cost", "limits": {"accuracy": "soft", "cost": "hard", "latency": "soft"}},
            "max_rounds": 7,
            "_per_run_prompted": True,
        },
    )
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["budget_usd"] = 2.0
    cfg["per_run_cost_limit_usd"] = 0.4
    cfg["max_rounds"] = 1
    cfg["ranking"] = {"priority": "accuracy", "limits": {"accuracy": "hard", "cost": "hard", "latency": "soft"}}
    cfg["targets"] = {"default": {"accuracy": 0.8, "latency_ms": 2000}}
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    resolved = resolve_settings(config_path=cfg_path, out_dir=out, offline=True, interactive=False)
    assert float(resolved["budget_usd"]) == 2.0
    assert float(resolved["per_run_cost_limit_usd"]) == 0.4
    assert int(resolved["max_rounds"]) == 1
    assert resolved["ranking"]["priority"] == "accuracy"
    assert float(resolved["targets"]["default"]["accuracy"]) == 0.8


def test_report_ignores_log_cases_when_logs_gate_was_not_passed(tmp_path: Path):
    repo = _copy(tmp_path)
    run_calibration_cli(repo, approve=True, approver="accept", changes=[])
    out = tmp_path / "audit"
    out.mkdir()
    (out / "log-cases.jsonl").write_text(
        json.dumps({"task_id": "classify", "input": {"message": "STALE-LOG-CASE-LABEL"}, "expected": "x"}) + "\n",
        encoding="utf-8",
    )
    configure(flags=set(), approver="accept", audit_path=tmp_path / "a.jsonl")
    audit(repo, out_dir=out, config_path=repo / "model-selector.yaml", offline=True)
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "STALE-LOG-CASE-LABEL" not in report


def test_flow_keeps_user_pipeline_cases(tmp_path: Path):
    repo = _copy(tmp_path)
    run_calibration_cli(repo, approve=True, approver="accept", changes=[])
    pipeline = repo / "pipeline.yaml"
    doc = yaml.safe_load(pipeline.read_text(encoding="utf-8"))
    doc["cases"] = [{"id": "user-1", "task_id": "classify", "input": {"message": "user case"}, "expected": "service_request"}]
    pipeline.write_text(yaml.safe_dump(doc), encoding="utf-8")
    (repo / "log-cases.jsonl").write_text("{}\n", encoding="utf-8")
    configure(flags={"calibration", "logs", "plan", "spend", "round", "write", "pr"}, approver="accept", audit_path=tmp_path / "a.jsonl")
    result = run_flow(
        design_path=None,
        example_dir=repo,
        out_dir=tmp_path / "flow",
        config_path=repo / "model-selector.yaml",
        offline=True,
        budget=2.0,
        logs=[_logs(repo)],
        repo=repo,
        open_pr=False,
    )
    assert result["status"] == "complete"
    saved = yaml.safe_load(pipeline.read_text(encoding="utf-8"))
    assert saved.get("cases")
    assert saved["cases"][0]["id"] == "user-1"
    assert (repo / "log-cases.jsonl").exists()


def test_offline_mock_has_no_domain_words():
    text = (ROOT / "src" / "model_selector" / "providers" / "mock.py").read_text(encoding="utf-8").lower()
    assert "contractor" not in text
    assert "admin access" not in text
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "domain words" in readme
    assert "contractor" in readme

