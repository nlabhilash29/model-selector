"""Ordered developer approval flow. Each approval is recorded in the repo."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from model_selector.config import dump_yaml, load_yaml
from model_selector.gates import require
from model_selector.interactive import stdin_is_interactive
from model_selector.pii import scrub
from model_selector.privacy import restrict_file
from model_selector.runtime.calibration import (
    approve_calibration,
    build_calibration,
    load_calibration,
    render_calibration,
    unapproved_steps,
    write_calibration,
)
from model_selector.runtime.plugin import load_plugin

ORDER = (
    "calibration",
    "logs",
    "plan",
    "spend",
    "round",
    "pr",
)


def record_repo_approval(repo_dir: Path, gate: str, *, approver: str, summary: dict[str, Any]) -> Path:
    """Append a reviewed approval to approvals.yaml in the repo. Never stores raw records."""
    path = Path(repo_dir) / "approvals.yaml"
    doc = load_yaml(path) if path.exists() else {"version": 1, "kind": "developer-approvals", "gates": []}
    doc.setdefault("gates", []).append(
        {
            "gate": gate,
            "approver": approver,
            "approved_at": datetime.now(timezone.utc).isoformat(),
            "summary": {k: v for k, v in summary.items() if k not in {"input", "raw", "prompt", "content"}},
        }
    )
    dump_yaml(path, doc)
    restrict_file(path)
    return path


def _count_log_records(logs: list[Path]) -> int:
    count = 0
    for path in logs:
        from model_selector.limits import MAX_LOG_BYTES, read_text_limited

        text = read_text_limited(Path(path), MAX_LOG_BYTES)
        count += sum(1 for line in text.splitlines() if line.strip())
    return count


def _write_draft_pipeline(repo: Path) -> Path:
    from model_selector.scanners.scan import scan_repo

    sites = scan_repo(repo)
    steps = []
    seen = set()
    for site in sites:
        step_id = site.step or Path(site.file).stem
        if step_id in seen:
            continue
        seen.add(step_id)
        from model_selector.infer import infer_task_type

        steps.append(
            {
                "id": step_id,
                "text": f"Model call {step_id} in {site.file}",
                "task_type": infer_task_type(f"{step_id} {site.prompt or ''} {site.prompt_file or ''}"),
                "model": site.model,
                "prompt_file": site.prompt_file,
                "config_file": site.config_file,
                "config_key": site.config_key,
            }
        )
    path = Path(repo) / "pipeline.yaml"
    dump = {
        "kind": "pipeline",
        "id": Path(repo).name,
        "draft": True,
        "units": [{"id": Path(repo).name, "steps": steps}],
    }
    import yaml

    path.write_text(yaml.safe_dump(dump, sort_keys=False), encoding="utf-8")
    return path


def run_calibration_cli(example_dir: Path, *, approve: bool, approver: str, changes: list[str]) -> dict[str, Any]:
    from model_selector.runtime.plugin import example_has_runtime

    if not example_has_runtime(example_dir):
        draft = _write_draft_pipeline(Path(example_dir))
        print(f"Wrote draft pipeline from the scan: {draft}. Confirm it before approving.", file=sys.stderr)
    plugin = load_plugin(example_dir)
    path = Path(example_dir) / "calibration.yaml"
    calibration = build_calibration(plugin.units(), load_calibration(path))
    print(render_calibration(calibration), file=sys.stderr)
    parsed = {}
    for item in changes:
        if "=" not in item:
            raise RuntimeError(f"change must look like unit.step=code, got {item}")
        key, handling = item.split("=", 1)
        parsed[key.strip()] = handling.strip()
    from model_selector.interactive import stdin_is_interactive

    if not approve and stdin_is_interactive():
        from model_selector.interactive import ask

        answer = ask("Accept the suggested split? [y] accept / [e] edit / [n] reject: ", optional=True).strip().lower()
        if answer in {"y", "yes"}:
            approve = True
        elif answer in {"e", "edit"}:
            raw = ask("Change steps as unit.step=code|decision|small|frontier, comma separated: ", optional=True).strip()
            for item in [part.strip() for part in raw.split(",") if part.strip()]:
                if "=" not in item:
                    raise RuntimeError(f"change must look like unit.step=code, got {item}")
                key, handling = item.split("=", 1)
                parsed[key.strip()] = handling.strip()
            approve = True
        else:
            write_calibration(path, calibration)
            return {"status": "rejected", "calibration": str(path), "pending": calibration.get("pending")}
    if approve:
        calibration = approve_calibration(calibration, approver=approver, changes=parsed)
        write_calibration(path, calibration)
        record_repo_approval(
            Path(example_dir),
            "calibration",
            approver=approver,
            summary={"pending": 0, "units": len(plugin.units())},
        )
        return {"status": "approved", "calibration": str(path), "pending": 0}
    write_calibration(path, calibration)
    return {
        "status": "awaiting_calibration_approval",
        "calibration": str(path),
        "pending": calibration.get("pending"),
        "unapproved": unapproved_steps(calibration)[:20],
    }


def run_runtime_cli(example_dir: Path, *, out_dir: Path, offline: bool, dry_run: bool) -> dict[str, Any]:
    cases_path = Path(out_dir) / "log-cases.jsonl"
    plugin = load_plugin(example_dir, cases_path=cases_path if cases_path.exists() else None)
    plan = plugin.dry_run(offline=offline)
    print(plan.get("calibration_text") or "", file=sys.stderr)
    print("Run plan and cost estimate (no model calls yet)", file=sys.stderr)
    print(json.dumps({"estimated_cost_usd": plan.get("estimated_cost_usd"), "steps": plan.get("plan")}, indent=2), file=sys.stderr)
    if dry_run:
        return {
            "status": "dry-run",
            "estimated_cost_usd": plan.get("estimated_cost_usd"),
            "calibration_pending": (plan.get("calibration") or {}).get("pending"),
            "plan": plan.get("plan"),
        }
    missing = unapproved_steps(plan.get("calibration") or {})
    if missing:
        raise RuntimeError("Unapproved calibration steps are not run. Approve calibration first.")
    require("calibration", {"pending": 0, "example": str(example_dir)})
    require("plan", {"estimated_cost_usd": plan.get("estimated_cost_usd")})
    if not offline:
        require("spend", {"estimated_usd": plan.get("estimated_cost_usd"), "cap_usd": plan.get("estimated_cost_usd")})
    report = plugin.run(offline=offline, out_dir=out_dir, require_calibration=True)
    return {
        "status": "complete",
        "report": str(out_dir / "runtime-report.md"),
        "kind": report.get("kind"),
    }


def run_flow(
    *,
    design_path: Path | None,
    example_dir: Path | None,
    out_dir: Path,
    config_path: Path | None,
    offline: bool,
    budget: float | None,
    logs: list[Path],
    repo: Path | None,
    open_pr: bool,
    per_run_cost_limit: float | None = None,
    per_step_targets: bool = False,
) -> dict[str, Any]:
    """Walk the six owner gates in order. Stop at the first gate that is not approved."""
    example = Path(example_dir) if example_dir else (Path(design_path).parent if design_path else None)
    if example is None:
        raise RuntimeError("flow needs a design doc or --example")
    record_dir = repo or example
    steps = []
    from model_selector.runtime.plugin import example_has_runtime

    if not example_has_runtime(example):
        _write_draft_pipeline(example)
    plugin = load_plugin(example)

    calibration = build_calibration(plugin.units(), load_calibration(example / "calibration.yaml"))
    print(render_calibration(calibration), file=sys.stderr)
    missing = unapproved_steps(calibration)
    require("calibration", {"pending": len(missing), "example": str(example)})
    calibration = approve_calibration(calibration, approver=_approver())
    write_calibration(example / "calibration.yaml", calibration)
    record_repo_approval(record_dir, "calibration", approver=_approver(), summary={"pending": 0})
    steps.append("calibration")

    if logs:
        require(
            "logs",
            {
                "sources": ["files"],
                "record_count_estimate": _count_log_records(logs),
                "scrub_summary": "Records are scrubbed locally after approval. Raw text is not printed.",
                "raw_view": False,
            },
        )
        for path in logs:
            scrub(Path(path).read_text(encoding="utf-8"))
        cases_path = _store_log_cases(example, logs, config_path, out_dir)
        plugin = load_plugin(example, cases_path=cases_path)
        record_repo_approval(record_dir, "logs", approver=_approver(), summary={"files": len(logs), "scrubbed": True})
        steps.append("logs")

    from model_selector.reasoned_flow import approve_flow, draft_flow, reasoned_flow_enabled
    from model_selector.scanners.scan import scan_repo

    cfg_for_flow = {}
    if config_path and Path(config_path).exists():
        from model_selector.config import load_yaml

        cfg_for_flow = load_yaml(Path(config_path))
    declared = []
    if design_path and Path(design_path).is_file():
        from model_selector.design import parse_design_file

        declared = parse_design_file(Path(design_path))
    if declared:
        print(f"Using the {len(declared)} step(s) written in the design document.", file=sys.stderr)
        if not offline:
            require(
                "design-send",
                {
                    "model": cfg_for_flow.get("reasoning_model"),
                    "gateway": cfg_for_flow.get("reasoning_provider"),
                    "purpose": "candidate suggestion",
                    "files": [{"file": Path(design_path).name}],
                },
            )
            steps.append("design-send")
    elif reasoned_flow_enabled(cfg_for_flow, 1, None) and not offline:
        sites = scan_repo(example)
        draft_flow(sites, [example], cfg=cfg_for_flow, offline=False, out_dir=out_dir)
        steps.append("flow-send")
        approve_flow(out_dir)
        steps.append("flow")
    elif reasoned_flow_enabled(cfg_for_flow, 1, None) and offline:
        print("Offline mode uses the static call-site list. No code was sent.", file=sys.stderr)

    plan = plugin.dry_run(offline=offline)
    print("Run plan:", file=sys.stderr)
    print(json.dumps({"estimated_cost_usd": plan.get("estimated_cost_usd"), "budget": budget}, indent=2), file=sys.stderr)
    from model_selector.ranking import RANKING_HELP, RankingRequired, require_ranking

    print(RANKING_HELP, file=sys.stderr)
    from model_selector.runstate import resolve_settings

    if config_path and not Path(config_path).exists():
        raise FileNotFoundError(f"Config file is missing: {config_path}. Pass --config with an existing model-selector.yaml.")
    cfg = resolve_settings(
        config_path=config_path,
        out_dir=out_dir,
        offline=offline,
        budget=budget,
        per_run_cost_limit=per_run_cost_limit,
        per_step_targets=per_step_targets,
        interactive=stdin_is_interactive(),
        tasks=plugin.tasks(),
    )
    from model_selector.firstrun import confirm_setup

    confirm_setup(
        cfg,
        repos=[Path(example)],
        offline=offline,
        design=str(design_path) if design_path else None,
        interactive=stdin_is_interactive(),
        config_path=config_path,
    )
    try:
        policy = require_ranking(cfg)
    except RankingRequired:
        raise
    from model_selector.reasoner import reasoning_summary

    plan_summary = {
        "estimated_cost_usd": plan.get("estimated_cost_usd"),
        "budget_usd": cfg.get("budget_usd"),
        "ranking": policy,
        **reasoning_summary(cfg if not offline else {}),
    }
    if offline:
        plan_summary.update(
            {
                "reasoning_model": "offline-mock",
                "reasoning_provider": "mock",
                "reasoning_model_source": "offline",
                "reasoning_provider_source": "offline",
                "notice": "Offline test output. This is not a real plan.",
            }
        )
    require("plan", plan_summary)
    record_repo_approval(record_dir, "plan", approver=_approver(), summary=plan_summary)
    steps.append("plan")

    if cfg.get("budget_usd") is None:
        raise RuntimeError("flow needs --budget or budget_usd in the config. There is no default spend cap.")
    cap = float(cfg["budget_usd"])
    estimate = float(plan.get("estimated_cost_usd") or 0.0)
    if estimate <= 0 and config_path:
        estimate = _audit_estimate(example, config_path, offline, cap, out_dir)
    if not offline:
        from model_selector.config import candidates_from_config, load_config
        from model_selector.modelcheck import announce, filter_listed_candidates

        live_cfg = load_config(config_path, offline=False) if config_path else {}
        _kept, messages = filter_listed_candidates(candidates_from_config(live_cfg), offline=False)
        announce(messages)
    if estimate > cap + 1e-12:
        require("spend", {"estimated_usd": estimate, "cap_usd": cap, "over_cap": True})
        raise RuntimeError(f"Estimate ${estimate:.4f} is over the approved budget ${cap:.4f}. Paused. No calls were made.")
    require("spend", {"estimated_usd": estimate, "cap_usd": cap, "over_cap": False})
    record_repo_approval(record_dir, "spend", approver=_approver(), summary={"estimated_usd": estimate, "cap_usd": cap})
    steps.append("spend")

    from model_selector.gates import current
    from model_selector.modes import audit

    if logs:
        current().flags.add("logs")
    evaluated = audit(
        example,
        out_dir=out_dir,
        config_path=config_path,
        offline=offline,
        logs=logs,
        budget=cap,
        resume=True,
        declared_tasks=declared or None,
    )
    decisions = Path(evaluated.get("decisions") or out_dir / "model-decisions.yaml")
    missed = _missed_from_decisions(decisions)
    if missed:
        require("round", {"missed_steps": missed, "auto_advance": False, "targets_relaxed": False})
        record_repo_approval(record_dir, "round", approver=_approver(), summary={"missed_steps": missed})
        steps.append("round")

    if open_pr:
        if not repo:
            raise RuntimeError("flow --open-pr needs --repo")
        from model_selector.modes import apply

        written = apply(decisions, out_dir=out_dir / "adapters", repo=repo, open_pr=True)
        record_repo_approval(record_dir, "pr", approver=_approver(), summary={"merge": False, "pr": written.get("pull_request")})
        steps.append("write")
        steps.append("pr")
        return {"status": "pr_opened", "gates": steps, "pull_request": written.get("pull_request"), "merged": False}

    return {
        "status": "complete",
        "gates": steps,
        "report": (evaluated.get("report") or {}).get("markdown"),
        "decisions": str(decisions),
        "missed_steps": missed,
        "merged": False,
    }


def _audit_estimate(example: Path, config_path: Path, offline: bool, cap: float, out_dir: Path | None = None) -> float:
    from model_selector.budget import estimate_run
    from model_selector.config import candidates_from_config, load_config
    from model_selector.runtime.plugin import load_plugin

    cfg = load_config(config_path, offline=offline)
    cfg["budget_usd"] = cap
    cases_path = Path(out_dir) / "log-cases.jsonl" if out_dir else None
    plugin = load_plugin(example, cases_path=cases_path if cases_path and cases_path.exists() else None)
    tasks = plugin.tasks()
    cases = plugin.cases()
    if not tasks or not any(cases.values()):
        return 0.0
    plan = estimate_run(
        tasks,
        cases,
        candidates_from_config(cfg),
        int(cfg.get("repeats") or 1),
        cap,
        judge_model=str(cfg.get("judge_model") or ""),
        max_cases_per_task=cfg.get("max_cases_per_task"),
        offline=offline,
    )
    return float(plan.estimated_usd)


def _store_log_cases(example: Path, logs: list[Path], config_path: Path | None, out_dir: Path) -> Path:
    """After the logs gate, store scrubbed step cases with the other run outputs."""
    from model_selector.datasources.base import load_inputs
    from model_selector.pii import scrub
    from model_selector.runstate import pick_expected

    pipeline = Path(example) / "pipeline.yaml"
    cases_path = Path(out_dir) / "log-cases.jsonl"
    if not pipeline.exists():
        return cases_path
    doc = load_yaml(pipeline) or {}
    mapping = {}
    if config_path and Path(config_path).exists():
        mapping = (load_yaml(config_path) or {}).get("log_mapping") or {}
    cases = []
    for path in logs:
        for row in load_inputs([path], mapping=mapping, scrub_pii=False):
            if row.get("input") is None or not row.get("task_id"):
                continue
            cases.append(
                {
                    "id": f"{row.get('task_id')}-{len(cases)+1}",
                    "task_id": row.get("task_id"),
                    "input": scrub(row.get("input")),
                    "expected": scrub(pick_expected(row.get("expected"))),
                }
            )
    cases_path = Path(out_dir) / "log-cases.jsonl"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    cases_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cases), encoding="utf-8")
    restrict_file(cases_path)
    leftover = Path(example) / "log-cases.jsonl"
    marker = Path(example) / ".model-selector-log-cases"
    if leftover.exists() and marker.exists():
        leftover.unlink()
        marker.unlink()
    if doc.get("cases") and doc.get("cases_written_by") == "model-selector":
        doc.pop("cases", None)
        doc.pop("cases_written_by", None)
        dump_yaml(pipeline, doc)
    return cases_path


def _missed_from_decisions(path: Path) -> list[str]:
    if not path.exists():
        return []
    from model_selector.decisions import read_decisions

    missed = []
    for task in read_decisions(path).get("tasks") or []:
        pick = task.get("pick") or {}
        if not pick.get("model"):
            missed.append(str(task.get("task_id")))
    return missed


def _approver() -> str:
    from model_selector.gates import current

    return current().approver
