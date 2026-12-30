"""Human-in-the-loop model selection. Nothing runs until the developer approves the plan."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from model_selector.budget import estimate_run
from model_selector.config import dump_yaml, estimate_safety_margin, load_config, load_yaml, synthetic_count
from model_selector.design import parse_design_file
from model_selector.engine import MIN_CASES_TO_RECOMMEND, run_eval, save_run
from model_selector.importers.base import import_evals
from model_selector.interactive import stdin_is_interactive
from model_selector.live_catalog import build_live_catalog
from model_selector.models import Candidate, EvalCase, TaskSpec
from model_selector.privacy import restrict_dir, restrict_file, safe_write_text
from model_selector.reasoner import Reasoner, get_reasoner, resolve_reasoning
from model_selector.report.render import write_report
from model_selector.synth import cases_from_examples, generate_synthetic
from model_selector.workspace import write_eval_files

DEFAULT_MAX_ROUNDS = 3
NO_MODEL_MESSAGE = "No model meets the target yet"


def accuracy_target_for(task: TaskSpec, cfg: dict[str, Any] | None = None) -> float:
    """Use the step override when one was set, otherwise the global accuracy target."""
    cfg = cfg or {}
    from model_selector.runstate import step_override

    override = step_override(cfg, task.id, task.name)
    if override.get("accuracy") is not None:
        return float(override["accuracy"])
    default = ((cfg.get("targets") or {}).get("default") or {})
    if default.get("accuracy") is not None:
        return float(default["accuracy"])
    if cfg.get("quality_bar") is not None:
        return float(cfg["quality_bar"])
    if task.quality_bar is not None:
        return float(task.quality_bar)
    raise RuntimeError("targets.default.accuracy is required. There is no default.")


def latency_target_for(task: TaskSpec, cfg: dict[str, Any] | None = None) -> float:
    cfg = cfg or {}
    from model_selector.runstate import step_override

    override = step_override(cfg, task.id, task.name)
    if override.get("latency_ms") is not None:
        return float(override["latency_ms"])
    default = ((cfg.get("targets") or {}).get("default") or {})
    if default.get("latency_ms") is not None:
        return float(default["latency_ms"])
    if cfg.get("latency_budget_ms") is not None:
        return float(cfg["latency_budget_ms"])
    if task.latency_budget_ms:
        return float(task.latency_budget_ms)
    raise RuntimeError("targets.default.latency_ms is required. There is no default.")


def run_loop(
    design_path: Path | None = None,
    *,
    out_dir: Path,
    config_path: Path | None = None,
    offline: bool = False,
    budget: float | None = None,
    approve_plan: bool = False,
    continue_loop: bool = False,
    next_round_path: Path | None = None,
    approve_round: bool = False,
    evals_dir: Path | None = None,
    max_rounds: int | None = None,
    reasoner: Reasoner | None = None,
    provider=None,
    per_step_targets: bool = False,
    per_run_cost_limit: float | None = None,
) -> dict[str, Any]:
    from model_selector.runstate import resolve_settings

    cfg = resolve_settings(
        config_path=config_path,
        out_dir=out_dir,
        offline=offline,
        budget=budget,
        per_run_cost_limit=per_run_cost_limit,
        per_step_targets=per_step_targets,
        interactive=stdin_is_interactive(),
        resume=continue_loop,
    )
    from model_selector.ranking import RankingRequired, require_ranking

    from model_selector.firstrun import confirm_setup

    confirm_setup(cfg, offline=offline, interactive=stdin_is_interactive(), config_path=config_path)
    try:
        require_ranking(cfg)
    except RankingRequired:
        raise
    if not cfg.get("max_rounds") and max_rounds is None:
        raise RuntimeError("max_rounds is required in the config. There is no default.")
    restrict_dir(out_dir)
    state_path = out_dir / "loop-state.json"
    if continue_loop:
        return _continue_loop(
            out_dir=out_dir,
            cfg=cfg,
            offline=offline,
            next_round_path=next_round_path,
            approve_round=approve_round,
            reasoner=reasoner,
            provider=provider,
        )
    if design_path is None:
        raise RuntimeError("loop needs a design doc unless --continue is set")
    tasks = parse_design_file(design_path)
    design_tasks = list(tasks)
    if not tasks:
        print("This document has no explicit model-call sections. Add those sections, or confirm the headings in the design.", file=sys.stderr)
    runtime_dir = Path(design_path).parent
    from model_selector.runtime.plugin import example_has_runtime, load_plugin

    from model_selector.runtime.plugin import is_caseless_draft

    # A caseless draft that misses a step written in the design is not used.
    declared_ids = [task.id for task in design_tasks]
    if example_has_runtime(runtime_dir) and not (design_tasks and is_caseless_draft(runtime_dir, declared_ids)):
        from model_selector.runtime.calibration import build_calibration, load_calibration, render_calibration, unapproved_steps

        plugin = load_plugin(runtime_dir)
        tasks = plugin.tasks()
        from model_selector.scanners.scan import scan_repo
        from model_selector.modes import _tasks_from_sites

        scanned = _tasks_from_sites(scan_repo(runtime_dir))
        if scanned:
            for task in tasks:
                match = next((row for row in scanned if row.id == task.id or row.name == task.id), None)
                if match is None:
                    from model_selector.runstate import steps_match

                    match = next((row for row in scanned if steps_match(row.id, task.id)), None)
                if match:
                    task.task_type = match.task_type
                    task.grader = match.grader
                    task.prompt = task.prompt or match.prompt
        stored = load_calibration(runtime_dir / "calibration.yaml")
        calibration = build_calibration(plugin.units(), stored)
        print(render_calibration(calibration), file=sys.stderr)
        missing = unapproved_steps(calibration)
        if missing and approve_plan:
            raise RuntimeError(
                "Approve step calibration before the selection loop runs. "
                "Unapproved steps: " + ", ".join(missing[:8])
            )
        runtime_cases = plugin.cases()
        if any(runtime_cases.values()):
            cfg["_runtime_cases"] = runtime_cases
        from model_selector.runstate import steps_match

        for task in tasks:
            if task.examples:
                continue
            matched = next((row for row in design_tasks if steps_match(row.id, task.id)), None)
            if matched and matched.examples:
                task.examples = list(matched.examples)
    if not tasks:
        raise RuntimeError(f"No tasks inferred from {design_path}")
    from model_selector.runstate import prepare_tasks, resolve_settings

    cfg = resolve_settings(
        config_path=config_path,
        out_dir=out_dir,
        offline=offline,
        budget=budget,
        per_run_cost_limit=per_run_cost_limit,
        per_step_targets=per_step_targets,
        interactive=stdin_is_interactive(),
        resume=True,
        tasks=tasks,
    )
    preview_cases = cfg.get("_runtime_cases") or _preview_cases(tasks, evals_dir=evals_dir)
    preview_cases = prepare_tasks(tasks, preview_cases, cfg, repo=runtime_dir)
    catalog = build_live_catalog(offline=offline, live=not offline)
    if not offline:
        from model_selector.reasoner import ensure_reasoning_model

        cfg["_out_dir"] = str(out_dir)
        ensure_reasoning_model(cfg, offline=False, config_path=config_path)
    if not offline and reasoner is None:
        from model_selector.gates import require

        require(
            "design-send",
            {
                "model": cfg.get("reasoning_model"),
                "gateway": cfg.get("reasoning_provider"),
                "purpose": "candidate suggestion",
                "files": [{"file": Path(design_path).name}],
            },
        )
    if not offline and reasoner is None:
        from model_selector.modes import _filter_catalog_to_reachable

        catalog = _filter_catalog_to_reachable(catalog)[0]
    active_reasoner = get_reasoner(cfg, offline=offline, override=reasoner)
    # Plan estimates use the examples already in the design. Extra synthetic cases
    # are generated only after the developer approves the plan.
    preview_cases = cfg.get("_runtime_cases") or _preview_cases(tasks, evals_dir=evals_dir)
    plan_path = out_dir / "selection-plan.yaml"
    if plan_path.exists():
        plan = load_yaml(plan_path)
    else:
        plan = build_selection_plan(
            tasks,
            preview_cases,
            cfg,
            catalog=catalog,
            reasoner=active_reasoner,
            offline=offline,
            max_rounds=max_rounds,
            loop_budget=float(cfg["budget_usd"]),
        )
        plan["design"] = str(design_path)
        _write_plan(out_dir, plan)
    print(render_plan_screen(plan), file=sys.stderr)
    from model_selector.ranking import RANKING_HELP, RankingRequired, require_ranking

    print(RANKING_HELP, file=sys.stderr)
    try:
        policy = require_ranking(cfg)
    except RankingRequired:
        raise
    plan["ranking"] = policy
    print(f"Chosen priority: {policy['priority']}. Limits: {policy['limits']}.", file=sys.stderr)
    from model_selector.gates import ApprovalRequired, current, require

    try:
        if approve_plan:
            current().flags.add("plan")
        if approve_plan or stdin_is_interactive():
            from model_selector.reasoner import reasoning_summary

            require(
                "plan",
                {
                    "priority": policy.get("priority"),
                    "limits": policy.get("limits"),
                    "max_rounds": plan.get("max_rounds"),
                    **reasoning_summary(cfg if not offline else {}),
                    **(
                        {
                            "reasoning_model": "offline-mock",
                            "reasoning_provider": "mock",
                            "reasoning_model_source": "offline",
                            "reasoning_provider_source": "offline",
                            "notice": "Offline test output. This is not a real plan.",
                        }
                        if offline
                        else {}
                    ),
                },
            )
        else:
            raise ApprovalRequired("plan")
    except ApprovalRequired:
        _write_state(
            state_path,
            {
                "status": "awaiting_plan_approval",
                "design": str(design_path),
                "round": 0,
                "spent_usd": 0.0,
            },
        )
        if stdin_is_interactive():
            print(
                f"Nothing was run. To change the models, edit {out_dir / 'selection-plan.yaml'} and run the same command again.",
                file=sys.stderr,
            )
        return {
            "status": "awaiting_plan_approval",
            "plan": str(out_dir / "selection-plan.yaml"),
            "screen": str(out_dir / "selection-plan.md"),
        }
    plan["approved"] = True
    _write_plan(out_dir, plan)
    from model_selector.runtime.flow_gates import record_repo_approval

    record_repo_approval(
        out_dir,
        "plan",
        approver="plan-approval",
        summary={"ranking": plan.get("ranking"), "max_rounds": plan.get("max_rounds"), "loop_budget_usd": plan.get("loop_budget_usd")},
    )
    cases_by_task = cfg.get("_runtime_cases") or _build_cases(tasks, cfg, offline=offline, evals_dir=evals_dir)
    from model_selector.runstate import prepare_tasks

    runtime_dir = Path(plan.get("design") or ".").parent
    cases_by_task = prepare_tasks(tasks, cases_by_task, cfg, repo=runtime_dir)
    for step in plan.get("steps") or []:
        match = next((task for task in tasks if task.id == step.get("task_id")), None)
        if match:
            step["task_type"] = match.task_type
    return _run_round(
        tasks=tasks,
        cases_by_task=cases_by_task,
        plan=plan,
        cfg=cfg,
        out_dir=out_dir,
        offline=offline,
        catalog=catalog,
        reasoner=active_reasoner,
        provider=provider,
        round_number=1,
        spent_usd=0.0,
    )


def build_selection_plan(
    tasks: list[TaskSpec],
    cases_by_task: dict[str, list[EvalCase]],
    cfg: dict[str, Any],
    *,
    catalog: dict[str, Any],
    reasoner: Reasoner,
    offline: bool,
    max_rounds: int | None,
    loop_budget: float,
) -> dict[str, Any]:
    repeats = int(cfg.get("repeats") or 1)
    steps = []
    for task in tasks:
        target = accuracy_target_for(task, cfg)
        latency = latency_target_for(task, cfg)
        limits = {
            "accuracy_target": target,
            "max_latency_ms": latency,
            "task_type": task.task_type,
            "volume": task.volume,
            "cost_sensitivity": task.cost_sensitivity,
        }
        suggestions = reasoner.suggest_candidates(task, catalog, limits)
        if not offline:
            from model_selector.modes import _map_suggestions_to_keyed_gateways

            suggestions = _map_suggestions_to_keyed_gateways(suggestions, cfg)
            from model_selector.modes import _drop_unreachable

            suggestions = _drop_unreachable(suggestions)[0]
        candidates = []
        for item in suggestions:
            raw = dict(item.get("candidate") or {})
            if not raw.get("model"):
                continue
            raw.setdefault("id", f"{task.id}:{raw.get('model')}")
            raw.setdefault("tier", raw.get("class") or "small")
            cand = Candidate.from_dict(raw)
            estimate = _candidate_run_cost(task, cases_by_task.get(task.id) or [], cand, repeats, cfg)
            candidates.append(
                {
                    "candidate": cand.to_dict(),
                    "why": item.get("why"),
                    "role": item.get("role") or "primary",
                    "source": item.get("source"),
                    "estimated_cost_usd": estimate,
                    "estimated_latency_ms": raw.get("prior_latency_ms") or cand.cost_per_request,
                    "context_window": raw.get("context_window"),
                }
            )
        steps.append(
            {
                "task_id": task.id,
                "task_type": task.task_type,
                "accuracy_target": target,
                "max_latency_ms": latency,
                "ranking": cfg.get("ranking"),
                "candidates": candidates,
                "status": "pending",
            }
        )
    return {
        "version": 1,
        "kind": "selection-plan",
        "approved": False,
        "max_rounds": int(max_rounds or cfg.get("max_rounds") or 0),
        "loop_budget_usd": float(loop_budget),
        "test_budget_usd": float(loop_budget),
        "per_run_cost_limit_usd": cfg.get("per_run_cost_limit_usd"),
        "targets": cfg.get("targets"),
        "offline": offline,
        "reasoning": {
            "model": "offline-mock" if offline else resolve_reasoning(cfg)["model"],
            "provider": "mock" if offline else resolve_reasoning(cfg)["provider"],
            "model_source": "offline" if offline else (cfg.get("_reasoning_model_source") or ""),
            "provider_source": "offline" if offline else (cfg.get("_reasoning_provider_source") or ""),
            "fallback": "offline-test-only" if offline else "none",
        },
        "steps": steps,
        "priors_notice": (
            "Cost and latency on this screen are estimates. A candidate becomes the pick "
            "only after measured results meet the accuracy target. The optional production "
            "cost limit applies to the whole agent run, not to one step. A slower reply is flagged, not rejected. The accuracy target is never relaxed automatically."
        ),
    }


def render_plan_screen(plan: dict[str, Any]) -> str:
    reasoning = plan.get("reasoning") or {}
    lines = [
        "Selection plan (nothing runs until you approve it)",
        (
            f"Reasoning model: {reasoning.get('model')} ({reasoning.get('provider')}), "
            f"model from {reasoning.get('model_source') or 'unset'}, "
            f"provider from {reasoning.get('provider_source') or 'unset'}"
        ),
        f"Max rounds: {plan.get('max_rounds')}",
        f"Test budget: ${float(plan.get('test_budget_usd') or plan.get('loop_budget_usd') or 0):.4f}",
        (
            f"Production cost limit per agent run: ${float(plan['per_run_cost_limit_usd']):.4f}"
            if plan.get("per_run_cost_limit_usd") is not None
            else "Production cost limit per agent run: none"
        ),
        plan.get("priors_notice") or "",
        "",
    ]
    for step in plan.get("steps") or []:
        lines += [
            f"Step {step.get('task_id')} ({step.get('task_type')})",
            f"  Accuracy target: {float(step.get('accuracy_target') or 0):.0%}",
            f"  Slowest acceptable reply: {step.get('max_latency_ms')} ms",
            "  Starting candidates:",
        ]
        for item in step.get("candidates") or []:
            cand = item.get("candidate") or {}
            lines.append(
                f"    - {cand.get('model')} ({cand.get('provider')}): {item.get('why')} "
                f"[est. ${float(item.get('estimated_cost_usd') or 0):.4f}, "
                f"~{item.get('estimated_latency_ms')} ms]"
            )
        lines.append("")
    lines.append("Edit selection-plan.yaml to change targets, limits, candidates, max rounds, or the loop budget.")
    return "\n".join(lines) + "\n"


def decide_against_targets(
    step: dict[str, Any],
    results: list[dict[str, Any]],
    candidates: list[Candidate],
    *,
    min_cases: int = 0,
) -> dict[str, Any]:
    """Rank models with the user's chosen priority and hard or soft limits."""
    from model_selector.ranking import eligible, flag_text, limit_misses, require_ranking, sort_key

    if step.get("accuracy_target") is None or step.get("max_latency_ms") is None:
        raise RuntimeError("Each step needs accuracy_target and max_latency_ms. There is no default.")
    policy = require_ranking({"ranking": step.get("ranking")})
    target = float(step["accuracy_target"])
    max_cost = 0.0
    max_latency = float(step["max_latency_ms"])
    by_id = {c.id: c for c in candidates}
    scored = []
    for row in results:
        quality = float(row.get("quality") or 0.0)
        cost = float(row.get("cost_usd") or 0.0)
        latency = float(row.get("latency_p95_ms") or row.get("latency_p50_ms") or 0.0)
        item = {**row, "quality": quality, "cost_usd": cost, "latency_ms": latency}
        misses = limit_misses(item, accuracy=target, max_cost=max_cost, max_latency=max_latency)
        item["limit_misses"] = misses
        item["meets_target"] = eligible(item, policy, misses)
        item["slower_than_limit"] = "latency" in misses
        item["flag"] = flag_text(misses, policy, max_latency=max_latency, max_cost=max_cost, accuracy=target)
        scored.append(item)
    winners = [r for r in scored if r["meets_target"]]
    winners.sort(key=lambda r: sort_key(r, policy))
    closest = None
    if scored:
        closest = sorted(
            scored,
            key=lambda r: (
                abs(target - r["quality"]) if r["quality"] < target else 0.0,
                0 if r["latency_ms"] <= max_latency else 1,
                -r["quality"],
            ),
        )[0]
    n_cases = int((winners[0] if winners else {}).get("n_cases") or 0)
    if 0 < n_cases < min_cases:
        word = "test case" if n_cases == 1 else "test cases"
        return {
            "status": "missed",
            "needs_human": True,
            "too_few_cases": True,
            "message": f"Not enough test cases to recommend a model: {n_cases} {word}, and at least {min_cases} are needed",
            "pick": {"candidate_id": None, "model": None, "tier": None, "provider": None},
            "closest": _closest_view(winners[0], by_id),
            "accuracy_target": target,
            "results": scored,
        }
    if winners:
        pick = winners[0]
        cand = by_id.get(pick.get("candidate_id"))
        return {
            "status": "met",
            "needs_human": False,
            "message": _primary_reason(pick, target, max_latency, policy),
            "pick": {
                "candidate_id": pick.get("candidate_id"),
                "model": cand.model if cand else pick.get("candidate_id"),
                "tier": cand.tier if cand else None,
                "provider": cand.provider if cand else None,
            },
            "closest": _closest_view(closest, by_id),
            "accuracy_target": target,
            "results": scored,
        }
    return {
        "status": "missed",
        "needs_human": True,
        "message": NO_MODEL_MESSAGE,
        "pick": {"candidate_id": None, "model": None, "tier": None, "provider": None},
        "closest": _closest_view(closest, by_id),
        "accuracy_target": target,
        "results": scored,
    }


def _continue_loop(
    *,
    out_dir: Path,
    cfg: dict[str, Any],
    offline: bool,
    next_round_path: Path | None,
    approve_round: bool,
    reasoner: Reasoner | None,
    provider,
) -> dict[str, Any]:
    state = _read_state(out_dir / "loop-state.json")
    if state.get("status") not in {"awaiting_round_review", "awaiting_plan_approval"}:
        if state.get("status") == "complete":
            return {"status": "complete", "report": str(out_dir / "report.md")}
        raise RuntimeError("No paused selection loop is waiting in this output directory")
    from model_selector.interactive import stdin_is_interactive

    if not next_round_path and stdin_is_interactive():
        next_round_path = _prompt_next_round(out_dir)
    if not next_round_path:
        if stdin_is_interactive():
            return {"status": "stopped", "reason": "developer_stopped", "review": str(out_dir / "round-review.md")}
        raise RuntimeError("The next round does not start on its own. Pass --next-round after you edit it.")
    from model_selector.gates import ApprovalRequired, current, require

    try:
        if approve_round:
            current().flags.add("round")
        if approve_round or stdin_is_interactive():
            require("round", {"auto_advance": False, "next_round": str(next_round_path)})
        else:
            raise ApprovalRequired("round")
    except ApprovalRequired:
        return {"status": "awaiting_round_review", "review": str(out_dir / "round-review.md")}
    plan = load_yaml(out_dir / "selection-plan.yaml")
    nxt = load_yaml(next_round_path)
    plan = _apply_next_round(plan, nxt, out_dir)
    _write_plan(out_dir, plan)
    design = Path(state.get("design") or "")
    tasks = _tasks_from_plan(plan) if plan.get("steps") else (parse_design_file(design) if design.exists() else [])
    tasks = _apply_prompt_edits(tasks, nxt)
    cases_by_task = _load_loop_cases(out_dir, tasks)
    from model_selector.runstate import align_cases

    cases_by_task = align_cases(tasks, cases_by_task)
    cases_by_task = _apply_case_edits(cases_by_task, nxt)
    from model_selector.runstate import prepare_tasks

    design_for_runtime = Path(state.get("design") or "")
    runtime_dir = design_for_runtime.parent if design_for_runtime.suffix else design_for_runtime
    cases_by_task = prepare_tasks(tasks, cases_by_task, cfg, repo=runtime_dir if design_for_runtime else None)
    if plan.get("targets"):
        cfg["targets"] = plan.get("targets")
    if plan.get("loop_budget_usd") is not None:
        cfg["budget_usd"] = plan.get("loop_budget_usd")
    if "per_run_cost_limit_usd" in plan:
        cfg["per_run_cost_limit_usd"] = plan.get("per_run_cost_limit_usd")
    if plan.get("ranking"):
        cfg["ranking"] = plan.get("ranking")
    catalog = build_live_catalog(offline=offline, live=not offline)
    active_reasoner = get_reasoner(cfg, offline=offline, override=reasoner)
    return _run_round(
        tasks=tasks,
        cases_by_task=cases_by_task,
        plan=plan,
        cfg=cfg,
        out_dir=out_dir,
        offline=offline,
        catalog=catalog,
        reasoner=active_reasoner,
        provider=provider,
        round_number=int(state.get("round") or 0) + 1,
        spent_usd=float(state.get("spent_usd") or 0.0),
        preserve_evals=not any(row.get("cases") for row in nxt.get("steps") or []),
    )


def _run_round(
    *,
    tasks: list[TaskSpec],
    cases_by_task: dict[str, list[EvalCase]],
    plan: dict[str, Any],
    cfg: dict[str, Any],
    out_dir: Path,
    offline: bool,
    catalog: dict[str, Any],
    reasoner: Reasoner,
    provider,
    round_number: int,
    spent_usd: float,
    preserve_evals: bool = False,
) -> dict[str, Any]:
    max_rounds = int(plan.get("max_rounds") or DEFAULT_MAX_ROUNDS)
    if plan.get("loop_budget_usd") is None and cfg.get("budget_usd") is None:
        raise RuntimeError("budget_usd is required. It is the test budget spend cap. There is no default.")
    loop_budget = float(plan.get("loop_budget_usd") or cfg.get("budget_usd"))
    pending_steps = [s for s in plan.get("steps") or [] if s.get("status") != "met"]
    pending_ids = {s.get("task_id") for s in pending_steps}
    run_tasks = [t for t in tasks if t.id in pending_ids]
    by_task = _candidates_from_plan(plan, pending_only=True)
    estimate = estimate_run(
        run_tasks,
        cases_by_task,
        [],
        int(cfg.get("repeats") or 1),
        loop_budget,
        judge_model=str(cfg.get("judge_model") or ""),
        safety_margin=estimate_safety_margin(cfg),
        candidates_by_task=by_task,
        max_cases_per_task=cfg.get("max_cases_per_task"),
        offline=offline,
    )
    remaining = loop_budget - spent_usd
    if estimate.estimated_usd > remaining + 1e-12:
        _write_state(
            out_dir / "loop-state.json",
            {
                "status": "budget_exhausted",
                "round": round_number - 1,
                "spent_usd": spent_usd,
                "design": str(plan.get("design") or ""),
            },
        )
        raise RuntimeError(
            f"Next round estimate ${estimate.estimated_usd:.4f} exceeds remaining loop budget "
            f"${remaining:.4f}. No calls were made."
        )
    cfg = dict(cfg)
    cfg["budget_usd"] = remaining
    cfg["checkpoint_path"] = str(out_dir / f"checkpoint-round-{round_number}.json")
    # Keep each step's accuracy target on the task so grading uses the approved bar.
    for task in run_tasks:
        step = next(s for s in pending_steps if s.get("task_id") == task.id)
        task.quality_bar = float(step.get("accuracy_target") or task.quality_bar)
        if step.get("prompt"):
            task.prompt = str(step.get("prompt"))
    eval_dir = out_dir / "evals"
    if not (preserve_evals and (eval_dir / "manifest.json").exists()):
        write_eval_files(eval_dir, tasks, cases_by_task)
    run = run_eval(
        run_tasks,
        cases_by_task,
        cfg,
        offline=offline,
        provider=provider,
        candidates_by_task=by_task,
    )
    spent_usd = round(spent_usd + float((run.get("budget") or {}).get("spent_usd") or 0.0), 6)
    decisions = []
    missed = []
    results_by_task: dict[str, list[dict[str, Any]]] = {}
    for row in run.get("results") or []:
        results_by_task.setdefault(row.get("task_id"), []).append(row)
    for step in plan.get("steps") or []:
        task_id = step.get("task_id")
        if step.get("status") == "met":
            decisions.append(step.get("decision") or {"task_id": task_id, "status": "met"})
            continue
        judged = decide_against_targets(
            {**step, "ranking": step.get("ranking") or plan.get("ranking")},
            results_by_task.get(task_id) or [],
            by_task.get(task_id) or [],
            min_cases=0 if offline else MIN_CASES_TO_RECOMMEND,
        )
        decision = {
            "task_id": task_id,
            "task_type": step.get("task_type"),
            "status": judged["status"],
            "needs_human": judged["needs_human"],
            "message": judged["message"],
            "pick": judged["pick"],
            "closest": judged["closest"],
            "accuracy_target": judged["accuracy_target"],
            "max_latency_ms": step.get("max_latency_ms"),
            "why": judged["message"]
            if judged["status"] == "met"
            else (
                f"{judged['message']}. Closest option: "
                f"{(judged.get('closest') or {}).get('model') or 'none'}."
            ),
            "evidence": _decision_evidence(judged),
        }
        step["status"] = judged["status"]
        step["decision"] = decision
        decisions.append(decision)
        if judged["status"] != "met":
            missed.append(step)
    from model_selector.runcost import evaluate_run_limit

    results_for_cost: dict[str, list[dict[str, Any]]] = {}
    for decision in decisions:
        evidence = decision.get("evidence") or {}
        results_for_cost[str(decision.get("task_id"))] = list(evidence.get("candidates") or [])
    policy = plan.get("ranking") or cfg.get("ranking") or {}
    cost_hard = str(((policy.get("limits") or {}).get("cost") or "must_meet")) in {"hard", "must_meet"}
    run_cost = evaluate_run_limit(
        decisions,
        results_for_cost,
        tasks,
        cases_by_task,
        cfg.get("per_run_cost_limit_usd") if cfg.get("per_run_cost_limit_usd") is not None else plan.get("per_run_cost_limit_usd"),
        cost_hard=cost_hard,
    )
    run_payload = {
        "budget": {
            **(run.get("budget") or {}),
            "cap_usd": loop_budget,
            "spent_usd": spent_usd,
        },
        "results": run.get("results") or [],
        "decisions": [_report_decision(d) for d in decisions],
        "selection_plan": {k: v for k, v in plan.items() if k != "steps"} | {"steps": [
            {k: v for k, v in s.items() if k != "decision"} for s in plan.get("steps") or []
        ]},
        "round": round_number,
        "loop": True,
        "test_budget_usd": plan.get("test_budget_usd") or plan.get("loop_budget_usd"),
        "per_run_cost_limit_usd": plan.get("per_run_cost_limit_usd"),
        "targets": plan.get("targets") or cfg.get("targets"),
        "run_cost": run_cost,
    }
    run_payload["ranking"] = plan.get("ranking")
    design_for_tables = Path(plan.get("design") or "")
    if design_for_tables:
        from model_selector.modes import _attach_scenario_tables

        _attach_scenario_tables(run_payload, design_for_tables, out_dir)
    from model_selector.modes import _save_answers

    _save_answers(out_dir, run_payload)
    from model_selector.config import dump_yaml as _dump
    from model_selector.decisions import empty_decisions

    doc = empty_decisions()
    doc["tasks"] = [_report_decision(d) for d in decisions]
    named = {cand.id: cand for group in _candidates_from_plan(plan, pending_only=False).values() for cand in group}
    for row in doc["tasks"]:
        measured = []
        for item in (row.get("evidence") or {}).get("candidates") or []:
            cand = named.get(item.get("candidate_id"))
            measured.append({**item, "model": cand.model, "provider": cand.provider} if cand else item)
        if measured:
            row["evidence"]["candidates"] = measured
        backup = (row.get("fallback") or {}).get("model")
        if not backup or backup == (row.get("pick") or {}).get("model"):
            row.pop("fallback", None)
    _dump(out_dir / "model-decisions.yaml", doc)
    write_report(out_dir, run_payload, title="Selection loop report")
    save_run(out_dir, run_payload)
    _write_plan(out_dir, plan)
    design = plan.get("design")
    if not missed:
        _write_state(
            out_dir / "loop-state.json",
            {"status": "complete", "round": round_number, "spent_usd": spent_usd, "design": design},
        )
        return {
            "status": "complete",
            "round": round_number,
            "report": str(out_dir / "report.md"),
            "spent_usd": spent_usd,
        }
    if round_number >= max_rounds or spent_usd >= loop_budget - 1e-12:
        _write_state(
            out_dir / "loop-state.json",
            {
                "status": "stopped",
                "reason": "max_rounds" if round_number >= max_rounds else "budget",
                "round": round_number,
                "spent_usd": spent_usd,
                "design": design,
            },
        )
        review = _write_review(
            out_dir,
            plan,
            missed,
            tasks,
            cases_by_task,
            run,
            catalog,
            reasoner,
            round_number,
            paused=False,
        )
        return {
            "status": "stopped",
            "reason": "max_rounds" if round_number >= max_rounds else "budget",
            "round": round_number,
            "report": str(out_dir / "report.md"),
            "review": review,
            "spent_usd": spent_usd,
        }
    review = _write_review(
        out_dir,
        plan,
        missed,
        tasks,
        cases_by_task,
        run,
        catalog,
        reasoner,
        round_number,
        paused=True,
    )
    _write_state(
        out_dir / "loop-state.json",
        {
            "status": "awaiting_round_review",
            "round": round_number,
            "spent_usd": spent_usd,
            "design": design,
        },
    )
    print(
        "Round paused. Review round-review.md, edit next-round.yaml, then re-run with --continue --approve-round.",
        file=sys.stderr,
    )
    return {
        "status": "awaiting_round_review",
        "round": round_number,
        "report": str(out_dir / "report.md"),
        "review": review,
        "next_round": str(out_dir / "next-round.yaml"),
        "spent_usd": spent_usd,
    }


def _write_review(
    out_dir: Path,
    plan: dict[str, Any],
    missed: list[dict[str, Any]],
    tasks: list[TaskSpec],
    cases_by_task: dict[str, list[EvalCase]],
    run: dict[str, Any],
    catalog: dict[str, Any],
    reasoner: Reasoner,
    round_number: int,
    *,
    paused: bool,
) -> str:
    by_id = {t.id: t for t in tasks}
    outputs_by_cand: dict[str, list[dict[str, Any]]] = {}
    for result in run.get("result_objects") or []:
        outputs_by_cand[f"{result.task_id}:{result.candidate_id}"] = list(result.outputs or [])
    # Public run.json strips outputs; fall back to in-memory results when present.
    if not outputs_by_cand:
        for row in run.get("results") or []:
            outputs_by_cand[f"{row.get('task_id')}:{row.get('candidate_id')}"] = list(row.get("outputs") or [])
    review_steps = []
    next_steps = []
    lines = [
        f"# Round {round_number} review",
        "",
        "The loop is paused. Nothing else runs until you edit next-round.yaml and approve the next round."
        if paused
        else "The loop stopped at the round or budget cap. Missed steps stay flagged for a human.",
        "",
    ]
    failed_dump = []
    for step in missed:
        task = by_id.get(step.get("task_id"))
        if task is None:
            continue
        decision = step.get("decision") or {}
        results = (decision.get("evidence") or {}).get("candidates") or []
        failed = _failed_cases(task, cases_by_task.get(task.id) or [], results, outputs_by_cand)
        failed_dump.extend(failed)
        limits = {
            "accuracy_target": step.get("accuracy_target"),
            "max_latency_ms": step.get("max_latency_ms"),
        }
        if (decision.get("evidence") or {}).get("too_few_cases"):
            # More cases are needed, not other models, so no paid analysis: keep the same models.
            analysis = {
                "likely_cause": "too few test cases",
                "explanation": "Add test cases, then run the same models again.",
                "source": "rule",
                "next_candidates": list(step.get("candidates") or []),
            }
        else:
            analysis = reasoner.analyse_failures(task, failed, results, catalog, limits)
        review_steps.append(
            {
                "task_id": task.id,
                "message": decision.get("message"),
                "closest": decision.get("closest"),
                "analysis": {
                    "likely_cause": analysis.get("likely_cause"),
                    "explanation": analysis.get("explanation"),
                    "source": analysis.get("source"),
                },
                "next_candidates": analysis.get("next_candidates") or [],
            }
        )
        next_steps.append(
            {
                "task_id": task.id,
                "accuracy_target": step.get("accuracy_target"),
                "max_latency_ms": step.get("max_latency_ms"),
                "prompt": task.prompt or task.question,
                "candidates": [
                    {
                        "model": (c.get("candidate") or c).get("model") if isinstance(c, dict) else None,
                        "provider": (c.get("candidate") or c).get("provider") if isinstance(c, dict) else None,
                        "why": c.get("why") if isinstance(c, dict) else "",
                    }
                    for c in (analysis.get("next_candidates") or [])
                ],
            }
        )
        lines += [
            f"## {task.id}",
            "",
            f"- Result: {decision.get('message')}",
            f"- Closest option: {(decision.get('closest') or {}).get('model')}",
            f"- Likely cause: {analysis.get('likely_cause')}",
            f"- Analysis: {analysis.get('explanation')}",
            "- Suggested next candidates:",
        ]
        for cand in analysis.get("next_candidates") or []:
            raw = cand.get("candidate") or cand
            lines.append(
                f"  - {raw.get('model')}: {cand.get('why')} "
                f"(est. cost {raw.get('prior_cost_per_request') or raw.get('cost_per_request')}, "
                f"est. latency {raw.get('prior_latency_ms')} ms)"
            )
        lines.append("")
    safe_write_text(out_dir / "round-review.md", "\n".join(lines) + "\n", scrubbed=True)
    dump_yaml(out_dir / "round-review.yaml", {"round": round_number, "steps": review_steps})
    dump_yaml(
        out_dir / "next-round.yaml",
        {
            "round": round_number + 1,
            "instructions": (
                "Edit candidates, prompts, cases, or targets. Then run "
                "model-selector loop --continue --next-round next-round.yaml --approve-round. "
                "The loop will not advance on its own."
            ),
            "steps": next_steps,
        },
    )
    if failed_dump:
        path = out_dir / "failed-cases.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for row in failed_dump:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        restrict_file(path)
    return str(out_dir / "round-review.md")


def _failed_cases(
    task: TaskSpec,
    cases: list[EvalCase],
    results: list[dict[str, Any]],
    outputs_by_cand: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    by_case = {c.id: c for c in cases}
    failed = []
    seen = set()
    for result in results:
        key = f"{task.id}:{result.get('candidate_id')}"
        for output in outputs_by_cand.get(key) or []:
            if output.get("passed"):
                continue
            case = by_case.get(output.get("case_id"))
            if not case or case.id in seen:
                continue
            seen.add(case.id)
            failed.append(
                {
                    "case_id": case.id,
                    "task_id": task.id,
                    "input": scrub_value(case.input),
                    "expected": scrub_value(case.expected),
                    "predicted": output.get("error") or output.get("score"),
                }
            )
    return failed


def scrub_value(value: Any) -> Any:
    from model_selector.pii import scrub

    return scrub(value)


def _apply_next_round(plan: dict[str, Any], nxt: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    edits = {row.get("task_id"): row for row in nxt.get("steps") or []}
    for step in plan.get("steps") or []:
        edit = edits.get(step.get("task_id"))
        if not edit:
            continue
        if step.get("status") == "met" and not edit.get("retry"):
            continue
        for key in ("accuracy_target", "max_latency_ms", "prompt"):
            if edit.get(key) is not None:
                # Targets may be edited by the developer. They are never lowered by the tool.
                step[key] = edit.get(key)
        if edit.get("candidates"):
            rebuilt = []
            for item in edit.get("candidates") or []:
                raw = dict(item.get("candidate") or item)
                if not raw.get("model"):
                    continue
                raw.setdefault("id", f"{step.get('task_id')}:{raw.get('model')}")
                raw.setdefault("tier", raw.get("tier") or raw.get("class") or "small")
                raw.setdefault("provider", raw.get("provider") or "mock")
                rebuilt.append(
                    {
                        "candidate": Candidate.from_dict(raw).to_dict(),
                        "why": item.get("why") or "Chosen by the developer for the next round.",
                        "role": item.get("role") or "primary",
                        "estimated_cost_usd": item.get("estimated_cost_usd"),
                        "estimated_latency_ms": item.get("estimated_latency_ms"),
                    }
                )
            if rebuilt:
                step["candidates"] = rebuilt
        if edit.get("cases"):
            path = out_dir / f"cases-{step.get('task_id')}.jsonl"
            with path.open("w", encoding="utf-8") as fh:
                for case in edit.get("cases") or []:
                    fh.write(json.dumps(case, ensure_ascii=False) + "\n")
            restrict_file(path)
        step["status"] = "pending"
    if nxt.get("max_rounds") is not None:
        plan["max_rounds"] = int(nxt["max_rounds"])
    if nxt.get("loop_budget_usd") is not None:
        plan["loop_budget_usd"] = float(nxt["loop_budget_usd"])
    return plan


def _apply_prompt_edits(tasks: list[TaskSpec], nxt: dict[str, Any]) -> list[TaskSpec]:
    edits = {row.get("task_id"): row for row in nxt.get("steps") or []}
    for task in tasks:
        edit = edits.get(task.id) or {}
        if edit.get("prompt"):
            task.prompt = str(edit["prompt"])
        if edit.get("accuracy_target") is not None:
            task.quality_bar = float(edit["accuracy_target"])
    return tasks


def _apply_case_edits(
    cases_by_task: dict[str, list[EvalCase]],
    nxt: dict[str, Any],
) -> dict[str, list[EvalCase]]:
    for row in nxt.get("steps") or []:
        if not row.get("cases"):
            continue
        task_id = row.get("task_id")
        cases_by_task[task_id] = [EvalCase.from_dict({**c, "task_id": task_id}) for c in row.get("cases") or []]
    return cases_by_task


def _candidates_from_plan(plan: dict[str, Any], *, pending_only: bool) -> dict[str, list[Candidate]]:
    by_task: dict[str, list[Candidate]] = {}
    for step in plan.get("steps") or []:
        if pending_only and step.get("status") == "met":
            continue
        found = []
        for item in step.get("candidates") or []:
            raw = dict(item.get("candidate") or {})
            if raw.get("id"):
                found.append(Candidate.from_dict(raw))
        by_task[str(step.get("task_id"))] = found
    return by_task


def _candidate_run_cost(
    task: TaskSpec,
    cases: list[EvalCase],
    cand: Candidate,
    repeats: int,
    cfg: dict[str, Any],
) -> float:
    plan = estimate_run(
        [task],
        {task.id: cases},
        [cand],
        repeats,
        float(cfg.get("budget_usd") or 5.0),
        judge_model=str(cfg.get("judge_model") or ""),
        safety_margin=1.0,
        candidates_by_task={task.id: [cand]},
    )
    return round(plan.raw_estimated_usd, 6)


def _preview_cases(tasks: list[TaskSpec], *, evals_dir: Path | None) -> dict[str, list[EvalCase]]:
    imported = import_evals(evals_dir) if evals_dir and Path(evals_dir).exists() else []
    cases_by_task: dict[str, list[EvalCase]] = {}
    from model_selector.runstate import steps_match

    for task in tasks:
        imported_cases = [c for c in imported if steps_match(c.task_id, task.id) or c.task_id in {task.id, ""}]
        cases = imported_cases or cases_from_examples(task)
        for case in cases:
            case.task_id = task.id
        cases_by_task[task.id] = cases
    return cases_by_task


def _build_cases(
    tasks: list[TaskSpec],
    cfg: dict[str, Any],
    *,
    offline: bool,
    evals_dir: Path | None,
) -> dict[str, list[EvalCase]]:
    imported = import_evals(evals_dir) if evals_dir and Path(evals_dir).exists() else []
    cases_by_task: dict[str, list[EvalCase]] = {}
    for task in tasks:
        from model_selector.runstate import steps_match

        imported_cases = [c for c in imported if steps_match(c.task_id, task.id) or c.task_id in {task.id, ""}]
        cases = list(imported_cases) if imported_cases else cases_from_examples(task)
        for case in cases:
            case.task_id = task.id
        if not imported_cases:
            cases.extend(generate_synthetic(task, synthetic_count(cfg), offline=offline))
        cases_by_task[task.id] = cases
    return cases_by_task


def _load_loop_cases(out_dir: Path, tasks: list[TaskSpec]) -> dict[str, list[EvalCase]]:
    from model_selector.workspace import load_eval_files

    eval_dir = out_dir / "evals"
    if eval_dir.exists():
        _tasks, cases = load_eval_files(eval_dir)
        return cases
    return {t.id: cases_from_examples(t) for t in tasks}


def _tasks_from_plan(plan: dict[str, Any]) -> list[TaskSpec]:
    tasks = []
    for step in plan.get("steps") or []:
        tasks.append(
            TaskSpec(
                id=str(step.get("task_id")),
                name=str(step.get("task_id")),
                task_type=str(step.get("task_type") or "writing"),
                quality_bar=float(step["accuracy_target"]) if step.get("accuracy_target") is not None else None,
                latency_budget_ms=step.get("max_latency_ms"),
                prompt=str(step.get("prompt") or ""),
            )
        )
    return tasks


def _write_plan(out_dir: Path, plan: dict[str, Any]) -> None:
    dump_yaml(out_dir / "selection-plan.yaml", plan)
    (out_dir / "selection-plan.md").write_text(render_plan_screen(plan), encoding="utf-8")
    restrict_file(out_dir / "selection-plan.md")


def _write_state(path: Path, state: dict[str, Any]) -> None:
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    restrict_file(path)


def _read_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _prompt_next_round(out_dir: Path) -> Path | None:
    review = out_dir / "round-review.md"
    if review.exists():
        print(review.read_text(encoding="utf-8"), file=sys.stderr)
    from model_selector.interactive import ask

    answer = ask("Pick the next round, or stop? [pick/stop] ", optional=True).strip().lower()
    if answer in {"stop", "n", "no", ""}:
        return None
    source = out_dir / "next-round.yaml"
    if not source.exists():
        raise RuntimeError("next-round.yaml is missing. Edit it, then continue.")
    print(f"Using {source}. Edit that file first if you want different candidates.", file=sys.stderr)
    return source


def _prompt_ranking() -> dict[str, Any]:
    from model_selector.ranking import normalize_ranking

    from model_selector.interactive import ask

    priority = ask("Priority (accuracy, speed, cost, custom): ").strip().lower()
    limits = {}
    for name in ("accuracy", "cost", "latency"):
        limits[name] = ask(f"{name} limit (hard or soft): ").strip().lower()
    raw: dict[str, Any] = {"priority": priority, "limits": limits}
    if priority == "custom":
        raw["order"] = [part.strip() for part in ask("Order, comma separated: ").split(",") if part.strip()]
    return normalize_ranking(raw)


def _interactive_approve(prompt: str) -> bool:
    from model_selector.interactive import stdin_is_interactive

    if not stdin_is_interactive():
        return False
    from model_selector.interactive import ask

    answer = ask(f"{prompt} [y/N] ", optional=True).strip().lower()
    return answer in {"y", "yes"}


def _primary_reason(pick: dict[str, Any], target: float, max_latency: float, policy: dict[str, Any]) -> str:
    name = pick.get("candidate_id")
    sentence = (
        f"{name} was chosen with priority {policy.get('priority')} "
        f"and scored {float(pick.get('quality') or 0):.2f} against the {target:.2f} accuracy target."
    )
    if pick.get("flag"):
        sentence += f" It is {pick['flag']}."
    return sentence


def _closest_view(row: dict[str, Any] | None, by_id: dict[str, Candidate]) -> dict[str, Any] | None:
    if not row:
        return None
    cand = by_id.get(row.get("candidate_id"))
    return {
        "candidate_id": row.get("candidate_id"),
        "model": cand.model if cand else row.get("candidate_id"),
        "quality": row.get("quality"),
        "cost_usd": row.get("cost_usd"),
        "latency_p95_ms": row.get("latency_p95_ms"),
        "meets_target": bool(row.get("meets_target")),
    }


def _decision_evidence(judged: dict[str, Any]) -> dict[str, Any]:
    chosen_id = (judged.get("pick") or {}).get("candidate_id") or (judged.get("closest") or {}).get("candidate_id")
    chosen = next((r for r in judged.get("results") or [] if r.get("candidate_id") == chosen_id), None) or {}
    return {
        "quality_bar": judged["accuracy_target"],
        "candidates": judged["results"],
        "below_bar": judged["status"] != "met",
        **({"too_few_cases": True} if judged.get("too_few_cases") else {}),
        "pick_quality": chosen.get("quality"),
        "pick_cost_usd": chosen.get("cost_usd"),
        "pick_latency_p50_ms": chosen.get("latency_p50_ms"),
        "pick_latency_p95_ms": chosen.get("latency_p95_ms"),
    }


def _report_decision(decision: dict[str, Any]) -> dict[str, Any]:
    pick = decision.get("pick") or {}
    closest = decision.get("closest") or {}
    evidence = dict(decision.get("evidence") or {})
    return {
        "task_id": decision.get("task_id"),
        "task_type": decision.get("task_type"),
        "pick": pick,
        "fallback": {
            "tier": (closest.get("tier") if closest else None) or "small",
            "model": closest.get("model") if closest and not evidence.get("too_few_cases") else None,
            "when": {"on_miss": True},
        },
        "handover_to_human": bool(decision.get("needs_human")),
        "why": decision.get("why") or decision.get("message"),
        "evidence": evidence,
        "config_snippet": (
            f"# task: {decision.get('task_id')}\n"
            f"model: {pick.get('model') or 'UNSET'}\n"
            f"status: {decision.get('status')}\n"
        ),
        "needs_human": decision.get("needs_human"),
        "message": decision.get("message"),
        "closest": closest,
        "accuracy_target": decision.get("accuracy_target"),
        "max_latency_ms": decision.get("max_latency_ms"),
        "suggestion_why": [],
    }
