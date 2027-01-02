"""Plan, audit, run, apply, and watch."""

from __future__ import annotations

import hashlib
import json
import math
import re
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any

from model_selector.adapters.base import apply_adapters
from model_selector.code_request import without_request
from model_selector.config import dump_yaml, load_config
from model_selector.datasources.base import load_inputs
from model_selector.decisions import read_decisions, write_decisions
from model_selector.design import parse_design_file
from model_selector.engine import run_eval, save_run
from model_selector.importers.base import import_evals
from model_selector.infer import infer_task_type, slugify, suggested_grader
from model_selector.interactive import progress_work, stdin_is_interactive
from model_selector.models import Candidate, EvalCase, TaskSpec
from model_selector.pii import scrub
from model_selector.report.render import write_report
from model_selector.screens import chosen, print_next_steps, print_section, tick
from model_selector.scanners.scan import scan_repo
from model_selector.config import estimate_safety_margin, synthetic_count
from model_selector.mapping import attach_call_sites, attach_sites_to_tasks, load_mapping
from model_selector.synth import cases_from_examples, generate_synthetic, write_samples_for_review
from model_selector.suggest import (
    candidates_from_test_plan,
    load_test_plan,
    suggest_for_tasks,
    write_test_plan,
)
from model_selector.workspace import load_eval_files, work_dir, write_eval_files


def plan(
    design_path: Path,
    *,
    out_dir: Path,
    config_path: Path | None = None,
    offline: bool = False,
    approve_samples: bool = False,
    samples_approved: Path | None = None,
    evals_dir: Path | None = None,
    budget: float | None = None,
    confirm_yes: bool = False,
    suggest_only: bool = False,
    test_plan_path: Path | None = None,
    repo: Path | list[Path] | None = None,
    mapping_path: Path | None = None,
    vision: bool = False,
    confirm_steps: bool = False,
    per_step_targets: bool = False,
    per_run_cost_limit: float | None = None,
    reason_flow: bool | None = None,
) -> dict[str, Any]:
    from model_selector.runstate import resolve_settings

    cfg = resolve_settings(
        config_path=config_path,
        out_dir=out_dir,
        offline=offline,
        budget=budget,
        per_run_cost_limit=per_run_cost_limit,
        per_step_targets=per_step_targets,
    )
    cfg["_out_dir"] = str(out_dir)
    if config_path:
        cfg["_config_path"] = str(config_path)
    from model_selector.firstrun import _announce_config, reject_mock_provider

    if config_path:
        _announce_config(cfg, Path(config_path))
        cfg["_config_announced"] = True
    reject_mock_provider(cfg, offline=offline)
    from model_selector.callguard import set_run_log, set_spend_cap

    set_run_log(out_dir)
    from model_selector.ranking import RankingRequired, require_ranking

    from model_selector.firstrun import confirm_setup

    from model_selector.repos import normalize_repos as _normalize_repos

    confirm_setup(
        cfg,
        repos=_normalize_repos(repo),
        offline=offline,
        design=str(design_path),
        interactive=__import__("model_selector.interactive", fromlist=["stdin_is_interactive"]).stdin_is_interactive(),
        config_path=config_path,
    )
    if cfg.get("budget_usd") is not None:
        set_spend_cap(float(cfg["budget_usd"]))
    from model_selector.runstate import persist_settings

    persist_settings(out_dir, cfg)
    try:
        require_ranking(cfg)
    except RankingRequired:
        raise
    cfg["checkpoint_path"] = str(out_dir / "checkpoint.json")
    from model_selector.gates import bind_plan
    from model_selector.planhash import hash_file, plan_hash

    bind_plan(plan_hash({"cmd": "plan", "design": hash_file(design_path), "config": hash_file(config_path), "budget": budget or cfg.get("budget_usd"), "offline": offline}))
    tasks = _tasks_from_design_input(
        design_path,
        out_dir=out_dir,
        cfg=cfg,
        offline=offline,
        vision=vision,
        confirm_steps=confirm_steps,
    )
    if isinstance(tasks, dict):
        return tasks
    runtime_cases = None
    from model_selector.runtime.plugin import example_has_runtime, load_plugin

    design_tasks = list(tasks) if isinstance(tasks, list) else []
    if example_has_runtime(Path(design_path)):
        plugin = load_plugin(Path(design_path).parent)
        tasks = plugin.tasks()
        runtime_cases = plugin.cases()
        if not any(runtime_cases.values()):
            runtime_cases = None
    from model_selector.runstate import prepare_tasks, resolve_settings

    cfg = resolve_settings(
        config_path=config_path,
        out_dir=out_dir,
        offline=offline,
        budget=budget,
        per_run_cost_limit=per_run_cost_limit,
        per_step_targets=per_step_targets,
        resume=True,
        tasks=tasks,
    )
    cfg["checkpoint_path"] = str(out_dir / "checkpoint.json")
    cfg["_out_dir"] = str(out_dir)
    if config_path:
        cfg["_config_path"] = str(config_path)
    from model_selector.callguard import set_run_log, set_spend_cap

    set_run_log(out_dir)
    if cfg.get("budget_usd") is not None:
        set_spend_cap(float(cfg["budget_usd"]))
    if runtime_cases:
        prepare_tasks(tasks, runtime_cases, cfg, repo=Path(design_path).parent)
    from model_selector.repos import normalize_repos

    repos = normalize_repos(repo)
    tasks = _maybe_reason_plan(
        tasks if isinstance(tasks, list) else [],
        design_path=design_path,
        repos=repos,
        cfg=cfg,
        offline=offline,
        out_dir=out_dir,
        reason_flow=reason_flow,
    )
    if not tasks:
        headings = _heading_titles(design_path)
        if headings and not confirm_steps:
            print("This document has headings, but no explicit model-call sections.")
            print("Confirm these headings before they become steps:")
            for title in headings:
                print(f"- {title}")
            return {"status": "awaiting_step_confirmation", "headings": headings}
        raise SystemExit(f"No tasks inferred from {design_path}")
    if len(repos) == 1:
        attach_sites_to_tasks(tasks, repos[0], load_mapping(mapping_path) if mapping_path else None)
    elif repos:
        for item in repos:
            attach_sites_to_tasks(tasks, item, load_mapping(mapping_path) if mapping_path else None)
    from model_selector.privacy import restrict_dir

    restrict_dir(out_dir)
    test_plan = _prepare_test_plan(tasks, out_dir, offline=offline, test_plan_path=test_plan_path, cfg=cfg)
    tasks, skipped_tasks = _keep_planned_tasks(tasks, test_plan)
    if suggest_only:
        return {
            "status": "suggested",
            "test_plan": test_plan["_paths"],
            "tasks": [t.id for t in tasks],
            "skipped_tasks": skipped_tasks,
        }
    cases_by_task: dict[str, list[EvalCase]] = {}
    imported = []
    if evals_dir and Path(evals_dir).exists():
        imported = import_evals(Path(evals_dir))
    for task in tasks:
        cases = cases_from_examples(task)
        if not cases:
            matched = next((row for row in design_tasks if row.id == task.id or row.name == task.id), None)
            if matched is None:
                from model_selector.runstate import steps_match

                matched = next((row for row in design_tasks if steps_match(row.id, task.id)), None)
            if matched:
                cases = cases_from_examples(matched)
        if runtime_cases:
            from model_selector.runstate import align_cases

            aligned = align_cases(tasks, runtime_cases)
            if aligned.get(task.id):
                cases = list(aligned[task.id])
        from model_selector.runstate import steps_match

        cases.extend([c for c in imported if steps_match(c.task_id, task.id) or c.task_id in {task.id, ""}])
        n_synth = synthetic_count(cfg)
        generator = None
        if cfg.get("generator_model"):
            generator = Candidate(
                id="generator",
                tier="small",
                model=str(cfg.get("generator_model")),
                provider=str(cfg.get("provider") or ""),
                family=str(cfg.get("generator_family") or "unknown"),
            )
        synth = generate_synthetic(
            task,
            n_synth,
            offline=offline,
            generator=generator,
        )
        cases.extend(synth)
        cases_by_task[task.id] = cases

    missing_cases = [task.id for task in tasks if not cases_by_task.get(task.id)]
    if missing_cases:
        print(
            "Steps with no cases: "
            + ", ".join(missing_cases)
            + ". Plan uses design examples and approved eval files only. It does not read logs until the data-access gate.",
            file=__import__("sys").stderr,
        )
    from model_selector.runstate import prepare_tasks

    cases_by_task = prepare_tasks(tasks, cases_by_task, cfg, repo=Path(design_path).parent)
    cases_by_task = _ensure_case_counts(tasks, cases_by_task, cfg)
    from model_selector.runstate import limit_to_cases_override

    cases_by_task = limit_to_cases_override(cases_by_task)

    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = out_dir / "evals"
    write_eval_files(eval_dir, tasks, cases_by_task)
    dump_yaml(out_dir / "tasks.yaml", {"tasks": [t.to_dict() for t in tasks]})

    all_cases = [c for cases in cases_by_task.values() for c in cases]
    review_path = out_dir / "samples-for-review.jsonl"
    write_samples_for_review(review_path, all_cases)
    if approve_samples and not samples_approved:
        return {
            "status": "awaiting_sample_approval",
            "samples": str(review_path),
            "evals": str(eval_dir),
            "tasks": [t.id for t in tasks],
        }
    if samples_approved:
        approved = _load_jsonl_cases(samples_approved)
        cases_by_task = {}
        for case in approved:
            cases_by_task.setdefault(case.task_id, []).append(case)

    cases_by_task = _apply_suggested_cases(tasks, cases_by_task, cfg)
    cases_by_task = _check_label_cases(tasks, cases_by_task, cfg)
    cases_by_task = _fill_to_cases_per_step(tasks, cases_by_task, cfg)
    from model_selector.runstate import limit_to_cases_override

    cases_by_task = limit_to_cases_override(cases_by_task)
    from model_selector.cases_file import write_test_cases

    write_test_cases(out_dir / "test-cases.md", tasks, cases_by_task)
    cfg["_out_dir"] = str(out_dir)
    _approve_run_plan(cfg, offline=offline, tasks=tasks, test_plan=test_plan, cases_by_task=cases_by_task)
    by_task, why = _candidates_and_why(test_plan)
    run = run_eval(tasks, cases_by_task, cfg, offline=offline, candidates_by_task=by_task, suggestion_why=why, confirm_yes=confirm_yes)
    _attach_tested_with(run, tasks, cases_by_task)
    run["practice"] = offline
    run["test_plan"] = {k: v for k, v in test_plan.items() if k != "_paths"}
    run["skipped_tasks"] = skipped_tasks
    for decision, task in zip(run["decision_objects"], tasks):
        if task.call_sites:
            decision.evidence["call_sites"] = without_request(task.call_sites)
    decisions_path = out_dir / "model-decisions.yaml"
    write_decisions(
        decisions_path,
        run["decision_objects"],
        weights=cfg.get("weights"),
        quality_bar=cfg.get("quality_bar"),
    )
    run["ranking"] = cfg.get("ranking")
    _attach_scenario_tables(run, design_path, out_dir)
    _save_answers(out_dir, run)
    with progress_work("Writing your report…"):
        reports = write_report(out_dir, run, title="Plan report")
    save_run(out_dir, run)
    apply_adapters(read_decisions(decisions_path), out_dir / "adapters")
    return {
        "status": "ok",
        "tasks": [t.id for t in tasks],
        "skipped_tasks": skipped_tasks,
        "decisions": str(decisions_path),
        "evals": str(eval_dir),
        "report": reports,
        "run": {k: v for k, v in run.items() if k not in {"decision_objects", "result_objects"}},
    }


def audit(
    repo: Path | list[Path],
    *,
    out_dir: Path,
    config_path: Path | None = None,
    offline: bool = False,
    logs: list[Path] | None = None,
    evals_dir: Path | None = None,
    langfuse: bool = False,
    otel: Path | None = None,
    langsmith: bool = False,
    helicone: bool = False,
    openrouter_logs: bool = False,
    start: str | None = None,
    end: str | None = None,
    model: str | None = None,
    generation_ids: list[str] | None = None,
    openrouter_export: Path | None = None,
    budget: float | None = None,
    confirm_yes: bool = False,
    approve_samples: bool = False,
    suggest_only: bool = False,
    test_plan_path: Path | None = None,
    allow_unscrubbed: bool = False,
    per_step_targets: bool = False,
    per_run_cost_limit: float | None = None,
    cases_per_step: int | None = None,
    resume: bool = False,
    reason_flow: bool | None = None,
    design_path: Path | None = None,
    declared_tasks: list[TaskSpec] | None = None,
) -> dict[str, Any]:
    from model_selector.repos import normalize_repos, primary_repo

    repos = normalize_repos(repo)
    repo = primary_repo(repos)
    if repo is None:
        raise RuntimeError("audit needs at least one repo")
    for path in repos:
        if not Path(path).exists():
            raise RuntimeError(f"I could not find that folder: {path}")
    out_dir = Path(out_dir).expanduser().resolve()
    if config_path:
        cfg_path = Path(config_path).expanduser().resolve()
    else:
        default_cfg = repo / "model-selector.yaml"
        cfg_path = default_cfg if default_cfg.exists() else None
    from model_selector.runstate import resolve_settings

    cfg = resolve_settings(
        config_path=cfg_path,
        out_dir=out_dir,
        offline=offline,
        budget=budget,
        per_run_cost_limit=per_run_cost_limit,
        per_step_targets=per_step_targets,
        resume=resume,
    )
    cfg["_out_dir"] = str(out_dir)
    if cfg_path:
        cfg["_config_path"] = str(cfg_path)
    from model_selector.firstrun import _announce_config, reject_mock_provider

    if cfg_path:
        _announce_config(cfg, Path(cfg_path))
        cfg["_config_announced"] = True
    reject_mock_provider(cfg, offline=offline)
    from model_selector.callguard import set_run_log, set_spend_cap

    set_run_log(out_dir)
    repos = normalize_repos(repos, cfg=cfg)
    repo = primary_repo(repos) or repo
    from model_selector.ranking import RankingRequired, require_ranking

    from model_selector.firstrun import confirm_setup

    confirm_setup(
        cfg,
        repos=[Path(item) for item in repos],
        offline=offline,
        design=str(design_path) if design_path else None,
        interactive=__import__("model_selector.interactive", fromlist=["stdin_is_interactive"]).stdin_is_interactive(),
        config_path=cfg_path,
    )
    if cfg.get("budget_usd") is not None:
        set_spend_cap(float(cfg["budget_usd"]))
    from model_selector.runstate import persist_settings

    persist_settings(out_dir, cfg)
    try:
        require_ranking(cfg)
    except RankingRequired:
        raise
    cfg["checkpoint_path"] = str(out_dir / "checkpoint.json")
    from model_selector.gates import bind_plan
    from model_selector.planhash import hash_file, hash_tree, plan_hash

    bind_plan(
        plan_hash(
            {
                "cmd": "audit",
                "repo": str(Path(repo).resolve()) if len(repos) == 1 else None,
                "repos": [str(path) for path in repos] if len(repos) > 1 else None,
                "config": hash_file(cfg_path if cfg_path and Path(cfg_path).exists() else None),
                "logs": [hash_file(p) for p in (logs or [])],
                "evals": hash_tree(evals_dir),
                "budget": budget or cfg.get("budget_usd"),
                "offline": offline,
            }
        )
    )
    from model_selector.runtime.flow_gates import _write_draft_pipeline
    from model_selector.runtime.plugin import example_has_runtime

    if not example_has_runtime(Path(repo)):
        draft = _write_draft_pipeline(Path(repo))
        print(
            f"Wrote a draft step list into your repository: {draft}. "
            "Add it to .gitignore or delete it if you do not want to keep it.",
            file=__import__("sys").stderr,
        )
    from model_selector.scanners.scan import scan_repos

    sites = scan_repos(repos) if len(repos) > 1 else scan_repo(repo)
    from model_selector.scanners.wrappers import declared_wrappers, manual_call_sites, scan_wrappers

    if declared_wrappers(cfg):
        sites.extend(manual_call_sites(cfg))
    if not sites:
        print(
            "No model call sites found. Declare wrappers or call_sites in model-selector.yaml.",
            file=__import__("sys").stderr,
        )
    from model_selector.reasoned_flow import approve_flow, draft_flow, reasoned_flow_enabled, tasks_from_flow
    from model_selector.gates import ApprovalRequired

    if not reasoned_flow_enabled(cfg, len(repos), reason_flow):
        from model_selector.reasoned_flow import YAML_ONLY

        raise RuntimeError(YAML_ONLY)
    if declared_tasks:
        tasks = _declared_with_sites(declared_tasks, _tasks_from_sites(sites, apart=False))
    elif offline:
        print(
            "Offline test output. This is not a real plan. The static call-site list was used. No code was sent.",
            file=__import__("sys").stderr,
        )
        tasks = _tasks_from_sites(sites)
    else:
        from model_selector.reasoner import ensure_reasoning_model

        ensure_reasoning_model(cfg, offline=False, config_path=cfg_path)
        try:
            design_text = None
            if design_path:
                from model_selector.design import read_design

                design_text = read_design(Path(design_path))
            draft_flow(sites, repos, cfg=cfg, offline=False, design_text=design_text, out_dir=out_dir)
            flow = approve_flow(out_dir, previous=_saved_flow_ids(out_dir), sites=sites, repos=repos, cfg=cfg)
            kinds = len(flow.get("groups") or [])
            if kinds and not flow.get("announced"):
                chosen(f"List accepted: {kinds} {'kind' if kinds == 1 else 'kinds'} of work")
        except ApprovalRequired as exc:
            if "flow-send" in str(exc) or "flow" in str(exc):
                raise RuntimeError("The code send or flow approval was declined. No plan was written.") from exc
            raise
        tasks = _tasks_from_groups(flow, sites) or _tasks_from_flow_steps(flow, sites)
    from model_selector.privacy import restrict_dir

    restrict_dir(out_dir)
    test_plan = None
    skipped_tasks = []
    if suggest_only or test_plan_path:
        test_plan = _prepare_test_plan(tasks, out_dir, offline=offline, test_plan_path=test_plan_path, cfg=cfg)
        tasks, skipped_tasks = _keep_planned_tasks(tasks, test_plan)
    if suggest_only:
        from model_selector.privacy import safe_write_text

        safe_write_text(
            out_dir / "call-sites.json",
            json.dumps([scrub(s.to_dict()) for s in sites], indent=2),
        )
        return {
            "status": "suggested",
            "test_plan": test_plan["_paths"],
            "tasks": [t.id for t in tasks],
            "skipped_tasks": skipped_tasks,
            "call_sites": len(sites),
        }
    pulling = bool(logs or langfuse or otel or langsmith or helicone or openrouter_logs)
    if pulling:
        from model_selector.gates import require

        require(
            "logs",
            {
                "sources": [
                    name
                    for name, on in {
                        "files": bool(logs),
                        "langfuse": langfuse,
                        "otel": bool(otel),
                        "langsmith": langsmith,
                        "helicone": helicone,
                        "openrouter": openrouter_logs,
                    }.items()
                    if on
                ],
                "time_window": {"start": start, "end": end},
                "fields": ["input", "expected", "model", "latency_ms", "cost_usd"],
                "record_count_estimate": _estimate_local_records(logs),
                "scrub_summary": "Records are scrubbed locally. Raw text is not printed.",
            },
        )
        from model_selector.gates import current, finish_dry_run

        if current().dry_run:
            finish_dry_run()
    from model_selector.gates import finish_dry_run as _finish_dry

    _finish_dry()
    records = load_inputs(
        logs or [],
        langfuse=langfuse,
        otel_path=otel,
        langsmith=langsmith,
        helicone=helicone,
        openrouter_logs=openrouter_logs,
        start=start,
        end=end,
        model=model,
        generation_ids=generation_ids,
        openrouter_export=openrouter_export,
        scrub_pii=not allow_unscrubbed,
        mapping=cfg.get("log_mapping") or {},
    )
    if allow_unscrubbed:
        print(
            "WARNING: unscrubbed PII is enabled. Records are stored and may be sent without scrubbing.",
            file=__import__("sys").stderr,
        )
    from model_selector.privacy import store_pulled

    if logs and not records:
        raise RuntimeError("Log files produced no usable records. Check that the file is non-empty and each record has input and output.")
    if records:
        store_pulled("audit-inputs.json", json.dumps({"record_count": len(records)}))
    imported = import_evals(evals_dir) if evals_dir and Path(evals_dir).exists() else []

    from model_selector.runstate import expected_for_step, pick_expected, resolve_logged_step

    known_ids = {task.id for task in tasks} | {task.name for task in tasks}
    unmatched: dict[str, int] = {}
    for rec in records:
        rec_task = rec.get("task_id")
        if rec_task and resolve_logged_step(str(rec_task), known_ids, cfg.get("log_mapping") or {}) is None:
            unmatched[str(rec_task)] = unmatched.get(str(rec_task), 0) + 1
    if unmatched:
        print("Unmatched log steps: " + ", ".join(f"{name} ({count})" for name, count in sorted(unmatched.items())), file=__import__("sys").stderr)
    cases_by_task: dict[str, list[EvalCase]] = {}
    for task in tasks:
        cases: list[EvalCase] = []
        for i, rec in enumerate(records):
            rec_task = rec.get("task_id")
            resolved = resolve_logged_step(str(rec_task) if rec_task else None, known_ids, cfg.get("log_mapping") or {})
            if rec_task and resolved not in {task.id, task.name}:
                continue
            if rec.get("input") is None:
                continue
            expected = pick_expected(rec.get("expected"), expected_for_step(task.id, cfg))
            cases.append(
                EvalCase(
                    id=f"{task.id}-real-{i+1}",
                    task_id=task.id,
                    input=scrub(rec.get("input")),
                    expected=scrub(expected),
                    source="real",
                )
            )
        from model_selector.runstate import steps_match

        cases.extend([c for c in imported if steps_match(c.task_id, task.id) or c.task_id in {task.id, Path(str(c.task_id)).stem, ""}])
        # Fill gaps with synthetic cases when real labelled inputs are thin.
        labelled = [c for c in cases if c.expected is not None]
        if len(labelled) < 3:
            if not task.examples:
                task.examples = [
                    {"input": c.input, "expected": c.expected}
                    for c in labelled
                ] or _examples_from_unlabelled(task, cases)
            # Seed synthetic cases from labelled traffic; do not invent empty gold labels.
            if labelled:
                cases.extend(
                    generate_synthetic(task, synthetic_count(cfg), offline=offline)
                )
            else:
                cases.extend(cases_from_examples(task))
                cases.extend(
                    generate_synthetic(task, synthetic_count(cfg), offline=offline)
                )
        # Graders need expected values; drop unlabelled leftovers.
        cases_by_task[task.id] = [c for c in cases if c.expected is not None]

    from model_selector.runstate import prepare_tasks, resolve_settings

    chosen_model = cfg.get("reasoning_model")
    chosen_provider = cfg.get("reasoning_provider")
    suggested_cases = cfg.get("_suggested_cases")
    cfg = resolve_settings(
        config_path=cfg_path,
        out_dir=out_dir,
        offline=offline,
        budget=budget,
        per_run_cost_limit=per_run_cost_limit,
        per_step_targets=per_step_targets,
        resume=True,
        tasks=tasks,
    )
    if chosen_model and chosen_provider:
        cfg["reasoning_model"] = chosen_model
        cfg["reasoning_provider"] = chosen_provider
    if suggested_cases:
        cfg["_suggested_cases"] = suggested_cases
    cfg["checkpoint_path"] = str(out_dir / "checkpoint.json")
    cfg["_out_dir"] = str(out_dir)
    if cfg_path:
        cfg["_config_path"] = str(cfg_path)
    if cases_per_step is not None:
        cfg["cases_per_step"] = cases_per_step
    from model_selector.callguard import set_run_log, set_spend_cap

    set_run_log(out_dir)
    if cfg.get("budget_usd") is not None:
        set_spend_cap(float(cfg["budget_usd"]))
    if declared_tasks:
        for task in tasks:
            have = list(cases_by_task.get(task.id) or [])
            seen = {str(case.input) for case in have}
            have += [case for case in cases_from_examples(task) if str(case.input) not in seen]
            cases_by_task[task.id] = have
    cases_by_task = prepare_tasks(tasks, cases_by_task, cfg, repo=Path(repo))
    cases_by_task = _ensure_case_counts(tasks, cases_by_task, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    from model_selector.privacy import safe_write_text

    safe_write_text(
        out_dir / "call-sites.json",
        json.dumps([scrub(s.to_dict()) for s in sites], indent=2),
    )
    if approve_samples:
        write_eval_files(out_dir / "evals", tasks, cases_by_task)
        review_path = out_dir / "samples-for-review.jsonl"
        write_samples_for_review(review_path, [c for cs in cases_by_task.values() for c in cs])
        return {"status": "awaiting_sample_approval", "samples": str(review_path), "call_sites": len(sites)}

    asked_about_cases = test_plan is None
    own_cases = None
    if asked_about_cases:
        own_cases = _ask_about_own_cases(evals_dir)
        _mark_steps_with_own_cases(tasks, own_cases)
    with _writing_line(asked_about_cases and not own_cases and not offline):
        if asked_about_cases:
            test_plan = _prepare_test_plan(tasks, out_dir, offline=offline, test_plan_path=None, cfg=cfg)
            tasks, skipped_tasks = _keep_planned_tasks(tasks, test_plan)
        if not offline and not cfg.get("provider"):
            from model_selector.providers.registry import list_configured

            keyed = [str(row.get("name")) for row in list_configured() if row.get("configured")]
            if len(keyed) == 1:
                cfg["provider"] = keyed[0]
            elif keyed:
                cfg["provider"] = "router"
        if not offline and not cfg.get("judge_model") and cfg.get("reasoning_model"):
            cfg["judge_model"] = _default_judge(cfg)
            cfg["judge_provider"] = cfg.get("reasoning_provider") or cfg.get("provider")
        if not asked_about_cases:
            own_cases = _ask_about_own_cases(evals_dir)
        cases_by_task = _add_own_cases(tasks, cases_by_task, own_cases)
        for task in tasks:
            if (task.custom or {}).get("has_own_cases"):
                for key in (task.id, task.name, task.description):  # Their own cases are tested as they are.
                    (cfg.get("_suggested_cases") or {}).pop(key, None)
                cases_by_task[task.id] = _without_written_cases(cases_by_task.get(task.id) or [])
        cases_by_task = _apply_suggested_cases(tasks, cases_by_task, cfg)
        cases_by_task = _check_label_cases(tasks, cases_by_task, cfg)
        cases_by_task = _fill_to_cases_per_step(tasks, cases_by_task, cfg)
    edited = _load_edited_cases(out_dir, tasks)
    if edited:
        for task in tasks:
            if edited.get(task.id):
                cases_by_task[task.id] = edited[task.id]
    cases_by_task = _cases_from_each_agent(tasks, cases_by_task)
    from model_selector.config import cases_per_step as _limit_cases

    for task in tasks:
        cases_by_task[task.id] = list(cases_by_task.get(task.id) or [])[: _limit_cases(cfg)]
    if not offline:
        cases_by_task = _require_real_cases(tasks, cases_by_task, cfg)
    _normalize_expected(tasks, cases_by_task)
    _fakify_written_cases(cases_by_task)
    from model_selector.cases_file import write_test_cases

    write_test_cases(out_dir / "test-cases.md", tasks, cases_by_task)
    write_eval_files(out_dir / "evals", tasks, cases_by_task)
    review_path = out_dir / "samples-for-review.jsonl"
    write_samples_for_review(review_path, [c for cs in cases_by_task.values() for c in cs])
    _approve_run_plan(cfg, offline=offline, tasks=tasks, test_plan=test_plan, cases_by_task=cases_by_task)
    by_task, why = _candidates_and_why(test_plan)
    run = run_eval(tasks, cases_by_task, cfg, offline=offline, candidates_by_task=by_task, suggestion_why=why, confirm_yes=confirm_yes)
    _attach_agent_overrides(run, tasks, cases_by_task)
    _attach_tested_with(run, tasks, cases_by_task)
    run["practice"] = offline
    run["test_plan"] = {k: v for k, v in test_plan.items() if k != "_paths"}
    run["skipped_tasks"] = skipped_tasks
    # Attach call sites onto decisions for the code-edit adapter.
    for decision, task in zip(run["decision_objects"], tasks):
        decision.evidence["call_sites"] = without_request(task.call_sites)
    decisions_path = out_dir / "model-decisions.yaml"
    write_decisions(
        decisions_path,
        run["decision_objects"],
        weights=cfg.get("weights"),
        quality_bar=cfg.get("quality_bar"),
    )
    run["ranking"] = cfg.get("ranking")
    _attach_scenario_tables(run, Path(repo), out_dir, logs_approved=bool(logs))
    _save_answers(out_dir, run)
    with progress_work("Writing your report…"):
        _note_offered_changes(run, repos, decisions_path)
        reports = write_report(out_dir, run, title="Audit report")
    save_run(out_dir, run)
    _print_terminal_report(run, reports)
    choice = _offer_next_round(run, cfg, tasks=tasks, cases_by_task=cases_by_task, test_plan=test_plan, out_dir=out_dir, offline=offline)
    from model_selector import flow_check

    flow_check.use_settings(cfg)  # Used if the person asks for the whole flow to be checked.
    if choice == "pr":
        from model_selector.pr_screen import offer

        offer(run, repo=repos, out_dir=out_dir, decisions_path=decisions_path, chosen=True)
    elif choice != "stop":
        _offer_pull_request(run, repo=repos, out_dir=out_dir, decisions_path=decisions_path)
    adapters = apply_adapters(read_decisions(decisions_path), out_dir / "adapters", repo=repo)
    return {
        "status": "ok" if sites else "warning",
        "warning": None if sites else "No model call sites found. Declare wrappers or call_sites in model-selector.yaml.",
        "call_sites": [s.to_dict() for s in sites],
        "unmatched_log_steps": unmatched if records else {},
        "tasks": [t.id for t in tasks],
        "skipped_tasks": skipped_tasks,
        "decisions": str(decisions_path),
        "report": reports,
        "adapters": adapters,
        "run": {k: v for k, v in run.items() if k not in {"decision_objects", "result_objects"}},
    }


def suggest(
    *,
    out_dir: Path,
    design_path: Path | None = None,
    repo: Path | list[Path] | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    from model_selector.repos import normalize_repos
    from model_selector.scanners.scan import scan_repos

    repos = normalize_repos(repo)
    if design_path:
        tasks = parse_design_file(design_path)
    elif repos:
        tasks = _tasks_from_sites(scan_repos(repos) if len(repos) > 1 else scan_repo(repos[0]))
    else:
        raise SystemExit("suggest needs a design doc or --repo")
    if not tasks and design_path:
        headings = _heading_titles(design_path)
        if headings and not confirm_steps:
            print("This document has headings, but no explicit model-call sections.")
            print("Confirm these headings before they become steps:")
            for title in headings:
                print(f"- {title}")
            return {"status": "awaiting_step_confirmation", "headings": headings}
        raise SystemExit("No tasks found. Add explicit model-call sections, or confirm the headings.")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {"_out_dir": str(out_dir)}
    if not offline:
        from model_selector.config import load_config

        cfg = load_config(None, offline=False)
        cfg["_out_dir"] = str(out_dir)
    plan_doc = _prepare_test_plan(tasks, out_dir, offline=offline, test_plan_path=None, cfg=cfg)
    return {"status": "suggested", "test_plan": plan_doc["_paths"], "tasks": [t.id for t in tasks]}


def rerun(
    evals_dir: Path,
    *,
    out_dir: Path,
    config_path: Path | None = None,
    offline: bool = False,
    budget: float | None = None,
    test_plan_path: Path | None = None,
    confirm_yes: bool = False,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from model_selector.runstate import resolve_settings

    cfg = resolve_settings(config_path=config_path, out_dir=out_dir, offline=offline, budget=budget)
    cfg["checkpoint_path"] = str(out_dir / "checkpoint.json")
    tasks, cases_by_task = load_eval_files(evals_dir)
    from model_selector.runstate import prepare_tasks

    cases_by_task = prepare_tasks(tasks, cases_by_task, cfg)
    by_task = None
    why = None
    skipped_tasks: list[str] = []
    if test_plan_path:
        plan_doc = load_test_plan(test_plan_path)
        by_task, why = _candidates_and_why(plan_doc)
        tasks, skipped_tasks = _keep_planned_tasks(tasks, plan_doc)
    elif previous and not cfg.get("candidates"):
        by_task = _candidates_from_decisions(previous, tasks, cfg) or None
        if not by_task and not offline:
            raise RuntimeError(
                "No models to test. List candidates in the config, or pass the model-decisions.yaml that named them."
            )
    run = run_eval(
        tasks,
        cases_by_task,
        cfg,
        offline=offline,
        candidates_by_task=by_task,
        suggestion_why=why,
        confirm_yes=confirm_yes,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = out_dir / "model-decisions.yaml"
    write_decisions(decisions_path, run["decision_objects"], weights=cfg.get("weights"), quality_bar=cfg.get("quality_bar"))
    run["skipped_tasks"] = skipped_tasks
    _save_answers(out_dir, run)
    with progress_work("Writing your report…"):
        reports = write_report(out_dir, run, title="Eval run report")
    save_run(out_dir, run)
    return {"status": "ok", "decisions": str(decisions_path), "report": reports, "skipped_tasks": skipped_tasks}


def apply(
    decisions_path: Path,
    *,
    out_dir: Path,
    repo: Path | list[Path] | None = None,
    adapters: list[str] | None = None,
    open_pr: bool = False,
    mapping_path: Path | None = None,
) -> dict[str, str]:
    from model_selector.gates import bind_plan, finish_dry_run, require
    from model_selector.planhash import hash_file, plan_hash

    from model_selector.runstate import steps_match
    from model_selector.safe_pr import check_estimate

    decisions_path = Path(decisions_path).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    from model_selector.repos import normalize_repos, primary_repo, repo_folders, repo_labels

    repos = normalize_repos(repo)
    repo = primary_repo(repos)
    bind_plan(
        plan_hash(
            {
                "cmd": "apply",
                "decisions": hash_file(decisions_path),
                "repo": str(repo) if repo and len(repos) == 1 else None,
                "repos": [str(path) for path in repos] if len(repos) > 1 else None,
                "open_pr": open_pr,
            }
        )
    )
    doc = read_decisions(decisions_path)
    mapping = load_mapping(mapping_path) if mapping_path else None
    if mapping:
        for task in doc.get("tasks") or []:
            task_id = str(task.get("task_id") or "")
            matched_key = next((key for key in mapping if steps_match(key, task_id)), None)
            if matched_key and matched_key != task_id:
                mapping[task_id] = mapping[matched_key]
    if len(repos) == 1 and repo:
        doc = attach_call_sites(doc, Path(repo), mapping)
    elif len(repos) > 1:
        doc = _attach_call_sites_many(doc, repos, mapping)
    _warn_unmatched_steps(doc, repos)
    preview = apply_adapters(doc, out_dir, names=adapters or ["code"], repo=repo)
    diff_path = Path(preview.get("code") or out_dir / "model-selector.patch")
    diff_lines = 0
    diff_preview = ""
    if diff_path.exists():
        diff_text = diff_path.read_text(encoding="utf-8")
        diff_lines = diff_text.count("\n")
        diff_preview = _print_write_diff(diff_text, diff_path)
    review_file = preview.get("review")
    if review_file and Path(review_file).exists():
        _, marker, notes = Path(review_file).read_text(encoding="utf-8").partition("## Before you apply")
        if marker:
            print(f"Before you apply:{notes.rstrip()}", file=__import__("sys").stderr)
    require(
        "write",
        {
            "tasks": len(doc.get("tasks") or []),
            "repo": str(repo) if repo else None,
            "open_pr": open_pr,
            "diff_lines": diff_lines,
            "diff_path": str(diff_path),
            "diff_preview": diff_preview,
            "review": preview.get("review"),
        },
    )
    finish_dry_run()
    written = apply_adapters(doc, out_dir, names=adapters, repo=repo)
    folders = repo_folders(repos)
    if len(repos) > 1:
        written["repos"] = {}
        for item in repos:
            repo_doc = _decisions_for_repo(doc, item)
            repo_out = Path(out_dir) / "repos" / folders[item]
            written["repos"][str(item)] = apply_adapters(repo_doc, repo_out, names=adapters or ["code"], repo=item)
    if open_pr:
        checks = [check_estimate(_doc_for(doc, item, repos), item) for item in repos]
        require(
            "pr",
            {
                "repo": str(repo) if repo else None,
                "repos": [str(path) for path in repos],
                "merge": False,
                "test_requests": sum(count for count, _ in checks),
                "estimated_cost_usd": sum(cost for _, cost in checks),
            },
        )
        if len(repos) <= 1:
            if repo and not _write_safe_patch(doc, repo, out_dir, written):
                written["pull_request"] = "No change is safe to offer, so no pull request was opened."
                written["merged"] = False
                return written
            written["pull_request"] = _open_review_pr(repo, out_dir, written)
        else:
            opened = []
            for item in repos:
                repo_written = (written.get("repos") or {}).get(str(item)) or {}
                if not _write_safe_patch(_decisions_for_repo(doc, item), item, Path(out_dir) / "repos" / folders[item], repo_written):
                    continue
                patch = Path(repo_written.get("code") or "")
                if not patch.exists() or "--- a/" not in patch.read_text(encoding="utf-8"):
                    continue
                try:
                    opened.append(_open_review_pr(item, Path(out_dir) / "repos" / folders[item], repo_written))
                except (RuntimeError, OSError) as exc:  # The other repositories still get theirs.
                    opened.append(f"{repo_labels(repos)[item]}: no pull request was opened. {exc}")
            written["pull_request"] = "\n".join(opened)
        written["merged"] = False
    return written


def _doc_for(doc: dict[str, Any], repo: Path, repos: list[Path]) -> dict[str, Any]:
    return doc if len(repos) <= 1 else _decisions_for_repo(doc, repo)


def _write_safe_patch(doc: dict[str, Any], repo: Path, out_dir: Path, written: dict[str, str]) -> bool:
    """Replace the review patch with the changes that were tried and work. False when none is left."""
    from model_selector.safe_pr import prepare, pull_request_body, summary_lines

    changes = prepare(doc, repo)
    if changes.practice:
        return True  # Pretend models: the review patch is only for show.
    print("\n".join(summary_lines(changes)), file=__import__("sys").stderr)
    if not changes.offered or not changes.patch:
        return False
    patch = Path(written.get("code") or Path(out_dir) / "model-selector.patch")
    patch.write_bytes(changes.patch.encode("utf-8"))
    review = Path(written.get("review") or Path(out_dir) / "apply-review.md")
    review.write_text(pull_request_body(changes, doc), encoding="utf-8")
    written["code"], written["review"] = str(patch), str(review)
    return True


def _print_write_diff(diff_text: str, diff_path: Path, *, limit: int = 80) -> str:
    import sys

    lines = diff_text.splitlines()
    print(f"These are the code changes ({len(lines)} lines):", file=sys.stderr)
    shown = lines[:limit]
    for line in shown:
        print(line, file=sys.stderr)
    if len(lines) > limit:
        print(f"... {len(lines) - limit} more lines; full diff at {diff_path}", file=sys.stderr)
    preview = "\n".join(shown)
    if len(preview) > 280:
        preview = preview[:280] + "…"
    return preview


def _open_review_pr(repo: Path | None, out_dir: Path, written: dict[str, str]) -> str:
    """Open a reviewable PR. Never merge it."""
    if not repo:
        raise RuntimeError("apply --open-pr needs --repo")
    from model_selector.pathsafety import inside
    from model_selector.privacy import restrict_dir, safe_write_text
    from model_selector.safesubprocess import assert_safe_ref, assert_safe_relpath, run_gh, run_git

    repo = Path(repo).resolve()
    out_dir = Path(out_dir).resolve()
    review = Path(written.get("review") or out_dir / "apply-review.md")
    body = review.read_text(encoding="utf-8") if review.exists() else "Model decision update."
    branch = assert_safe_ref("model-selector/apply-decisions")
    identity = run_git(["config", "user.name"], cwd=repo, check=False)
    email = run_git(["config", "user.email"], cwd=repo, check=False)
    can_commit = bool((identity.stdout or "").strip() and (email.stdout or "").strip())
    if not can_commit:
        print(
            "git user.name or user.email is not set. The review branch was not committed. "
            "Changes are staged only. Set git user.name and user.email, then commit on model-selector/apply-decisions.",
            file=__import__("sys").stderr,
        )
    remote = run_git(["remote", "get-url", "origin"], cwd=repo, check=False)
    remote_url = (remote.stdout or "").strip()
    worktree = (Path(out_dir) / "review-worktree").resolve()
    worktree.parent.mkdir(parents=True, exist_ok=True)
    added = run_git(["worktree", "add", "-B", branch, str(worktree)], cwd=repo, check=False)
    if added.returncode != 0 and "already used by worktree" in ((added.stderr or "") + (added.stdout or "")):
        removed = run_git(["worktree", "remove", "--force", str(worktree)], cwd=repo, check=False)
        if removed.returncode != 0:
            detail = (removed.stderr or removed.stdout or "git worktree remove failed").strip()
            raise RuntimeError(
                f"Could not replace the review worktree at {worktree}. {detail} "
                "Other checkouts were left in place."
            )
        added = run_git(["worktree", "add", "-B", branch, str(worktree)], cwd=repo, check=False)
    if added.returncode != 0 or not worktree.exists():
        detail = (added.stderr or added.stdout or "git worktree add failed").strip()
        raise RuntimeError(
            f"Could not create the review worktree at {worktree}. {detail} "
            "Pass an absolute --out directory and a git repo in --repo."
        )
    print(f"Review branch {branch} is in {worktree}. The original checkout was not switched.", file=__import__("sys").stderr)
    repo = worktree
    patch = Path(written.get("code") or out_dir / "model-selector.patch")
    touched: list[str] = []
    if patch.exists() and ("--- a/" in patch.read_text(encoding="utf-8")):
        for line in patch.read_text(encoding="utf-8").splitlines():
            if line.startswith("+++ b/") or line.startswith("--- a/"):
                rel = assert_safe_relpath(line[6:])
                target = inside(repo, repo / rel)
                if target.is_symlink() or (repo / rel).is_symlink():
                    raise RuntimeError(f"refusing to patch a symlink: {rel}")
                if line.startswith("+++ b/"):
                    touched.append(rel)
        applied = run_git(["apply", "--", str(patch.resolve())], cwd=repo, check=False)
        if applied.returncode != 0:
            rewritten = _patch_for_worktree(patch, repo)
            if rewritten != patch:
                applied = run_git(["apply", "--", str(rewritten.resolve())], cwd=repo, check=False)
        if applied.returncode != 0:
            detail = (applied.stderr or applied.stdout or "git apply failed").strip()
            raise RuntimeError(
                f"The review patch did not apply on {branch}. {detail} "
                "Nothing was pushed or merged."
            )
    if touched:
        run_git(["add", "--", *touched], cwd=repo, check=False)
    if not can_commit:
        return (
            f"Branch {branch} has the patch staged only. "
            "Set git user.name and user.email, then commit on that branch. Nothing was pushed or merged."
        )
    committed_run = run_git(["commit", "-m", "Apply model-selector decisions"], cwd=repo, check=False)
    if committed_run.returncode != 0:
        detail = (committed_run.stderr or committed_run.stdout or "git commit failed").strip()
        raise RuntimeError(
            f"Branch {branch} was not committed. {detail} "
            "Nothing was pushed or merged."
        )
    if "github.com" not in remote_url:
        return (
            f"Remote is not GitHub ({remote_url or 'none'}). "
            f"Branch {branch} has the patch committed. Open a pull request on that host yourself. Nothing was pushed or merged."
        )
    body_dir = restrict_dir(Path(out_dir) / "pr")
    body_file = safe_write_text(body_dir / "pr-body.md", body, scrubbed=True)
    from model_selector.safesubprocess import UnsafeCommand

    try:
        result = run_gh(
            ["pr", "create", "--title", "Apply model-selector decisions", "--body-file", str(body_file)],
            cwd=repo,
        )
    except UnsafeCommand:
        return (
            f"Branch {branch} has the patch committed. GitHub CLI (gh) is not installed. "
            "Install gh, or push the branch and open the pull request yourself. Nothing was pushed or merged."
        )
    if result.returncode != 0:
        return "PR was not opened. Review the diff and apply-review.md, then open a PR yourself. Nothing was merged."
    return (result.stdout or "").strip()


def watch(
    evals_dir: Path,
    decisions_path: Path,
    *,
    out_dir: Path,
    config_path: Path | None = None,
    offline: bool = False,
    budget: float | None = None,
    confirm_yes: bool = False,
) -> dict[str, Any]:
    """Re-run saved evals. Discover new provider models, then report only if a better candidate clears the bar."""
    from model_selector.gates import bind_plan, finish_dry_run, require
    from model_selector.planhash import hash_file, hash_tree, plan_hash

    bind_plan(
        plan_hash(
            {
                "cmd": "watch",
                "evals": hash_tree(evals_dir),
                "decisions": hash_file(decisions_path),
                "config": hash_file(config_path),
                "budget": budget,
                "offline": offline,
            }
        )
    )
    if not any(load_eval_files(Path(evals_dir))[1].values()):
        raise RuntimeError(f"No saved test cases in {evals_dir}. Run plan, audit or loop first, then point --evals at its evals folder.")
    previous = read_decisions(decisions_path) if decisions_path.exists() else {"tasks": []}
    require(
        "watch",
        {
            "evals": str(evals_dir),
            "offline": offline,
            "action": "discover models and re-run evals",
            "purpose": "watch rerun",
            "model": "configured candidates",
            "gateway": "configured providers",
            "estimated_cost_usd": budget,
        },
    )
    finish_dry_run()
    discovered = _discover_for_watch(evals_dir, out_dir, offline=offline)
    result = rerun(
        evals_dir,
        out_dir=out_dir,
        config_path=config_path,
        offline=offline,
        budget=budget,
        confirm_yes=confirm_yes,
        previous=previous,
    )
    current = read_decisions(Path(result["decisions"]))
    changes = _better_changes(previous, current)
    summary = {
        "status": "changed" if changes else "unchanged",
        "changes": changes,
        "report": result["report"],
        "decisions": result["decisions"],
        "discovered": discovered,
    }
    (out_dir / "watch.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _candidates_from_decisions(previous: dict[str, Any], tasks: list[TaskSpec], cfg: dict[str, Any]) -> dict[str, list]:
    """The models an earlier run measured, so watch can measure them again."""
    from model_selector.models import Candidate
    from model_selector.runstate import steps_match

    found: dict[str, list] = {}
    for task in tasks:
        row = next((item for item in previous.get("tasks") or [] if steps_match(str(item.get("task_id") or ""), task.id)), None)
        if not row:
            continue
        pick = row.get("pick") or {}
        entries = [pick, row.get("fallback") or {}, *((row.get("evidence") or {}).get("candidates") or [])]
        seen: dict[str, Any] = {}
        for entry in entries:
            suffix = str(entry.get("candidate_id") or "").partition(":")[2]
            model = str(entry.get("model") or (suffix if "/" in suffix else ""))
            if not model or model in seen or entry.get("tier") == "code":
                continue
            raw = {key: value for key, value in entry.items() if key in {"tier", "temperature", "max_tokens", "output_mode", "reasoning_effort"} and value is not None}
            raw.update(
                id=f"{task.id}:{model}",
                model=model,
                provider=entry.get("provider") or pick.get("provider") or cfg.get("provider"),
            )
            raw.setdefault("tier", "small")
            seen[model] = Candidate.from_dict(raw)
        if seen:
            found[task.id] = list(seen.values())
    return found


def _declared_with_sites(declared: list[TaskSpec], scanned: list[TaskSpec]) -> list[TaskSpec]:
    """Keep the declared steps and their labels, and attach the matching call sites."""
    import copy

    from model_selector.runstate import steps_match

    tasks = copy.deepcopy(declared)
    for task in tasks:
        for found in scanned:
            if steps_match(found.id, task.id):
                task.call_sites = list(task.call_sites or []) + list(found.call_sites or [])
    return tasks


def _estimate_local_records(logs: list[Path] | None) -> str | int:
    total = 0
    saw = False
    for path in logs or []:
        path = Path(path)
        if not path.exists() or path.suffix.lower() not in {".jsonl", ".csv"}:
            continue
        saw = True
        with path.open(encoding="utf-8") as fh:
            lines = sum(1 for line in fh if line.strip())
        if path.suffix.lower() == ".csv" and lines:
            lines -= 1
        total += lines
    return total if saw else "unknown until pulled; scrubbed locally before use"


def _better_changes(previous: dict[str, Any], current: dict[str, Any]) -> list[dict[str, Any]]:
    prev_map = {t.get("task_id"): t for t in previous.get("tasks") or []}
    changes = []
    for task in current.get("tasks") or []:
        old = prev_map.get(task.get("task_id")) or {}
        old_pick = (old.get("pick") or {}).get("model")
        new_pick = (task.get("pick") or {}).get("model")
        new_quality = (task.get("evidence") or {}).get("pick_quality")
        old_quality = (old.get("evidence") or {}).get("pick_quality")
        bar = (task.get("evidence") or {}).get("quality_bar") or 0
        if new_pick and new_pick != old_pick and (new_quality or 0) >= bar:
            if old_quality is None or (new_quality or 0) >= (old_quality or 0):
                changes.append(
                    {
                        "task_id": task.get("task_id"),
                        "from": old_pick,
                        "to": new_pick,
                        "quality": new_quality,
                    }
                )
    return changes


def _patch_for_worktree(patch: Path, repo: Path) -> Path:
    """Rewrite patch newlines to match the files git checked out in the worktree."""
    text = patch.read_bytes().decode("utf-8")
    wants_crlf = False
    for line in text.splitlines():
        if line.startswith("+++ b/"):
            target = repo / line[6:]
            if target.exists() and b"\r\n" in target.read_bytes():
                wants_crlf = True
                break
    normalized = text.replace("\r\n", "\n")
    payload = normalized.replace("\n", "\r\n") if wants_crlf else normalized
    if payload.encode("utf-8") == patch.read_bytes():
        return patch
    rewritten = patch.with_name(patch.stem + ".worktree.patch")
    rewritten.write_bytes(payload.encode("utf-8"))
    return rewritten


def _attach_call_sites_many(doc: dict[str, Any], repos: list[Path], mapping: dict[str, Any] | None) -> dict[str, Any]:
    from model_selector.mapping import _sites_for_task
    from model_selector.repos import match_repo
    from model_selector.scanners.scan import scan_repos

    merged = dict(doc)
    tasks = [dict(task) for task in doc.get("tasks") or []]
    sites = [site.to_dict() for site in scan_repos(repos)]
    mapping = mapping or {}
    used: set[tuple[str, int, str]] = set()
    for task in tasks:
        matched = []
        recorded = (task.get("evidence") or {}).get("call_sites") or task.get("call_sites") or []
        placed = [{**site, "repo": str(home)} for site in recorded if (home := match_repo(site.get("repo"), repos))]
        # An audit already recorded where each step is called; only a step without that is matched by name.
        for site in placed or _sites_for_task(str(task.get("task_id") or ""), sites, mapping, set()):
            key = (str(site.get("file")), int(site.get("line") or 0), str(site.get("repo") or ""))
            if key in used:
                continue
            used.add(key)
            matched.append(site)
        evidence = dict(task.get("evidence") or {})
        evidence["call_sites"] = matched
        task["evidence"] = evidence
        task["call_sites"] = matched
    merged["tasks"] = tasks
    return merged


def _decisions_for_repo(doc: dict[str, Any], repo: Path) -> dict[str, Any]:
    label = str(Path(repo).resolve())
    tasks = []
    for task in doc.get("tasks") or []:
        sites = [
            site
            for site in (task.get("call_sites") or (task.get("evidence") or {}).get("call_sites") or [])
            if str(site.get("repo") or "") in {"", label}
        ]
        if not sites:
            continue
        copy = dict(task)
        copy["call_sites"] = sites
        evidence = dict(copy.get("evidence") or {})
        evidence["call_sites"] = sites
        copy["evidence"] = evidence
        tasks.append(copy)
    return {"tasks": tasks}


def _warn_unmatched_steps(doc: dict[str, Any], repos: list[Path]) -> None:
    if not repos:
        return
    missing = []
    for task in doc.get("tasks") or []:
        sites = task.get("call_sites") or (task.get("evidence") or {}).get("call_sites") or []
        if not sites:
            missing.append(str(task.get("task_id") or ""))
    if missing:
        print(
            "Warning: these steps matched no call site in the given repos: " + ", ".join(missing),
            file=__import__("sys").stderr,
        )


def _names_by_repo(sites) -> dict[tuple[str, str], str]:
    """New step ids where two repositories have a file of the same name that asks something else."""
    from model_selector.repos import repo_labels

    asked: dict[str, dict[str, set[str]]] = {}
    for site in sites:
        text = " ".join(str(site.prompt or site.snippet or "").split())
        asked.setdefault(slugify(site.step or Path(site.file).stem), {}).setdefault(str(site.repo or ""), set()).add(text)
    labels = {str(path): label for path, label in repo_labels([Path(repo) for repo in dict.fromkeys(str(site.repo or "") for site in sites) if repo]).items()}
    return {
        (task_id, repo): slugify(f"{task_id}-{labels.get(repo, '')}")
        for task_id, by_repo in asked.items()
        if len({frozenset(texts) for texts in by_repo.values()}) > 1
        for repo in by_repo
    }


def _tasks_from_sites(sites, *, apart: bool = True) -> list[TaskSpec]:
    grouped: dict[str, TaskSpec] = {}
    renamed = _names_by_repo(sites) if apart else {}
    for site in sites:
        blob = " ".join(filter(None, [site.prompt, site.function, site.snippet, site.file]))
        hint = blob.replace("_", " ").replace("-", " ")
        task_type = infer_task_type(hint)
        task_id = slugify(site.step or Path(site.file).stem)
        task_id = renamed.get((task_id, str(site.repo or "")), task_id)
        if task_id not in grouped:
            grouped[task_id] = TaskSpec(
                id=task_id,
                name=task_id,
                task_type=task_type,
                description=site.prompt or site.snippet,
                prompt=site.prompt or "",
                grader=suggested_grader(task_type),
                code_eligible=task_type in {"code", "yes_no", "pick_one", "extraction"},
                call_sites=[],
            )
        grouped[task_id].call_sites.append(site.to_dict())
        if site.prompt and not grouped[task_id].prompt:
            grouped[task_id].prompt = site.prompt
    return list(grouped.values())


def _examples_from_unlabelled(task: TaskSpec, cases: list[EvalCase]) -> list[dict[str, Any]]:
    examples = []
    for case in cases[:3]:
        examples.append({"input": case.input, "expected": _guess_expected(task, case.input)})
    return examples


def _guess_expected(task: TaskSpec, case_input: Any) -> Any:
    # Last-resort placeholder so a run can proceed; flagged via source=synthetic later.
    if task.task_type == "yes_no":
        return "yes"
    if task.task_type == "pick_one":
        return (task.choices or ["unknown"])[0]
    if task.task_type == "extraction":
        return {f: "" for f in (task.fields or ["value"])}
    return ""


def _discover_for_watch(evals_dir: Path, out_dir: Path, *, offline: bool) -> list[dict[str, Any]]:
    from model_selector.discover import load_snapshot, new_candidates, save_snapshot, snapshot_path
    from model_selector.providers.registry import discover_models
    from model_selector.workspace import load_eval_files

    if offline:
        return []
    tasks, _cases = load_eval_files(evals_dir)
    from model_selector.callguard import call_purpose
    from model_selector.gates import require

    with call_purpose("catalog lookup"):
        live = discover_models()
    snap = snapshot_path(out_dir)
    known = load_snapshot(snap)
    added = new_candidates(live, tasks, known=known)
    ids = [f"{row.get('provider')}:{row.get('id')}" for row in live if row.get("id")]
    save_snapshot(snap, list(known) + ids)
    (out_dir / "discovered-models.json").write_text(json.dumps(added, indent=2), encoding="utf-8")
    return added


def _saved_flow_ids(out_dir: Path) -> list[str] | None:
    path = Path(out_dir) / "saved-flow-ids.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return [str(item) for item in data] if isinstance(data, list) else None


def _approve_run_plan(
    cfg: dict[str, Any],
    *,
    offline: bool,
    tasks: list[TaskSpec],
    test_plan: dict[str, Any] | None = None,
    cases_by_task: dict[str, list] | None = None,
) -> None:
    """Show one run-plan screen covering candidates, synthetic samples, and the spend cap."""
    from model_selector.gates import require
    from model_selector.reasoner import reasoning_summary

    _confirm_steps_have_models(test_plan or {}, tasks)
    _apply_live_model_filter(test_plan, offline=offline)
    with progress_work("Preparing your test plan…"):
        screen, total = _run_plan_screen(cfg, tasks, test_plan or {}, cases_by_task or {})
    print(screen, file=__import__("sys").stderr)
    budget = cfg.get("budget_usd")
    summary = {
        "tasks": [task.id for task in tasks],
        "offline": offline,
        "budget_usd": budget,
        "spend_cap": budget,
        "estimated_cost_usd": total,
        "synthetic_generation": "included in this approval",
        **reasoning_summary(cfg if not offline else {**cfg, "reasoning_model": "offline-mock", "reasoning_provider": "mock"}),
    }
    if offline:
        summary["reasoning_model_source"] = "offline"
        summary["reasoning_provider_source"] = "offline"
        summary["notice"] = "Offline test output. This is not a real plan."
        # The menu above is shown so people can see it. A practice run does not wait for an answer.
        print("\nThis is a practice run, so you do not need to answer. It costs nothing and starts now.", file=__import__("sys").stderr)
        return
    from model_selector.interactive import ask, stdin_is_interactive
    from model_selector.callguard import raised_cap

    if raised_cap() is not None and raised_cap() > float(cfg.get("budget_usd") or 0.0):
        cfg["budget_usd"] = raised_cap()

    if stdin_is_interactive():
        while True:
            from model_selector.interactive import ask_yes_no

            from model_selector.screens import CHOICE_PROMPT

            budget = cfg.get("budget_usd")
            over_cap = budget is not None and total > float(budget) + 1e-12
            from model_selector.screens import next_step_lines

            if over_cap:
                answer = ask(CHOICE_PROMPT, optional=True).strip().lower()
            else:
                answer = ask_yes_no(CHOICE_PROMPT)
            if answer in {"y", "yes"} and over_cap:
                # Typed on purpose: a bare Enter never raises what can be spent.
                from model_selector.callguard import choose_cap

                cfg["budget_usd"] = budget = _accepted_budget(total)
                choose_cap(float(budget))
                chosen(f"New budget: ${budget:.2f}", file=__import__("sys").stderr)
                over_cap = False
            if answer in {"y", "yes"} or (answer == "f" and over_cap):
                if over_cap:
                    fit_n, _fit_cost, fit_models = _fit_plan(cfg, tasks, test_plan or {}, cases_by_task or {})
                    if fit_n:
                        if fit_models:
                            for row in (test_plan or {}).get("tasks") or []:
                                row["suggestions"] = fit_models[row.get("task_id")]
                        _apply_case_count(cfg, tasks, cases_by_task or {}, fit_n)
                        _refresh_cases_from_file(cfg, tasks, cases_by_task)
                        _apply_live_model_filter(test_plan, offline=offline)
                        screen, total = _run_plan_screen(cfg, tasks, test_plan or {}, cases_by_task or {})
                        budget = cfg.get("budget_usd")
                        over_cap = budget is not None and total > float(budget) + 1e-12
                        if not over_cap:
                            break
                    print(
                        "The estimate is still over the budget. Pick another key from the list below.",
                        file=__import__("sys").stderr,
                    )
                    screen, total = _run_plan_screen(cfg, tasks, test_plan or {}, cases_by_task or {})
                    print(screen, file=__import__("sys").stderr)
                    over_cap = budget is not None and total > float(budget) + 1e-12
                    if over_cap:
                        _screen_actions = _plan_screen_actions(cfg, tasks, test_plan or {}, cases_by_task or {}, total)
                        for line in next_step_lines(_screen_actions):
                            print(line, file=__import__("sys").stderr, flush=True)
                    continue
                refreshed = _refresh_cases_from_file(cfg, tasks, cases_by_task)
                if refreshed is None:
                    _apply_live_model_filter(test_plan, offline=offline)
                    screen, total = _run_plan_screen(cfg, tasks, test_plan or {}, cases_by_task or {})
                    print(screen, file=__import__("sys").stderr)
                    continue
                _apply_live_model_filter(test_plan, offline=offline)
                screen, total = _run_plan_screen(cfg, tasks, test_plan or {}, cases_by_task or {})
                budget = cfg.get("budget_usd")
                if budget is not None and total > float(budget) + 1e-12:
                    print("The estimate is over the budget. Change the test cases or raise the budget.", file=__import__("sys").stderr)
                    print(screen, file=__import__("sys").stderr)
                    continue
                break
            if answer == "m" and over_cap:
                cheaper = _cheaper_plan(cfg, tasks, test_plan or {}, cases_by_task or {})
                if cheaper:
                    for row in (test_plan or {}).get("tasks") or []:
                        row["suggestions"] = cheaper[0][row.get("task_id")]
                screen, total = _run_plan_screen(cfg, tasks, test_plan or {}, cases_by_task or {})
                print(screen, file=__import__("sys").stderr)
                continue
            if answer in {"b", "budget"}:
                raw = ask("New budget in US dollars: ", optional=True).strip()
                try:
                    from model_selector.firstrun import _parse_budget

                    cfg["budget_usd"] = _parse_budget(raw)
                    budget = cfg["budget_usd"]
                    from model_selector.callguard import choose_cap

                    choose_cap(float(budget))
                except RuntimeError:
                    print("Type a number, like 1 or 0.50.", file=__import__("sys").stderr)
                    continue
                _refresh_cases_from_file(cfg, tasks, cases_by_task)
                screen, total = _run_plan_screen(cfg, tasks, test_plan or {}, cases_by_task or {})
                print(screen, file=__import__("sys").stderr)
                continue
            if answer == "d":
                for task in tasks:
                    row = next((item for item in (test_plan or {}).get("tasks") or [] if item.get("task_id") == task.id), {})
                    for dropped in row.get("dropped") or []:
                        print(f"{dropped.get('model')} was skipped.", file=__import__("sys").stderr)
                _refresh_cases_from_file(cfg, tasks, cases_by_task)
                screen, total = _run_plan_screen(cfg, tasks, test_plan or {}, cases_by_task or {})
                print(screen, file=__import__("sys").stderr)
                continue
            if answer in {"e", "v", "o", "c"}:
                shown_before = screen
                if answer in {"e", "v"}:
                    _show_cases(tasks, cases_by_task or {}, examples_only=answer == "e")
                elif answer == "o":
                    _open_case_file(cfg)
                else:
                    _change_case_count(cfg, tasks, test_plan or {}, cases_by_task or {})
                _refresh_cases_from_file(cfg, tasks, cases_by_task)
                screen, total = _run_plan_screen(cfg, tasks, test_plan or {}, cases_by_task or {})
                if screen == shown_before:
                    # Nothing changed, so the whole plan is not repeated.
                    print(_short_menu(cfg, tasks, test_plan or {}, cases_by_task or {}, total), file=__import__("sys").stderr)
                else:
                    print(screen, file=__import__("sys").stderr)
                continue
            if answer not in {"", "n", "no"}:
                # A mistyped key must not end the run and lose the work so far.
                print("That is not one of the choices. Type 'n' to stop.", file=__import__("sys").stderr)
                continue
            from model_selector.callguard import spent_usd

            spent = spent_usd()
            raise RuntimeError(
                f"Stopped. No models were tested and nothing was spent beyond the ${spent:.4f} already used."
            )
        from model_selector.gates import current

        current().flags.add("plan")
        from model_selector.callguard import record_approval

        record_approval("plan", summary)
    else:
        if not offline and budget is not None and total > float(budget) + 1e-12:
            raise RuntimeError(
                f"The estimated cost ${total:.4f} is over the test budget ${float(budget):.4f}. "
                "No model calls were made. Lower the candidate list or raise the budget, then run again."
            )
        require("plan", summary)
    from model_selector.callguard import record_approval
    from model_selector.gates import current

    current().flags.update({"send", "spend", "judge"})
    record_approval("send", summary)
    record_approval("spend", summary)
    record_approval("judge", summary)


def _apply_live_model_filter(test_plan: dict[str, Any] | None, *, offline: bool) -> None:
    if offline or not test_plan:
        return
    from model_selector.callguard import call_purpose

    notes: list[str] = []
    with call_purpose("catalog lookup"):
        for row in test_plan.get("tasks") or []:
            kept, dropped, messages = _drop_unlisted_models(row.get("suggestions") or [], offline=offline)
            row["suggestions"] = kept
            notes.extend(messages)
            if dropped:
                combined = list(row.get("dropped") or [])
                combined.extend(dropped)
                row["dropped"] = combined
    if notes:
        seen: set[str] = set()
        unique = []
        for msg in notes:
            if msg not in seen:
                seen.add(msg)
                unique.append(msg)
        test_plan["filter_notes"] = unique


def _cheaper_plan(
    cfg: dict[str, Any], tasks: list[TaskSpec], test_plan: dict[str, Any], cases_by_task: dict[str, list], keep: int = 2
) -> tuple[dict[str, list], float] | None:
    """Each step's cheapest models, if that lowers the estimate."""
    kept: dict[str, list] = {}
    changed = False
    for row in test_plan.get("tasks") or []:
        suggestions = list(row.get("suggestions") or [])
        if len(suggestions) <= keep:
            kept[row.get("task_id")] = suggestions
            continue
        task = [item for item in tasks if item.id == row.get("task_id")]
        priced = sorted(
            suggestions,
            key=lambda item: _checked_plan_costs(cfg, task, {"tasks": [{**row, "suggestions": [item]}]}, cases_by_task)[1],
        )
        kept[row.get("task_id")] = [item for item in suggestions if item in priced[:keep] or item.get("role") == "current"]
        changed = True
    if not changed:
        return None
    trimmed = {**test_plan, "tasks": [{**row, "suggestions": kept[row.get("task_id")]} for row in test_plan.get("tasks") or []]}
    before = _checked_plan_costs(cfg, tasks, test_plan, cases_by_task)[1]
    after = _checked_plan_costs(cfg, tasks, trimmed, cases_by_task)[1]
    return (kept, after) if after < before else None


def _plan_screen_actions(
    cfg: dict[str, Any],
    tasks: list[TaskSpec],
    test_plan: dict[str, Any],
    cases_by_task: dict[str, list],
    total: float,
) -> list[tuple[str, str]]:
    budget = cfg.get("budget_usd")
    over = budget is not None and total > float(budget) + 1e-12
    actions: list[tuple[str, str]] = []
    if over:
        new = _accepted_budget(total)
        already = " (it includes what planning already cost)" if new > _new_budget(total) else ""
        actions.append(("y", f"accept a new budget of ${new:.2f}{already} and run the test"))
        fit_n, fit_cost, fit_models = _fit_plan(cfg, tasks, test_plan, cases_by_task)
        if fit_n:
            fit_text = f"about ${fit_cost:.2f}" if fit_cost >= 0.01 else "less than $0.01"
            kept = max((len(rows) for rows in (fit_models or {}).values()), default=0)
            models = "" if not fit_models else (", cheapest model per step" if kept == 1 else f", {kept} cheapest models per step")
            cases_word = "test case" if fit_n == 1 else "test cases"
            actions.append(("f", f"fit your budget: {fit_n} {cases_word} per step{models} ({fit_text})" + ("; too few to recommend a model" if fit_n < _PREFERRED_CASES else "")))
    else:
        actions.append(("y", "run the test"))
    if over:
        cheaper = _cheaper_plan(cfg, tasks, test_plan, cases_by_task)
        if cheaper:
            actions.append(("m", f"test only the 2 cheapest models per step (about ${cheaper[1]:.2f})"))
    actions.extend(
        [
            ("e", "see 2 example test cases per step (one typical, one tricky)"),
            ("v", "view all test cases"),
            ("o", "open the test cases in your editor"),
            ("c", "change how many test cases each step uses"),
            ("b", "set a different budget" if over else "raise the budget"),
            ("n", "stop here (nothing more is spent)"),
        ]
    )
    return actions


def _default_judge(cfg: dict[str, Any]) -> str:
    """A small model marks answers reliably and costs a fraction of the model that reads the code."""
    provider = str(cfg.get("reasoning_provider") or cfg.get("provider") or "")
    if provider in {"openrouter", "router"}:
        return "anthropic/claude-haiku-4.5"
    if provider == "anthropic":
        return "claude-haiku-4-5"
    return str(cfg.get("reasoning_model") or "")


def _money(cost: float) -> str:
    return f"${cost:.2f}" if cost >= 0.01 else "less than $0.01"


def _field(label: str, text: str) -> list[str]:
    return _wrap_plan_line(f"   {label:<17}: {text}", 80, cont=" " * 22)


def _run_plan_screen(
    cfg: dict[str, Any],
    tasks: list[TaskSpec],
    test_plan: dict[str, Any],
    cases_by_task: dict[str, list],
) -> tuple[str, float]:
    _apply_live_model_filter(test_plan, offline=bool(cfg.get("offline")))
    from model_selector.case_format import judge_note, step_format
    from model_selector.report.render import plain_model_name
    from model_selector.screens import bullet, section_lines

    mark = bullet()
    steps_word = "step" if len(tasks) == 1 else "steps"
    lines = section_lines("Question 8 of 8: Run the test?")
    lines += ["", f"I found {len(tasks)} {steps_word}. Each one now has models to test and test cases.", ""]
    by_id = {row.get("task_id"): row for row in test_plan.get("tasks") or []}
    plan_costs, total = _checked_plan_costs(cfg, tasks, test_plan, cases_by_task)
    for number, task in enumerate(tasks, start=1):
        row = by_id.get(task.id) or {}
        cases = cases_by_task.get(task.id) or task.examples or []
        models = []
        for suggestion in row.get("suggestions") or []:
            cand = suggestion.get("candidate") or {}
            model = str(cand.get("model") or suggestion.get("model") or "")
            provider = str(cand.get("provider") or suggestion.get("provider") or "")
            tier = cand.get("tier") or cand.get("class")
            shown_model = plain_model_name(model, str(tier) if tier is not None else None, provider)
            newer = suggestion.get("replaces") and f" (newer version of {plain_model_name(suggestion['replaces'])}, which is retired)"
            models.append(shown_model + (newer or " (your current model)" if suggestion.get("role") == "current" else ""))
        agents = []
        for site in task.call_sites or []:
            agent = str(site.get("agent") or "")
            if agent and agent not in agents:
                agents.append(agent)
        shown = task.name if task.name and task.name != task.id else _plain_step_name(task.id)
        if len(agents) > 1:
            shown += " (" + ", ".join(agents) + ")"
        lines += _wrap_plan_line(f"{number}. {shown}", 80, cont="   ")
        lines += _field("Approx. max cost", _money(float(plan_costs.get(task.id) or 0.0)))
        lines += _field("Models selected", ", ".join(dict.fromkeys(models)) or "no model")
        note = "the order of the options" if task.task_type == "rank" else judge_note(step_format(task))
        for start, short in (
            ("Answers are judged against these labels: ", "the labels "),
            ("Answers are judged on the JSON fields ", "the fields "),
            ("Free-text answers are judged on whether they say ", "whether answers say "),
            ("Answers are judged as ", ""),
        ):
            if note.startswith(start):
                note = short + note[len(start):]
        if note:
            lines += _field("Judged on", note.rstrip("."))
        lines += _field("Test cases", _case_count_line(cases))
        lines.append("")
    budget = cfg.get("budget_usd")
    over = budget is not None and total > float(budget) + 1e-12
    lines += ["", *_cost_lines(cfg, total)]
    lines.extend(_menu_lines(cfg, tasks, test_plan, cases_by_task, total))
    return "\n".join(lines), total


def _cost_lines(cfg: dict[str, Any], total: float) -> list[str]:
    budget = cfg.get("budget_usd")
    # Rounded up, so it matches the new budget offered below it.
    shown = _money(_new_budget(total) if total >= 0.01 else total)
    if budget is None:
        return [f"This test could cost up to {shown}."]
    lines = [f"This test could cost up to {shown}. Your budget is ${float(budget):.2f}."]
    if total > float(budget) + 1e-12:
        lines.append("The estimate is over the budget, so the test cannot start yet.")
    return lines


def _new_budget(total: float) -> float:
    """The estimate rounded up to the next cent."""
    return math.ceil(total * 100 - 1e-7) / 100


def _accepted_budget(total: float) -> float:
    """The budget covers the whole run, so the planning already paid for is added to the test's cost."""
    from model_selector.callguard import spent_usd

    return _new_budget(total + spent_usd())


def _menu_lines(cfg, tasks, test_plan, cases_by_task, total: float) -> list[str]:
    from model_selector.screens import next_step_lines

    return next_step_lines(_plan_screen_actions(cfg, tasks, test_plan, cases_by_task, total))


def _short_menu(cfg, tasks, test_plan, cases_by_task, total: float) -> str:
    """Only the choices again, after something was viewed."""
    from model_selector.screens import section_lines

    lines = section_lines("Question 8 of 8: Run the test?  What next?")
    lines.extend(_cost_lines(cfg, total))
    lines.extend(_menu_lines(cfg, tasks, test_plan, cases_by_task, total))
    return "\n".join(lines)


def _checked_plan_costs(
    cfg: dict[str, Any],
    tasks: list[TaskSpec],
    test_plan: dict[str, Any],
    cases_by_task: dict[str, list],
    *,
    typical: bool = False,
) -> tuple[dict[str, float], float]:
    """Use the same estimate the budget check uses after the user says yes."""
    from model_selector.budget import estimate_run
    from model_selector.config import estimate_safety_margin

    by_task = {}
    for row in test_plan.get("tasks") or []:
        built = []
        for suggestion in row.get("suggestions") or []:
            raw = dict(suggestion.get("candidate") or {})
            model = str(raw.get("model") or suggestion.get("model") or "")
            provider = str(raw.get("provider") or suggestion.get("provider") or cfg.get("provider") or "openrouter")
            if not model:
                continue
            raw.setdefault("id", f"{row.get('task_id')}:{model}")
            raw["model"] = model
            raw["provider"] = provider
            raw.setdefault("tier", raw.get("class") or "small")
            from model_selector.models import Candidate

            built.append(Candidate.from_dict(raw))
        by_task[row.get("task_id")] = built
    flat = [cand for group in by_task.values() for cand in group]
    cap = float(cfg.get("budget_usd") or 0.0)
    plan = estimate_run(
        tasks,
        cases_by_task,
        flat,
        int(cfg.get("repeats") or 1),
        cap,
        judge_calls=bool(cfg.get("judge_model")),
        typical=typical,
        judge_model=str(cfg.get("judge_model") or "") or None,
        safety_margin=estimate_safety_margin(cfg),
        candidates_by_task=by_task,
        max_cases_per_task=cfg.get("max_cases_per_task"),
        offline=str(cfg.get("provider") or "") == "mock",
    )
    costs: dict[str, float] = {task.id: 0.0 for task in tasks}
    margin_ratio = (plan.estimated_usd / plan.raw_estimated_usd) if plan.raw_estimated_usd else 1.0
    for row in plan.breakdown:
        costs[str(row.get("task_id"))] = costs.get(str(row.get("task_id")), 0.0) + float(row.get("estimated_usd") or 0.0) * margin_ratio
    return costs, float(plan.estimated_usd)


def _wrap_plan_line(text: str, width: int, *, cont: str = "    ") -> list[str]:
    if len(text) <= width:
        return [text]
    import textwrap

    return textwrap.wrap(text, width=width, subsequent_indent=cont, break_long_words=False, break_on_hyphens=False) or [text]


def _cost_text(cost: float, note: str) -> str:
    if note:
        return f"price unknown; counted as ${cost:.4f} ({note})"
    return f"estimated ${cost:.4f}"


def _unit_cost(model: str, provider: str, cand: dict[str, Any], suggestion: dict[str, Any]) -> tuple[float, str]:
    from model_selector.models import Candidate
    from model_selector.pricing import PRICE_TABLE, conservative_estimate

    raw = cand.get("cost_per_request")
    if raw is None:
        raw = cand.get("prior_cost_per_request")
    if raw is None:
        raw = suggestion.get("cost_per_request")
    if raw is None:
        raw = suggestion.get("prior_cost_per_request")
    if raw is not None:
        return float(raw), ""
    live = _live_unit_price(model)
    if live is not None:
        return live, ""
    if cand.get("input_cost_per_mtok") is not None and cand.get("output_cost_per_mtok") is not None:
        built = Candidate(
            id=model or "candidate",
            tier=str(cand.get("tier") or cand.get("class") or "small"),
            model=model,
            provider=provider,
            input_cost_per_mtok=float(cand["input_cost_per_mtok"]),
            output_cost_per_mtok=float(cand["output_cost_per_mtok"]),
        )
        return conservative_estimate(built), ""
    if model in PRICE_TABLE or model.startswith("mock-") or provider in {"mock", "code"}:
        built = Candidate(id=model or "candidate", tier=str(cand.get("tier") or "small"), model=model or "mock-small", provider=provider or "mock")
        return conservative_estimate(built), ""
    built = Candidate(
        id=model or "candidate",
        tier=str(cand.get("tier") or cand.get("class") or suggestion.get("class") or "frontier"),
        model=model or "unknown",
        provider=provider or "unknown",
    )
    unit = conservative_estimate(built, 400, 80)
    return unit, "conservative tier floor for 400 input tokens and 80 output tokens"


def _synthetic_cost(cfg: dict[str, Any], task: TaskSpec, cases: list) -> tuple[float, str, str]:
    synthetic = [case for case in cases if getattr(case, "source", "") == "synthetic"]
    generator = str(cfg.get("generator_model") or "")
    provider = str(cfg.get("generator_provider") or cfg.get("provider") or "")
    if not synthetic:
        return 0.0, "", "synthetic generation: none on this step, $0.0000"
    if not generator:
        return 0.0, "", f"synthetic generation: {len(synthetic)} local template cases, $0.0000"
    unit, note = _unit_cost(generator, provider, {}, {})
    cost = unit * len(synthetic)
    label = f"synthetic generation: {generator} via {provider or 'unset'}, {len(synthetic)} cases, {_cost_text(cost, note)}"
    return cost, note, label


def _judge_cost(cfg: dict[str, Any], task: TaskSpec, n_cases: int, n_candidates: int, repeats: int) -> tuple[float, str, str]:
    model = str(cfg.get("judge_model") or "")
    provider = str(cfg.get("judge_provider") or cfg.get("provider") or "")
    calls = n_cases * max(1, n_candidates) * max(1, repeats)
    if not model:
        unit, note = _unit_cost("unknown-judge", provider, {"tier": "frontier"}, {})
        cost = unit * calls
        return cost, note, f"judge: model not set, {calls} calls, {_cost_text(cost, note)}"
    unit, note = _unit_cost(model, provider, {}, {})
    cost = unit * calls
    return cost, note, f"judge: {model} via {provider or 'unset'}, {calls} calls, {_cost_text(cost, note)}"


def _edit_candidates(test_plan: dict[str, Any], edit: str) -> None:
    """Apply one add or remove line: remove step model, or add step model via gateway."""
    parts = edit.split()
    if len(parts) < 3 or parts[0] not in {"add", "remove"}:
        raise RuntimeError("Use: remove <step> <model>   or   add <step> <model> via <gateway>")
    action, step, model = parts[0], parts[1], parts[2]
    for row in test_plan.get("tasks") or []:
        if row.get("task_id") != step:
            continue
        suggestions = list(row.get("suggestions") or [])
        if action == "remove":
            row["suggestions"] = [
                item for item in suggestions if (item.get("candidate") or {}).get("model") != model and item.get("model") != model
            ]
            return
        gateway = parts[4] if len(parts) >= 5 and parts[3] == "via" else ""
        if not gateway:
            raise RuntimeError("Adding a candidate needs: add <step> <model> via <gateway>")
        suggestions.append({"model": model, "provider": gateway, "candidate": {"model": model, "provider": gateway}, "why": "Added on the run plan."})
        row["suggestions"] = suggestions
        return
    raise RuntimeError(f"No step named {step} is on the run plan.")


def _prepare_test_plan(
    tasks: list[TaskSpec],
    out_dir: Path,
    *,
    offline: bool,
    test_plan_path: Path | None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if test_plan_path:
        plan_doc = load_test_plan(test_plan_path)
    elif offline:
        plan_doc = suggest_for_tasks(tasks, offline=True, live=False)
        plan_doc["offline_test_output"] = True
        plan_doc["notice"] = "Offline test output. This is not a real plan."
        print("Offline test output. This is not a real plan.", file=__import__("sys").stderr)
    else:
        plan_doc = _live_candidate_plan(tasks, cfg or {})
    paths = write_test_plan(out_dir, plan_doc)
    plan_doc["_paths"] = paths
    return plan_doc


_WRITING = "Choosing models and writing test cases…"
_WRITING_HINT = "This usually takes 1 to 3 minutes. Next: you'll see the test plan and its cost."


def _writing_line(writing_cases: bool):
    """One running line from the last answer to the test plan, while cases are written and checked."""
    if not writing_cases:
        return nullcontext()
    return progress_work(_WRITING, done_text=f"{tick()} Models chosen and test cases written", hint=_WRITING_HINT)


def _live_candidate_plan(tasks: list[TaskSpec], cfg: dict[str, Any]) -> dict[str, Any]:
    if tasks and all((task.custom or {}).get("has_own_cases") for task in tasks):
        message, hint = "Choosing models…", "Next: you'll see the test plan and its cost."
    else:
        message, hint = _WRITING, _WRITING_HINT
    with progress_work(message, hint=hint):
        return _live_candidate_plan_now(tasks, cfg)


def _live_candidate_plan_now(tasks: list[TaskSpec], cfg: dict[str, Any]) -> dict[str, Any]:
    """Ask the reasoning model for candidates. A live run does not use the rule list."""
    from model_selector.live_catalog import build_live_catalog
    from model_selector.reasoner import ensure_reasoning_model, get_reasoner

    ensure_reasoning_model(cfg, offline=False, config_path=cfg.get("_config_path"))
    from model_selector.interactive import progress_work

    reasoner = get_reasoner(cfg, offline=False)
    catalog = build_live_catalog(offline=False, live=True)
    catalog = _merge_gateway_lists(catalog)
    catalog = _add_openrouter_chat_models(catalog)
    catalog, catalog_dropped = _filter_catalog_to_reachable(catalog)
    limits_by_task = {
        task.id: {
            "accuracy_target": task.quality_bar,
            "max_latency_ms": task.latency_budget_ms,
            "task_type": task.task_type,
        }
        for task in tasks
    }
    if hasattr(reasoner, "suggest_candidates_for_steps"):
        grouped = reasoner.suggest_candidates_for_steps(tasks, catalog, limits_by_task)
    else:
        grouped = {task.id: reasoner.suggest_candidates(task, catalog, limits_by_task[task.id]) for task in tasks}
    cfg["_suggested_cases"] = getattr(reasoner, "last_cases", {})
    plans = []
    for task in tasks:
        suggestions = grouped.get(task.id) or []
        suggestions = _map_suggestions_to_keyed_gateways(suggestions, cfg)
        kept, dropped = _drop_unreachable(suggestions)
        kept, unlisted, _list_msgs = _drop_unlisted_models(kept, offline=False)
        dropped.extend(unlisted)
        if len([item for item in kept if str((item.get("candidate") or {}).get("model") or "") != "code"]) < 2:
            kept.extend(_fallback_candidates(task, catalog, kept))
        kept = _with_current_model(task, kept)
        named = next((str(site["model"]) for site in task.call_sites or [] if isinstance(site, dict) and site.get("model")), "")
        untestable = "" if not named or any(item.get("role") == "current" for item in kept) else named
        plans.append(
            {
                "current_unavailable": untestable,
                "task_id": task.id,
                "task_type": task.task_type,
                "suggestions": kept,
                "dropped": dropped + catalog_dropped,
            }
        )
    return {
        "version": 1,
        "source": "reasoning-model",
        "tasks": plans,
    }


def _merge_gateway_lists(catalog: dict[str, Any]) -> dict[str, Any]:
    """Add each reachable gateway's model list to the built-in catalog."""
    from model_selector.callguard import call_purpose
    from model_selector.firstrun import found_gateways
    from model_selector.providers.base import get_provider

    models = list(catalog.get("models") or [])
    seen = {(str(row.get("model")), str(row.get("provider"))) for row in models}
    for gateway in found_gateways():
        provider_name = gateway["provider"]
        try:
            with call_purpose("catalog lookup"):
                listed = get_provider(provider_name, offline=False).list_models()
        except Exception as exc:
            models.append({"model": "", "provider": provider_name, "dropped": True, "reason": str(exc)})
            continue
        for row in listed or []:
            model = str(row.get("id") or row.get("model") or "")
            key = (model, provider_name)
            if not model or key in seen:
                continue
            seen.add(key)
            models.append({"model": model, "provider": provider_name, "class": row.get("class") or "chat"})
    catalog = dict(catalog)
    catalog["models"] = [row for row in models if not row.get("dropped")]
    catalog["unreachable"] = [row for row in models if row.get("dropped")]
    return catalog


def _reachable_providers() -> set[str]:
    from model_selector.firstrun import found_gateways

    reachable = {row["provider"] for row in found_gateways()} | {"mock", "code"}
    try:
        from model_selector.providers.registry import list_configured

        for row in list_configured():
            if row.get("configured") and row.get("name"):
                reachable.add(str(row["name"]))
    except (ImportError, OSError, RuntimeError, ValueError):
        return reachable
    return reachable


def _gateway_label(provider: str) -> str:
    labels = {
        "openrouter": "OpenRouter",
        "openrouter-decisions": "OpenRouter",
        "litellm": "LiteLLM",
        "groq": "Groq",
        "openai": "OpenAI",
        "anthropic": "Anthropic",
        "code": "a local rule",
        "mock": "the test gateway",
    }
    return labels.get(provider, provider or "an unnamed gateway")


def _live_unit_price(model: str) -> float | None:
    try:
        from model_selector.catalog.load import openrouter_price

        row = openrouter_price(model)
    except Exception:
        return None
    if not row or row.get("prompt") is None or row.get("completion") is None:
        return None
    return (400 / 1_000_000) * float(row["prompt"]) * 1_000_000 + (80 / 1_000_000) * float(row["completion"]) * 1_000_000


def _model_on_openrouter(model: str) -> bool:
    try:
        from model_selector.catalog.load import openrouter_price

        return openrouter_price(model) is not None
    except Exception:
        return False


def _explicit_gateways(cfg: dict[str, Any]) -> set[str]:
    found = set()
    for row in cfg.get("candidates") or []:
        if isinstance(row, dict) and row.get("provider"):
            found.add(str(row.get("provider")))
    return found


def _served_by_anthropic(model: str, reachable: set[str]) -> bool:
    return "anthropic" in reachable and model.startswith("anthropic/")


def _map_suggestions_to_keyed_gateways(suggestions: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    from model_selector.firstrun import found_gateways

    reachable = _reachable_providers()
    explicit = _explicit_gateways(cfg)
    mapped = []
    for item in suggestions:
        row = dict(item)
        cand = dict(row.get("candidate") or {})
        provider = str(cand.get("provider") or row.get("provider") or "")
        model = str(cand.get("model") or row.get("model") or "")
        if provider in reachable or provider in explicit or model.startswith("mock-") or provider in {"mock", "code"}:
            mapped.append(row)
            continue
        target = ""
        if "openrouter" in reachable and _model_on_openrouter(model):
            target = "openrouter"
        elif _served_by_anthropic(model, reachable):
            target = "anthropic"
        if target:
            row["mapped_from"] = provider
            row["provider"] = target
            cand["mapped_from"] = provider
            cand["provider"] = target
            row["candidate"] = cand
        mapped.append(row)
    return mapped


def _add_openrouter_chat_models(catalog: dict[str, Any]) -> dict[str, Any]:
    from model_selector.discover import classify_model
    from model_selector.firstrun import found_gateways

    if not any(row["provider"] == "openrouter" for row in found_gateways()):
        return catalog
    try:
        from model_selector.catalog.load import openrouter_chat_models

        listed = openrouter_chat_models()
    except Exception:
        return catalog
    models = list(catalog.get("models") or [])
    seen = {str(row.get("model")) for row in models}
    for row in listed:
        model_id = str(row.get("id") or "")
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        prompt = row.get("prompt")
        completion = row.get("completion")
        models.append(
            {
                "id": model_id,
                "model": model_id,
                "provider": "openrouter",
                "class": classify_model(model_id),
                "live_input_cost_per_mtok": None if prompt is None else float(prompt) * 1_000_000,
                "live_output_cost_per_mtok": None if completion is None else float(completion) * 1_000_000,
                "context_window": row.get("context_length"),
                "price_source": "gateway",
            }
        )
    updated = dict(catalog)
    updated["models"] = models
    return updated


def _filter_catalog_to_reachable(catalog: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, str]]]:
    from model_selector.firstrun import found_gateways

    reachable = _reachable_providers()
    kept = []
    dropped = []
    for row in catalog.get("models") or []:
        provider = str(row.get("provider") or "")
        model = str(row.get("model") or "")
        if provider in reachable or model.startswith("mock-"):
            kept.append(row)
            continue
        if "openrouter" in reachable and _model_on_openrouter(model):
            mapped = dict(row)
            mapped["mapped_from"] = provider
            mapped["provider"] = "openrouter"
            kept.append(mapped)
            continue
        if _served_by_anthropic(model, reachable):
            kept.append({**row, "mapped_from": provider, "provider": "anthropic"})
            continue
        dropped.append(
            {
                "model": model,
                "provider": provider,
                "reason": f"no key is set for {_gateway_label(provider)}",
            }
        )
    filtered = dict(catalog)
    filtered["models"] = kept
    return filtered, dropped


def _drop_unlisted_models(
    suggestions: list[dict[str, Any]], *, offline: bool
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[str]]:
    """Drop suggested models that are not on the gateway's live list."""
    if offline:
        return suggestions, [], []
    from model_selector.modelcheck import filter_listed_candidates
    from model_selector.models import Candidate

    built: list[Candidate] = []
    for item in suggestions:
        cand = item.get("candidate") or {}
        model = str(cand.get("model") or item.get("model") or "")
        provider = str(cand.get("provider") or item.get("provider") or "")
        if provider in {"code", "mock"} or model in {"code", ""} or model.startswith("mock-"):
            continue
        tier = cand.get("tier") or cand.get("class") or "small"
        built.append(
            Candidate.from_dict(
                {
                    **cand,
                    "model": model,
                    "provider": provider,
                    "id": cand.get("id") or f"{model}:{provider}",
                    "tier": tier,
                    "supports_decisions": cand.get("supports_decisions")
                    or tier == "decision"
                    or str(model).startswith("decision-"),
                }
            )
        )
    if not built:
        return suggestions, [], []
    kept_rows, messages = filter_listed_candidates(built, offline=False)
    kept_ids = {c.id for c in kept_rows}
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, str]] = []
    for item in suggestions:
        cand = item.get("candidate") or {}
        model = str(cand.get("model") or item.get("model") or "")
        provider = str(cand.get("provider") or item.get("provider") or "")
        if provider in {"code", "mock"} or model in {"code", ""} or model.startswith("mock-"):
            kept.append(item)
            continue
        if (cand.get("id") or f"{model}:{provider}") in kept_ids:
            kept.append(item)
            continue
        reason = next((msg for msg in messages if model in msg), f"{model} is not on the {provider or 'gateway'} model list")
        dropped.append({"model": model, "provider": provider, "reason": reason})
    return kept, dropped, messages


def _drop_unreachable(suggestions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    from model_selector.firstrun import found_gateways

    reachable = _reachable_providers()
    kept = []
    dropped = []
    for item in suggestions:
        cand = item.get("candidate") or {}
        provider = str(cand.get("provider") or item.get("provider") or "")
        model = str(cand.get("model") or item.get("model") or "")
        if provider in reachable or model.startswith("mock-"):
            kept.append(item)
        else:
            dropped.append(
                {
                    "model": model,
                    "provider": provider,
                    "reason": f"{model} is not available on a gateway you have a key for",
                }
            )
    return kept, dropped


def _attach_tested_with(run: dict[str, Any], tasks: list[TaskSpec], cases_by_task: dict[str, list]) -> None:
    from model_selector.cases_file import _source_label
    from model_selector.pii import case_for_sending

    by_task: dict[str, list] = {}
    for row in run.get("results") or []:
        by_task.setdefault(str(row.get("task_id") or ""), []).append(row)
    by_id = {task.id: task for task in tasks}
    for decision in run.get("decisions") or []:
        task = by_id.get(str(decision.get("task_id") or ""))
        if task is None:
            continue
        rows = []
        for case in cases_by_task.get(task.id) or []:
            answers = []
            for result in by_task.get(task.id) or []:
                match = next((item for item in result.get("outputs") or [] if item.get("case_id") == case.id), None)
                if match:
                    tries = [item for item in result.get("outputs") or [] if item.get("case_id") == case.id]
                    passes = {bool(item.get("passed")) for item in tries}
                    answers.append(
                        {
                            "model": result.get("model") or result.get("candidate_id"),
                            "answer": match.get("answer"),
                            "passed": "sometimes" if len(passes) > 1 else passes.pop(),
                            "tries": len(tries),
                            "error": match.get("error"),
                        }
                    )
            shown_input, shown_expected = case_for_sending(case)
            rows.append(
                {
                    "input": shown_input,
                    "expected": shown_expected,
                    "from": _source_label(case),
                    "answers": answers,
                }
            )
        decision["tested_with"] = rows


def _fakify_written_cases(cases_by_task: dict[str, list]) -> None:
    from model_selector.pii import fakify_written_case

    written = {"synthetic", "example", "design", "reasoning-model", ""}
    for cases in cases_by_task.values():
        for case in cases:
            if str(getattr(case, "source", "") or "") not in written:
                continue
            case.input, case.expected = fakify_written_case(case.input, case.expected, invented=str(case.source or "") in {"synthetic", "reasoning-model"})


def _case_count_line(cases: list) -> str:
    total = len(cases)
    from_file = sum(1 for case in cases if str(getattr(case, "source", "")) in {"imported", "file", "real", "edited"})
    written = total - from_file
    noun = "test case" if total == 1 else "test cases"
    if from_file and written:
        return f"{total} {noun} ({from_file} from your file, {written} written for you)"
    if from_file:
        return f"{total} {noun} from your file"
    return f"{total} {noun} written for you"


def _block(label: str, text: str) -> list[str]:
    """A labelled value, wrapped under its own column and keeping its line breaks."""
    out: list[str] = []
    for index, part in enumerate(str(text).splitlines() or [""]):
        head = f"    {label:<9}: " if index == 0 else " " * 15
        out += _wrap_plan_line(head + part, 80, cont=" " * 15)
    return out


def _expected_lines(task: TaskSpec, expected: Any) -> list[str]:
    from model_selector.case_format import step_format

    fmt = step_format(task)
    value = expected
    if isinstance(value, str) and value.strip().startswith(("{", "[")):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    if task.task_type == "rank":
        order = value if isinstance(value, list) else [part.strip() for part in str(value).split(">") if part.strip()]
        return _block("Expected", "The model should rank them in this order:\n" + "\n".join(f"  {i}. {item}" for i, item in enumerate(order, 1)))
    if isinstance(value, dict):
        rows = "\n".join(f"  {key}: {item}" for key, item in value.items())
        return _block("Expected", "The model should pull out these details:\n" + rows)
    if str(value).strip().lower() in {"yes", "no"}:
        return _block("Expected", f'The model should answer "{value}"')
    if fmt.get("kind") == "label":
        return _block("Expected", f'The model should classify this as "{value}"')
    return _block("Expected", "The model's answer should say the same thing as:\n" + str(value))


def _show_cases(tasks: list[TaskSpec], cases_by_task: dict[str, list], *, examples_only: bool) -> None:
    from model_selector.screens import print_section

    print_section("Example test cases, 2 per step" if examples_only else "All test cases")
    print("Input    = what the model is sent", flush=True)
    print("Expected = the answer it should give", flush=True)
    for number, task in enumerate(tasks, start=1):
        cases = list(cases_by_task.get(task.id) or [])
        print_section(f"Step {number} of {len(tasks)} · {task.name or task.id}")
        chosen = cases[:2] if examples_only else cases
        if examples_only and len(cases) > 1:
            chosen = [cases[0], cases[-1]]
        for position, case in enumerate(chosen, start=1):
            kind = ""
            if examples_only and len(chosen) > 1:
                kind = " (typical)" if position == 1 else " (tricky)"
            given = case.input if isinstance(case.input, str) else json.dumps(case.input, ensure_ascii=False, indent=2)
            print("", flush=True)
            print(f"  Test case {position}{kind}", flush=True)
            for line in _block("Input", given) + _expected_lines(task, case.expected):
                print(line, flush=True)


def _ask_for_golden_cases(tasks, cases_by_task, cfg, out_dir, evals_dir):
    return _add_own_cases(tasks, cases_by_task, _ask_about_own_cases(evals_dir))


def _ask_about_own_cases(evals_dir) -> tuple[list, str] | None:
    """Question 7: the person's own test cases and the file name, or None to have them written."""
    from model_selector.interactive import ask, stdin_is_interactive

    path = Path(evals_dir) if evals_dir else None
    asking = stdin_is_interactive() and path is None
    while True:
        if asking:
            print_section("Question 7 of 8: Do you already have test cases with expected answers for these steps?")
            print_next_steps(
                [
                    ("f", "point to a file (JSONL, DeepEval, Promptfoo, or Braintrust)"),
                    ("w", "say no, and have them written for you"),
                    ("n", "stop"),
                ]
            )
            path = None
            answer = ask("Test cases: ", optional=True).strip().lower()
            if answer in {"n", "no"}:
                raise RuntimeError("Stopped. No models were tested.")
            if answer in {"f", "file"}:
                raw = ask("File path: ", optional=True).strip().strip("\"'")
                path = Path(raw).expanduser() if raw else None
        if path is None:
            if asking:
                chosen("Test cases: written for you")
            return None
        try:
            imported = _read_golden_cases(path)
        except RuntimeError as exc:
            if not asking:
                raise
            print(str(exc), flush=True)  # A mistyped path must not end the run and lose the work so far.
            continue
        if asking:
            chosen(f"Test cases: your file, {path.name}")
        return imported, path.stem


def _cases_for_step(task, imported: list) -> list:
    from model_selector.runstate import steps_match

    names = {task.id, task.name, _plain_step_name(task.id)}
    return [case for case in imported if steps_match(str(case.task_id or ""), task.id) or str(case.task_id or "") in names]


def _name_single_step(tasks, imported: list, stem: str) -> None:
    if len(tasks) == 1:
        # With one step there is no doubt where cases that name no step belong.
        for case in imported:
            if str(case.task_id or "") in {"", stem}:
                case.task_id = tasks[0].id


def _mark_steps_with_own_cases(tasks, own: tuple[list, str] | None) -> None:
    """A step whose file has enough usable cases needs none written. The rest are listed first."""
    from model_selector.case_format import case_fits, step_format
    from model_selector.interactive import ask, stdin_is_interactive

    if own is None:
        return
    imported, stem = own
    _name_single_step(tasks, imported, stem)
    missing = []
    for task in tasks:
        fmt = step_format(task)
        usable = _distinct_cases([case for case in _cases_for_step(task, imported) if case_fits(case.expected, fmt)])
        task.custom = dict(task.custom or {})
        if len(usable) >= 2:
            task.custom["has_own_cases"] = True
        else:
            missing.append(str(task.name or task.id))
    if not missing or not stdin_is_interactive():
        return
    print(f"Your file does not have enough test cases for: {', '.join(missing)}.", flush=True)
    print_next_steps([("w", "have test cases written for those steps"), ("n", "stop")])
    while True:
        answer = ask("Your choice: ", optional=True).strip().lower()
        if answer in {"w", "write"}:
            return
        if answer in {"n", "no", ""}:
            raise RuntimeError("Stopped. No models were tested.")
        print("Please type w or n.", flush=True)


def _without_written_cases(cases: list) -> list:
    """Leave out the template cases made before the person was asked for their own."""
    return [case for case in cases if str(case.source or "") not in {"synthetic", "reasoning-model"}]


def _add_own_cases(tasks, cases_by_task, own: tuple[list, str] | None):
    if own is None:
        return cases_by_task
    imported, stem = own
    _name_single_step(tasks, imported, stem)
    for task in tasks:
        matched = _cases_for_step(task, imported)
        for case in matched:
            case.source = "imported"
            case.task_id = task.id
        if matched:
            existing = list(cases_by_task.get(task.id) or [])
            cases_by_task[task.id] = matched + existing
        print(f"{task.name or task.id}: {len(matched)} cases matched.", flush=True)
    matched_ids = {id(case) for task in tasks for case in (cases_by_task.get(task.id) or []) if case.source == "imported"}
    unmatched = [case for case in imported if id(case) not in matched_ids]
    if unmatched:
        print(f"{len(unmatched)} cases did not match a step. Name the step on each case.", flush=True)
        print("Use these names as task_id: " + ", ".join(str(task.name or task.id) for task in tasks), flush=True)
    return cases_by_task


def _read_golden_cases(path: Path) -> list:
    from model_selector.importers.base import import_evals

    if not path.exists():
        raise RuntimeError(f"I could not find that test-case file: {path}")
    try:
        imported = import_evals(path)
    except Exception as exc:
        raise RuntimeError(f"I could not read that test-case file. {exc}") from exc
    if not imported:
        raise RuntimeError("That file has no test cases with expected answers.")
    return imported


def _case_file(cfg: dict[str, Any]) -> Path:
    return Path(str(cfg.get("_out_dir") or ".model-selector/out")) / "test-cases.md"


def _refresh_cases_from_file(cfg: dict[str, Any], tasks: list[TaskSpec], cases_by_task: dict[str, list] | None) -> dict[str, list] | None:
    from model_selector.cases_file import TestCaseFileError, read_test_cases

    if cases_by_task is None:
        return None
    if not cfg.get("_out_dir"):
        return cases_by_task
    path = _case_file(cfg)
    if not path.exists():
        return cases_by_task
    try:
        loaded = read_test_cases(path, tasks)
    except TestCaseFileError as exc:
        print(str(exc), flush=True)
        return None
    if not loaded:
        return cases_by_task
    for task in tasks:
        if task.id in loaded:
            cases_by_task[task.id] = loaded[task.id]
    return cases_by_task


def _open_case_file(cfg: dict[str, Any]) -> None:
    from model_selector.cases_file import open_test_cases

    path = _case_file(cfg)
    if not path.exists():
        print(f"Open this file to edit the test cases: {path}", flush=True)
        return
    open_test_cases(path)


def _user_case(case: Any) -> bool:
    return str(getattr(case, "source", "") or "") in {"imported", "file", "real", "edited"}


def _drop_to_count(cases: list, target: int) -> list:
    kept = list(cases)
    while len(kept) > target:
        index = next((i for i in range(len(kept) - 1, -1, -1) if not _user_case(kept[i])), None)
        if index is None:
            kept.pop()
        else:
            del kept[index]
    return kept


def _change_case_count(
    cfg: dict[str, Any],
    tasks: list[TaskSpec],
    test_plan: dict[str, Any],
    cases_by_task: dict[str, list],
) -> None:
    from model_selector.cases_file import write_test_cases
    from model_selector.interactive import ask

    raw = ask("How many test cases should each step use? ", optional=True).strip()
    try:
        target = int(raw)
    except ValueError:
        print("Type a number, like 5 or 10.", flush=True)
        return
    if target < 1:
        print("Use at least 1 test case.", flush=True)
        return
    which = ask("Press Enter to apply this to every step, or type one step name: ", optional=True).strip()
    chosen = tasks
    if which:
        chosen = [
            task
            for task in tasks
            if which.lower() in {task.id.lower(), str(task.name or "").lower(), _plain_step_name(task.id).lower()}
        ]
        if not chosen:
            print("I could not find that step.", flush=True)
            return
    raising = any(len(cases_by_task.get(task.id) or []) < target for task in chosen)
    preview = {task.id: list(cases_by_task.get(task.id) or []) for task in tasks}
    for task in chosen:
        current = list(preview.get(task.id) or [])
        if len(current) > target:
            preview[task.id] = _drop_to_count(current, target)
        elif len(current) < target:
            # Priced before anything is written: writing the cases costs money too.
            preview[task.id] = (current * target)[:target]
    if raising:
        _costs, total = _checked_plan_costs(cfg, tasks, test_plan, preview)
        cost_text = f"about ${total:.2f}" if total >= 0.01 else "less than $0.01"
        print(f"With {target} test cases, the estimate is {cost_text}.", flush=True)
        answer = ask("Write the extra test cases? Type y or n: ", optional=True).strip().lower()
        if answer not in {"y", "yes"}:
            print("The test cases were not changed.", flush=True)
            return
    for task in chosen:
        current = list(cases_by_task.get(task.id) or [])
        if len(current) >= target:
            continue
        while len(current) < target:
            extra = _extra_cases(task, current, target, cfg)
            if not extra:
                break
            current += extra
        preview[task.id] = current
        if len(current) < target:
            print(f"{task.name or task.id} has {len(current)} test cases. No more different ones could be written.", flush=True)
    for task in chosen:
        cases_by_task[task.id] = preview[task.id]
    cfg["cases_per_step"] = target
    write_test_cases(_case_file(cfg), tasks, cases_by_task)


def _cases_that_fit(cfg, tasks, test_plan, cases_by_task) -> tuple[int, float]:
    budget = cfg.get("budget_usd")
    if budget is None:
        return 0, 0.0
    current = max((len(cases_by_task.get(task.id) or []) for task in tasks), default=0)
    for count in range(current, 0, -1):
        preview = {}
        for task in tasks:
            preview[task.id] = list(cases_by_task.get(task.id) or [])[:count]
        _costs, total = _checked_plan_costs(cfg, tasks, test_plan, preview)
        if total <= float(budget) + 1e-12:
            return count, total
    return 0, 0.0


_PREFERRED_CASES = 3


def _fit_plan(cfg, tasks, test_plan, cases_by_task) -> tuple[int, float, dict[str, list] | None]:
    """The best run that fits the budget: (cases per step, cost, trimmed models).

    Fewer models come before fewer than 3 cases. Below 3 it is still offered, as a
    first look that recommends nothing. Zero cases means nothing fits.
    """
    most = max((len(cases_by_task.get(task.id) or []) for task in tasks), default=0)
    floor = min(_PREFERRED_CASES, most)
    count, total = _cases_that_fit(cfg, tasks, test_plan, cases_by_task)
    if count and count >= floor:
        return count, total, None
    best: tuple[int, float, dict[str, list] | None] = (count, total, None)
    for keep in (2, 1):
        cheaper = _cheaper_plan(cfg, tasks, test_plan, cases_by_task, keep)
        if not cheaper:
            continue
        trimmed = {**test_plan, "tasks": [{**row, "suggestions": cheaper[0][row.get("task_id")]} for row in test_plan.get("tasks") or []]}
        count, total = _cases_that_fit(cfg, tasks, trimmed, cases_by_task)
        if count and count >= floor:
            return count, total, cheaper[0]
        if count > best[0]:
            best = (count, total, cheaper[0])
    return best


def _apply_case_count(cfg, tasks, cases_by_task, target: int) -> None:
    from model_selector.cases_file import write_test_cases

    for task in tasks:
        current = list(cases_by_task.get(task.id) or [])
        if len(current) > target:
            cases_by_task[task.id] = _drop_to_count(current, target)
    cfg["cases_per_step"] = target
    write_test_cases(_case_file(cfg), tasks, cases_by_task)


def _prefer_varied_expected(cases: list, target: int) -> list:
    """Keep different expected answers before repeating the same one."""
    chosen = []
    seen = set()
    for case in cases:
        key = json.dumps(getattr(case, "expected", None), sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(case)
        if len(chosen) >= target:
            return chosen
    for case in cases:
        if case in chosen:
            continue
        chosen.append(case)
        if len(chosen) >= target:
            break
    return chosen


# How many different cases a real run asks the planning model for, per step.
_DISTINCT_CASES = 5


def _may_pad(cfg: dict[str, Any]) -> bool:
    """Template copies only for practice runs. A real run pays for each case, and a copy tells it nothing."""
    return bool(cfg.get("offline")) or str(cfg.get("provider") or "") == "mock" or not cfg.get("reasoning_model")


def _written_inputs(cases: list) -> list[str]:
    """Inputs the model may be told not to repeat. The person's own cases are not sent for this."""
    from model_selector.pii import disguise_example, fakify_written_case

    shown = []
    for case in cases:
        source = str(case.source or "")
        if _user_case(case) or source == "log":
            continue
        # Never show "[NAME]" here: the model copies it into the cases it writes next.
        hide = (lambda value: fakify_written_case(value, None, invented=True)) if source in {"synthetic", "reasoning-model"} else (
            lambda value: disguise_example(value, None)
        )
        shown.append(str(hide(case.input)[0]))
    return shown


def _extra_cases(task, current: list, target: int, cfg: dict[str, Any]) -> list:
    """More cases for a step that is short: written by the planning model in a real run."""
    if _may_pad(cfg):
        from model_selector.synth import fill_cases

        return fill_cases(task, current, target)
    if not current or all(str(case.source or "") in {"real", "imported", "file", "edited", "log"} for case in current):
        return []  # The person's own cases are tested as they are.
    from model_selector.case_format import case_fits, step_format

    try:
        written = _more_cases_from_model(task, {**cfg, "_have_inputs": _written_inputs(current)})
    except Exception:  # noqa: BLE001 — the cases already written are still usable
        return []
    fmt = step_format(task)
    seen = {str(case.input).strip().lower() for case in current}
    extra = []
    for case in written:
        key = str(case.input).strip().lower()
        if key in seen or _is_placeholder(case) or case.expected in (None, ""):
            continue
        if fmt.get("kind") in {"label", "json"} and not case_fits(case.expected, fmt):
            continue
        seen.add(key)
        extra.append(case)
    return extra[: max(0, target - len(current))]


def _fill_to_cases_per_step(tasks, cases_by_task, cfg):
    from model_selector.case_format import case_fits, step_format
    from model_selector.config import cases_per_step

    target = cases_per_step(cfg)
    filled = {}
    for task in tasks:
        cases = []
        seen = set()
        fmt = step_format(task)
        for case in cases_by_task.get(task.id) or []:
            if _is_placeholder(case) or case.expected is None or case.expected == "":
                continue
            if not case_fits(case.expected, fmt) and fmt.get("kind") in {"label", "json"}:
                continue
            key = str(case.input)
            if key in seen:
                continue
            seen.add(key)
            cases.append(case)
        user = [case for case in cases if str(case.source or "") in {"imported", "file", "real", "edited"}]
        written = [case for case in cases if case not in user]
        kept = _prefer_varied_expected(user + written, target)
        wanted = target if _may_pad(cfg) else min(target, _DISTINCT_CASES)
        if len(kept) < wanted:
            extra = _extra_cases(task, kept, target, cfg)
            for case in extra:
                key = str(case.input)
                if key in seen or _is_placeholder(case):
                    continue
                seen.add(key)
                kept.append(case)
                if len(kept) >= target:
                    break
        filled[task.id] = kept[:target]
    if not _may_pad(cfg):
        _fakify_written_cases(filled)
    return filled


def _load_edited_cases(out_dir: Path, tasks: list[TaskSpec]):
    from model_selector.cases_file import TestCaseFileError, read_test_cases

    path = Path(out_dir) / "test-cases.md"
    if not path.exists():
        return {}
    try:
        return read_test_cases(path, tasks)
    except TestCaseFileError as exc:
        raise RuntimeError(str(exc)) from exc


def _ensure_case_counts(tasks: list[TaskSpec], cases_by_task: dict[str, list], cfg: dict[str, Any]) -> dict[str, list]:
    from model_selector.synth import fill_cases

    if cfg.get("_synthetic_explicit"):
        return cases_by_task
    filled = {}
    for task in tasks:
        cases = list(cases_by_task.get(task.id) or [])
        cases = [case for case in cases if not _is_placeholder(case)]
        from model_selector.config import cases_per_step as _cases_per_step

        if _may_pad(cfg):
            cases.extend(fill_cases(task, cases, _cases_per_step(cfg)))
        cases = [case for case in cases if not _is_placeholder(case)]
        filled[task.id] = cases
    return filled


def _cases_from_each_agent(tasks: list[TaskSpec], cases_by_task: dict[str, list]) -> dict[str, list]:
    from model_selector.models import EvalCase

    for task in tasks:
        agents = []
        for site in task.call_sites or []:
            agent = str(site.get("agent") or "")
            if agent and agent not in agents:
                agents.append(agent)
        if len(agents) <= 1:
            for case in cases_by_task.get(task.id) or []:
                if agents:
                    case.metadata["agent"] = agents[0]
            continue
        base = list(cases_by_task.get(task.id) or [])
        drawn = []
        for agent in agents:
            for case in base:
                drawn.append(
                    EvalCase(
                        id=f"{case.id}-{agent}",
                        task_id=task.id,
                        input=case.input,
                        expected=case.expected,
                        source=case.source,
                        metadata={**(case.metadata or {}), "agent": agent},
                    )
                )
        if drawn:
            cases_by_task[task.id] = drawn
    return cases_by_task


def _attach_agent_overrides(run: dict[str, Any], tasks: list[TaskSpec], cases_by_task: dict[str, list]) -> None:
    from model_selector.call_groups import per_agent_overrides

    results = run.get("results") or []
    models = {}
    for task_id, candidates in ((run.get("test_plan") or {}).get("candidates") or {}).items():
        del task_id, candidates
    by_task: dict[str, list] = {}
    for row in results:
        payload = dict(row)
        if not payload.get("model"):
            payload["model"] = payload.get("candidate_id")
        by_task.setdefault(str(row.get("task_id") or ""), []).append(payload)
    decisions = run.get("decisions") or []
    model_by_id = {str(row.get("candidate_id")): row.get("model") for row in results}
    for decision in decisions:
        for row in (decision.get("evidence") or {}).get("candidates") or []:
            cid = str(row.get("candidate_id") or "")
            guessed = cid.split(":", 1)[1] if ":" in cid else cid
            row["model"] = model_by_id.get(cid) or row.get("model") or guessed
    for decision, task in zip(decisions, tasks):
        pick = (decision.get("pick") or {}).get("model") or ""
        decision["agent_overrides"] = per_agent_overrides(cases_by_task.get(task.id) or [], by_task.get(task.id) or [], str(pick))
        decision["group_name"] = task.name
        decision["agents"] = []
        for site in task.call_sites or []:
            agent = str(site.get("agent") or "")
            if agent and agent not in decision["agents"]:
                decision["agents"].append(agent)


def _check_label_cases(tasks: list[TaskSpec], cases_by_task: dict[str, list], cfg: dict[str, Any]) -> dict[str, list]:
    """Drop generated classify cases whose text does not fit the expected label."""
    from model_selector.case_format import step_format

    for number, task in enumerate(tasks, start=1):
        labels = list(step_format(task).get("labels") or task.choices or [])
        if len(labels) < 2:
            continue
        kept = []
        for case in cases_by_task.get(task.id) or []:
            if str(case.source or "") in {"real", "imported", "file", "edited"}:
                kept.append(case)
                continue
            expected = str(case.expected or "")
            text = str(case.input or "").lower()
            if expected not in labels:
                continue
            others = [label for label in labels if label != expected and label.lower() in text]
            if others and expected.lower() not in text:
                continue
            kept.append(case)
        if len(kept) < len(cases_by_task.get(task.id) or []) and _may_pad(cfg):
            from model_selector.synth import fill_cases

            kept.extend(fill_cases(task, kept, max(len(cases_by_task.get(task.id) or []), 2)))
        cases_by_task[task.id] = kept
        if not cfg.get("offline") and str(cfg.get("provider") or "") != "mock" and cfg.get("reasoning_model"):
            with progress_work(f"Checking test cases: step {number} of {len(tasks)}, {task.name or task.id}…"):
                cases_by_task[task.id] = _reasoner_label_check(task, cases_by_task[task.id], cfg, labels)
    return cases_by_task


def _warn_unchecked_cases(task: TaskSpec, why: str) -> None:
    over = "budget" in why.lower() or "more than the" in why.lower()
    reason = "the budget does not cover the check" if over else "the check failed"
    from model_selector.interactive import pause_progress

    pause_progress()  # The warning gets its own line.
    print(
        f"Note: the test cases written for {task.name or task.id} were not checked, because {reason}. "
        "Read them before trusting the scores (type 'v' at the next screen).",
        file=__import__("sys").stderr,
        flush=True,
    )


def _reasoner_label_check(task: TaskSpec, cases: list, cfg: dict[str, Any], labels: list[str]) -> list:
    from model_selector.reasoner import get_reasoner

    written = [case for case in cases if str(case.source or "") not in {"real", "imported", "file", "edited"}]
    if not written:
        return cases
    reasoner = get_reasoner(cfg, offline=False)
    payload = [{"input": case.input, "expected": case.expected} for case in written]
    prompt = (
        "For each case, say whether the expected label is right for the text under the step's prompt and any rules in it. "
        "Reply with JSON only: {\"keep\":[true,false]}. "
        f"Step prompt: {scrub(str(task.prompt or task.question or ''))}. "
        f"Labels: {labels}. Cases: {json.dumps(payload, ensure_ascii=False)}"
    )
    try:
        parsed = reasoner._complete_json(prompt, purpose="case check")
    except Exception as exc:  # noqa: BLE001 — the cases are still usable, but the person must know
        _warn_unchecked_cases(task, str(exc))
        return cases
    flags = parsed.get("keep") if isinstance(parsed, dict) else None
    if not isinstance(flags, list) or len(flags) != len(written):
        _warn_unchecked_cases(task, "the reply did not cover every case")
        return cases
    drop = {id(case) for case, keep in zip(written, flags) if keep is not True}
    return [case for case in cases if id(case) not in drop]


def _apply_suggested_cases(tasks: list[TaskSpec], cases_by_task: dict[str, list], cfg: dict[str, Any]) -> dict[str, list]:
    from model_selector.models import EvalCase

    suggested = cfg.get("_suggested_cases") or {}
    for task in tasks:
        rows = suggested.get(task.id) or suggested.get(task.name) or suggested.get(task.description) or []
        if not rows:
            continue
        built = [
            case
            for case in (cases_by_task.get(task.id) or [])
            if str(case.source or "") in {"imported", "file", "real", "edited", "design", "example"}
        ]
        have = {str(case.input).strip().lower() for case in built}
        for index, row in enumerate(rows, start=1):
            if str(row.get("input")).strip().lower() in have:
                continue
            built.append(
                EvalCase(
                    id=f"{task.id}-case-{index}",
                    task_id=task.id,
                    input=row.get("input"),
                    expected=row.get("expected"),
                    source="synthetic",
                )
            )
        if built:
            cases_by_task[task.id] = built
    return cases_by_task


def _require_real_cases(tasks: list[TaskSpec], cases_by_task: dict[str, list], cfg: dict[str, Any] | None = None) -> dict[str, list]:
    from model_selector.models import EvalCase

    kept = []
    for task in tasks:
        from model_selector.case_format import case_fits, step_format

        fmt = step_format(task)
        real = _distinct_cases(
            [
                case
                for case in cases_by_task.get(task.id) or []
                if not _is_placeholder(case) and case_fits(case.expected, fmt)
            ]
        )
        if len(real) < 2:
            real = _repair_short_cases(task, real, cfg)
        if real is None:
            continue
        real = [case for case in real if case_fits(case.expected, fmt)]
        if len(real) < 2:
            continue
        cases_by_task[task.id] = real
        task.examples = [{"input": case.input, "expected": case.expected} for case in real]
        kept.append(task)
    tasks[:] = kept
    return cases_by_task


def _saved_more_cases(cfg: dict[str, Any]) -> dict[str, list]:
    folder = cfg.get("_out_dir")
    if not folder:
        return {}
    try:
        data = json.loads((Path(folder) / "more-cases.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_more_cases(cfg: dict[str, Any], key: str, rows: list) -> None:
    folder = cfg.get("_out_dir")
    if not folder:
        return
    from model_selector.privacy import restrict_file, safe_write_text

    path = Path(folder) / "more-cases.json"
    safe_write_text(path, json.dumps({**_saved_more_cases(cfg), key: rows}, default=str), scrubbed=False)
    restrict_file(path)


def _more_cases_from_model(task: TaskSpec, cfg: dict[str, Any]) -> list:
    """Four more cases. A reply already paid for is reused, unless the person asked for fresh ones."""
    from model_selector.models import EvalCase
    from model_selector.reasoner import get_reasoner

    from model_selector.interactive import progress_work

    from model_selector.case_format import step_format

    fmt = step_format(task)
    prompt = (
        "Write 4 distinct test cases as JSON: "
        '{"cases":[{"input":"...","expected":"..."}]}. '
        f"Step: {task.name}. Purpose: {task.description or task.name}. "
        f"Prompt: {fmt.get('prompt') or ''}. Output: {fmt.get('kind')}. "
        f"Labels: {fmt.get('labels') or []}. JSON keys: {fmt.get('keys') or []}. "
        "The expected output must use those labels, those JSON keys, or free text. "
        "Give people made-up full names, never a placeholder such as [NAME]. "
        "The step's prompt is sent to the model exactly as written, followed by your input. Rules or policy already in the prompt are fixed: do not repeat them, change them or add other rules in the input. Write the input as only what fills the {...} gaps, and make each expected answer follow those rules exactly."
    )
    have = cfg.get("_have_inputs") or []
    if have:
        prompt += f" Do not repeat these inputs: {json.dumps(have)}"
    saved = _saved_more_cases(cfg)
    key = hashlib.sha256(f"{cfg.get('reasoning_model')}\n{prompt}".encode("utf-8")).hexdigest()
    if key in saved and not cfg.get("_fresh_cases"):
        rows = saved[key]
    else:
        try:
            with progress_work(f"Writing test cases: {task.name or task.id}…"):
                parsed = get_reasoner(cfg, offline=False)._complete_json(prompt, purpose="test cases")
        except RuntimeError as exc:
            # A reply that was paid for but unreadable is not bought again on the next run.
            if "could not be parsed" in str(exc):
                _save_more_cases(cfg, key, [])
            raise
        rows = (parsed.get("cases") or []) if isinstance(parsed, dict) else []
        _save_more_cases(cfg, key, rows)
    built = []
    for index, row in enumerate(rows, start=1):
        if isinstance(row, dict) and row.get("input") is not None and row.get("expected") is not None and row.get("expected") != "":
            built.append(
                EvalCase(
                    id=f"{task.id}-more-{key[:6]}-{index}",
                    task_id=task.id,
                    input=row.get("input"),
                    expected=row.get("expected"),
                    source="synthetic",
                )
            )
    return built


def _fitting_cases(task: TaskSpec, cases: list) -> list:
    from model_selector.case_format import case_fits, step_format

    fmt = step_format(task)
    return _distinct_cases([case for case in cases if case_fits(case.expected, fmt)])


def _distinct_cases(cases: list) -> list:
    seen = set()
    distinct = []
    for case in cases:
        key = json.dumps({"input": case.input, "expected": case.expected}, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        distinct.append(case)
    return distinct


def _repair_short_cases(task: TaskSpec, real: list, cfg: dict[str, Any]):
    from model_selector.interactive import ask, stdin_is_interactive
    from model_selector.models import EvalCase
    from model_selector.screens import print_next_steps

    name = task.name or _plain_step_name(task.id)
    count = len(real)
    if not stdin_is_interactive():
        raise RuntimeError(
            f"{name} has fewer than 2 real test cases. Add cases with expected answers before any model is ranked."
        )
    from model_selector.callguard import estimate_call_usd
    from model_selector.reasoner import resolve_reasoning

    resolved = resolve_reasoning(cfg or {})
    model = str(resolved.get("model") or "the reasoning model").split("/")[-1]
    cost = estimate_call_usd(resolved.get("model") or "", resolved.get("provider") or "", "cases", 800)
    cost_text = f"about ${cost:.2f}" if cost >= 0.01 else "less than $0.01"
    while len(real) < 2:
        noun = "test case" if count == 1 else "test cases"
        print(f"Question 6b of 8: I could only write {count} {noun} for {name}.", flush=True)
        print_next_steps(
            [
                ("r", f"ask {model} to write more ({cost_text})"),
                ("a", "add a case yourself"),
                ("s", "skip this step"),
                ("n", "stop"),
            ]
        )
        answer = ask("Your choice: ", optional=True).strip().lower()
        if answer in {"n", "no"}:
            raise RuntimeError("Stopped. No models were tested.")
        if answer in {"s", "skip"}:
            print(f"Skipped. {name} won't be tested.", flush=True)
            return None
        if answer in {"a", "add"}:
            incoming = ask("Case input: ", optional=True).strip()
            expected = ask("Expected output: ", optional=True).strip()
            if incoming and expected:
                real.append(
                    EvalCase(
                        id=f"{task.id}-case-{len(real) + 1}",
                        task_id=task.id,
                        input=incoming,
                        expected=expected,
                        source="example",
                    )
                )
                real = _fitting_cases(task, real)
                count = len(real)
            continue
        if answer in {"r", "retry"}:
            try:
                real.extend(_more_cases_from_model(task, {**(cfg or {}), "_have_inputs": _written_inputs(real), "_fresh_cases": True}))
            except RuntimeError as exc:
                print(f"No test cases were written. {exc}", flush=True)
            real = _fitting_cases(task, real)
            count = len(real)
            continue
        print("Type r, a, s, or n.", flush=True)
    return real


def _is_placeholder(case: Any) -> bool:
    expected = getattr(case, "expected", None)
    if expected is None and isinstance(case, dict):
        expected = case.get("expected")
    text = str(expected or "").strip().lower()
    return text in {"", "placeholder expected output", "unknown"}


def _current_model_candidate(task: TaskSpec) -> dict[str, Any] | None:
    """The model the step uses now, so a recommendation can be compared with it."""
    named = next((str(site["model"]) for site in task.call_sites or [] if isinstance(site, dict) and site.get("model")), "")
    if not named:
        return None
    from model_selector.current_models import is_retired, route_for

    route = route_for(named, _reachable_providers())
    if route is None:
        return None
    model, provider = route.model, route.provider
    return {
        "model": model,
        "provider": provider,
        "role": "current",
        "replaces": named if is_retired(named) else "",
        "why": "This is the newer version of the retired model the step uses now." if is_retired(named) else "This is what the step uses now.",
        "candidate": {"id": f"{task.id}:current:{model}", "model": model, "provider": provider, "tier": "frontier", "max_tokens": 1024},
    }


def _with_current_model(task: TaskSpec, kept: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from model_selector.current_models import same_model

    current = _current_model_candidate(task)
    if current is None:
        return kept
    for item in kept:
        if same_model((item.get("candidate") or {}).get("model") or item.get("model"), current["model"]):
            item["role"] = "current"
            item["replaces"] = current["replaces"]
            return kept
    return [current, *kept]


def _fallback_candidates(task: TaskSpec, catalog: dict[str, Any], kept: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from model_selector.live_catalog import short_catalog

    have = {str((item.get("candidate") or {}).get("model") or item.get("model") or "") for item in kept}
    extra = []
    for row in short_catalog(catalog):
        model = str(row.get("id") or "")
        if not model or model in have:
            continue
        provider = "openrouter"
        for catalog_row in catalog.get("models") or []:
            if str(catalog_row.get("model") or "") == model and catalog_row.get("provider"):
                provider = str(catalog_row.get("provider"))
                break
        extra.append(
            {
                "model": model,
                "provider": provider,
                "why": "Added so this step has more than one model to test.",
                "candidate": {"id": f"{task.id}:{model}", "model": model, "provider": provider, "tier": "small"},
            }
        )
        if len(extra) + len(have) >= 2:
            break
    return extra


def _failed_call_phrase(count: int) -> str:
    n = int(count or 0)
    return f"{n} call failed" if n == 1 else f"{n} calls failed"


def _plain_step_name(task_id: str) -> str:
    import re

    text = str(task_id)
    if re.fullmatch(r"group_\d+", text):
        return f"Step {text.split('_', 1)[1]}"
    text = text.replace("_", " ").replace("-", " ")
    parts = text.split()
    if parts and parts[0] == "step" and len(parts) > 1 and parts[1].isdigit():
        return f"Step {parts[1]}: {' '.join(parts[2:]).capitalize()}"
    return text[:1].upper() + text[1:]


def _confirm_steps_have_models(test_plan: dict[str, Any], tasks: list[TaskSpec]) -> None:
    if not test_plan.get("tasks"):
        return
    by_id = {row.get("task_id"): row for row in test_plan.get("tasks") or []}
    empty = []
    for task in tasks:
        suggestions = (by_id.get(task.id) or {}).get("suggestions") or []
        ai = [
            item
            for item in suggestions
            if str((item.get("candidate") or {}).get("provider") or item.get("provider") or "") not in {"code", ""}
            and str((item.get("candidate") or {}).get("model") or item.get("model") or "") != "code"
        ]
        if not ai:
            empty.append(_plain_step_name(task.id))
    if not empty:
        return
    print(
        "These steps have no model that can be tested with the keys you have: " + ", ".join(empty) + ".",
        file=__import__("sys").stderr,
    )
    from model_selector.interactive import ask, stdin_is_interactive

    if not stdin_is_interactive():
        raise RuntimeError(
            "No model can be tested for "
            + ", ".join(empty)
            + ". Add a key for a gateway that offers those models, or run again and choose to continue."
        )
    answer = ask("Continue without testing a model for those steps? [y/N] ", optional=True).strip().lower()
    if answer not in {"y", "yes"}:
        raise RuntimeError("Stopped. No model calls were made.")


def _shrink_cases_to_budget(
    cfg: dict[str, Any],
    tasks: list[TaskSpec],
    test_plan: dict[str, Any],
    cases_by_task: dict[str, list],
) -> None:
    budget = cfg.get("budget_usd")
    if budget is None:
        return
    while True:
        _screen, total = _run_plan_screen(cfg, tasks, test_plan, cases_by_task)
        if total <= float(budget) + 1e-12:
            return
        removed = False
        for task in tasks:
            cases = cases_by_task.get(task.id) or []
            for index in range(len(cases) - 1, -1, -1):
                if getattr(cases[index], "source", "") == "synthetic" and len(cases) > 2:
                    del cases[index]
                    removed = True
                    break
            if removed:
                break
        if not removed:
            return


def _tasks_from_groups(flow: dict[str, Any], sites) -> list[TaskSpec]:
    groups = flow.get("groups") or []
    if not groups:
        return []
    from model_selector.call_groups import site_key
    from model_selector.repos import match_repo

    by_key: dict[str, dict[str, Any]] = {}
    for site in sites:
        by_key.setdefault(site_key(site), {})[str(site.repo or "")] = site
    tasks = []
    for index, group in enumerate(groups, start=1):
        call_sites = []
        for call in group.get("calls") or []:
            found = by_key.get(f"{call.get('file')}:{call.get('function')}:{call.get('line')}") or {}
            # Two repositories may have the same file, function and line.
            home = match_repo(call.get("repo"), [Path(repo) for repo in found if repo]) if len(found) > 1 else None
            for site in [found[str(home)]] if home is not None else found.values():
                row = site.to_dict()
                row["agent"] = call.get("agent")
                call_sites.append(row)
        name = str(group.get("name") or f"Group {index}")
        prompt = " ".join(str(site.get("prompt") or "") for site in call_sites if site.get("prompt"))
        task_type = _group_task_type(group, flow, prompt, name)
        from model_selector.case_format import step_format

        probe = TaskSpec(id=f"group_{index}", name=name, task_type=task_type, prompt=prompt, question=prompt, call_sites=call_sites)
        fmt = step_format(probe)
        if fmt.get("labels") == ["Yes", "No"]:
            task_type = "yes_no"
        elif fmt.get("labels"):
            task_type = "pick_one"
        elif fmt.get("keys"):
            task_type = "extraction"
        tasks.append(
            TaskSpec(
                id=f"group_{index}",
                name=name,
                task_type=task_type,
                description=name,
                question=prompt,
                prompt=prompt,
                choices=list(fmt.get("labels") or []),
                fields=list(fmt.get("keys") or []),
                grader=suggested_grader(task_type),
                call_sites=call_sites,
                custom={"type_from_code": True},
            )
        )
    return tasks


def _group_task_type(group: dict[str, Any], flow: dict[str, Any], prompt: str = "", name: str = "") -> str:
    files = {str(call.get("file") or "") for call in group.get("calls") or []}
    stems = {Path(item).stem.replace("_", "-") for item in files if item}
    from model_selector.repos import match_repo

    everywhere = [Path(repo) for repo in dict.fromkeys(str(call.get("repo") or "") for row in flow.get("groups") or [] for call in row.get("calls") or []) if repo]
    homes = {str(call.get("repo") or "") for call in group.get("calls") or []}
    for step in flow.get("steps") or []:
        home = match_repo(step.get("repo"), everywhere) if len(everywhere) > 1 else None
        if home is not None and str(home) not in homes:
            continue  # A step of another repository, which may have a file of the same name.
        step_files = {str(item.get("file") or "") for item in step.get("call_sites") or [] if isinstance(item, dict)}
        step_id = str(step.get("id") or "").replace("_", "-")
        members = {str(item).replace("_", "-") for item in (step.get("from_steps") or [])}
        if step.get("task_type") and ((files & step_files) or step_id in stems or stems & members):
            return str(step.get("task_type"))
    from model_selector.infer import infer_task_type

    guessed = infer_task_type(f"{name} {prompt}", default="")
    return guessed or "writing"


def _tasks_from_flow_steps(flow: dict[str, Any], sites) -> list[TaskSpec]:
    """Build live Audit tasks from the approved flow. Call sites are attached, not guessed."""
    grouped: dict[str, list] = {}
    for site in sites:
        key = slugify(site.step or Path(site.file).stem)
        grouped.setdefault(key, []).append(site.to_dict())
        grouped.setdefault(site.step or Path(site.file).stem, []).append(site.to_dict())
    tasks = []
    for step in flow.get("steps") or []:
        step_id = str(step.get("id") or "")
        if not step_id:
            continue
        members = [str(item) for item in (step.get("from_steps") or [step_id])]
        call_sites = []
        for member in members:
            call_sites.extend(grouped.get(member) or grouped.get(slugify(member)) or [])
        task_type = str(step.get("task_type") or "")
        if not task_type:
            raise RuntimeError(
                f"The reasoning model did not name a task type for step {step_id}. No plan was written."
            )
        tasks.append(
            TaskSpec(
                id=step_id,
                name=step_id,
                task_type=task_type,
                description=str(step.get("purpose") or ""),
                grader=suggested_grader(task_type),
                call_sites=call_sites,
            )
        )
    if not tasks:
        raise RuntimeError("The reasoning model returned no steps. No plan was written.")
    return tasks


def _keep_planned_tasks(
    tasks: list[TaskSpec],
    plan_doc: dict[str, Any],
) -> tuple[list[TaskSpec], list[str]]:
    """Keep only steps still listed in the test plan. Removed steps are skipped."""
    planned_ids = [row.get("task_id") for row in plan_doc.get("tasks") or [] if row.get("task_id")]
    planned = set(planned_ids)
    by_id = {task.id: task for task in tasks}
    kept = [by_id[task_id] for task_id in planned_ids if task_id in by_id]
    skipped = [task.id for task in tasks if task.id not in planned]
    return kept, skipped


def _candidates_and_why(plan_doc: dict[str, Any]) -> tuple[dict[str, list], dict[str, list[str]]]:
    by_task = {}
    why: dict[str, list[str]] = {}
    for task in plan_doc.get("tasks") or []:
        task_id = task.get("task_id")
        by_task[task_id] = candidates_from_test_plan(plan_doc, task_id=task_id)
        why[task_id] = [
            f"{(s.get('candidate') or {}).get('model')}: {s.get('why')}"
            for s in task.get("suggestions") or []
        ]
    return by_task, why


def _maybe_reason_plan(
    tasks: list[TaskSpec],
    *,
    design_path: Path,
    repos: list[Path],
    cfg: dict[str, Any],
    offline: bool,
    out_dir: Path,
    reason_flow: bool | None,
) -> list[TaskSpec]:
    """Use the reasoner for a free-form doc, an explicit request, or a doc plus repos."""
    from model_selector.design import parse_design, read_design
    from model_selector.gates import ApprovalRequired
    from model_selector.reasoned_flow import approve_flow, draft_design_flow, tasks_from_flow
    from model_selector.scanners.scan import scan_repos

    text = read_design(design_path)
    structured = bool(_yaml_tasks(text))
    from model_selector.reasoned_flow import reasoned_flow_enabled

    if not reasoned_flow_enabled(cfg, len(repos), reason_flow):
        from model_selector.design import parse_design
        from model_selector.reasoned_flow import YAML_ONLY

        yaml_tasks = _yaml_tasks(text)
        if not yaml_tasks:
            raise RuntimeError(YAML_ONLY)
        print("Reasoned flow is off. Using the YAML steps from the design doc.", file=__import__("sys").stderr)
        return yaml_tasks
    sites = scan_repos(repos) if repos else []
    if offline:
        print(
            "Offline test output. This is not a real plan. The design doc was not sent.",
            file=__import__("sys").stderr,
        )
        return tasks
    from model_selector.reasoner import ensure_reasoning_model

    ensure_reasoning_model(cfg, offline=False, config_path=cfg.get("_config_path"))
    try:
        flow = draft_design_flow(
            text,
            cfg=cfg,
            offline=False,
            out_dir=out_dir,
            sites=sites,
            repos=repos,
            structured=structured,
        )
        if not flow:
            raise RuntimeError("The reasoning model did not return a flow. No plan was written.")
        approve_flow(out_dir)
    except ApprovalRequired as exc:
        if "design-send" in str(exc) or "flow" in str(exc):
            raise RuntimeError("Sending the design doc or approving the flow was declined. No plan was written.") from exc
        raise
    if _declares_steps(text) and tasks and not structured:
        # The document spells out its steps. A rewrite would lose the question, the allowed answers and the fields.
        return tasks
    if structured:
        # Keep YAML task ids, types, choices, and examples exactly. Flow order can still change.
        ordered = tasks_from_flow(flow, tasks)
        by_id = {task.id: task for task in tasks}
        kept = []
        for task in ordered:
            original = by_id.get(task.id)
            kept.append(original or task)
        return kept or tasks
    from model_selector.models import TaskSpec as Spec

    built = []
    for step in flow.get("steps") or []:
        step_id = str(step.get("id") or "")
        if not step_id:
            continue
        task_type = str(step.get("task_type") or "")
        if not task_type:
            raise RuntimeError(
                f"The reasoning model did not name a task type for step {step_id}. No plan was written."
            )
        built.append(
            Spec(
                id=step_id,
                name=step_id,
                task_type=task_type,
                description=str(step.get("purpose") or ""),
                grader=suggested_grader(task_type),
                examples=list(step.get("examples") or []),
            )
        )
    if not built:
        raise RuntimeError("The reasoning model returned no steps. No plan was written.")
    return built


def _declares_steps(text: str) -> bool:
    """True for a design file written as explicit steps, each with its task type."""
    return bool(re.search(r"^\s*-\s*task_type\s*:", text or "", re.M))


def _yaml_tasks(text: str) -> list[TaskSpec]:
    from model_selector.design import _parse_yaml_blocks

    return _parse_yaml_blocks(text)


def _tasks_from_design_input(
    design_path: Path,
    *,
    out_dir: Path,
    cfg: dict[str, Any],
    offline: bool,
    vision: bool,
    confirm_steps: bool,
) -> list[TaskSpec] | dict[str, Any]:
    from model_selector.design import image_needs_vision, parse_design

    design_path = Path(design_path)
    if design_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"} and image_needs_vision(design_path):
        if not vision:
            raise SystemExit(
                f"{design_path.name} has no local text. Re-run with --vision after approving the send gate, "
                "or provide an SVG or a PNG with embedded text."
            )
        from model_selector.vision import extract_design_with_vision

        text = extract_design_with_vision(design_path, cfg, offline=offline)
        out_dir.mkdir(parents=True, exist_ok=True)
        derived = out_dir / "derived-steps.md"
        derived.write_text(text, encoding="utf-8")
        tasks = parse_design(text)
        if not confirm_steps:
            print("Vision extracted these steps. Confirm them before the plan continues:")
            for task in tasks:
                print(f"- {task.id}: {task.name} ({task.task_type})")
            print(f"Wrote {derived}. Re-run with --confirm-steps after you review it.")
            return {
                "status": "awaiting_step_confirmation",
                "derived_steps": str(derived),
                "tasks": [t.id for t in tasks],
            }
        return tasks
    return parse_design_file(design_path)


def _heading_titles(design_path: Path) -> list[str]:
    path = Path(design_path)
    if not path.exists() or path.suffix.lower() not in {".md", ".txt", ""}:
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    titles = []
    for line in text.splitlines():
        if line.startswith("## "):
            title = line[3:].strip()
            if title.lower() not in {"tasks", "overview", "examples", "notes"}:
                titles.append(title)
    return titles


def _normalize_expected(tasks: list[TaskSpec], cases_by_task: dict[str, list]) -> None:
    for task in tasks:
        if task.task_type != "extraction":
            continue
        for case in cases_by_task.get(task.id) or []:
            if isinstance(case.expected, str):
                try:
                    parsed = json.loads(case.expected)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, dict):
                    case.expected = parsed


def _save_answers(out_dir: Path, run: dict[str, Any]) -> None:
    rows = []
    for result in run.get("results") or []:
        for item in result.get("outputs") or []:
            rows.append(
                {
                    "step": result.get("task_id"),
                    "model": result.get("model") or result.get("candidate_id"),
                    "case": item.get("case_id"),
                    "answer": item.get("answer"),
                    "expected": item.get("expected"),
                    "score": item.get("score"),
                    "error": item.get("error"),
                }
            )
    path = Path(out_dir) / "answers.json"
    path.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")
    from model_selector.privacy import restrict_file

    restrict_file(path)


def _pick_figures(task: dict[str, Any], evidence: dict[str, Any]) -> list[str]:
    """The recommended model's accuracy and median time, as tested on this step."""
    from model_selector.report.page import _speed

    lines = []
    quality = evidence.get("pick_quality")
    if quality is not None:
        lines.append(f"  Accuracy: {round(float(quality) * 100)}%")
    median = evidence.get("pick_latency_p50_ms")
    if median:
        limit = evidence.get("latency_budget_ms") or task.get("max_latency_ms")
        lines.append(f"  Median time: {_speed(median)}" + (f"   (your limit: {_speed(limit)})" if limit else ""))
    return lines


def _print_terminal_report(run: dict[str, Any], reports: dict[str, Any]) -> None:
    print_section("Results")
    for number, task in enumerate(run.get("decisions") or [], start=1):
        if number > 1:
            print("", flush=True)
        name = task.get("group_name") or task.get("task_id")
        pick_row = task.get("pick") or {}
        evidence = task.get("evidence") or {}
        tested = []
        for row in evidence.get("candidates") or []:
            from model_selector.report.render import plain_model_name

            tested.append(
                plain_model_name(
                    row.get("model") or row.get("candidate_id"),
                    row.get("tier"),
                    row.get("provider"),
                )
            )
        print(f"{name}", flush=True)
        print("  Models tested: " + (", ".join(tested) if tested else "none"), flush=True)
        if pick_row.get("model"):
            from model_selector.report.render import plain_model_name, plain_report_text

            print(
                f"  Primary model: {plain_model_name(pick_row.get('model'), pick_row.get('tier'), pick_row.get('provider'))}",
                flush=True,
            )
            fallback = task.get("fallback") or {}
            fb_model = fallback.get("model")
            print(
                f"  Secondary model: {plain_model_name(fb_model, fallback.get('tier'), fallback.get('provider')) if fb_model else 'No second model met your targets'}",
                flush=True,
            )
            for line in _pick_figures(task, evidence):
                print(line, flush=True)
        else:
            print(f"  {task.get('why') or 'No model met the targets.'}", flush=True)
            failed = []
            for row in evidence.get("candidates") or []:
                from model_selector.report.render import plain_model_name

                reasons = (row.get("metrics") or {}).get("error_reasons") or {}
                n_err = int(row.get("n_errors") or 0)
                if not reasons or n_err <= 0:
                    continue
                label = plain_model_name(
                    row.get("model") or row.get("candidate_id"),
                    row.get("tier"),
                    row.get("provider"),
                )
                n_cases = int(row.get("n_cases") or 0)
                n_attempts = int((row.get("metrics") or {}).get("n_attempts") or 0)
                total_calls = n_attempts or max(n_cases, n_err)
                if len(reasons) == 1 and n_err > 0:
                    reason = next(iter(reasons))
                    if total_calls > n_err:
                        failed.append(f"  {label}: {n_err} of {total_calls} calls failed ({reason})")
                    else:
                        failed.append(f"  {label}: all {n_err} calls failed ({reason})")
                else:
                    for reason, count in reasons.items():
                        if total_calls > count:
                            failed.append(f"  {label}: {count} of {total_calls} calls failed ({reason})")
                        else:
                            failed.append(f"  {label}: {_failed_call_phrase(count)} ({reason})")
            for line in failed:
                print(line, flush=True)
            from model_selector.report.render import _empty_answers_note

            for row in evidence.get("candidates") or []:
                note = _empty_answers_note(row)
                if note:
                    print(f"  {note.replace('**Empty answers:** ', '')}", flush=True)
            continue
        from model_selector.report.render import plain_report_text, _empty_answers_note

        print(f"  {plain_report_text(task.get('why') or '')}", flush=True)
        for row in evidence.get("candidates") or []:
            note = _empty_answers_note(row)
            if note:
                print(f"  {note.replace('**Empty answers:** ', '')}", flush=True)
    print_section("Summary")
    _print_run_outcome_summary(run)
    if run.get("not_tested"):
        print("Not tested, so the results are incomplete:", flush=True)
        for row in run["not_tested"]:
            print(f"  {row['step']}: {row['reason']}.", flush=True)
    spent = (run.get("budget") or {}).get("spent_usd") or 0.0
    print(f"Total spend: ${float(spent):.4f}", flush=True)
    report_path = (reports or {}).get("html") or (reports or {}).get("markdown") or "report.html"
    print(f"Full report: {report_path}", flush=True)
    print("Each model's answers and scores are in answers.json.", flush=True)


def _task_repeat_inconsistent(task: dict[str, Any]) -> bool:
    return "between repeats" in str(task.get("why") or "")


def _can_retry(task: dict[str, Any]) -> bool:
    evidence = task.get("evidence") or {}
    return not (evidence.get("too_few_cases") or evidence.get("not_tested"))


def _print_run_outcome_summary(run: dict[str, Any]) -> None:
    inconsistent: list[dict[str, Any]] = []
    missed: list[dict[str, Any]] = []
    for task in run.get("decisions") or []:
        evidence = task.get("evidence") or {}
        if (task.get("pick") or {}).get("model") or evidence.get("not_tested") or evidence.get("too_few_cases"):
            continue
        if _task_repeat_inconsistent(task):
            inconsistent.append(task)
        else:
            missed.append(task)
    for task in inconsistent:
        name = str(task.get("group_name") or task.get("task_id"))
        closest = (task.get("evidence") or {}).get("closest") or {}
        best = closest.get("quality")
        if best is not None:
            print(f"Close, but not consistent across repeats: {name} (best score {float(best):.2f}).", flush=True)
        else:
            print(f"Close, but not consistent across repeats: {name}.", flush=True)
    if missed:
        names = ", ".join(str(task.get("group_name") or task.get("task_id")) for task in missed)
        print(f"No model met the target for: {names}.", flush=True)
    from model_selector.report.render import few_cases_warning

    warning = few_cases_warning(run.get("decisions") or [])
    if warning:
        print(warning, flush=True)


def _offer_next_round(
    run: dict[str, Any],
    cfg: dict[str, Any],
    *,
    tasks: list[TaskSpec] | None = None,
    cases_by_task: dict[str, list] | None = None,
    test_plan: dict[str, Any] | None = None,
    out_dir: Path | None = None,
    offline: bool = False,
) -> None:
    missed = [task for task in run.get("decisions") or [] if not (task.get("pick") or {}).get("model")]
    if not missed:
        return ""
    from model_selector.interactive import ask, stdin_is_interactive
    from model_selector.screens import print_next_steps

    if not stdin_is_interactive():
        return ""
    for task in missed:
        if not _can_retry(task):
            print(f"{task.get('group_name') or task.get('task_id')} needs more test cases, not other models.", flush=True)
    missed = [task for task in missed if _can_retry(task)]
    if not missed:
        return ""
    retry_targets = [task for task in missed if not _task_repeat_inconsistent(task)]
    if not retry_targets:
        print("No other round is suggested for steps that were close but inconsistent across repeats.", flush=True)
    print_next_steps(
        [
            ("r", "try another round of suggested models for those steps"),
            ("p", "prepare a pull request with the model changes that met the targets"),
            ("n", "stop"),
        ]
    )
    if not retry_targets:
        return ""
    answer = ask("Next choice: ", optional=True).strip().lower()
    while answer not in {"n", "no", "", "p", "pr", "r", "round"}:
        print("Type r, p or n.", flush=True)
        answer = ask("Next choice: ", optional=True).strip().lower()
    if answer in {"n", "no", ""}:
        print("Stopped. The report is saved.", flush=True)
        return "stop"
    if answer in {"p", "pr"}:
        return "pr"
    if answer in {"r", "round"}:
        _start_another_round(
            run,
            cfg,
            missed,
            tasks=tasks or [],
            cases_by_task=cases_by_task or {},
            test_plan=test_plan or {},
            out_dir=out_dir,
            offline=offline,
        )
    return ""


def _offer_pull_request(run: dict[str, Any], *, repo: Path | list[Path], out_dir: Path, decisions_path: Path) -> None:
    from model_selector.pr_screen import offer

    offer(run, repo=repo, out_dir=out_dir, decisions_path=decisions_path)


def _note_offered_changes(run: dict[str, Any], repo: Path | list[Path], decisions_path: Path) -> None:
    """Record which changes a pull request can hold, for the report. Reads the code only; nothing is sent."""
    from model_selector.repo_changes import prepare_all
    from model_selector.safe_pr import prepare

    run.pop("pull_request", None)
    repos = repo if isinstance(repo, list) else [repo]
    if len(repos) > 1:
        try:
            run["pull_request"] = prepare_all(run, repos, decisions_path=decisions_path, check=False).to_dict()
        except Exception:  # noqa: BLE001 — as below
            pass  # nosec B110
        return
    repo = Path(repos[0])
    try:
        changes = prepare(run, repo, decisions_path=decisions_path, check=False)
    except Exception:  # noqa: BLE001 — the report then makes no promise about a pull request
        return
    run["pull_request"] = {"repo": str(repo), "steps": [step.to_dict() for step in changes.steps]}


def _safe_changes(
    run: dict[str, Any], *, repo: Path, decisions_path: Path, exclude: set[str] | None = None, quiet: bool = False
):
    """Plan and try each change, and say in plain lines what will and will not be in the pull request."""
    from model_selector.safe_pr import prepare, summary_lines

    picks = [task.get("pick") or {} for task in run.get("decisions") or []]
    if not quiet and any(pick.get("model") and pick.get("provider") != "mock" for pick in picks):
        print("Checking each change with one small test request (under a cent a step)...", flush=True)
    with progress_work("Trying each change…"):
        changes = prepare(run, Path(repo), decisions_path=decisions_path, exclude=exclude or ())
    if not quiet:
        print("\n".join(summary_lines(changes)), flush=True)
    return changes


def _unused_review_branch(repo: Path) -> str:
    """A branch name the remote does not have, so an earlier pull request is left alone."""
    from model_selector.safesubprocess import run_git

    base = "model-selector/apply-decisions"
    listed = run_git(["ls-remote", "--heads", "origin", base + "*"], cwd=repo, check=False)
    taken = {line.split("refs/heads/", 1)[1].strip() for line in (listed.stdout or "").splitlines() if "refs/heads/" in line}
    name, number = base, 2
    while name in taken:
        name, number = f"{base}-{number}", number + 1
    return name


def _commit_review_branch(repo: Path, out_dir: Path, written: dict[str, str], *, say=partial(print, flush=True)) -> Path | None:
    """Create model-selector/apply-decisions and commit the model changes there. `say` reports a problem."""
    from model_selector.pathsafety import inside
    from model_selector.safesubprocess import assert_safe_ref, assert_safe_relpath, run_git

    repo = Path(repo).resolve()
    out_dir = Path(out_dir).resolve()
    branch = assert_safe_ref(_unused_review_branch(repo))
    identity = run_git(["config", "user.name"], cwd=repo, check=False)
    email = run_git(["config", "user.email"], cwd=repo, check=False)
    if not ((identity.stdout or "").strip() and (email.stdout or "").strip()):
        say("Set your git name and email with: git config user.name \"Your Name\" and git config user.email \"you@example.com\".")
        return None
    worktree = (out_dir / "review-worktree").resolve()
    worktree.parent.mkdir(parents=True, exist_ok=True)
    added = run_git(["worktree", "add", "-B", branch, str(worktree)], cwd=repo, check=False)
    if added.returncode != 0 and "already used by worktree" in ((added.stderr or "") + (added.stdout or "")):
        run_git(["worktree", "remove", "--force", str(worktree)], cwd=repo, check=False)
        added = run_git(["worktree", "add", "-B", branch, str(worktree)], cwd=repo, check=False)
    if added.returncode != 0 or not worktree.exists():
        detail = (added.stderr or added.stdout or "git worktree add failed").strip()
        say(f"Could not create the review branch. {detail}")
        return None
    patch = Path(written.get("code") or out_dir / "model-selector.patch")
    touched: list[str] = []
    if patch.exists() and "--- a/" in patch.read_text(encoding="utf-8"):
        for line in patch.read_text(encoding="utf-8").splitlines():
            if line.startswith("+++ b/") or line.startswith("--- a/"):
                rel = assert_safe_relpath(line[6:])
                target = inside(worktree, worktree / rel)
                if target.is_symlink() or (worktree / rel).is_symlink():
                    raise RuntimeError(f"refusing to patch a symlink: {rel}")
                if line.startswith("+++ b/"):
                    touched.append(rel)
        applied = run_git(["apply", "--", str(patch.resolve())], cwd=worktree, check=False)
        if applied.returncode != 0:
            rewritten = _patch_for_worktree(patch, worktree)
            if rewritten != patch:
                applied = run_git(["apply", "--", str(rewritten.resolve())], cwd=worktree, check=False)
        if applied.returncode != 0:
            detail = (applied.stderr or applied.stdout or "git apply failed").strip()
            say(f"The review patch did not apply. {detail}")
            return None
    if touched:
        run_git(["add", "--", *touched], cwd=worktree, check=False)
    committed = run_git(["commit", "-m", "Apply model-selector decisions"], cwd=worktree, check=False)
    if committed.returncode != 0:
        detail = (committed.stderr or committed.stdout or "git commit failed").strip()
        say(f"The review branch was not committed. {detail}")
        return None
    # Make the branch visible in the original repo as well as the worktree.
    run_git(["branch", "-f", branch, "HEAD"], cwd=worktree, check=False)
    return worktree


def _branch_of(branch_dir: Path) -> str:
    from model_selector.safesubprocess import assert_safe_ref, run_git

    shown = run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=branch_dir, check=False)
    return assert_safe_ref((shown.stdout or "").strip() or "model-selector/apply-decisions")


def _push_review_branch(branch_dir: Path, body_file: Path, title: str, show_progress: bool = False) -> str:
    from model_selector.safesubprocess import UnsafeCommand, run_gh, run_git

    branch = _branch_of(branch_dir)
    if show_progress:
        # A plain line, not a moving one: git may ask for a password here, and it must stay readable.
        print("Pushing it to GitHub…", flush=True)
    pushed = run_git(["push", "-u", "origin", branch], cwd=branch_dir, check=False)
    if pushed.returncode != 0:
        detail = (pushed.stderr or pushed.stdout or "git push failed").strip()
        return f"The branch was not pushed. {detail}"
    try:
        with progress_work("Opening the pull request…") if show_progress else nullcontext():
            result = run_gh(
                ["pr", "create", "--title", title, "--body-file", str(body_file)],
                cwd=branch_dir,
            )
    except UnsafeCommand:
        return "The branch was pushed. GitHub CLI (gh) is not installed, so the pull request was not opened."
    if result.returncode != 0:
        return "The branch was pushed. The pull request was not opened."
    return (result.stdout or "").strip() or "The pull request was opened."


def _prepare_pull_request(
    run: dict[str, Any],
    *,
    repo: Path,
    out_dir: Path,
    decisions_path: Path,
    changes: Any = None,
    exclude: set[str] | None = None,
    approved: bool = False,
    problems: list[str] | None = None,
) -> str | None:
    """Commit the safe changes on a branch. `changes` is a safe_pr.SafeChanges; `exclude` holds step ids to leave out.

    With several repositories, `problems` collects what went wrong for this one, to be shown at the end.
    """
    from model_selector.interactive import ask
    from model_selector.safe_pr import pull_request_body

    say = partial(print, flush=True) if problems is None else problems.append
    repo = Path(repo)
    if changes is None:
        changes = _safe_changes(run, repo=repo, decisions_path=decisions_path, exclude=exclude)
    elif exclude:
        changes = changes.without(exclude)
    if not changes.offered or not changes.patch:
        print("No change is safe to offer, so no branch or pull request was made.", flush=True)
        return
    pr_dir = Path(out_dir) / "pr"
    pr_dir.mkdir(parents=True, exist_ok=True)
    patch_path = pr_dir / "changes.patch"
    patch_path.write_bytes(changes.patch.encode("utf-8"))
    if not (repo / ".git").exists():
        print(f"{repo} is not a git repository. The patch is in {patch_path}, and no pull request was opened.", flush=True)
        return
    from model_selector.gates import current, require

    current().flags.add("write")
    # On the pull request screen the code is shown only when asked for.
    diff_preview = "" if approved else _print_write_diff(changes.patch, patch_path)
    require(
        "write",
        {
            "tasks": len(changes.offered),
            "repo": str(repo),
            "open_pr": True,
            "diff_lines": changes.patch.count("\n"),
            "diff_path": str(patch_path),
            "diff_preview": diff_preview,
        },
    )
    title = "Use the models that met the targets"
    body = pull_request_body(changes, run)
    (pr_dir / "pr-title.txt").write_text(title + "\n", encoding="utf-8")
    (pr_dir / "pr-body.md").write_text(body, encoding="utf-8")
    count = len(changes.offered)
    noun = "change" if count == 1 else "changes"
    if approved:
        chosen(f"List accepted: {count} {noun}")
        print(f"Creating the branch with {count} {noun}…", flush=True)
    branch_dir = _commit_review_branch(repo, Path(out_dir) / "adapters", {"code": str(patch_path)}, say=say)
    if branch_dir is None:
        return
    test_cmd = _known_test_command(branch_dir)
    if not test_cmd and not approved:
        typed = ask("Test command for this repo, or press Enter to skip: ", optional=True).strip()
        test_cmd = typed
    if test_cmd:
        from model_selector.safesubprocess import run_repo_tests

        print(f"Running tests: {test_cmd}", flush=True)
        if run_repo_tests(test_cmd, cwd=branch_dir) != 0:
            say("The tests failed. No pull request was opened.")
            return
    send = "y" if approved else ask("Type 'y' to push the branch and open the pull request: ", optional=True).strip().lower()
    branch = _branch_of(branch_dir)
    commands = (
        f"git push -u origin {branch}\n"
        f"gh pr create --title {title!r} --body-file {pr_dir / 'pr-body.md'}"
    )
    if send not in {"y", "yes"}:
        print(f"The branch {branch} was created with the model changes committed. Nothing was pushed.", flush=True)
        print(commands, flush=True)
        return
    opened = _push_review_branch(branch_dir, pr_dir / "pr-body.md", title, show_progress=approved)
    if approved and opened.startswith("http"):
        return opened
    if problems is not None:
        title_text, body_file = f'"{title}"', f'"{pr_dir / "pr-body.md"}"'
        problems += [
            opened,
            "To finish it yourself, run:",
            f'  cd "{branch_dir}"',
            f"  git push -u origin {branch}",
            f"  gh pr create --title {title_text} --body-file {body_file}",
        ]
        return None
    print(opened, flush=True)
    if "not opened" in opened.lower() or "not GitHub" in opened or "not installed" in opened.lower():
        print(commands, flush=True)


def _pull_request_body(run: dict[str, Any], report_path: Path) -> str:
    lines = [
        "This pull request changes the model used for each step that met every target.",
        "",
    ]
    for task in run.get("decisions") or []:
        name = task.get("group_name") or _plain_step_name(str(task.get("task_id") or ""))
        pick = (task.get("pick") or {}).get("model")
        evidence = task.get("evidence") or {}
        if not pick:
            why = str(task.get("why") or "")
            if "between repeats" in why or not _can_retry(task):
                lines.append(f"- {name}: {why}")
            else:
                lines.append(f"- {name}: no model met the targets, so this step was left unchanged.")
            continue
        from model_selector.report.render import plain_model_name

        lines.append(
            f"- {name}: use {plain_model_name(pick)}. "
            f"Score {evidence.get('pick_quality')} against the accuracy target {evidence.get('quality_bar')}. "
            f"Median time {evidence.get('pick_latency_p50_ms')} ms against the speed target {evidence.get('latency_budget_ms')} ms. "
            f"Cost {_money_plain(evidence.get('pick_cost_usd'))}."
        )
    lines += ["", "The full report is saved with this run.", ""]
    return "\n".join(lines)


def _money_plain(value: Any) -> str:
    try:
        amount = float(value or 0.0)
        if 0 < amount < 0.0001:
            return "under $0.0001"
        if amount == 0:
            return "under $0.0001"
        return f"${amount:.4f}"
    except (TypeError, ValueError):
        return "$0.00"


def _known_test_command(repo: Path) -> str:
    if (repo / "pytest.ini").exists() or (repo / "pyproject.toml").exists():
        return "python -m pytest -q"
    package = repo / "package.json"
    if package.exists():
        return "npm test"
    return ""


def _start_another_round(
    run: dict[str, Any],
    cfg: dict[str, Any],
    missed: list[dict[str, Any]],
    *,
    tasks: list[TaskSpec],
    cases_by_task: dict[str, list],
    test_plan: dict[str, Any],
    out_dir: Path | None,
    offline: bool,
) -> None:
    """Suggest new models for steps with no winner, then ask before spending."""
    from model_selector.interactive import ask

    missed_ids = {str(row.get("task_id")) for row in missed}
    round_tasks = [task for task in tasks if task.id in missed_ids]
    if not round_tasks:
        print("No step needs another round.", flush=True)
        return
    already: dict[str, set[str]] = {}
    for row in run.get("results") or []:
        cid = str(row.get("candidate_id") or "")
        already.setdefault(str(row.get("task_id") or ""), set()).add(str(row.get("model") or cid.split(":", 1)[-1]))
    for row in (test_plan or {}).get("tasks") or []:
        # A result only holds an id such as "small-openai"; the plan says which model that was.
        for item in row.get("suggestions") or []:
            name = (item.get("candidate") or {}).get("model") or item.get("model")
            already.setdefault(str(row.get("task_id") or ""), set()).add(str(name or ""))
    if offline:
        plan = {"tasks": []}
        for task in round_tasks:
            plan["tasks"].append(
                {
                    "task_id": task.id,
                    "suggestions": [{"model": "mock-frontier", "provider": "mock", "candidate": {"id": f"{task.id}:mock-frontier", "model": "mock-frontier", "provider": "mock", "tier": "frontier"}}],
                }
            )
    else:
        plan = _live_candidate_plan(round_tasks, cfg)
    found_new = False
    for row in plan.get("tasks") or []:
        kept = []
        for suggestion in row.get("suggestions") or []:
            model = str((suggestion.get("candidate") or {}).get("model") or suggestion.get("model") or "")
            if model and model not in already.get(str(row.get("task_id")), set()):
                if not found_new:
                    print("New models for the steps that missed the targets:", flush=True)
                found_new = True
                kept.append(suggestion)
                print(f"  {row.get('task_id')}: {model}", flush=True)
        row["suggestions"] = kept
    if not found_new:
        print("Every suggested model was already tested, so there is nothing new to try.", flush=True)
        return
    _costs, total = _checked_plan_costs(cfg, round_tasks, plan, cases_by_task)
    print(f"Approx. max cost for this round: ${total:.2f}", flush=True)
    print_next_steps([("y", "test these models"), ("n", "stop")])
    answer = ask("Your choice: ", optional=True).strip().lower()
    if answer not in {"y", "yes"}:
        print("Stopped. The report is saved.", flush=True)
        return
    by_task, why = _candidates_and_why(plan)
    extra = run_eval(round_tasks, cases_by_task, cfg, offline=offline, candidates_by_task=by_task, suggestion_why=why)
    _attach_agent_overrides(extra, round_tasks, cases_by_task)
    _attach_tested_with(extra, round_tasks, cases_by_task)
    before = {str(row.get("task_id")): (row.get("evidence") or {}).get("candidates") or [] for row in missed}
    sites = {task.id: without_request(task.call_sites) for task in round_tasks}
    evidence = {id(item): (str(row["task_id"]), item) for row in extra.get("decisions") or [] if (item := row.get("evidence")) is not None}
    evidence.update({id(row.evidence): (str(row.task_id), row.evidence) for row in extra.get("decision_objects") or []})
    for task_id, item in evidence.values():
        item["call_sites"] = sites.get(task_id) or []  # Without these it cannot go in a pull request.
        # The report lists the models of the first round too.
        item["candidates"] = [*before.get(task_id, []), *(item.get("candidates") or [])]
    print("The extra round finished. The updated results are in the report.", flush=True)
    if out_dir:
        from model_selector.report.render import write_report

        run["results"] = list(run.get("results") or []) + list(extra.get("results") or [])
        run["budget"] = {**(run.get("budget") or {}), "spent_usd": (extra.get("budget") or {}).get("spent_usd")}
        run["decisions"] = [
            row for row in run.get("decisions") or [] if str(row.get("task_id")) not in missed_ids
        ] + list(extra.get("decisions") or [])
        run["decision_objects"] = [
            row for row in run.get("decision_objects") or [] if str(row.task_id) not in missed_ids
        ] + list(extra.get("decision_objects") or [])
        write_decisions(
            Path(out_dir) / "model-decisions.yaml",
            run["decision_objects"],
            weights=cfg.get("weights"),
            quality_bar=cfg.get("quality_bar"),
        )
        _save_answers(Path(out_dir), run)
        if run.get("pull_request"):
            noted = run["pull_request"]
            paths = [Path(row["repo"]) for row in noted["repos"]] if "repos" in noted else [Path(noted["repo"])]
            _note_offered_changes(run, paths, Path(out_dir) / "model-decisions.yaml")
        write_report(Path(out_dir), run, title="Audit report")
        save_run(Path(out_dir), run)
        _print_terminal_report(run, {"markdown": str(Path(out_dir) / "report.md")})


def _attach_scenario_tables(
    run: dict[str, Any],
    design_path: Path,
    out_dir: Path | None = None,
    *,
    logs_approved: bool = False,
) -> None:
    from model_selector.runtime.plugin import example_has_runtime, load_plugin
    from model_selector.step_wording import build_scenario_tables

    design_path = Path(design_path)
    root = design_path.parent if design_path.suffix else design_path
    from model_selector.runtime.plugin import is_caseless_draft

    if not example_has_runtime(root):
        return
    decision_ids = {str(row.get("task_id") or "") for row in run.get("decisions") or []}
    cases_path = None
    if logs_approved and out_dir and (Path(out_dir) / "log-cases.jsonl").exists():
        cases_path = Path(out_dir) / "log-cases.jsonl"
    plugin = load_plugin(root, cases_path=cases_path)
    if not hasattr(plugin, "scenario_types"):
        return
    groups = plugin.scenario_types()
    scenario_ids = {
        str(step.get("task_id") or step.get("id") or "")
        for group in groups
        for step in group.get("steps") or []
    }
    from model_selector.runstate import canonical_step_id

    listed = {canonical_step_id(item) for item in scenario_ids}
    # The table must cover every tested step. If the step lists differ, it would
    # contradict the decisions, so the report uses the decisions alone.
    if scenario_ids and any(canonical_step_id(item) not in listed for item in decision_ids):
        return
    # A list drafted from a code scan has no request of its own. Without logs, borrowing
    # one step's test case to describe every step would mislead.
    borrowed = is_caseless_draft(root) and not logs_approved
    request = "" if borrowed else _request_from_run_outputs(out_dir, logs_approved=logs_approved)
    if request:
        for group in groups:
            group["request"] = request
    run["scenario_tables"] = build_scenario_tables(groups, run.get("decisions") or [])
    # Keep the ranking object already stored on the run. Decision evidence may
    # only carry the priority name.


def _request_from_run_outputs(out_dir: Path | None, *, logs_approved: bool = False) -> str:
    """Read a request label from this run's scrubbed cases. Never open repository logs."""
    if not out_dir:
        return ""
    from model_selector.runtime.pipeline import _request_from_value

    root = Path(out_dir)
    paths = []
    cases_path = root / "log-cases.jsonl"
    if logs_approved and cases_path.exists():
        paths.append(cases_path)
    eval_dir = root / "evals"
    if eval_dir.is_dir():
        paths.extend(sorted(eval_dir.glob("*.jsonl")))
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            found = _request_from_value(row.get("input"))
            if found:
                return found
    return ""


def _load_jsonl_cases(path: Path) -> list[EvalCase]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("approved") is True:
            cases.append(EvalCase.from_dict(row))
    return cases
