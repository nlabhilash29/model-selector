"""Run candidates, prune losers, pick a model per task."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from model_selector import code_request
from model_selector.budget import BudgetExceeded, BudgetPlan, SpendTracker, enforce_budget, estimate_run
from model_selector.pricing import billed_cost
from model_selector.config import candidates_from_config, estimate_safety_margin, max_error_rate
from model_selector.graders.metrics import (
    brier_score,
    expected_calibration_error,
    percentile,
    threshold_sweep,
)
from model_selector.graders.registry import grade, judge_prompt, parse_judge_output
from model_selector.models import (
    Candidate,
    CandidateResult,
    CaseScore,
    EvalCase,
    TaskDecision,
    TaskSpec,
)
from model_selector.pii import case_for_sending
from model_selector.providers.base import Provider, get_provider, render_prompt
from model_selector.board import StepBoard
from model_selector.interactive import report_progress
from model_selector.screens import console_supports_unicode, print_section
from model_selector.report.render import plain_model_name


_MAX_DERIVED_CHOICES = 30
_MAX_CHOICE_CHARS = 60


def _fill_missing_choices(tasks: list[TaskSpec], cases_by_task: dict[str, list[EvalCase]]) -> None:
    """A pick-one step with no label list cannot tell a model what to pick.

    Use the labels its test cases expect, when they look like a short label set.
    """
    for task in tasks:
        if task.task_type != "pick_one" or task.choices:
            continue
        labels = [case.expected for case in cases_by_task.get(task.id) or []]
        if not all(isinstance(label, str) and 0 < len(label.strip()) <= _MAX_CHOICE_CHARS for label in labels):
            continue
        unique = sorted({label.strip() for label in labels})
        if 2 <= len(unique) <= _MAX_DERIVED_CHOICES:
            task.choices = unique


def run_eval(
    tasks: list[TaskSpec],
    cases_by_task: dict[str, list[EvalCase]],
    cfg: dict[str, Any],
    *,
    offline: bool = False,
    provider: Provider | None = None,
    candidates_by_task: dict[str, list[Candidate]] | None = None,
    suggestion_why: dict[str, list[str]] | None = None,
    confirm_yes: bool = False,
) -> dict[str, Any]:
    from model_selector.gates import bind_plan, current, require
    from model_selector.planhash import plan_hash
    from model_selector.privacy import scrub_stats

    if not current().plan_sha256:
        bind_plan(
            plan_hash(
                {
                    "tasks": [t.id for t in tasks],
                    "cases": {k: [c.id for c in v] for k, v in cases_by_task.items()},
                    "candidates": [c.get("id") for c in cfg.get("candidates") or []],
                    "budget": cfg.get("budget_usd"),
                    "repeats": cfg.get("repeats"),
                    "offline": offline,
                }
            )
        )
    from model_selector.runstate import limit_to_cases_override

    cases_by_task = limit_to_cases_override(cases_by_task)
    _fill_missing_choices(tasks, cases_by_task)
    candidates = candidates_from_config(cfg)
    model_warnings: list[str] = []
    if not offline and provider is None:
        from model_selector.modelcheck import announce, apply_model_ids, filter_listed_candidates

        apply_model_ids(candidates)
        if candidates_by_task:
            for task_id, group in list(candidates_by_task.items()):
                apply_model_ids(group)
                kept, messages = filter_listed_candidates(group, offline=False)
                candidates_by_task[task_id] = kept
                model_warnings.extend(messages)
        else:
            candidates, model_warnings = filter_listed_candidates(candidates, offline=False)
        announce(model_warnings)
    repeats = int(cfg.get("repeats") or 1)
    if cfg.get("budget_usd") is None:
        raise RuntimeError("budget_usd is required. It is the test budget spend cap. There is no default.")
    from model_selector.callguard import raised_cap

    if raised_cap() is not None and raised_cap() > float(cfg.get("budget_usd")):
        cfg["budget_usd"] = raised_cap()
    cap = float(cfg.get("budget_usd"))
    margin = estimate_safety_margin(cfg)
    judge_model = str(cfg.get("judge_model") or "")
    if candidates_by_task:
        plan = estimate_run(
            tasks,
            cases_by_task,
            candidates,
            repeats,
            cap,
            judge_calls=bool(judge_model),
            judge_model=judge_model or None,
            safety_margin=margin,
            candidates_by_task=candidates_by_task,
            max_cases_per_task=cfg.get("max_cases_per_task"),
            offline=offline,
        )
    else:
        plan = estimate_run(
            tasks,
            cases_by_task,
            candidates,
            repeats,
            cap,
            judge_model=judge_model,
            safety_margin=margin,
            max_cases_per_task=cfg.get("max_cases_per_task"),
            offline=offline,
        )
    enforce_budget(plan)
    from model_selector.callguard import set_spend_cap

    set_spend_cap(cap)
    sample_values = [case.input for cases in cases_by_task.values() for case in cases]
    providers = sorted({c.provider for c in (candidates or [])})
    if candidates_by_task:
        providers = sorted({c.provider for group in candidates_by_task.values() for c in group})
    if not offline:
        require(
            "send",
            {
                "providers": providers,
                "samples": len(sample_values),
                "scrub": scrub_stats(sample_values),
                "purpose": "benchmark",
                "model": ", ".join(sorted({c.model for group in (candidates_by_task or {}).values() for c in group} or {c.model for c in candidates or []})),
                "gateway": ", ".join(providers),
                "estimated_cost_usd": plan.estimated_usd,
            },
        )
        require(
            "spend",
            {
                "estimated_usd": plan.estimated_usd,
                "raw_estimated_usd": plan.raw_estimated_usd,
                "safety_margin": plan.safety_margin,
                "margin_usd": plan.margin_usd,
                "cap_usd": plan.cap_usd,
                "calls": plan.n_calls,
                "by_candidate": _spend_by_candidate(plan.breakdown),
            },
        )
        if any(task.grader == "llm_judge" for task in tasks):
            host, _native = _judge_host_and_model(cfg)
            require(
                "judge",
                {
                    "judge_model": cfg.get("judge_model"),
                    "judge_provider": host,
                    "judge_family": cfg.get("judge_family") or "",
                    "tasks": [t.id for t in tasks if t.grader == "llm_judge"],
                },
            )
    from model_selector.gates import finish_dry_run

    finish_dry_run()
    provider = provider or get_provider(cfg.get("provider"), offline=offline)
    tracker = SpendTracker(cap)
    results: list[CandidateResult] = []
    decisions: list[TaskDecision] = []

    max_cases = cfg.get("max_cases_per_task")
    checkpoint = _load_checkpoint(cfg)
    skipped_tasks: list[str] = []
    budget_stop = False
    not_tested: list[dict[str, str]] = []
    step_total = len(tasks)
    for step_index, task in enumerate(tasks, start=1):
        if candidates_by_task is not None and task.id not in candidates_by_task:
            skipped_tasks.append(task.id)
            continue
        all_cases = [c for c in cases_by_task.get(task.id) or [] if c.approved]
        cases = all_cases[: int(max_cases)] if max_cases else list(all_cases)
        task_results = []
        if not cases:
            not_tested.append({"step": task.name or task.id, "reason": "there are no test cases for it"})
        if candidates_by_task is not None:
            task_candidates = list(candidates_by_task.get(task.id) or [])
            if not task_candidates:
                skipped_tasks.append(task.id)
                continue
        else:
            task_candidates = _candidates_for_task(task, candidates)
        step_name = task.name or task.id
        print_section(f"Testing · step {step_index} of {step_total}")
        print(step_name, flush=True)
        labels = [plain_model_name(cand.model, cand.tier)[:24] for cand in task_candidates]
        # What the step's own code sends. Practice runs use pretend models, so nothing is sent there.
        requests = [] if offline else code_request.step_requests(task)
        with StepBoard(labels) as board:
            for position, cand in enumerate(task_candidates):
                saved_as = f"{cand.id}@{_fingerprint(task, cases, cand, cfg, repeats, _requests_for(cand, requests))}"
                cached = checkpoint.get(f"{task.id}:{saved_as}")
                if cached:
                    board.skip(position, "already tested")
                    result = CandidateResult(**{k: cached[k] for k in CandidateResult.__dataclass_fields__ if k in cached})
                    task_results.append(result)
                    results.append(result)
                    continue
                try:
                    with board.run(position):
                        result = _run_candidate(
                            task,
                            cases,
                            cand,
                            repeats,
                            provider,
                            tracker,
                            cfg,
                            offline=offline,
                            requests=_requests_for(cand, requests),
                        )
                except BudgetExceeded as exc:
                    if not results:
                        raise
                    print(str(exc), flush=True)
                    budget_stop = True
                    break
                except RuntimeError as exc:
                    text = str(exc).lower()
                    if "budget" in text or "spend cap" in text:
                        print(str(exc), flush=True)
                        from model_selector.callguard import spent_usd

                        print(f"Stopped because the budget was reached. Spent so far: ${spent_usd():.4f}", flush=True)
                        budget_stop = True
                        break
                    result = CandidateResult(
                        candidate_id=cand.id,
                        task_id=task.id,
                        quality=0.0,
                        pass_hat_k=0.0,
                        cost_usd=0.0,
                        latency_p50_ms=0.0,
                        latency_p95_ms=0.0,
                        n_cases=len(cases),
                        n_repeats=repeats,
                        metrics={"error": "candidate failed"},
                        synthetic_only=_synthetic_only(cases),
                        clears_bar=False,
                        outputs=[],
                        n_errors=len(cases),
                        n_scored=0,
                        error_rate=1.0,
                        invalid=True,
                    )
                except Exception:
                    result = CandidateResult(
                        candidate_id=cand.id,
                        task_id=task.id,
                        quality=0.0,
                        pass_hat_k=0.0,
                        cost_usd=0.0,
                        latency_p50_ms=0.0,
                        latency_p95_ms=0.0,
                        n_cases=len(cases),
                        n_repeats=repeats,
                        metrics={"error": "candidate failed"},
                        synthetic_only=_synthetic_only(cases),
                        clears_bar=False,
                        outputs=[],
                        n_errors=len(cases),
                        n_scored=0,
                        error_rate=1.0,
                        invalid=True,
                    )
                if not result.invalid:  # Failed calls are tried again on the next run.
                    _save_checkpoint(cfg, task.id, saved_as, result)
                task_results.append(result)
                results.append(result)
        if budget_stop and not task_results:
            not_tested.extend(
                {"step": later.name or later.id, "reason": "the budget ran out"} for later in tasks[step_index - 1 :]
            )
            break
        decision = decide_task(task, task_results, cfg, candidates=task_candidates)
        if requests:
            _note_code_settings(decision, task, requests)
        if not offline:
            _require_enough_cases(decision, len(cases))
        if not cases:
            decision.why = "Not tested: there are no test cases for this step."
            decision.evidence["not_tested"] = True
        expected_values = [json.dumps(case.expected, sort_keys=True, default=str) for case in all_cases if case.expected is not None]
        if len(expected_values) >= 2 and len(set(expected_values)) == 1:
            decision.evidence["constant_expected"] = True
            score_source = "offline mock score" if offline else "score"
            decision.evidence["score_note"] = (
                "Every case has the same expected answer. "
                f"The {score_source} may not reflect model quality."
            )
        decision.suggestion_why = _pick_suggestion_why(
            list((suggestion_why or {}).get(task.id) or []),
            decision.pick,
        )
        if decision.suggestion_why:
            decision.evidence["suggestion_why"] = decision.suggestion_why
        decisions.append(decision)
        if budget_stop:
            not_tested.append(
                {"step": task.name or task.id, "reason": f"the budget ran out after {len(task_results)} of {len(task_candidates)} models"}
            )
            not_tested.extend(
                {"step": later.name or later.id, "reason": "the budget ran out"} for later in tasks[step_index:]
            )
            break

    from model_selector.runcost import evaluate_run_limit
    from model_selector.targets import target_header

    decision_dicts = [d.to_dict() for d in decisions]
    results_by_task: dict[str, list] = {}
    for row in results:
        payload = row.to_dict()
        payload["meets_target"] = bool(row.clears_bar)
        known = list(candidates)
        if candidates_by_task:
            known.extend(cand for group in candidates_by_task.values() for cand in group)
        payload["model"] = next((c.model for c in known if c.id == row.candidate_id), row.candidate_id)
        results_by_task.setdefault(row.task_id, []).append(payload)
    policy = cfg.get("ranking") or {}
    cost_hard = str(((policy.get("limits") or {}).get("cost") or "must_meet")) in {"hard", "must_meet"}
    run_cost = evaluate_run_limit(
        decision_dicts,
        results_by_task,
        tasks,
        cases_by_task,
        cfg.get("per_run_cost_limit_usd"),
        cost_hard=cost_hard,
    )
    header = target_header(cfg)
    picked = {row.get("task_id"): row.get("pick") or {} for row in decision_dicts}
    for decision in decisions:
        chosen = picked.get(decision.task_id) or {}
        if chosen.get("candidate_id") and chosen.get("candidate_id") != (decision.pick or {}).get("candidate_id"):
            decision.pick = {**(decision.pick or {}), **chosen}
    return {
        "budget": {
            "estimated_usd": plan.estimated_usd,
            "raw_estimated_usd": plan.raw_estimated_usd,
            "safety_margin": plan.safety_margin,
            "margin_usd": plan.margin_usd,
            "cap_usd": plan.cap_usd,
            "n_calls": plan.n_calls,
            "spent_usd": round(_spent_total(tracker), 6),
            "cost_source": _cost_source_label(results),
        },
        "results": [r.to_dict() for r in results],
        "decisions": [d.to_dict() for d in decisions],
        "decision_objects": decisions,
        "result_objects": results,
        "reproducibility": _repro(tasks, cases_by_task, cfg),
        "skipped_tasks": skipped_tasks,
        "stopped_for_budget": budget_stop,
        "not_tested": not_tested,
        "model_warnings": model_warnings,
        "test_budget_usd": header.get("test_budget_usd"),
        "per_run_cost_limit_usd": header.get("per_run_cost_limit_usd"),
        "targets": header.get("targets"),
        "run_cost": run_cost,
    }


def _pick_suggestion_why(reasons: list[str], pick: dict[str, Any]) -> list[str]:
    model = str(pick.get("model") or "")
    cand_id = str(pick.get("candidate_id") or "")
    matched = []
    for reason in reasons:
        head = reason.split(":", 1)[0].strip()
        if head in {model, cand_id} or (model and model in reason) or (cand_id and cand_id in reason):
            matched.append(reason)
    return matched[:1] if matched else []


def _judge_provider(cfg: dict[str, Any]) -> str:
    host, _model = _judge_host_and_model(cfg)
    return host


def _judge_host_and_model(cfg: dict[str, Any]) -> tuple[str, str]:
    import os

    from model_selector.providers.model_ids import judge_host_and_model, native_model_id

    configured = str(cfg.get("provider") or "").lower()
    if not configured:
        raise RuntimeError("provider is required for a live judge call. There is no default.")
    model = str(cfg.get("judge_model") or "")
    if not model:
        raise RuntimeError("judge_model is required in the config. There is no default.")
    if configured in {"router", "auto", "litellm"}:
        return judge_host_and_model(
            model,
            anthropic_key=bool(os.environ.get("ANTHROPIC_API_KEY")),
            openai_key=bool(os.environ.get("OPENAI_API_KEY")),
            openrouter_key=bool(os.environ.get("OPENROUTER_API_KEY")),
        )
    return configured, native_model_id(model, configured)


def _candidate_available(cand: Candidate) -> bool:
    if cand.provider in {"mock", "code"} or str(cand.model).startswith("mock-"):
        return True
    return True


def _cost_source_label(results: list[CandidateResult]) -> str:
    sources = set()
    for row in results:
        sources.update((row.metrics or {}).get("cost_sources") or {})
    sources.discard("none")
    sources.discard("offline")
    if sources == {"provider"}:
        return "provider usage cost"
    if sources == {"price-table"}:
        return "price table"
    if "provider" in sources and "price-table" in sources:
        return "provider usage cost where returned, otherwise price table"
    return "price table"


def _spend_by_candidate(breakdown: list[dict[str, Any]]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for row in breakdown:
        key = str(row.get("candidate_id"))
        totals[key] = round(totals.get(key, 0.0) + float(row.get("estimated_usd") or 0.0), 6)
    return totals


def _candidates_for_task(task: TaskSpec, candidates: list[Candidate]) -> list[Candidate]:
    chosen = []
    for cand in candidates:
        if cand.tier == "code" or cand.provider == "code":
            from model_selector.providers.code import has_code_rule

            if not has_code_rule(task.id):
                continue
        if cand.tier == "code" and not (task.code_eligible or task.task_type == "code" or "code" in task.suggested_tiers):
            # Still try code when the task listed it; skip otherwise unless code_eligible.
            if "code" not in task.suggested_tiers:
                continue
        if cand.tier in task.suggested_tiers or cand.tier == task.suggested_tiers[0]:
            chosen.append(cand)
        elif cand.id.endswith("-weak") or "weak" in cand.model:
            chosen.append(cand)
    return chosen or candidates


def _requests_for(cand: Candidate, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The code's requests, for the models that are sent one. Decision models and simple rules are asked differently."""
    from model_selector.callguard import is_local_candidate

    if not requests:
        return []
    decides = cand.supports_decisions or cand.tier == "decision" or cand.provider in {"openrouter-decisions", "decisions"}
    return [] if decides or cand.tier == "code" or is_local_candidate(cand.model, cand.provider) else requests


def _note_code_settings(decision: TaskDecision, task: TaskSpec, requests: list[dict[str, Any]]) -> None:
    """Save the pick with the settings it was tested with, and the line the report shows."""
    line = code_request.settings_line(requests)
    if line:
        decision.evidence["code_settings"] = line
    pick = decision.pick
    if pick.get("model") and _requests_for(Candidate.from_dict({**pick, "id": "pick"}), requests):
        pick.update(code_request.tested_settings(requests))
        decision.config_snippet = _snippet(task, pick, decision.fallback)


def _run_candidate(
    task: TaskSpec,
    cases: list[EvalCase],
    cand: Candidate,
    repeats: int,
    provider: Provider,
    tracker: SpendTracker,
    cfg: dict[str, Any],
    *,
    offline: bool,
    requests: list[dict[str, Any]] | None = None,
) -> CandidateResult:
    per_case_pass: dict[str, list[bool]] = defaultdict(list)
    scores: list[float] = []
    latencies: list[float] = []
    cost = 0.0
    outputs: list[dict[str, Any]] = []
    confidences: list[float] = []
    correct_flags: list[bool] = []
    brier_ps: list[float] = []
    brier_ys: list[int] = []
    prune_after = int(cfg.get("prune_after_cases") or 2)
    early = bool(cfg.get("early_prune", True))
    bar = _accuracy_bar(task, cfg)
    error_limit = max_error_rate(cfg)
    n_errors = 0
    n_empty_answers = 0
    n_empty_scored = 0
    settings_refused = False
    n_empty_retries = 0
    empty_retry_failures = 0
    more_room = False
    answered_with: dict[str, Any] = {}
    error_details: dict[str, int] = {}
    error_reasons: dict[str, int] = {}
    n_attempts = 0
    cost_sources: dict[str, int] = {}

    from model_selector.report.render import plain_model_name

    unavailable: str | None = None
    timeouts_in_a_row = 0
    total_answers = len(cases) * max(1, repeats)
    # Say what the count is made of, so 15 answers for 5 test cases is not a surprise.
    times = "×" if console_supports_unicode() else "x"
    noun = "case" if len(cases) == 1 else "cases"
    unit = f" answers ({len(cases)} {noun} {times} {repeats})" if repeats > 1 else ""
    report_progress(0, total_answers, unit)  # The bar shows from the start.

    for idx, case in enumerate(cases):
        if unavailable:
            n_errors += 1
            error_reasons[unavailable] = error_reasons.get(unavailable, 0) + 1
            error_details[unavailable] = error_details.get(unavailable, 0) + 1
            outputs.append(
                {
                    "case_id": case.id,
                    "passed": False,
                    "score": None,
                    "latency_ms": 0.0,
                    "cost_usd": 0.0,
                    "error": unavailable,
                    "answer": "",
                    "expected": case.expected,
                }
            )
            continue
        safe_input = _case_input_for_model(case)
        prompt = render_prompt(task, safe_input, cand.prompt_variant)
        for rep in range(max(1, repeats)):
            if unavailable:
                break
            from model_selector.pricing import conservative_estimate

            tracker.reserve(0.0 if offline else conservative_estimate(cand, 400, 80))
            from model_selector.callguard import call_purpose, guard_model_call, is_local_candidate

            effective = _candidate_for_call(cand, task)
            sent = None
            if requests:  # Calls of one step that differ take turns.
                sent = code_request.for_case(requests[(idx + rep) % len(requests)], task, safe_input, cand)
                prompt = code_request.as_text(sent)
                effective = _as_code_sends(effective, sent)
            if more_room and not (sent and code_request.limit_of(sent["settings"])):
                effective = _with_more_room(effective)
            with call_purpose("benchmark"):
                if not offline and not is_local_candidate(effective.model, effective.provider):
                    guard_model_call(effective, purpose="benchmark")
                if effective.tier in {"decision"} or effective.supports_decisions:
                    output = provider.decide(effective, task, safe_input)
                else:
                    output = provider.complete(effective, task, safe_input, prompt)
            charged = billed_cost(
                cand,
                output.cost_usd,
                output.input_tokens,
                output.output_tokens,
                offline=offline,
                cost_reported=bool(output.cost_reported),
                reached_provider=bool(output.reached_provider),
                error=output.error,
            )
            from model_selector.pricing import cost_source

            source = cost_source(
                offline=offline,
                cost_reported=bool(output.cost_reported),
                reported=output.cost_usd,
                error=output.error,
            )
            cost_sources[source] = cost_sources.get(source, 0) + 1
            if not offline:
                tracker.add(charged)
            cost += charged
            latencies.append(output.latency_ms)
            n_attempts += 1
            report_progress(n_attempts, total_answers)
            timeouts_in_a_row = timeouts_in_a_row + 1 if "took longer than" in str(output.error or "") else 0
            wrong = ""
            if sent:
                wrong = _settle_code_reply(output, sent)
            elif not output.error and _answer_was_cut_off(output):
                output.error = "answer was cut off"
            if not sent and not output.error and _is_empty_answer(output):
                output.error = "returned empty answers"
            # An empty answer usually means the model used its whole output allowance
            # on reasoning. Ask once more with more room and light reasoning.
            retryable = (
                output.error
                and _error_reason(output.error) == "returned empty answers"
                and effective.tier != "decision"
                and not effective.supports_decisions
                and empty_retry_failures < _MAX_FAILED_EMPTY_RETRIES
            )
            if retryable:
                roomier = _with_more_room(_candidate_for_call(cand, task))
                if sent:
                    roomier = _as_code_sends(roomier, sent)
                estimate = 0.0 if offline else conservative_estimate(roomier, 400, int(roomier.max_tokens or 0))
                if offline or tracker.spent + estimate <= tracker.cap_usd:
                    with call_purpose("benchmark"):
                        if not offline and not is_local_candidate(roomier.model, roomier.provider):
                            guard_model_call(roomier, purpose="benchmark")
                        second = provider.complete(roomier, task, safe_input, prompt)
                    second_charged = billed_cost(
                        cand,
                        second.cost_usd,
                        second.input_tokens,
                        second.output_tokens,
                        offline=offline,
                        cost_reported=bool(second.cost_reported),
                        reached_provider=bool(second.reached_provider),
                        error=second.error,
                    )
                    if not offline:
                        tracker.add(second_charged)
                    cost += second_charged
                    n_empty_retries += 1
                    if sent:
                        wrong = _settle_code_reply(second, sent)
                    elif not second.error and _answer_was_cut_off(second):
                        second.error = "answer was cut off"
                    if not sent and not second.error and _is_empty_answer(second):
                        second.error = "returned empty answers"
                    if second.error:
                        empty_retry_failures += 1
                    else:
                        more_room = True
                        answered_with = {"max_tokens": roomier.max_tokens, "reasoning_effort": roomier.reasoning_effort}
                    second.latency_ms += output.latency_ms
                    latencies[-1] = second.latency_ms
                    output = second
            if output.error:
                reason = _error_reason(output.error)
                if reason == "returned empty answers":
                    n_empty_answers += 1
                    error_details[reason] = error_details.get(reason, 0) + 1
                    outputs.append(
                        {
                            "case_id": case.id,
                            "passed": False,
                            "score": None,
                            "latency_ms": output.latency_ms,
                            "cost_usd": output.cost_usd,
                            "error": reason,
                            "empty_answer": True,
                            "answer": "",
                            "expected": case.expected,
                        }
                    )
                    continue
                n_errors += 1
                error_reasons[reason] = error_reasons.get(reason, 0) + 1
                detail = _error_detail(output.error)
                error_details[detail] = error_details.get(detail, 0) + 1
                outputs.append(
                    {
                        "case_id": case.id,
                        "passed": False,
                        "score": None,
                        "latency_ms": output.latency_ms,
                        "cost_usd": output.cost_usd,
                        "error": reason,
                        "answer": "",
                        "expected": case.expected,
                    }
                )
                if timeouts_in_a_row >= _MAX_TIMEOUTS_IN_A_ROW:
                    unavailable = f"{plain_model_name(cand.model)} did not answer twice in a row, dropped"
                    print(f"\n  {unavailable}.", flush=True)
                    break
                if reason.startswith(_REFUSES):
                    unavailable, settings_refused = reason, True  # Every call would be refused the same way.
                    break
                if _model_unavailable_on_gateway(output.error):
                    unavailable = f"{plain_model_name(cand.model)} isn't available on this gateway, skipped"
                    break
                continue
            if wrong and not _expects_nothing(case.expected):
                # The code would get this reply too, so it is a wrong answer and not a failed call.
                if wrong == "returned empty answers":
                    n_empty_scored += 1
                else:
                    error_details[wrong] = error_details.get(wrong, 0) + 1
                per_case_pass[case.id].append(False)
                scores.append(0.0)
                outputs.append(
                    {
                        "case_id": case.id,
                        "passed": False,
                        "score": 0.0,
                        "latency_ms": output.latency_ms,
                        "cost_usd": output.cost_usd,
                        "error": wrong,
                        "answer": output.text,
                        "expected": case_for_sending(case)[1],
                    }
                )
                continue
            graded = case
            shown_expected = case.expected
            if str(case.source or "") not in {"synthetic", "reasoning-model"}:
                _safe, redacted_expected = case_for_sending(case)
                shown_expected = redacted_expected
                graded = EvalCase(
                    id=case.id,
                    task_id=case.task_id,
                    input=_safe,
                    expected=redacted_expected,
                    source=case.source,
                    approved=case.approved,
                    metadata=dict(case.metadata or {}),
                )
            case_score = _score_case(task, graded, output, provider, cfg, offline=offline, tracker=tracker, candidate_model=cand.model)
            if case_score.detail.get("unexpected_shape") and sent:
                odd = "answers in an unexpected shape"
                error_details[odd] = error_details.get(odd, 0) + 1  # Scored as wrong, with the reason shown.
            elif case_score.detail.get("unexpected_shape"):
                n_errors += 1
                reason = "answers in an unexpected shape"
                error_reasons[reason] = error_reasons.get(reason, 0) + 1
                error_details[reason] = error_details.get(reason, 0) + 1
                outputs.append(
                    {
                        "case_id": case.id,
                        "passed": False,
                        "score": None,
                        "latency_ms": output.latency_ms,
                        "cost_usd": output.cost_usd,
                        "error": reason,
                        "unexpected_shape": True,
                        "answer": output.text,
                        "expected": shown_expected,
                    }
                )
                continue
            if case_score.detail.get("judge_failed"):
                n_errors += 1
                reason = _error_reason(str(case_score.detail.get("error") or "judge failed"))
                error_reasons[reason] = error_reasons.get(reason, 0) + 1
                judge_detail = "grading call failed: " + _error_detail(case_score.detail.get("error") or "judge failed")
                error_details[judge_detail] = error_details.get(judge_detail, 0) + 1
                outputs.append(
                    {
                        "case_id": case.id,
                        "passed": False,
                        "score": 0.0,
                        "latency_ms": output.latency_ms,
                        "cost_usd": output.cost_usd,
                        "error": reason,
                        "judge_failed": True,
                        "judge": case_score.detail,
                    }
                )
                continue
            per_case_pass[case.id].append(case_score.passed)
            scores.append(case_score.score)
            outputs.append(
                {
                    "case_id": case.id,
                    "passed": case_score.passed,
                    "score": case_score.score,
                    "latency_ms": output.latency_ms,
                    "cost_usd": output.cost_usd,
                    "error": None,
                    "answer": output.text,
                    "expected": shown_expected,
                }
            )
            if case_score.detail.get("confidence") is not None:
                confidences.append(float(case_score.detail["confidence"]))
                correct_flags.append(case_score.passed)
            if task.task_type == "yes_no" and case_score.detail.get("p_yes") is not None:
                brier_ps.append(float(case_score.detail["p_yes"]))
                brier_ys.append(int(case_score.detail.get("outcome") or 0))
        # Early prune: after a few cases, drop a candidate that is clearly below the bar.
        if early and idx + 1 >= prune_after and scores:
            running = sum(scores) / len(scores)
            if running < bar - 0.25:
                quality = running
                return CandidateResult(
                    candidate_id=cand.id,
                    task_id=task.id,
                    quality=round(quality, 4),
                    pass_hat_k=0.0,
                    cost_usd=round(cost, 6),
                    latency_p50_ms=round(percentile(latencies, 50), 1),
                    latency_p95_ms=round(percentile(latencies, 95), 1),
                    n_cases=idx + 1,
                    n_repeats=repeats,
                    metrics={
                        "running_quality": quality,
                        "n_errors": n_errors,
                        "n_attempts": n_attempts,
                        "error_rate": (n_errors / n_attempts) if n_attempts else 0.0,
                        **({"error_details": dict(sorted(error_details.items()))} if error_details else {}),
                        **({"empty_answers": n_empty_answers + n_empty_scored} if n_empty_answers + n_empty_scored else {}),
                    },
                    pruned=True,
                    prune_reason=f"quality {quality:.2f} after {idx+1} cases is well below bar {bar:.2f}",
                    synthetic_only=_synthetic_only(cases),
                    clears_bar=False,
                    outputs=outputs,
                    n_errors=n_errors,
                    n_scored=len(scores),
                    error_rate=round((n_errors / n_attempts) if n_attempts else 0.0, 4),
                    invalid=bool(n_attempts and ((n_errors + n_empty_answers) / n_attempts) > error_limit),
                )

    quality = (sum(scores) / len(scores)) if scores else 0.0
    pass_hat_k = _pass_hat_k(per_case_pass)
    error_rate = (n_errors / n_attempts) if n_attempts else 0.0
    unanswered = ((n_errors + n_empty_answers) / n_attempts) if n_attempts else 0.0
    invalid = unanswered > error_limit or (n_attempts > 0 and not scores) or settings_refused
    metrics: dict[str, Any] = {
        "mean_score": quality,
        "pass_hat_k": pass_hat_k,
        "n_errors": n_errors,
        "n_attempts": n_attempts,
        "n_scored": len(scores),
        "error_rate": round(error_rate, 4),
        "invalid": invalid,
    }
    if error_reasons:
        metrics["error_reasons"] = dict(sorted(error_reasons.items()))
    if n_empty_answers + n_empty_scored:
        metrics["empty_answers"] = n_empty_answers + n_empty_scored
    if n_empty_retries:
        metrics["empty_retries"] = n_empty_retries
    if answered_with:
        metrics["answered_with"] = answered_with
    if error_details:
        metrics["error_details"] = dict(sorted(error_details.items()))
    if cost_sources:
        metrics["cost_sources"] = dict(sorted(cost_sources.items()))
    if task.task_type in {"yes_no", "pick_one"} and confidences:
        metrics["threshold_sweep"] = threshold_sweep(confidences, correct_flags)
    if task.task_type == "yes_no" and brier_ps:
        metrics["brier"] = round(brier_score(brier_ps, brier_ys), 4)
        metrics["ece"] = round(expected_calibration_error(brier_ps, brier_ys), 4)
    if task.task_type == "rank" and outputs:
        metrics["mean_ndcg"] = quality
        metrics["top1"] = sum(1 for o in outputs if (o.get("detail") or {}).get("top1") == 1.0) / len(outputs)
    if task.task_type == "extraction":
        metrics["mean_f1"] = quality

    clears = (not invalid) and quality >= bar and pass_hat_k >= max(0.0, bar - 0.15)
    limits = (cfg.get("ranking") or {}).get("limits") or {}
    speed_hard = str(limits.get("latency") or "must_meet") in {"hard", "must_meet"}
    typical = percentile(latencies, 50) if latencies else 0.0
    if speed_hard and task.latency_budget_ms and typical > float(task.latency_budget_ms):
        clears = False
    return CandidateResult(
        candidate_id=cand.id,
        task_id=task.id,
        quality=round(quality, 4),
        pass_hat_k=round(pass_hat_k, 4),
        cost_usd=round(cost, 6),
        latency_p50_ms=round(percentile(latencies, 50), 1),
        latency_p95_ms=round(percentile(latencies, 95), 1),
        n_cases=len(cases),
        n_repeats=repeats,
        metrics=metrics,
        synthetic_only=_synthetic_only(cases),
        clears_bar=clears,
        outputs=outputs,
        n_errors=n_errors,
        n_scored=len(scores),
        error_rate=round(error_rate, 4),
        invalid=invalid,
    )


def _nothing_in(output) -> bool:
    """True for a reply that is only an empty result, such as "{}"."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(output.text or "").strip())
    return re.sub(r"\s+", "", text) in {"", "{}", "[]", "null", '""'}


def _score_case(
    task: TaskSpec,
    case: EvalCase,
    output,
    provider: Provider,
    cfg: dict[str, Any],
    *,
    offline: bool,
    tracker: SpendTracker,
    candidate_model: str = "",
) -> CaseScore:
    if task.grader == "llm_judge" and not offline:
        if _nothing_in(output) and not _expects_nothing(case.expected):
            return CaseScore(case_id=case.id, passed=False, score=0.0, detail={"judge": "not asked: the reply is empty"})
        direct = _direct_anthropic_judge(cfg, candidate_model)
        if direct:
            cfg = {**cfg, "judge_model": direct, "judge_family": "anthropic-judge"}
        judge_family = str(cfg.get("judge_family") or "") or str(cfg.get("judge_model") or "").split("/")[0]
        generator_family = str(cfg.get("generator_family") or "") or str(candidate_model or "").split("/")[0]
        if judge_family and generator_family and judge_family == generator_family:
            judge_family = "openai" if generator_family != "openai" else "anthropic"
        if not judge_family or not generator_family:
            return CaseScore(
                case_id=case.id,
                passed=False,
                score=0.0,
                detail={
                    "judge": "failed",
                    "judge_failed": True,
                    "error": "judge_family and generator_family must be set. There is no default.",
                },
            )
        if judge_family == generator_family:
            return CaseScore(
                case_id=case.id,
                passed=False,
                score=0.0,
                detail={
                    "judge": "failed",
                    "judge_failed": True,
                    "error": "judge family matches generator family; refusing a same-family judge",
                },
            )
        from model_selector.reasoner import planning_effort

        judge_cfg = dict(cfg)
        # Swap judges only when the chosen one shares the tested model's family.
        chosen_family = str(cfg.get("judge_family") or "") or str(cfg.get("judge_model") or "").split("/")[0]
        if judge_family and judge_family != chosen_family:
            judge_cfg["judge_model"] = "openai/gpt-4o-mini" if judge_family == "openai" else "anthropic/claude-haiku-4.5"
            judge_cfg["provider"] = cfg.get("provider") or "openrouter"
        host, native = _judge_host_and_model(judge_cfg)
        if str(cfg.get("provider") or "") in {"openrouter", "router"}:
            host = "openrouter"
            native = str(judge_cfg.get("judge_model") or native)
        judge = Candidate(
            id="judge",
            tier="small",
            model=native,
            family=judge_family,
            provider=host,
            temperature=0.0,
            # A judge that thinks can use the whole reply limit and return no score.
            reasoning_effort=planning_effort(host, native),
        )
        prompt = judge_prompt(task, case, output)
        from model_selector.callguard import call_purpose, guard_model_call

        with call_purpose("judge"):
            guard_model_call(judge, purpose="judge")
            judged_input = case_for_sending(case)[0]
            judged = provider.complete(judge, task, judged_input, prompt)
        tracker.add(
            billed_cost(
                judge,
                judged.cost_usd,
                judged.input_tokens,
                judged.output_tokens,
                offline=offline,
                cost_reported=bool(judged.cost_reported),
                reached_provider=bool(judged.reached_provider),
                error=judged.error,
            )
        )
        if judged.error:
            return CaseScore(
                case_id=case.id,
                passed=False,
                score=0.0,
                detail={"judge": "failed", "judge_failed": True, "error": f"judge failed: {judged.error}", "judge_model": native, "judge_provider": host},
            )
        parsed = parse_judge_output(case, judged.text)
        judge_detail = parsed.detail.get("judge")
        # A successful judge stores a dict. Only the string markers mean the judge failed.
        if isinstance(judge_detail, str) and judge_detail in {"unparseable", "invalid-score", "invalid-pass"}:
            parsed.detail["judge_failed"] = True
            parsed.passed = False
            parsed.score = 0.0
        return parsed
    score = grade(task, case, output)
    if offline or task.task_type != "extraction" or output.error:
        return score
    return _check_field_wording(task, case, output, score, provider, cfg, tracker=tracker, candidate_model=candidate_model)


def _direct_anthropic_judge(cfg: dict[str, Any], tested: str) -> str | None:
    """With only an Anthropic key, a Claude model marks. It is the configured one unless that is the model tested."""
    from model_selector.providers.model_ids import native_model_id

    if str(cfg.get("provider") or "") != "anthropic":
        return None
    chosen = native_model_id(str(cfg.get("judge_model") or ""), "anthropic")
    if not chosen.startswith("claude-"):
        chosen = "claude-haiku-4-5"
    if chosen != native_model_id(tested, "anthropic"):
        return chosen
    return "claude-sonnet-4-6" if "haiku" in chosen else "claude-haiku-4-5"


def _check_field_wording(task, case, output, score, provider, cfg, *, tracker, candidate_model):
    """Ask the judge about text fields that are only worded differently. If it cannot, the exact score stands."""
    from model_selector.callguard import call_purpose, guard_model_call
    from model_selector.graders.registry import field_check_prompt, rescore_extraction, reworded_fields
    from model_selector.reasoner import planning_effort

    fields = reworded_fields(score)
    judge_model = str(cfg.get("judge_model") or "")
    if not fields or not judge_model:
        return score
    family = str(cfg.get("judge_family") or "") or judge_model.split("/")[0]
    direct = _direct_anthropic_judge(cfg, candidate_model)
    if direct:
        judge_model, family = direct, "anthropic"
    if not direct and family in {str(cfg.get("generator_family") or ""), str(candidate_model or "").split("/")[0]}:
        family = "openai" if family != "openai" else "anthropic"
        judge_model = "openai/gpt-4o-mini" if family == "openai" else "anthropic/claude-haiku-4.5"
    host, native = _judge_host_and_model({**cfg, "judge_model": judge_model})
    if str(cfg.get("provider") or "") in {"openrouter", "router"}:
        host, native = "openrouter", judge_model
    judge = Candidate(
        id="judge", tier="small", model=native, family=family, provider=host, temperature=0.0,
        reasoning_effort=planning_effort(host, native),
    )
    try:
        with call_purpose("judge"):
            guard_model_call(judge, purpose="judge")
            judged = provider.complete(judge, task, "", field_check_prompt(fields))
    except BudgetExceeded:
        raise
    except Exception:  # noqa: BLE001 — the exact-match score still stands
        return score
    tracker.add(
        billed_cost(
            judge, judged.cost_usd, judged.input_tokens, judged.output_tokens, offline=False,
            cost_reported=bool(judged.cost_reported), reached_provider=bool(judged.reached_provider), error=judged.error,
        )
    )
    return score if judged.error else rescore_extraction(score, fields, judged.text)


def _pass_hat_k(per_case_pass: dict[str, list[bool]]) -> float:
    if not per_case_pass:
        return 0.0
    ok = 0
    for flags in per_case_pass.values():
        if flags and all(flags):
            ok += 1
    return ok / len(per_case_pass)


def _accuracy_bar(task: TaskSpec, cfg: dict[str, Any]) -> float:
    if task.quality_bar is not None:
        return float(task.quality_bar)
    default = ((cfg.get("targets") or {}).get("default") or {})
    if default.get("accuracy") is not None:
        return float(default["accuracy"])
    if cfg.get("quality_bar") is not None:
        return float(cfg["quality_bar"])
    raise RuntimeError("targets.default.accuracy is required. There is no default.")


def _case_input_for_model(case: EvalCase) -> Any:
    """Written cases are sent as written. Your own cases, edited ones included, are redacted."""
    return case_for_sending(case)[0]


def _synthetic_only(cases: list[EvalCase]) -> bool:
    if not cases:
        return True
    return all(c.source in {"synthetic", "example"} for c in cases)


def _plain_candidate(result) -> str:
    from model_selector.report.render import plain_model_name

    model = getattr(result, "model", None) or ""
    if not model:
        raw = str(getattr(result, "candidate_id", "") or "")
        model = raw.split(":", 1)[-1]
    return plain_model_name(model)


def _with_model(result: CandidateResult, cand_by_id: dict[str, Candidate]) -> dict[str, Any]:
    row = result.to_dict()
    cand = cand_by_id.get(result.candidate_id)
    if cand:
        row.setdefault("model", cand.model)
        row.setdefault("provider", cand.provider)
    return row


MIN_CASES_TO_RECOMMEND = 3


def _require_enough_cases(decision: TaskDecision, n_cases: int) -> None:
    """Take back a pick that rests on one or two examples."""
    model = (decision.pick or {}).get("model")
    tested = [
        int(row.get("n_cases") or 0)
        for row in decision.evidence.get("candidates") or []
        if row.get("candidate_id") == (decision.pick or {}).get("candidate_id")
    ]
    if tested and tested[0]:
        n_cases = min(n_cases, tested[0])
    if not model or not 0 < n_cases < MIN_CASES_TO_RECOMMEND or decision.code_recommended:
        return
    best = next(
        (row for row in decision.evidence.get("candidates") or [] if row.get("candidate_id") == decision.pick.get("candidate_id")),
        {},
    )
    score = best.get("quality")
    word = "test case" if n_cases == 1 else "test cases"
    decision.why = (
        f"Not enough test cases to recommend a model: {n_cases} {word}, and at least {MIN_CASES_TO_RECOMMEND} are needed. "
        f"Best so far: {model}" + (f" with a score of {float(score):.2f}." if score is not None else ".")
    )
    decision.evidence["too_few_cases"] = True
    decision.pick = {key: None for key in decision.pick}
    decision.fallback = {key: None for key in (decision.fallback or {})}
    decision.config_snippet = ""


def _fingerprint(
    task: TaskSpec,
    cases: list[EvalCase],
    cand: Candidate,
    cfg: dict[str, Any],
    repeats: int,
    requests: list[dict[str, Any]] | None = None,
) -> str:
    """Everything a saved score depends on. A change to any of it means the model is tested again."""
    blob = json.dumps(
        [
            [render_prompt(task, "", cand.prompt_variant), task.task_type, task.grader, task.choices, task.fields, task.rubric],
            [_accuracy_bar(task, cfg), task.latency_budget_ms, (cfg.get("ranking") or {}).get("limits")],
            [[case.input, case.expected] for case in cases],
            [cand.model, cand.provider, cand.max_tokens, cand.reasoning_effort, cand.prompt_variant, cand.temperature],
            str(cfg.get("judge_model") or ""),
            int(repeats),
            *([{"code_requests": requests}] if requests else []),
        ],
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def decide_task(
    task: TaskSpec,
    results: list[CandidateResult],
    cfg: dict[str, Any],
    candidates: list[Candidate] | None = None,
) -> TaskDecision:
    weights = cfg.get("weights") or {"quality": 0.55, "cost": 0.25, "latency": 0.20}
    bar = _accuracy_bar(task, cfg)
    error_limit = max_error_rate(cfg)
    eligible = [
        r
        for r in results
        if not r.invalid and float(getattr(r, "error_rate", 0.0) or 0.0) <= error_limit
    ]
    viable = [r for r in eligible if r.clears_bar and not r.pruned]
    code_hit = next((r for r in viable if r.candidate_id == "code" or r.candidate_id.endswith("code")), None)
    code_recommended = bool(code_hit and (task.code_eligible or task.task_type == "code"))

    from model_selector.ranking import require_ranking, sort_key

    policy = require_ranking(cfg) if cfg.get("ranking") else None
    ranking = policy["priority"] if policy else "unset"
    if viable:
        pool = viable
        if policy:
            ordered = sorted(
                pool,
                key=lambda r: sort_key(
                    {"quality": r.quality, "cost_usd": r.cost_usd, "latency_p95_ms": r.latency_p95_ms},
                    policy,
                ),
            )
        else:
            ordered = sorted(pool, key=lambda r: (-r.quality, r.cost_usd, r.latency_p95_ms))
        winner = ordered[0] if ordered else None
        runner_up = ordered[1] if len(ordered) > 1 else None
    else:
        # Nothing met the accuracy target. Do not name a primary. Keep the closest result.
        pool = [r for r in eligible if not r.pruned] or eligible or [r for r in results if not r.invalid] or results
        ranked = sorted(pool, key=lambda r: (r.quality, -r.cost_usd, -r.latency_p95_ms), reverse=True)
        winner = None
        runner_up = ranked[0] if ranked else None

    pool_cands = list(candidates or [])
    cand_by_id = {c.id: c for c in pool_cands}
    result_by_id = {r.candidate_id: r for r in results}
    closest = winner or runner_up
    pick_cand = cand_by_id.get(winner.candidate_id) if winner else None
    fb_cand = cand_by_id.get(runner_up.candidate_id) if runner_up else None
    if fb_cand is None and winner:
        others = [r for r in eligible if r.candidate_id != winner.candidate_id and r.candidate_id in cand_by_id]
        others.sort(key=lambda r: (r.quality, _utility(r, others or [r], weights)), reverse=True)
        others = [r for r in others if r.clears_bar]
        if others:
            fb_cand = cand_by_id.get(others[0].candidate_id)

    declared_model = str(task.fallback or "")
    declared = next(
        (
            c
            for c in cand_by_id.values()
            if (c.model == declared_model or c.id == declared_model)
            and _candidate_available(c)
            and c.id in result_by_id
            and (not winner or c.id != winner.candidate_id)
        ),
        None,
    )
    if declared and winner and declared.id != winner.candidate_id:
        declared_result = result_by_id.get(declared.id)
        # Never name a fallback that beat the pick on quality.
        if declared_result and winner and declared_result.quality > winner.quality and not viable:
            winner, declared_result = declared_result, winner
            pick_cand = declared
            fb_cand = cand_by_id.get(declared_result.candidate_id)
        else:
            fb_cand = declared
    if fb_cand and not _candidate_available(fb_cand):
        fb_cand = None
    if fb_cand:
        fb_result = result_by_id.get(fb_cand.id)
        if not fb_result or not fb_result.clears_bar:
            fb_cand = None
    if not winner:
        fb_cand = None
    if fb_cand and winner:
        fb_result = result_by_id.get(fb_cand.id)
        if fb_result and fb_result.quality > winner.quality:
            winner, fb_result = fb_result, winner
            pick_cand = cand_by_id.get(winner.candidate_id)
            fb_cand = cand_by_id.get(fb_result.candidate_id)
    threshold = float(task.confidence_threshold or cfg.get("confidence_threshold") or 0.6)

    pick = {
        "candidate_id": winner.candidate_id if winner else None,
        "tier": pick_cand.tier if pick_cand else None,
        "model": pick_cand.model if pick_cand else None,
        "provider": pick_cand.provider if pick_cand else None,
        "temperature": pick_cand.temperature if pick_cand else None,
        "max_tokens": pick_cand.max_tokens if pick_cand else None,
        "reasoning_effort": pick_cand.reasoning_effort if pick_cand else None,
        "output_mode": _output_mode_for(pick_cand, task) if pick_cand else None,
        "prompt_variant": pick_cand.prompt_variant if pick_cand else None,
        "provider_pin": pick_cand.provider_pin if pick_cand else None,
    }
    # A model that only answered with more room needs that room in production too.
    if winner:
        pick.update((winner.metrics or {}).get("answered_with") or {})
    fallback_model = fb_cand.model if fb_cand else None
    if not fallback_model and winner and declared_model and declared_model.lower() not in {"frontier", "human", "llm"}:
        declared_result = next((result_by_id[c.id] for c in cand_by_id.values() if c.model == declared_model and c.id in result_by_id), None)
        if declared_result and declared_result.clears_bar:
            fallback_model = declared_model
    if fallback_model in {"frontier", "human", "llm"}:
        fallback_model = None
    if not fallback_model and fb_cand:
        fallback_model = fb_cand.model
    handover = bool(task.handover_to_human or not winner)
    latency_limit = task.latency_budget_ms
    slower = bool(winner and latency_limit and winner.latency_p50_ms > float(latency_limit))
    fallback = {
        "tier": fb_cand.tier if fb_cand else (pick_cand.tier if pick_cand else "small"),
        "model": fallback_model,
        "candidate_id": fb_cand.id if fb_cand else None,
        "when": {"confidence_below": threshold} if task.task_type in {"yes_no", "pick_one"} else {"on_fail": True},
        "confidence_threshold": threshold,
        "handover_to_human": handover,
    }
    priority = str((policy or {}).get("priority") or (cfg.get("ranking") or {}).get("priority") or "balanced")
    why = _why(
        task,
        winner or closest,
        runner_up if winner else None,
        bar,
        viable,
        slower=slower,
        latency_limit=latency_limit,
        ranking_priority=priority,
        results=results,
        winner_id=winner.candidate_id if winner else None,
    )
    evidence = {
        "quality_bar": bar,
        "latency_budget_ms": latency_limit,
        "ranking": ranking,
        "slower_than_limit": slower,
        "closest": {
            "candidate_id": closest.candidate_id,
            "quality": closest.quality,
            "cost_usd": closest.cost_usd,
            "latency_p95_ms": closest.latency_p95_ms,
            "model": (cand_by_id.get(closest.candidate_id).model if cand_by_id.get(closest.candidate_id) else closest.candidate_id),
        } if closest else None,
        "weights": weights,
        "candidates": [_with_model(r, cand_by_id) for r in results],
        "pick_quality": winner.quality if winner else None,
        "pick_cost_usd": winner.cost_usd if winner else None,
        "pick_latency_p50_ms": winner.latency_p50_ms if winner else None,
        "pick_latency_p95_ms": winner.latency_p95_ms if winner else None,
        "call_sites": code_request.without_request(task.call_sites),
        "metrics": winner.metrics if winner else {},
        "below_bar": not bool(winner),
        "pick_error_rate": winner.error_rate if winner else None,
        "pick_invalid": bool(winner.invalid) if winner else None,
    }
    snippet = _snippet(task, pick, fallback)
    return TaskDecision(
        task_id=task.id,
        task_type=task.task_type,
        pick=pick,
        fallback=fallback,
        why=why,
        evidence=evidence,
        config_snippet=snippet,
        synthetic_only=any(r.synthetic_only for r in results) and all(r.synthetic_only for r in results),
        code_recommended=code_recommended or (pick.get("tier") == "code"),
        handover_to_human=handover,
    )


def _utility(result: CandidateResult, pool: list[CandidateResult], weights: dict[str, float]) -> float:
    costs = [r.cost_usd for r in pool] or [0.0]
    lats = [r.latency_p50_ms for r in pool] or [0.0]
    max_c = max(costs) or 1.0
    max_l = max(lats) or 1.0
    q = result.quality
    c = 1.0 - (result.cost_usd / max_c if max_c else 0.0)
    lat = 1.0 - (result.latency_p50_ms / max_l if max_l else 0.0)
    # Prefer candidates that clear the bar.
    bonus = 0.15 if result.clears_bar else 0.0
    return (
        float(weights.get("quality", 0.55)) * q
        + float(weights.get("cost", 0.25)) * c
        + float(weights.get("latency", 0.20)) * lat
        + bonus
    )


def _spent_total(tracker: Any) -> float:
    from model_selector.callguard import spent_usd

    return max(float(tracker.spent), spent_usd())


def _candidate_for_call(cand: Candidate, task: TaskSpec) -> Candidate:
    from dataclasses import replace

    floor = 0
    if task.task_type == "rank":
        floor = 2400
    elif task.task_type in {"extraction"} or cand.output_mode in {"json", "strict_schema"}:
        floor = 1200
    if floor and (cand.max_tokens or 0) < floor:
        cand = replace(cand, max_tokens=floor)
    from model_selector.providers.openrouter import _model_uses_reasoning_channel

    if _model_uses_reasoning_channel(cand.model) and (cand.max_tokens or 0) < 4096:
        cand = replace(cand, max_tokens=max(cand.max_tokens or 0, 4096))
    if _output_mode_for(cand, task) != cand.output_mode:
        cand = replace(cand, output_mode="text")
    return cand


def _as_code_sends(cand: Candidate, sent: dict[str, Any]) -> Candidate:
    """The same model, asked with the code's own request. Its reply limit replaces the tool's."""
    from dataclasses import replace

    return replace(cand, sent_as=sent, max_tokens=code_request.limit_of(sent["settings"]) or cand.max_tokens)


def _settle_code_reply(output, sent: dict[str, Any]) -> str:
    """Why this reply is wrong, or "". When only the tool's own limit cut it off, it is marked to be asked again."""
    if output.error:
        return ""
    problem = code_request.reply_problem(output, sent)
    if problem == "retry":
        output.error = "returned empty answers" if _is_empty_answer(output) else "answer was cut off"
        return ""
    return problem


def _expects_nothing(expected: Any) -> bool:
    return expected in (None, "", {}, [])


def _output_mode_for(cand: Candidate, task: TaskSpec) -> str:
    """Pick-one and yes/no prompts ask for the bare option, which JSON mode contradicts."""
    if cand.output_mode != "json" or task.task_type not in {"pick_one", "yes_no"}:
        return cand.output_mode
    wording = f"{task.prompt or task.question or task.description or task.name}"
    return "json" if "json" in wording.lower() else "text"


_MAX_FAILED_EMPTY_RETRIES = 2
_REFUSES = "does not accept a setting your code uses"
_MAX_TIMEOUTS_IN_A_ROW = 2


def _with_more_room(cand: Candidate) -> Candidate:
    from dataclasses import replace

    from model_selector.reasoner import planning_effort

    # "Light" thinking is ignored by models that think at length, so it is turned off for them.
    return replace(
        cand,
        max_tokens=max(2 * int(cand.max_tokens or 0), 4096),
        reasoning_effort=planning_effort(cand.provider, cand.model) or cand.reasoning_effort or "low",
    )


def _is_empty_answer(output) -> bool:
    return not str(output.text or "").strip() and output.parsed in (None, "", {}, [])


def _error_detail(error: Any) -> str:
    """The plain reason plus the HTTP status and rejected settings. No response text."""
    reason = _error_reason(error)
    text = str(error or "")
    lowered = text.lower()
    missing = re.search(r"missing ([A-Z][A-Z0-9_]+)", text)
    if missing:
        return f"missing {missing.group(1)}"
    status = re.search(r"http (\d{3})", lowered)
    if not status:
        return reason
    code = status.group(1)
    meaning = {
        "400": "the request was rejected",
        "401": "the API key was rejected",
        "402": "not enough credit",
        "403": "access was refused",
    }.get(code, reason)
    rejected = re.search(r"unsupported ([a-z_,]+)", lowered) if code in {"400", "422"} else None
    extra = f", unsupported {rejected.group(1)}" if rejected else ""
    return f"{meaning} (HTTP {code}{extra})"


def _answer_was_cut_off(output) -> bool:
    from model_selector.logquality import looks_truncated

    if looks_truncated(output.text or ""):
        return True
    if output.parsed is not None:
        try:
            return looks_truncated(json.dumps(output.parsed, default=str))
        except TypeError:
            return looks_truncated(str(output.parsed))
    return False


def _why(
    task: TaskSpec,
    winner: CandidateResult | None,
    runner_up: CandidateResult | None,
    bar: float,
    viable: list[CandidateResult],
    *,
    slower: bool = False,
    latency_limit: float | None = None,
    ranking_priority: str = "balanced",
    results: list[CandidateResult] | None = None,
    winner_id: str | None = None,
) -> str:
    if not winner:
        return "No candidate produced a result."
    if not viable:
        best = winner.quality if winner else 0.0
        repeat_floor = max(0.0, bar - 0.15)
        if winner and winner.quality >= bar and winner.pass_hat_k < repeat_floor:
            return (
                f"Best score {winner.quality:.2f}, but answers changed between repeats, "
                "so it wasn't picked."
            )
        failed = ""
        if winner and float(getattr(winner, "error_rate", 0.0) or 0.0) >= 1.0:
            reasons = (winner.metrics or {}).get("error_reasons") or {}
            detail = next(iter(reasons), "the provider returned an error")
            failed = f" Every call failed: {detail}."
        missed = []
        if winner and winner.quality < bar:
            missed.append(f"accuracy {winner.quality:.2f} against {bar:.2f}")
        if winner and latency_limit and winner.latency_p50_ms > float(latency_limit):
            missed.append(f"speed {winner.latency_p50_ms:.0f} ms against {float(latency_limit):.0f} ms")
        detail = (" Closest miss: " + "; ".join(missed) + ".") if missed else ""
        return (
            f"No model met the targets. The best score reached was {best:.2f} "
            f"against the {bar:.2f} accuracy target.{detail}{failed}"
        )
    sentence = (
        f"{_plain_candidate(winner)} met the {bar:.2f} accuracy target with a score of {winner.quality:.2f}."
    )
    if slower and latency_limit:
        sentence += f" It is slower than the {latency_limit:.0f} ms limit."
    pool = viable or list(results or [])
    if pool and winner_id:
        best = max(pool, key=lambda r: r.quality)
        if best.candidate_id != winner_id and best.quality > winner.quality + 0.001:
            sentence += (
                f" {_plain_candidate(best)} scored higher ({best.quality:.2f}) but was not chosen"
                f" under your {ranking_priority} priority."
            )
    if runner_up:
        sentence += f" {_plain_candidate(runner_up)} is the secondary model."
    return sentence


def _snippet(task: TaskSpec, pick: dict[str, Any], fallback: dict[str, Any]) -> str:
    return (
        f"# task: {task.name or task.id}\n"
        f"model: {pick.get('model')}\n"
        f"tier: {pick.get('tier')}\n"
        f"temperature: {pick.get('temperature')}\n"
        f"max_tokens: {pick.get('max_tokens')}\n"
        f"output_mode: {pick.get('output_mode')}\n"
        f"fallback: {fallback.get('model')}\n"
        f"handover_to_human: {str(bool(fallback.get('handover_to_human'))).lower()}\n"
        f"confidence_threshold: {fallback.get('confidence_threshold')}\n"
    )


def save_run(out_dir: Path, payload: dict[str, Any]) -> None:
    from model_selector.report.render import _public_run

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run.json").write_text(json.dumps(_public_run(payload), indent=2, default=str), encoding="utf-8")


def _repro(tasks, cases_by_task, cfg) -> dict[str, Any]:
    import hashlib

    blob = json.dumps(
        {
            "tasks": [t.id for t in tasks],
            "cases": {k: [c.id for c in v] for k, v in cases_by_task.items()},
            "candidates": [c.get("model") for c in cfg.get("candidates") or []],
            "seed": cfg.get("seed") or 0,
        },
        sort_keys=True,
        default=str,
    )
    return {
        "seed": int(cfg.get("seed") or 0),
        "dataset_sha256": hashlib.sha256(blob.encode()).hexdigest(),
        "judge_model": cfg.get("judge_model"),
        "generator_model": cfg.get("generator_model"),
    }


def _checkpoint_path(cfg: dict[str, Any]):
    from pathlib import Path

    raw = cfg.get("checkpoint_path") or ".model-selector/runs/current/state.json"
    return Path(raw)


def _load_checkpoint(cfg: dict[str, Any]) -> dict[str, Any]:
    path = _checkpoint_path(cfg)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data.get("candidates") or {}


def _save_checkpoint(cfg: dict[str, Any], task_id: str, cand_id: str, result: CandidateResult) -> None:
    path = _checkpoint_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    current = _load_checkpoint(cfg)
    row = result.to_dict()
    row.pop("outputs", None)
    current[f"{task_id}:{cand_id}"] = row
    path.write_text(json.dumps({"candidates": current}, indent=2), encoding="utf-8")


def _model_unavailable_on_gateway(error: Any) -> bool:
    text = str(error or "").lower()
    return "http 404" in text or "provider returned http 404" in text or "provider http 404" in text


def _error_reason(error: Any) -> str:
    """Short, secret-free reason for a failed call, so errors are not read as scores."""
    from model_selector.providers.code_call import refused_settings

    refused = refused_settings(error)
    if refused:
        return f"{_REFUSES} ({refused})"
    text = str(error or "").lower()
    if text.startswith("judge failed"):
        return "the judge could not score the answer"
    if "returned empty answers" in text or "empty answer" in text:
        return "returned empty answers"
    if "daily quota" in text:
        return "daily quota exhausted"
    if "429" in text or "rate limit" in text:
        return "rate limited"
    for said, reason in (
        ("spending limit is reached", "your API key has reached its spending limit"),
        ("account is out of credit", "your account is out of credit"),
        ("api key was not accepted", "your API key was not accepted"),
    ):
        if said in text:
            return reason
    match = re.search(r"http (\d{3})", text)
    if match:
        code = match.group(1)
        if code == "404":
            return "not found"
        if code == "429":
            return "rate limited"
        if code == "422":
            return "provider error"
        if code.startswith("5"):
            return "provider error"
        return "provider error"
    if "provider returned http" in text and "404" in text:
        return "not found"
    if "took longer than" in text:
        return "timed out"
    if "timed out" in text or "timeout" in text:
        return "timed out"
    if "no_code_rule" in text:
        return "no code rule registered"
    if "network guard" in text or "refusing" in text:
        return "blocked by network guard"
    if "answer was cut off" in text or "cut off" in text:
        return "answer was cut off"
    if "provider request failed" in text or "provider returned" in text:
        return "provider error"
    return "provider error"
