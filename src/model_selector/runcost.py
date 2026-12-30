"""Production cost of one agent run, from per-step usage times call frequency."""

from __future__ import annotations

from typing import Any

from model_selector.models import TaskSpec


def call_frequency(task: TaskSpec, cases: list[Any] | None = None) -> float:
    custom = task.custom or {}
    if custom.get("call_frequency") is not None:
        return max(0.0, float(custom["call_frequency"]))
    return 1.0


def step_unit_cost(result: dict[str, Any], n_cases: int) -> float:
    total = float(result.get("cost_usd") or 0.0)
    n = max(1, int(n_cases or result.get("n_cases") or 1))
    return total / n


def combination_cost(
    picks: list[dict[str, Any]],
    tasks: dict[str, TaskSpec],
    cases_by_task: dict[str, list[Any]] | None = None,
) -> float:
    total = 0.0
    cases_by_task = cases_by_task or {}
    for pick in picks:
        task_id = str(pick.get("task_id") or "")
        task = tasks.get(task_id)
        freq = call_frequency(task, cases_by_task.get(task_id)) if task else 1.0
        unit = pick.get("unit_cost_usd")
        if unit is None:
            unit = step_unit_cost(pick, len(cases_by_task.get(task_id) or []) or int(pick.get("n_cases") or 1))
        total += float(unit) * freq
    return round(total, 8)


def evaluate_run_limit(
    decisions: list[dict[str, Any]],
    results_by_task: dict[str, list[dict[str, Any]]],
    tasks: list[TaskSpec],
    cases_by_task: dict[str, list[Any]],
    limit: float | None,
    *,
    cost_hard: bool = True,
) -> dict[str, Any]:
    """Keep the recommended combination inside the optional per-run cost limit."""
    by_id = {task.id: task for task in tasks}
    picks = []
    for decision in decisions:
        pick = decision.get("pick") or {}
        task_id = str(decision.get("task_id") or "")
        chosen = None
        for row in results_by_task.get(task_id) or []:
            if row.get("candidate_id") == pick.get("candidate_id"):
                chosen = row
                break
        if not pick.get("model") or chosen is None:
            continue
        picks.append(
            {
                "task_id": task_id,
                "candidate_id": pick.get("candidate_id"),
                "model": pick.get("model"),
                "cost_usd": chosen.get("cost_usd"),
                "n_cases": chosen.get("n_cases") or len(cases_by_task.get(task_id) or []),
                "unit_cost_usd": step_unit_cost(chosen, chosen.get("n_cases") or len(cases_by_task.get(task_id) or []) or 1),
            }
        )
    estimated = combination_cost(picks, by_id, cases_by_task)
    report = {
        "estimated_usd": estimated,
        "limit_usd": limit,
        "fits": True,
        "picks": picks,
        "closest": [],
        "message": "",
    }
    if limit is None:
        report["message"] = "No production cost limit per agent run was set."
        return report
    if estimated <= float(limit) + 1e-12:
        report["message"] = f"Recommended combination costs ${estimated:.6f} per agent run, within ${float(limit):.6f}."
        return report

    cheaper = _cheaper_combination(decisions, results_by_task, by_id, cases_by_task, float(limit))
    if cheaper and cheaper["estimated_usd"] <= float(limit) + 1e-12:
        report.update(cheaper)
        report["fits"] = True
        report["limit_usd"] = limit
        report["message"] = (
            f"The first combination was over the ${float(limit):.6f} per-run limit. "
            f"A cheaper combination that still meets the targets costs ${cheaper['estimated_usd']:.6f}."
        )
        _apply_picks(decisions, cheaper["picks"])
        return report

    closest = cheaper or {"estimated_usd": estimated, "picks": picks}
    report["fits"] = False
    report["closest"] = [closest]
    report["message"] = (
        f"No combination fits the ${float(limit):.6f} production cost limit per agent run. "
        f"Closest option costs ${float(closest.get('estimated_usd') or estimated):.6f}."
    )
    if cost_hard:
        for decision in decisions:
            if (decision.get("pick") or {}).get("model"):
                decision["run_cost_blocked"] = True
    return report


def _cheaper_combination(decisions, results_by_task, tasks, cases_by_task, limit: float) -> dict[str, Any] | None:
    picks = []
    for decision in decisions:
        task_id = str(decision.get("task_id") or "")
        if (decision.get("evidence") or {}).get("too_few_cases"):
            continue
        rows = [row for row in results_by_task.get(task_id) or [] if row.get("meets_target") or row.get("clears_bar")]
        if not rows:
            pick = decision.get("pick") or {}
            rows = [row for row in results_by_task.get(task_id) or [] if row.get("candidate_id") == pick.get("candidate_id")]
        if not rows:
            continue
        rows = sorted(rows, key=lambda row: float(row.get("cost_usd") or 0.0))
        chosen = rows[0]
        picks.append(
            {
                "task_id": task_id,
                "candidate_id": chosen.get("candidate_id"),
                "model": chosen.get("model") or chosen.get("candidate_id"),
                "cost_usd": chosen.get("cost_usd"),
                "n_cases": chosen.get("n_cases") or len(cases_by_task.get(task_id) or []),
                "unit_cost_usd": step_unit_cost(chosen, chosen.get("n_cases") or len(cases_by_task.get(task_id) or []) or 1),
                "quality": chosen.get("quality"),
            }
        )
    if not picks:
        return None
    return {"estimated_usd": combination_cost(picks, tasks, cases_by_task), "picks": picks}


def _apply_picks(decisions: list[dict[str, Any]], picks: list[dict[str, Any]]) -> None:
    by_task = {row.get("task_id"): row for row in picks}
    for decision in decisions:
        chosen = by_task.get(decision.get("task_id"))
        if not chosen or (decision.get("evidence") or {}).get("too_few_cases"):
            continue
        pick = dict(decision.get("pick") or {})
        pick["candidate_id"] = chosen.get("candidate_id")
        pick["model"] = chosen.get("model")
        decision["pick"] = pick
        decision["why"] = (decision.get("why") or "") + " Chosen to stay inside the per-run cost limit."
