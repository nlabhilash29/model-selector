"""Pre-run cost estimate and hard budget cap."""

from __future__ import annotations

from dataclasses import dataclass, replace

from model_selector.code_request import fixed_tokens, limit_of, step_requests
from model_selector.models import Candidate, EvalCase, TaskSpec
from model_selector.pricing import conservative_estimate

# Typical scrubbed prompt / completion sizes by task type. Priors, not measurements.
_TASK_TOKENS: dict[str, tuple[int, int]] = {
    "yes_no": (380, 48),
    "pick_one": (420, 64),
    "rank": (520, 140),
    "extraction": (480, 180),
    "summarization": (760, 280),
    "diagnosis": (860, 340),
    "writing": (640, 320),
    "code": (200, 40),
}
_REASONING_OUTPUT = {"low": 80, "medium": 220, "high": 480}
_RETRY_FACTOR = 1.2
_TYPICAL_CASE_TOKENS = 200
_JUDGE_TOKENS = (900, 80)
_FREE_TEXT = {"summarization", "diagnosis", "writing"}
# Long answers in real runs reach about 1,100 tokens. Pricing the whole reply limit
# (4,096 for some models) overstated a run several times over.
_FREE_TEXT_REPLY = 1500
# What a long answer usually comes to, for the "likely" figure.
_TYPICAL_FREE_TEXT_REPLY = 500
# Extraction: one short judge call when a text field is worded differently.
_FIELD_CHECK_TOKENS = (300, 60)


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class BudgetPlan:
    estimated_usd: float
    cap_usd: float
    n_calls: int
    breakdown: list[dict]
    raw_estimated_usd: float = 0.0
    safety_margin: float = 1.0
    margin_usd: float = 0.0

    @property
    def within_cap(self) -> bool:
        return self.estimated_usd <= self.cap_usd + 1e-12


def _code_requests(task: TaskSpec, cand: Candidate, *, offline: bool) -> list[dict]:
    from model_selector.engine import _requests_for

    return [] if offline else _requests_for(cand, step_requests(task))


def _tokens_for(task: TaskSpec, cand: Candidate, *, typical: bool = False, offline: bool = False) -> tuple[int, int]:
    inn, out = _TASK_TOKENS.get(task.task_type, (400, 80))
    effort = str(cand.reasoning_effort or "")
    requests = _code_requests(task, cand, offline=offline)
    if requests:
        # The code's own wording, answer layout and reply limit. Its longest call sets the price.
        inn = max(inn, max(map(fixed_tokens, requests)) + _TYPICAL_CASE_TOKENS)
        limits = [limit_of(request["settings"]) for request in requests]
        if all(limits):
            cand = replace(cand, max_tokens=max(int(limit or 0) for limit in limits))
    # Free-text answers run long, so price a long reply, within the limit.
    if task.task_type in _FREE_TEXT and cand.max_tokens:
        out = max(out, min(int(cand.max_tokens), _TYPICAL_FREE_TEXT_REPLY if typical else _FREE_TEXT_REPLY))
    out += _REASONING_OUTPUT.get(effort, 0)
    if cand.max_tokens:
        out = min(out, int(cand.max_tokens) + _REASONING_OUTPUT.get(effort, 0))
        out = max(out, 32)
    return inn, out


def _listed_price(model: str) -> tuple[float, float] | None:
    """The gateway's price per million tokens for a "vendor/model" id, if it is listed."""
    if "/" not in model:
        return None
    try:
        from model_selector.catalog.load import openrouter_price

        row = openrouter_price(model)
        if row and row.get("prompt") is not None and row.get("completion") is not None:
            return float(row["prompt"]) * 1_000_000, float(row["completion"]) * 1_000_000
    except Exception:  # noqa: BLE001 — no price list means the careful default
        return None
    return None


def _judge_candidate(judge_model: str | None) -> Candidate:
    if not judge_model:
        raise RuntimeError("judge_model is required. There is no default.")
    model = judge_model
    family = "anthropic" if "claude" in model or model.startswith("anthropic/") else "openai"
    input_price, output_price = (1.00, 5.00) if "haiku" in model else (3.0, 15.0)
    listed = _listed_price(model)
    if listed:
        input_price, output_price = listed
    return Candidate(
        id="judge",
        tier="small" if "haiku" in model or "mini" in model else "frontier",
        model=model,
        family=family,
        provider="router",
        input_cost_per_mtok=input_price,
        output_cost_per_mtok=output_price,
    )


def estimate_run(
    tasks: list[TaskSpec],
    cases_by_task: dict[str, list[EvalCase]],
    candidates: list[Candidate],
    repeats: int,
    cap_usd: float,
    judge_calls: bool = True,
    *,
    judge_model: str | None = None,
    safety_margin: float = 1.2,
    candidates_by_task: dict[str, list[Candidate]] | None = None,
    max_cases_per_task: int | None = None,
    offline: bool = False,
    typical: bool = False,
) -> BudgetPlan:
    breakdown = []
    raw_total = 0.0
    n_calls = 0
    needs_judge = judge_calls and any(task.grader == "llm_judge" or (judge_model and task.task_type == "extraction") for task in tasks)
    judge_cand = _judge_candidate(judge_model) if needs_judge else None
    margin = 1.0 if typical else max(1.0, float(safety_margin or 1.0))
    retry = 1.0 if typical else _RETRY_FACTOR
    for task in tasks:
        cases = cases_by_task.get(task.id) or []
        if max_cases_per_task:
            cases = cases[: int(max_cases_per_task)]
        if candidates_by_task is not None:
            if task.id not in candidates_by_task:
                continue
            task_cands = list(candidates_by_task.get(task.id) or [])
            if not task_cands:
                continue
        else:
            task_cands = [c for c in candidates if c.tier in task.suggested_tiers or c.tier == "code"]
            if not task_cands:
                task_cands = candidates
        for cand in task_cands:
            calls = len(cases) * max(1, repeats)
            inn, out = _tokens_for(task, cand, typical=typical, offline=offline)
            unit = 0.0 if offline else conservative_estimate(cand, inn, out)
            cost = calls * unit * retry
            billed_calls = calls
            if not offline and judge_calls and task.grader == "llm_judge" and cand.provider not in {"mock", "code"}:
                # The grader reads the whole answer it is grading.
                extra = out if task.task_type in _FREE_TEXT else 0
                judge_unit = conservative_estimate(judge_cand, _JUDGE_TOKENS[0] + extra, _JUDGE_TOKENS[1] + (120 if extra else 0))
                cost += calls * judge_unit * retry
                billed_calls += calls
            elif not offline and judge_calls and judge_cand and task.task_type == "extraction" and cand.provider not in {"mock", "code"}:
                cost += calls * conservative_estimate(judge_cand, *_FIELD_CHECK_TOKENS) * retry
                billed_calls += calls
            raw_total += cost
            n_calls += billed_calls
            breakdown.append(
                {
                    "task_id": task.id,
                    "candidate_id": cand.id,
                    "calls": billed_calls,
                    "unit_usd": round(unit, 8),
                    "input_tokens": inn,
                    "output_tokens": out,
                    "retry_factor": retry,
                    "estimated_usd": round(cost, 6),
                }
            )
    raw_total = round(raw_total, 6)
    margined = round(raw_total * margin, 6)
    return BudgetPlan(
        estimated_usd=margined,
        cap_usd=cap_usd,
        n_calls=n_calls,
        breakdown=breakdown,
        raw_estimated_usd=raw_total,
        safety_margin=margin,
        margin_usd=round(margined - raw_total, 6),
    )


def enforce_budget(plan: BudgetPlan) -> None:
    if not plan.within_cap:
        raise BudgetExceeded(
            f"Estimated cost ${plan.estimated_usd:.4f} "
            f"(raw ${plan.raw_estimated_usd:.4f} × margin {plan.safety_margin:.2f}) "
            f"exceeds hard budget cap ${plan.cap_usd:.4f} ({plan.n_calls} calls). "
            f"Raise --budget or budget_usd, set max_cases_per_task, or reduce candidates, cases, or repeats. "
            f"No paid calls were made."
        )


class BudgetNotConfirmed(RuntimeError):
    pass


def confirm_paid_run(plan: BudgetPlan, *, yes: bool, offline: bool, stdin=None) -> None:
    """Ask before a paid run. Offline and zero-cost estimates skip the prompt."""
    if offline or plan.estimated_usd <= 0:
        return
    summary = (
        f"Estimated cost ${plan.estimated_usd:.4f} across {plan.n_calls} calls "
        f"(hard cap ${plan.cap_usd:.4f}; raw ${plan.raw_estimated_usd:.4f}, "
        f"safety margin {plan.safety_margin:.2f})."
    )
    if yes:
        return
    stream = stdin
    interactive = False
    if stream is None:
        import sys

        stream = sys.stdin
        from model_selector.interactive import stdin_is_interactive

        interactive = stdin_is_interactive()
    else:
        interactive = True
    if not interactive:
        raise BudgetNotConfirmed(
            summary + " Refusing to start a paid run without confirmation. Approve the spend gate."
        )
    print(summary)
    answer = stream.readline() if hasattr(stream, "readline") else ""
    if str(answer).strip().lower() not in {"y", "yes"}:
        raise BudgetNotConfirmed("Paid run cancelled. No model calls were made.")


class SpendTracker:
    def __init__(self, cap_usd: float) -> None:
        self.cap_usd = cap_usd
        self.spent = 0.0

    def reserve(self, estimate: float) -> None:
        """Refuse the next call when its conservative estimate would pass the cap."""
        need = max(0.0, float(estimate or 0.0))
        if self.spent + need > self.cap_usd + 1e-9:
            raise BudgetExceeded(
                f"Hard budget cap ${self.cap_usd:.4f} would be exceeded by the next call "
                f"(spent ${self.spent:.4f}, estimate ${need:.4f}). No call was made."
            )

    def add(self, amount: float) -> None:
        self.spent += max(0.0, amount)
        if self.spent > self.cap_usd + 1e-9:
            raise BudgetExceeded(
                f"Hard budget cap ${self.cap_usd:.4f} reached after spending "
                f"${self.spent:.4f}. Remaining calls were stopped."
            )
