"""Every paid or decision-changing call needs an approval from this run."""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

# One earlier gate covers every call of that kind. No per-call prompt.
# Benchmark and judge calls need both the run-plan approval and the spend cap.
PURPOSE_GATES = {
    "flow drafting": {"flow-send", "design-send"},
    "design-doc reconcile": {"design-send"},
    "candidate suggestion": {"flow-send", "design-send"},
    "failure analysis": {"plan", "watch"},
    "benchmark": {"plan", "watch"},
    "judge": {"plan", "watch"},
    "vision": {"send"},
    "synthetic generation": {"send", "plan"},
    # Re-reads test cases the planning model wrote from code already approved for sending.
    "case check": {"flow-send", "design-send", "send", "plan"},
    "test cases": {"flow-send", "design-send", "send", "plan"},
    "catalog lookup": {"plan", "watch", "flow-send"},
    "health check": {"lookup"},
    # One small request per changed step, before a pull request offers it.
    "change check": {"plan", "pr"},
    "watch rerun": {"watch"},
    # Writing inputs, running the person's flow and judging the answers, before a pull request.
    "flow check": {"flow-check"},
    "flow judge": {"flow-check"},
}
PURPOSE_ALSO = {
    "benchmark": {"spend"},
    "judge": {"spend"},
    "watch rerun": {"spend"},
}

_PURPOSE: ContextVar[str] = ContextVar("model_selector_purpose", default="")
_PENDING_ESTIMATE: ContextVar[float | None] = ContextVar("model_selector_estimate", default=None)
_APPROVALS: list[dict[str, Any]] = []
_CALLS: list[dict[str, Any]] = []
_SPENT = 0.0
_CAP: float | None = None
_RAISED: float | None = None
_OUT: Path | None = None
_SEQ = 0


def reset_calls() -> None:
    global _SPENT, _CAP, _OUT, _SEQ, _RAISED
    _RAISED = None
    _APPROVALS.clear()
    _CALLS.clear()
    _SPENT = 0.0
    _CAP = None
    _OUT = None
    _SEQ = 0


def set_run_log(out_dir: Path | str | None) -> None:
    global _OUT
    _OUT = Path(out_dir) if out_dir else None


def set_spend_cap(cap: float | None) -> None:
    global _CAP
    _CAP = None if cap is None else float(cap)
    # A budget raised during this run is not lowered again by a later step.
    if _CAP is not None and _RAISED is not None:
        _CAP = max(_CAP, _RAISED)


def choose_cap(cap: float) -> None:
    """The budget the person just typed replaces any earlier raise."""
    global _RAISED
    _RAISED = None
    set_spend_cap(cap)


def raised_cap() -> float | None:
    return _RAISED


def _offer_to_raise(estimate: float) -> bool:
    """Ask for a bigger budget before a planning call that does not fit. Never assumes a yes."""
    global _CAP, _RAISED
    from model_selector.interactive import ask, stdin_is_interactive

    if _CAP is None or not stdin_is_interactive():
        return False
    needed = _SPENT + estimate
    from model_selector.interactive import pause_progress

    pause_progress()  # A moving line would overwrite the question.
    print(
        f"\nThe next step would cost about ${estimate:.4f}. You have spent ${_SPENT:.4f} of your ${_CAP:.2f} budget.\n"
        f"Type a new total budget of at least ${needed + 0.005:.2f} to continue, or n to stop.",
        flush=True,
    )
    raw = ask("New budget in US dollars: ", optional=True).strip().lstrip("$")
    try:
        value = float(raw)
    except ValueError:
        return False
    if not value >= needed or value == float("inf"):
        return False
    _CAP = _RAISED = value
    return True


def record_approval(gate: str, summary: dict[str, Any] | None = None) -> str:
    global _SEQ
    _SEQ += 1
    approval_id = f"{gate}-{_SEQ}"
    _APPROVALS.append({"id": approval_id, "gate": gate, "summary": dict(summary or {})})
    return approval_id


def approved_gates() -> set[str]:
    return {str(row["gate"]) for row in _APPROVALS}


def calls() -> list[dict[str, Any]]:
    return list(_CALLS)


@contextmanager
def call_purpose(purpose: str) -> Iterator[None]:
    token = _PURPOSE.set(purpose)
    try:
        yield
    finally:
        _PURPOSE.reset(token)


def current_purpose() -> str:
    return _PURPOSE.get() or ""


def estimate_call_usd(model: str, provider: str, prompt: str, max_tokens: int | None) -> float:
    """Cost of one call from prompt size plus the reply limit, at the model's price."""
    from model_selector.models import Candidate
    from model_selector.pricing import estimate_call_cost

    input_tokens = max(1, (len(prompt or "") + 3) // 4)
    output_tokens = int(max_tokens or 512)
    candidate = Candidate(id="estimate", tier="frontier", model=model, provider=provider, max_tokens=output_tokens)
    try:
        from model_selector.catalog.load import openrouter_price

        live = openrouter_price(model)
    except Exception:
        live = None
    if live and live.get("prompt") is not None and live.get("completion") is not None:
        candidate.input_cost_per_mtok = float(live["prompt"]) * 1_000_000
        candidate.output_cost_per_mtok = float(live["completion"]) * 1_000_000
    return float(estimate_call_cost(candidate, input_tokens, output_tokens))


@contextmanager
def call_estimate(amount: float) -> Iterator[None]:
    token = _PENDING_ESTIMATE.set(float(amount))
    try:
        yield
    finally:
        _PENDING_ESTIMATE.reset(token)


def is_local_candidate(model: str, provider: str) -> bool:
    return provider in {"mock", "code"} or str(model).startswith("mock-")


def authorize_call(*, model: str, provider: str, purpose: str | None = None) -> str:
    """Raise unless this run already approved a gate that covers the purpose."""
    if is_local_candidate(model, provider):
        return "local"
    wanted = purpose or current_purpose()
    if wanted == "catalog lookup":
        raise RuntimeError(
            "A catalog lookup was blocked because it is not tied to an allowlisted model-list GET. "
            "Nothing was sent."
        )
    if not wanted:
        raise RuntimeError(
            "A model call was blocked because it has no purpose and no approval. "
            "Nothing was sent."
        )
    allowed = PURPOSE_GATES.get(wanted)
    if not allowed:
        raise RuntimeError(
            f"A model call for {wanted} was blocked because that purpose has no approval rule. "
            "Nothing was sent."
        )
    match = next((row for row in reversed(_APPROVALS) if row["gate"] in allowed), None)
    if match is None:
        need = " or ".join(sorted(allowed))
        raise RuntimeError(
            f"A {wanted} call to {model} on {provider} needs {need} approval first. "
            "Nothing was sent."
        )
    also = PURPOSE_ALSO.get(wanted) or set()
    missing = [gate for gate in sorted(also) if gate not in approved_gates()]
    if missing:
        raise RuntimeError(
            f"A {wanted} call to {model} on {provider} needs {' and '.join(missing)} approval first. "
            "Nothing was sent."
        )
    if _CAP is not None and _SPENT > _CAP + 1e-12:
        raise RuntimeError(
            f"The spend cap of ${_CAP:.4f} is already used. No further model call was sent."
        )
    estimate = _PENDING_ESTIMATE.get()
    over = _CAP is not None and estimate is not None and _SPENT + float(estimate) > _CAP + 1e-12
    if over and not (wanted not in {"benchmark", "judge", "change check", "flow judge"} and _offer_to_raise(float(estimate))):
        raise RuntimeError(
            f"This call would cost about ${float(estimate):.4f}, more than the "
            f"${max(0.0, _CAP - _SPENT):.4f} left in the budget. Nothing was sent."
        )
    return str(match["id"])


def log_call(
    *,
    model: str,
    provider: str,
    purpose: str,
    approval_id: str,
    cost_usd: float,
) -> None:
    global _SPENT
    cost = float(cost_usd or 0.0)
    _SPENT += cost
    row = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "provider": provider,
        "purpose": purpose,
        "approval_id": approval_id,
        "cost_usd": cost,
        "spent_usd": round(_SPENT, 8),
    }
    _CALLS.append(row)
    if _OUT is not None:
        _OUT.mkdir(parents=True, exist_ok=True)
        path = _OUT / "call-log.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    if _CAP is not None and _SPENT > _CAP + 1e-12:
        raise RuntimeError(
            f"This call brought spend to ${_SPENT:.4f}, over the cap of ${_CAP:.4f}. "
            "No further model call was sent."
        )


def room_for(estimate: float) -> bool:
    """True when this much more fits the budget."""
    return _CAP is None or _SPENT + float(estimate) <= _CAP + 1e-12


def spend_cap() -> float | None:
    return _CAP


def offer_to_raise(estimate: float) -> bool:
    """Ask for a bigger budget. True only when the person types one that covers the estimate."""
    return _offer_to_raise(estimate)


def spent_usd() -> float:
    return float(_SPENT)


def guard_model_call(candidate: Any, *, purpose: str | None = None) -> str:
    model = str(getattr(candidate, "model", "") or "")
    provider = str(getattr(candidate, "provider", "") or "")
    return authorize_call(model=model, provider=provider, purpose=purpose)
