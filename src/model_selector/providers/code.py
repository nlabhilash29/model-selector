"""Deterministic code tier: structured input, clear rule."""

from __future__ import annotations

import time
from typing import Any, Callable

from model_selector.models import Candidate, ModelOutput, TaskSpec
from model_selector.providers.base import Provider

RuleFn = Callable[[Any], Any]

# Demo / example rules. Real projects register their own via CODE_RULES.
CODE_RULES: dict[str, RuleFn] = {}


def register_rule(task_id: str, fn: RuleFn) -> None:
    CODE_RULES[task_id] = fn


def has_code_rule(task_id: str) -> bool:
    """True when this step, or its canonical id, has a registered rule."""
    if task_id in CODE_RULES:
        return True
    from model_selector.runstate import canonical_step_id

    wanted = canonical_step_id(task_id)
    return any(canonical_step_id(name) == wanted for name in CODE_RULES)


def rule_for(task_id: str) -> RuleFn | None:
    if task_id in CODE_RULES:
        return CODE_RULES[task_id]
    from model_selector.runstate import canonical_step_id

    wanted = canonical_step_id(task_id)
    for name, fn in CODE_RULES.items():
        if canonical_step_id(name) == wanted:
            return fn
    return None


def _text(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(str(v) for v in value.values())
    return str(value)


def gateway_rule(case_input: Any) -> dict[str, Any]:
    text = _text(case_input).lower()
    incident_words = ("slow", "broken", "down", "crash", "error", "not working", "outage", "fail")
    if any(w in text for w in incident_words):
        return {"choice": "Incident", "confidence": 0.72}
    if any(w in text for w in ("access", "admin", "request", "need", "licence", "license")):
        return {"choice": "Service Request", "confidence": 0.70}
    return {"choice": "Service Request", "confidence": 0.40}


def policy_rule(case_input: Any) -> dict[str, Any]:
    data = case_input if isinstance(case_input, dict) else {"text": str(case_input)}
    role = str(data.get("role") or "").lower()
    employment = str(data.get("employment") or data.get("type") or "").lower()
    text = _text(data).lower()
    if employment == "contractor" or "contractor" in text:
        return {"answer": "no", "p_yes": 0.08, "confidence": 0.92}
    if role in {"admin", "owner"} or "manager approved" in text:
        return {"answer": "yes", "p_yes": 0.9, "confidence": 0.9}
    return {"answer": "no", "p_yes": 0.35, "confidence": 0.55}


def known_name_rule(case_input: Any) -> dict[str, Any]:
    """Match names only when the caller supplies a catalog on the input."""
    data = case_input if isinstance(case_input, dict) else {"text": str(case_input)}
    text = _text(data).lower()
    catalog = data.get("catalog") if isinstance(data.get("catalog"), dict) else {}
    found = {}
    for name, record in catalog.items():
        if str(name).lower() in text:
            found[str(name)] = record
    return {"fields": found, "confidence": 0.95 if found else 0.2}


for _tid, _fn in {
    "gateway-classify": gateway_rule,
    "policy-check": policy_rule,
    "anchor-extraction": known_name_rule,
}.items():
    register_rule(_tid, _fn)


class CodeProvider(Provider):
    name = "code"

    def complete(
        self,
        candidate: Candidate,
        task: TaskSpec,
        case_input: Any,
        prompt: str,
    ) -> ModelOutput:
        started = time.perf_counter()
        rule = rule_for(task.id)
        if rule is None:
            elapsed = (time.perf_counter() - started) * 1000
            return ModelOutput(
                text="",
                error="no_code_rule",
                latency_ms=elapsed,
                confidence=0.0,
            )
        result = rule(case_input)
        elapsed = (time.perf_counter() - started) * 1000
        text = result if isinstance(result, str) else str(result)
        confidence = None
        probabilities: dict[str, float] = {}
        parsed = result
        if isinstance(result, dict):
            confidence = result.get("confidence")
            if "choice" in result:
                probabilities = {result["choice"]: float(confidence or 0.0)}
            if "p_yes" in result:
                probabilities = {"yes": float(result["p_yes"]), "no": 1.0 - float(result["p_yes"])}
        return ModelOutput(
            text=text if isinstance(text, str) else str(result),
            parsed=parsed,
            probabilities=probabilities,
            confidence=float(confidence) if confidence is not None else None,
            latency_ms=max(elapsed, 1.0),
            cost_usd=0.0,
            raw={"tier": "code"},
        )
