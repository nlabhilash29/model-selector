"""Compiled rules run as code. Fuzzy rules go to decision model. No rule never means allowed."""

from __future__ import annotations

from typing import Any


def evaluate_compiled(policies: dict[str, Any], facts: dict[str, Any], request: dict[str, Any]) -> dict[str, Any] | None:
    """Return the first matching compiled rule. Account rules win over workspace defaults."""
    rules = list(policies.get("compiled") or [])
    account = [r for r in rules if r.get("scope") == "account"]
    workspace = [r for r in rules if r.get("scope") != "account"]
    for rule in account + workspace:
        if _matches(rule, facts, request):
            return {
                "rule_id": rule.get("id"),
                "version": rule.get("version") or "1",
                "outcome": rule.get("outcome"),
                "why": rule.get("why"),
                "compiled": True,
                "alternative": rule.get("alternative"),
            }
    return None


def fuzzy_rules(policies: dict[str, Any]) -> list[dict[str, Any]]:
    return list(policies.get("fuzzy") or [])


def matching_fuzzy(policies: dict[str, Any], facts: dict[str, Any], request: dict[str, Any]) -> dict[str, Any] | None:
    for rule in fuzzy_rules(policies):
        if _matches(rule, facts, request):
            return rule
    return None


def safe_default() -> dict[str, Any]:
    return {
        "rule_id": "safe-default",
        "version": "1",
        "outcome": "needs_approval",
        "why": "No matching rule. Safe by default: no rule never means allowed.",
        "compiled": True,
        "alternative": "Ask the policy owner",
    }


def _matches(rule: dict[str, Any], facts: dict[str, Any], request: dict[str, Any]) -> bool:
    when = dict(rule.get("when") or {})
    if not when:
        return False
    blob = " ".join(
        str(x).lower()
        for x in (
            request.get("text"),
            request.get("intent"),
            facts.get("app_name"),
            facts.get("role"),
            facts.get("employment"),
            facts.get("department"),
            facts.get("account"),
        )
        if x
    )
    for key, expected in when.items():
        if key == "text_contains":
            needles = expected if isinstance(expected, list) else [expected]
            if not all(str(n).lower() in blob or str(n).lower() in str(request.get("text") or "").lower() for n in needles):
                return False
            continue
        if key == "text_any":
            needles = expected if isinstance(expected, list) else [expected]
            hay = str(request.get("text") or "").lower()
            if not any(str(n).lower() in hay for n in needles):
                return False
            continue
        actual = facts.get(key, request.get(key))
        if isinstance(expected, list):
            if str(actual).lower() not in {str(v).lower() for v in expected}:
                return False
        elif str(actual).lower() != str(expected).lower():
            return False
    return True
