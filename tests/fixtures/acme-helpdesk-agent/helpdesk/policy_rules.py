"""Compiled policy rules. Fuzzy cases fall through to a model call."""

from __future__ import annotations

from typing import Any

from helpdesk.models import PolicyDecision, Ticket


def _matches(rule_when: dict[str, Any], ticket: Ticket) -> bool:
    facts = ticket.facts
    checks = {
        "playbook": ticket.playbook_id,
        "access_level": ticket.anchors.access_level,
        "role": facts.get("role"),
        "seats_available": facts.get("seats_available"),
        "device_compliant": facts.get("device_compliant"),
    }
    for key, allowed in rule_when.items():
        if checks.get(key) not in allowed:
            return False
    return True


def evaluate_compiled(rules: list[dict[str, Any]], ticket: Ticket) -> PolicyDecision | None:
    for rule in rules:
        if _matches(rule.get("when") or {}, ticket):
            return PolicyDecision(
                verdict=rule["verdict"],
                risk=rule["risk"],
                reason=rule["reason"],
                source=rule["id"],
            )
    return None
