"""Step 5 — compiled policy, then a fuzzy model call when no rule fires."""

from __future__ import annotations

import json

from helpdesk.models import PolicyDecision, Ticket
from helpdesk.policy_rules import evaluate_compiled
from helpdesk.steps.common import Runtime
from helpdesk.tracing import record_code


def decide_policy(runtime: Runtime, ticket: Ticket) -> None:
    compiled = evaluate_compiled(runtime.catalog.policy.get("compiled_rules") or [], ticket)
    if compiled is None:
        fuzzy = runtime.ask(
            ticket,
            "fuzzy_policy",
            "fuzzy_policy",
            ticket=json.dumps(ticket.as_dict()),
            facts=json.dumps(ticket.facts),
            hints=json.dumps(runtime.catalog.policy.get("fuzzy_hints") or []),
        )
        compiled = PolicyDecision(
            verdict=str(fuzzy.get("verdict") or "yes"),
            risk=str(fuzzy.get("risk") or "R1"),
            reason=str(fuzzy.get("reason") or ""),
            source="fuzzy_policy",
        )
    else:
        record_code(
            ticket,
            "compiled_policy",
            input_payload={"playbook": ticket.playbook_id, "access_level": ticket.anchors.access_level},
            output_payload=compiled.__dict__,
            outcome=compiled.verdict,
        )
    written = runtime.ask(
        ticket,
        "policy_reason",
        "policy_reason",
        verdict=compiled.verdict,
        risk=compiled.risk,
        rule_reason=compiled.reason,
        ticket=json.dumps({"id": ticket.id, "playbook": ticket.playbook_id, "text": ticket.text}),
    )
    compiled.reason = str(written.get("reason") or compiled.reason)
    ticket.policy = compiled
