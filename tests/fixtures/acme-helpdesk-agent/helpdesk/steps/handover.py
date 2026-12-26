"""Step 10 — check evidence and write the handover summary."""

from __future__ import annotations

import json

from helpdesk.models import Ticket
from helpdesk.steps.common import Runtime


def hand_over(runtime: Runtime, ticket: Ticket, reason: str) -> None:
    diagnosis = ticket.diagnosis.get("cause") or ticket.policy.reason or reason
    evidence = ticket.diagnosis.get("evidence") or [ticket.policy.reason, reason]
    runtime.ask(
        ticket,
        "check_evidence",
        "check_evidence",
        diagnosis=diagnosis,
        evidence=json.dumps(evidence),
        facts=json.dumps(ticket.facts),
    )
    payload = runtime.ask(
        ticket,
        "handover_summary",
        "handover_summary",
        ticket=json.dumps({**ticket.as_dict(), "handover_reason": reason}),
    )
    ticket.handover_summary = str(payload.get("summary") or reason)
    ticket.outcome = "handover"
    ticket.reply = ticket.handover_summary
    ticket.route = "handover"
