"""Incident root-cause sub-agent."""

from __future__ import annotations

import json

from helpdesk.models import Ticket
from helpdesk.steps.common import Runtime


def diagnose(runtime: Runtime, ticket: Ticket) -> dict:
    payload = runtime.ask(
        ticket,
        "root_cause",
        "root_cause",
        playbook_id=ticket.playbook_id,
        message=ticket.text,
        facts=json.dumps(ticket.facts),
    )
    ticket.diagnosis = payload
    return payload
