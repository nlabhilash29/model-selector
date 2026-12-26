"""Step 4 — gather plain facts. No model calls."""

from __future__ import annotations

from helpdesk.facts import collect
from helpdesk.models import Ticket
from helpdesk.steps.common import Runtime
from helpdesk.tracing import record_code


def gather_facts(runtime: Runtime, ticket: Ticket) -> None:
    ticket.facts = collect(runtime.graph, ticket)
    record_code(ticket, "facts", input_payload={"employee_id": ticket.requester_id}, output_payload=ticket.facts, outcome="ok")
