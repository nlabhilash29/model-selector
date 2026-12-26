"""Step 1 — classify the message as a service request or an incident."""

from __future__ import annotations

from helpdesk.models import Ticket
from helpdesk.steps.common import Runtime


def classify(runtime: Runtime, ticket: Ticket) -> None:
    payload = runtime.ask(ticket, "classify", "classify", message=ticket.text)
    kind = payload.get("kind")
    ticket.kind = kind if kind in {"service_request", "incident"} else "service_request"
