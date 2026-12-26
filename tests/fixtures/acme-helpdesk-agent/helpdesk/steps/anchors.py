"""Step 2 — extract anchors, then match them to the context graph."""

from __future__ import annotations

import json
from typing import Any

from helpdesk.models import Anchors, Ticket
from helpdesk.steps.common import Runtime
from helpdesk.tracing import record_code


def extract_and_match(runtime: Runtime, ticket: Ticket) -> None:
    requester = runtime.graph.employee(ticket.requester_id) or {}
    payload = runtime.ask(
        ticket,
        "extract_anchors",
        "extract_anchors",
        requester_name=requester.get("name", ""),
        requester_email=requester.get("email", ""),
        message=ticket.text,
    )
    ticket.anchors = Anchors(
        person=str(payload.get("person") or "me"),
        app_or_device=str(payload.get("app_or_device") or ""),
        access_level=str(payload.get("access_level") or ""),
        intent=str(payload.get("intent") or ""),
        goal=str(payload.get("goal") or ticket.text),
    )
    ticket.employee = _resolve_person(runtime, ticket, requester)
    ticket.app = _resolve_one(runtime, ticket, "app", ticket.anchors.app_or_device, runtime.graph.find_apps(ticket.anchors.app_or_device))
    devices = runtime.graph.find_devices(ticket.anchors.app_or_device)
    if devices:
        ticket.device = _resolve_one(runtime, ticket, "device", ticket.anchors.app_or_device, devices)
    else:
        ticket.device = runtime.graph.device_for(ticket.employee)
    record_code(
        ticket,
        "match_anchors",
        input_payload=ticket.anchors.__dict__,
        output_payload={
            "employee_id": (ticket.employee or {}).get("id"),
            "app_id": (ticket.app or {}).get("id"),
            "device_id": (ticket.device or {}).get("id"),
        },
        outcome="ok",
    )


def _resolve_person(runtime: Runtime, ticket: Ticket, requester: dict[str, Any]) -> dict[str, Any] | None:
    query = ticket.anchors.person.strip().lower()
    if query in {"", "me", "i", "myself"}:
        return requester or None
    hits = runtime.graph.find_employees(ticket.anchors.person)
    return _resolve_one(runtime, ticket, "person", ticket.anchors.person, hits) or requester or None


def _resolve_one(
    runtime: Runtime,
    ticket: Ticket,
    anchor_type: str,
    query: str,
    hits: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not hits:
        return None
    if len(hits) == 1:
        return hits[0]
    slim = [{"id": row["id"], "name": row.get("name") or row.get("hostname"), "email": row.get("email")} for row in hits]
    payload = runtime.ask(
        ticket,
        "pick_match",
        "pick_match",
        anchor_type=anchor_type,
        query=query,
        candidates=json.dumps(slim),
    )
    chosen = payload.get("id")
    for row in hits:
        if row["id"] == chosen:
            return row
    return hits[0]
