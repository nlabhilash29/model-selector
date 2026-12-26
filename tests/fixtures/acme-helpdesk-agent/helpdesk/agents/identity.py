"""Identity sub-agent. Picks the directory group with a model call."""

from __future__ import annotations

import json

from helpdesk.models import Ticket
from helpdesk.steps.common import Runtime


def pick_group(runtime: Runtime, ticket: Ticket) -> str:
    app = ticket.app or {}
    groups = app.get("groups") or {}
    payload = runtime.ask(
        ticket,
        "pick_group",
        "pick_group",
        employee=json.dumps({"id": (ticket.employee or {}).get("id"), "role": (ticket.employee or {}).get("role")}),
        app=json.dumps({"id": app.get("id"), "name": app.get("name")}),
        access_level=ticket.anchors.access_level or "user",
        groups=json.dumps(groups),
    )
    group = str(payload.get("group") or "")
    if group not in groups.values():
        # Fall back to the mapped group if the model returns a label rather than a group id.
        group = groups.get(ticket.anchors.access_level) or groups.get("user") or groups.get("member") or next(iter(groups.values()), "")
    ticket.group = group
    return group
