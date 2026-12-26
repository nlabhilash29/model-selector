"""SaaS sub-agent. Adds the user to the chosen group."""

from __future__ import annotations

from typing import Any

from helpdesk.models import Ticket
from helpdesk.tools import add_user_to_group


def grant(ticket: Ticket, group: str) -> dict[str, Any]:
    result = add_user_to_group(ticket, group)
    ticket.actions.append(result)
    if not result.get("ok"):
        ticket.errors.append(result)
    return result
