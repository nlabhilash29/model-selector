"""Plain lookups used by step 4. No model calls."""

from __future__ import annotations

from typing import Any

from helpdesk.graph import ContextGraph
from helpdesk.models import Ticket


def collect(graph: ContextGraph, ticket: Ticket) -> dict[str, Any]:
    employee = ticket.employee
    device = ticket.device or graph.device_for(employee)
    app = ticket.app
    network = graph.network_for(employee)
    seats = graph.seats_available(app)
    return {
        "employee_id": (employee or {}).get("id"),
        "role": (employee or {}).get("role"),
        "department": (employee or {}).get("department"),
        "manager_id": (employee or {}).get("manager_id"),
        "groups": list((employee or {}).get("groups") or []),
        "device_id": (device or {}).get("id"),
        "device_compliant": (device or {}).get("compliant"),
        "device_health": (device or {}).get("health"),
        "disk_free_gb": (device or {}).get("disk_free_gb"),
        "app_id": (app or {}).get("id"),
        "seats_available": seats,
        "network_site": network.get("site"),
        "latency_ms": network.get("latency_ms"),
        "packet_loss": network.get("packet_loss"),
        "vpn_gateway": network.get("vpn_gateway"),
    }
