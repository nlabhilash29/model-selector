"""Mock tool calls for identity, SaaS, endpoint, and network actions."""

from __future__ import annotations

from typing import Any

from helpdesk.models import Ticket


def add_user_to_group(ticket: Ticket, group: str) -> dict[str, Any]:
    employee = ticket.employee or {}
    groups = list(employee.get("groups") or [])
    if group in groups:
        return {"ok": True, "tool": "directory.add_group", "group": group, "already_member": True}
    if ticket.facts.get("seats_available") == 0 and (ticket.app or {}).get("license") == "named":
        return {"ok": False, "tool": "saas.add_user", "code": "SEAT_EXHAUSTED", "message": "no seats left on named license"}
    groups.append(group)
    employee["groups"] = groups
    if (ticket.app or {}).get("license") == "named":
        ticket.facts["seats_available"] = max(0, int(ticket.facts.get("seats_available") or 0) - 1)
    return {"ok": True, "tool": "saas.add_user", "group": group, "user": employee.get("email")}


def install_app(ticket: Ticket, app_name: str) -> dict[str, Any]:
    if not ticket.facts.get("device_compliant"):
        return {
            "ok": False,
            "tool": "endpoint.install",
            "code": "DEVICE_NONCOMPLIANT",
            "message": "device failed compliance check",
        }
    return {"ok": True, "tool": "endpoint.install", "app": app_name, "device": ticket.facts.get("device_id")}


def clear_cache(ticket: Ticket) -> dict[str, Any]:
    return {"ok": True, "tool": "endpoint.clear_cache", "device": ticket.facts.get("device_id")}


def reroute_vpn(ticket: Ticket) -> dict[str, Any]:
    ticket.facts["vpn_gateway"] = "healthy"
    ticket.facts["latency_ms"] = min(int(ticket.facts.get("latency_ms") or 40), 35)
    return {"ok": True, "tool": "network.reroute", "site": ticket.facts.get("network_site")}


def restart_service(ticket: Ticket, service: str) -> dict[str, Any]:
    if service == "wifi":
        ticket.facts["packet_loss"] = 0.0
    if service == "laptop":
        ticket.facts["device_health"] = "ok"
        ticket.facts["disk_free_gb"] = max(int(ticket.facts.get("disk_free_gb") or 0), 20)
    return {"ok": True, "tool": "endpoint.restart", "service": service}


def send_reset_link(ticket: Ticket) -> dict[str, Any]:
    email = (ticket.employee or {}).get("email")
    return {"ok": True, "tool": "identity.reset_password", "email": email}


def archive_mailbox(ticket: Ticket) -> dict[str, Any]:
    return {"ok": True, "tool": "mail.archive", "mailbox": (ticket.employee or {}).get("email")}


def clear_print_queue(ticket: Ticket) -> dict[str, Any]:
    return {"ok": True, "tool": "print.clear_queue", "site": ticket.facts.get("network_site")}
