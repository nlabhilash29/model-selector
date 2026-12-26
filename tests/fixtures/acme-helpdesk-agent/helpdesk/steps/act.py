"""Step 8 — fixed mock actions for installs and incident remediation."""

from __future__ import annotations

from helpdesk.models import Ticket
from helpdesk.steps.common import Runtime
from helpdesk.tools import (
    archive_mailbox,
    clear_cache,
    clear_print_queue,
    install_app,
    reroute_vpn,
    restart_service,
    send_reset_link,
)
from helpdesk.tracing import record_code


def act(runtime: Runtime, ticket: Ticket) -> None:
    if ticket.kb_answered:
        record_code(ticket, "act", input_payload={"kb": True}, output_payload={"skipped": True}, outcome="skipped")
        return
    playbook = ticket.playbook_id
    result = None
    if playbook == "install_app":
        result = install_app(ticket, ticket.anchors.app_or_device or "requested-app")
    elif playbook == "vpn_failing":
        remediation = ticket.diagnosis.get("remediation") or "reroute"
        result = reroute_vpn(ticket) if remediation == "reroute" else restart_service(ticket, "vpn")
    elif playbook == "laptop_slow":
        result = clear_cache(ticket)
        restart_service(ticket, "laptop")
    elif playbook == "wifi_drops":
        result = restart_service(ticket, "wifi")
    elif playbook == "printer":
        result = clear_print_queue(ticket)
    elif playbook == "password_reset":
        result = send_reset_link(ticket)
    elif playbook == "mailbox_full":
        result = archive_mailbox(ticket)
    elif playbook == "grant_app_access":
        result = {"ok": True, "tool": "noop", "reason": "access already granted in step 6"}
    if result is None:
        result = {"ok": True, "tool": "noop", "playbook": playbook}
    ticket.actions.append(result)
    if not result.get("ok"):
        ticket.errors.append(result)
    record_code(ticket, "act", input_payload={"playbook": playbook}, output_payload=result, outcome="ok" if result.get("ok") else "error")
