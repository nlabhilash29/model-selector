"""Step 6 — invoke identity, SaaS, or incident sub-agents."""

from __future__ import annotations

from helpdesk.agents import identity, incident, saas
from helpdesk.models import Ticket
from helpdesk.steps.common import Runtime
from helpdesk.tracing import record_code


def invoke_agents(runtime: Runtime, ticket: Ticket) -> None:
    if ticket.kind == "incident" or ticket.playbook_id in {"vpn_failing", "laptop_slow", "wifi_drops", "printer"}:
        incident.diagnose(runtime, ticket)
        return
    if ticket.playbook_id in {"grant_app_access", "license_request"}:
        group = identity.pick_group(runtime, ticket)
        saas.grant(ticket, group)
        record_code(ticket, "saas_grant", input_payload={"group": group}, output_payload=ticket.actions[-1], outcome="ok" if ticket.actions[-1].get("ok") else "error")
        return
    record_code(ticket, "invoke_agents", input_payload={"playbook": ticket.playbook_id}, output_payload={"skipped": True}, outcome="skipped")
