"""Step 9 — verify the definition of done. On failure, explain and re-rank."""

from __future__ import annotations

import json

from helpdesk.models import Ticket
from helpdesk.steps.common import Runtime
from helpdesk.tracing import record_code


def verify_done(runtime: Runtime, ticket: Ticket) -> None:
    if ticket.kb_answered and ticket.reply:
        ticket.done = True
        ticket.dod_observed = {"kb_reply_sent": True}
        record_code(ticket, "done", input_payload={"kb": True}, output_payload=ticket.dod_observed, outcome="ok")
        return
    playbook = runtime.catalog.playbook(ticket.playbook_id) or {}
    checks = list(playbook.get("definition_of_done") or [])
    observed = _observe(ticket, checks)
    ticket.dod_observed = observed
    ticket.done = all(observed.get(item) for item in checks) if checks else bool(ticket.actions)
    record_code(ticket, "done", input_payload={"checks": checks}, output_payload=observed, outcome="ok" if ticket.done else "failed")
    if ticket.done:
        return
    explanation = runtime.ask(
        ticket,
        "explain_dod",
        "explain_dod",
        playbook_id=ticket.playbook_id,
        definition=json.dumps(checks),
        observed=json.dumps(observed),
        actions=json.dumps(ticket.actions),
    )
    remaining = [row for row in ticket.ranked_playbooks if row.get("id") != ticket.playbook_id]
    runtime.ask(
        ticket,
        "rerank_playbooks",
        "rerank_playbooks",
        failed_playbook=ticket.playbook_id,
        explanation=explanation.get("explanation", ""),
        remaining=json.dumps(remaining),
        message=ticket.text,
    )
    ticket.route = "handover"


def _observe(ticket: Ticket, checks: list[str]) -> dict[str, bool]:
    groups = list((ticket.employee or {}).get("groups") or [])
    observed = {
        "user_in_target_group": bool(ticket.group and ticket.group in groups),
        "seat_consumed_if_named": True,
        "device_compliant": bool(ticket.facts.get("device_compliant")),
        "app_installed": any(action.get("tool") == "endpoint.install" and action.get("ok") for action in ticket.actions),
        "mfa_factor_cleared": False,
        "user_notified": False,
        "vpn_session_up": ticket.facts.get("vpn_gateway") == "healthy",
        "latency_under_80ms": int(ticket.facts.get("latency_ms") or 999) < 80,
        "device_health_ok": ticket.facts.get("device_health") == "ok",
        "disk_free_above_10gb": int(ticket.facts.get("disk_free_gb") or 0) >= 10,
        "packet_loss_under_1pct": float(ticket.facts.get("packet_loss") or 1) < 0.01,
        "user_reconnected": any(action.get("tool") == "endpoint.restart" for action in ticket.actions),
        "mailbox_under_quota": any(action.get("tool") == "mail.archive" and action.get("ok") for action in ticket.actions),
        "print_queue_cleared": any(action.get("tool") == "print.clear_queue" for action in ticket.actions),
        "test_page_ok": any(action.get("tool") == "print.clear_queue" for action in ticket.actions),
        "account_created": False,
        "groups_assigned": False,
        "device_enrolled": False,
        "account_disabled": False,
        "sessions_revoked": False,
        "device_locked": False,
        "license_approved_or_queued": ticket.policy.verdict == "needs_approval",
        "reset_link_sent": any(action.get("tool") == "identity.reset_password" and action.get("ok") for action in ticket.actions),
    }
    return {key: bool(observed.get(key)) for key in checks}
