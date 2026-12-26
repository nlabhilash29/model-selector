"""Step 7 — map known error codes, then use models for messy or unknown errors."""

from __future__ import annotations

import json

from helpdesk.models import Ticket
from helpdesk.steps.common import Runtime
from helpdesk.tracing import record_code


def handle_errors(runtime: Runtime, ticket: Ticket) -> None:
    if not ticket.errors:
        record_code(ticket, "errors", input_payload={}, output_payload={"errors": 0}, outcome="skipped")
        return
    catalog = runtime.catalog.errors
    codes = catalog.get("codes") or {}
    remaining = []
    for error in ticket.errors:
        code = str(error.get("code") or "")
        if code in codes:
            mapped = {"code": code, **codes[code], "source": "catalog"}
            record_code(ticket, "map_error_code", input_payload=error, output_payload=mapped, outcome=mapped["category"])
            error["mapped"] = mapped
            continue
        remaining.append(error)
    for error in remaining:
        text = str(error.get("message") or error)
        matched = runtime.ask(
            ticket,
            "match_error",
            "match_error",
            categories=json.dumps(catalog.get("categories") or []),
            codes=json.dumps(list(codes)),
            error_text=text,
        )
        if matched.get("category") and matched.get("category") != "unknown" and float(matched.get("confidence") or 0) >= 0.6:
            error["mapped"] = matched
            continue
        diagnosis = runtime.ask(
            ticket,
            "diagnose_error",
            "diagnose_error",
            error_text=text,
            failed_step="invoke_or_act",
            ticket=json.dumps({"id": ticket.id, "playbook": ticket.playbook_id}),
        )
        error["diagnosis"] = diagnosis
        if diagnosis.get("action") == "handover":
            ticket.route = "handover"
