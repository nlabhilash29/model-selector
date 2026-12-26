"""Parse stub Slack and Teams webhook payloads into a help-desk message."""

from __future__ import annotations

from typing import Any


def parse_slack(payload: dict[str, Any]) -> tuple[str, str]:
    event = payload.get("event") or payload
    text = str(event.get("text") or "").strip()
    employee_id = str(payload.get("employee_id") or "emp-1001")
    if not text:
        raise ValueError("Slack payload has no message text")
    return text, employee_id


def parse_teams(payload: dict[str, Any]) -> tuple[str, str]:
    text = str(payload.get("text") or "").strip()
    employee_id = str(payload.get("employee_id") or "emp-1001")
    if not text:
        raise ValueError("Teams payload has no message text")
    return text, employee_id
