"""Deterministic mock agents and tools. Signals and errors come from the scenario."""

from __future__ import annotations

from typing import Any

KNOWN_CODES = {
    "ETIMEDOUT": "timeout",
    "ECONNRESET": "timeout",
    "403": "permission",
    "FORBIDDEN": "permission",
    "404": "not_found",
    "NOT_FOUND": "not_found",
    "409": "conflict",
    "CONFLICT": "conflict",
    "429": "quota",
    "QUOTA": "quota",
    "FAILED_DEPENDENCY": "dependency",
}


def scenario_fixture(agents: dict[str, Any], scenario_id: str) -> dict[str, Any]:
    rows = agents.get("scenarios") or agents
    if isinstance(rows, dict):
        return dict(rows.get(scenario_id) or {})
    return {}


def collect_signals(fixture: dict[str, Any]) -> dict[str, Any]:
    signals = dict(fixture.get("signals") or {})
    return {
        "app_health": signals.get("app_health") or "ok",
        "device_health": signals.get("device_health") or "ok",
        "device_cpu": signals.get("device_cpu", 20),
        "disk_cache": signals.get("disk_cache") or "ok",
        "network_latency_ms": signals.get("network_latency_ms", 20),
        "packet_loss": bool(signals.get("packet_loss")),
        "wifi": signals.get("wifi") or "ok",
    }


def invoke_action(fixture: dict[str, Any], action: str) -> dict[str, Any]:
    errors = list(fixture.get("errors") or [])
    for err in errors:
        if err.get("on") in {None, action, "*"}:
            return {
                "ok": False,
                "action": action,
                "code": err.get("code"),
                "message": err.get("message") or "",
                "kind": err.get("kind") or ("known" if err.get("code") in KNOWN_CODES else "messy"),
            }
    result = dict((fixture.get("actions") or {}).get(action) or {"ok": True})
    result.setdefault("ok", True)
    result["action"] = action
    return result


def map_known_code(code: str | None) -> str | None:
    if not code:
        return None
    return KNOWN_CODES.get(str(code).upper()) or KNOWN_CODES.get(str(code))


def check_dod(fixture: dict[str, Any], playbook_id: str, attempt: int) -> dict[str, Any]:
    dod = dict(fixture.get("dod") or {})
    key = f"{playbook_id}:{attempt}"
    if key in dod:
        row = dod[key]
    elif str(attempt) in dod:
        row = dod[str(attempt)]
    else:
        row = dod.get("default") or {"met": True, "checks": {"verified": True}}
    if isinstance(row, bool):
        return {"met": row, "checks": {"verified": row}}
    return {"met": bool(row.get("met")), "checks": dict(row.get("checks") or {}), "reason": row.get("reason")}
