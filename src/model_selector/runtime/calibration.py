"""Step calibration for any app description. Prefer code. Re-ask only when a step changes."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from model_selector.config import dump_yaml, load_yaml
from model_selector.privacy import restrict_file

HANDLINGS = ("code", "decision", "small", "frontier")
_HANDLING_ALIASES = {
    "code": "code",
    "decision": "decision",
    "small": "small",
    "mid": "small",
    "frontier": "frontier",
}


def normalize_handling(name: str | None) -> str:
    return _HANDLING_ALIASES.get(str(name or "").strip().lower(), "code")

_CODE_HINTS = (
    "read ",
    "match ",
    "verify ",
    "look up",
    "lookup",
    "validate ",
    "record ",
    "apply the rule",
    "return the",
)
_DECISION_HINTS = ("pick ", "rank", "decide", "yes/no", "choose", "classify")
_SMALL_HINTS = ("extract", "write", "summar", "draft", "short reply", "plain-language")
_FRONTIER_HINTS = ("combine", "multi-signal", "reason over", "root cause")


def fingerprint(unit_id: str, step: dict[str, Any]) -> str:
    blob = f"{unit_id}|{step.get('id')}|{step.get('text')}|{step.get('version') or ''}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def propose_handling(step: dict[str, Any]) -> dict[str, Any]:
    text = " ".join(
        str(part or "")
        for part in (step.get("id"), step.get("name"), step.get("text"), step.get("prompt_file"), step.get("task_type"))
    ).lower().replace("_", " ").replace("-", " ")
    handling = "code"
    reason = "The step reads or writes structured state with a clear rule, so code is enough."
    cost = 0.0
    declared = str(step.get("task_type") or "").strip().lower().replace("-", "_")
    if declared in {"yes_no", "pick_one", "rank"}:
        return {
            "handling": "decision",
            "reason": "The step is a pick, rank, or yes/no judgment over known options.",
            "estimated_cost_usd": 0.0000165,
        }
    if declared in {"extraction", "summarization", "writing"}:
        return {
            "handling": "small",
            "reason": "The step turns free text into a short structured or written result.",
            "estimated_cost_usd": 0.0004,
        }
    if declared == "diagnosis":
        return {
            "handling": "frontier",
            "reason": "The step combines several inputs and needs broader reasoning.",
            "estimated_cost_usd": 0.012,
        }
    if any(h in text for h in _FRONTIER_HINTS) or any(word in text for word in ("root cause", "diagnose", "diagnosis")):
        handling = "frontier"
        reason = "The step combines several inputs and needs broader reasoning."
        cost = 0.012
    elif any(h in text for h in _DECISION_HINTS) or any(word in text for word in ("classify", "route", "rank", "pick", "policy")):
        handling = "decision"
        reason = "The step is a pick, rank, or yes/no judgment over known options."
        cost = 0.0000165
    elif any(h in text for h in _SMALL_HINTS) or any(word in text for word in ("extract", "summary", "answer", "explain", "reason")):
        handling = "small"
        reason = "The step turns free text into a short structured or written result."
        cost = 0.0004
    elif not any(h in text for h in _CODE_HINTS) and ("if " in text or "whether" in text):
        handling = "decision"
        reason = "The wording needs a judgment, not a compiled rule."
        cost = 0.0000165
    elif step.get("model"):
        handling = "small"
        reason = "The call site already uses a model, and the step looks like a short model judgment."
        cost = 0.0004
    return {"handling": handling, "reason": reason, "estimated_cost_usd": cost}


def units_from_app(description: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Accept pipeline units or a flat step list from any app description."""
    if isinstance(description, list):
        if description and description[0].get("steps"):
            return description
        return [{"id": "app", "title": "app", "type": "app", "version": "1", "steps": description}]
    if description.get("units"):
        return list(description["units"])
    if description.get("groups"):
        units = []
        for group in description["groups"].values():
            units.extend(group)
        return units
    if description.get("steps"):
        return [{
            "id": description.get("id") or "app",
            "title": description.get("title") or "app",
            "type": description.get("type") or "app",
            "version": description.get("version") or "1",
            "steps": list(description["steps"]),
        }]
    return []


def build_calibration(units: list[dict[str, Any]], stored: dict[str, Any] | None = None) -> dict[str, Any]:
    stored = stored or {}
    stored_steps = _stored_index(stored)
    grouped: dict[str, list[dict[str, Any]]] = {}
    pending = 0
    for unit in units:
        ptype = str(unit.get("type") or "other")
        steps_out = []
        for step in unit.get("steps") or []:
            proposal = propose_handling(step)
            if step.get("handling") and step.get("reason"):
                proposal = {
                    **proposal,
                    "handling": normalize_handling(step.get("handling")),
                    "reason": step.get("reason") or proposal["reason"],
                }
            fp = fingerprint(str(unit.get("id")), step)
            prev = stored_steps.get((str(unit.get("id")), str(step.get("id"))))
            unchanged = bool(prev and prev.get("fingerprint") == fp and prev.get("approved"))
            handling = prev.get("handling") if unchanged else proposal["handling"]
            approved = bool(unchanged)
            if not approved:
                pending += 1
            steps_out.append(
                {
                    "id": step.get("id"),
                    "text": step.get("text"),
                    "proposed": proposal["handling"],
                    "handling": handling,
                    "reason": proposal["reason"] if not unchanged else prev.get("reason") or proposal["reason"],
                    "estimated_cost_usd": proposal["estimated_cost_usd"],
                    "fingerprint": fp,
                    "approved": approved,
                    "changed": not unchanged,
                    "approver": prev.get("approver") if unchanged else None,
                    "approved_at": prev.get("approved_at") if unchanged else None,
                }
            )
        grouped.setdefault(ptype, []).append(
            {
                "id": unit.get("id"),
                "title": unit.get("title"),
                "version": unit.get("version"),
                "type": ptype,
                "steps": steps_out,
            }
        )
    return {
        "version": 1,
        "kind": "step-calibration",
        "pending": pending,
        "approved": pending == 0,
        "approver": stored.get("approver"),
        "approved_at": stored.get("approved_at"),
        "groups": grouped,
    }


def approve_calibration(
    calibration: dict[str, Any],
    *,
    approver: str,
    changes: dict[str, str] | None = None,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    changes = changes or {}
    pending = 0
    for _ptype, units in (calibration.get("groups") or {}).items():
        for unit in units:
            for step in unit.get("steps") or []:
                key = f"{unit.get('id')}.{step.get('id')}"
                if key in changes:
                    handling = normalize_handling(changes[key])
                    if handling not in HANDLINGS:
                        raise ValueError(f"{key}: handling must be one of {HANDLINGS}")
                    step["handling"] = handling
                step["approved"] = True
                step["changed"] = False
                step["approver"] = approver
                step["approved_at"] = now
    calibration["pending"] = pending
    calibration["approved"] = True
    calibration["approver"] = approver
    calibration["approved_at"] = now
    return calibration


def unapproved_steps(calibration: dict[str, Any]) -> list[str]:
    missing = []
    for units in (calibration.get("groups") or {}).values():
        for unit in units:
            for step in unit.get("steps") or []:
                if not step.get("approved"):
                    missing.append(f"{unit.get('id')}.{step.get('id')}")
    return missing


def render_calibration(calibration: dict[str, Any]) -> str:
    lines = [
        "Step calibration (approve or change each step before any model run)",
        f"Pending steps: {calibration.get('pending')}",
        "",
    ]
    for ptype, units in (calibration.get("groups") or {}).items():
        lines.append(f"## {ptype}")
        for unit in units:
            lines.append(f"Unit {unit.get('id')} v{unit.get('version')} — {unit.get('title')}")
            for step in unit.get("steps") or []:
                flag = "approved" if step.get("approved") else "NEEDS APPROVAL"
                lines.append(
                    f"  - {step.get('id')}: {step.get('handling')} ({flag}). "
                    f"{step.get('reason')} Cost impact ~${float(step.get('estimated_cost_usd') or 0):.6f}"
                )
        lines.append("")
    lines.append("Approve with --approve-calibration --approver NAME. Change a step in calibration.yaml before approving.")
    lines.append("Calibration is built from the app description supplied at run time.")
    return "\n".join(lines) + "\n"


def load_calibration(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return load_yaml(path)


def write_calibration(path: Path, calibration: dict[str, Any]) -> None:
    dump_yaml(path, calibration)
    restrict_file(path)


def _stored_index(stored: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    index = {}
    for units in (stored.get("groups") or {}).values():
        for unit in units:
            for step in unit.get("steps") or []:
                index[(str(unit.get("id")), str(step.get("id")))] = step
    return index
