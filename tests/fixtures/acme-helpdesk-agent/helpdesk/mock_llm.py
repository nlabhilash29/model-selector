"""Canned model responses for MOCK_LLM=1. Keyword routing keeps the offline path realistic."""

from __future__ import annotations

import json
import re
from typing import Any


def mock_complete(step: str, prompt: str) -> str:
    handler = _HANDLERS.get(step)
    if handler is None:
        return json.dumps({"error": f"no mock for {step}"})
    return json.dumps(handler(prompt.lower(), prompt))


def _message(prompt: str) -> str:
    marker = "message:"
    lower = prompt.lower()
    idx = lower.rfind(marker)
    if idx == -1:
        return lower
    rest = lower[idx + len(marker) :].lstrip()
    stop_labels = (
        "\nplaybook:",
        "\nplaybooks:",
        "\narticles:",
        "\nclassification:",
        "\nanchors:",
        "\ntop playbook:",
        "\nknowledge answered:",
        "\nfacts:",
        "\nticket:",
        "\ncandidates:",
        "\nremaining:",
    )
    cut = len(rest)
    for label in stop_labels:
        pos = rest.find(label)
        if pos != -1:
            cut = min(cut, pos)
    return_json = rest.find("\nreturn json only:")
    if return_json != -1:
        cut = min(cut, return_json)
    return rest[:cut].strip()


def _classify(lower: str, prompt: str) -> dict[str, Any]:
    text = _message(prompt)
    incident_words = ("vpn", "wifi", "wi-fi", "slow", "printer", "dropping", "drops", "freeze", "broken", "down")
    kind = "incident" if any(word in text for word in incident_words) else "service_request"
    return {"kind": kind, "confidence": 0.91, "rationale": f"keyword classify as {kind}"}


def _extract(lower: str, prompt: str) -> dict[str, Any]:
    text = _message(prompt)
    person = "me"
    for name in ("alex rivera", "alex okonkwo", "alex", "priya", "riley", "maya", "jordan"):
        if name in text:
            person = name
            break
    app = ""
    for candidate in ("figma", "github", "salesforce", "slack", "okta", "vpn", "zoom", "netsuite", "notion", "laptop", "printer", "mailbox", "wifi", "wi-fi"):
        if candidate in text:
            app = "Wi-Fi" if candidate in {"wifi", "wi-fi"} else candidate
            break
    access = ""
    if "admin" in text:
        access = "admin"
    elif "editor" in text:
        access = "editor"
    elif "viewer" in text:
        access = "viewer"
    elif any(word in text for word in ("access", "seat", "license")):
        access = "user"
    intent = "diagnose"
    if any(word in text for word in ("access", "admin", "permission")):
        intent = "grant_access"
    elif "install" in text:
        intent = "install"
    elif "password" in text:
        intent = "reset"
    elif "mfa" in text or "2fa" in text:
        intent = "reset"
    elif "license" in text or "seat" in text:
        intent = "request_license"
    elif "offboard" in text or "leaving" in text:
        intent = "offboard"
    elif "new joiner" in text or "new hire" in text:
        intent = "onboard"
    return {
        "person": person,
        "app_or_device": app,
        "access_level": access,
        "intent": intent,
        "goal": text[:120],
    }


def _pick_match(lower: str, prompt: str) -> dict[str, Any]:
    ids = re.findall(r'"id":\s*"([^"]+)"', prompt)
    if "sales" in lower or "rivera" in lower:
        for item in ids:
            if item == "emp-1005":
                return {"id": item, "reason": "Sales context points to Alex Rivera"}
    if "finance" in lower or "okonkwo" in lower:
        for item in ids:
            if item == "emp-1006":
                return {"id": item, "reason": "Finance context points to Alex Okonkwo"}
    chosen = ids[0] if ids else ""
    return {"id": chosen, "reason": "first candidate"}


def _rank(lower: str, prompt: str) -> dict[str, Any]:
    text = _message(prompt) or lower
    order = [
        ("password_reset", ("password", "locked out", "forgot")),
        ("reset_mfa", ("mfa", "2fa", "authenticator")),
        ("grant_app_access", ("access", "admin", "permission", "figma", "github")),
        ("install_app", ("install",)),
        ("license_request", ("license", "no seats")),
        ("vpn_failing", ("vpn",)),
        ("laptop_slow", ("slow", "laptop", "disk")),
        ("wifi_drops", ("wifi", "wi-fi")),
        ("mailbox_full", ("mailbox", "inbox")),
        ("printer", ("printer", "print")),
        ("new_joiner_setup", ("new joiner", "new hire", "onboarding")),
        ("offboarding", ("offboard", "leaving", "last day")),
    ]
    ranked = []
    for playbook_id, words in order:
        if any(word in text for word in words):
            ranked.append({"id": playbook_id, "score": 0.93, "why": "keyword match"})
    if len(ranked) == 1:
        ranked.append({"id": "install_app" if ranked[0]["id"] != "install_app" else "reset_mfa", "score": 0.41, "why": "next candidate"})
    if not ranked:
        ranked.append({"id": "grant_app_access", "score": 0.4, "why": "fallback"})
    if len(ranked) == 1:
        ranked.append({"id": "install_app", "score": 0.35, "why": "next candidate"})
    return {"ranked": ranked}


def _knowledge(lower: str, prompt: str) -> dict[str, Any]:
    text = _message(prompt) or lower
    if "password" in text and "mfa" not in text:
        return {
            "answered": True,
            "article_id": "kb-password-self",
            "reply": "Reset your password at https://id.acme.example/reset with your work email. The link expires in 30 minutes.",
        }
    if "mailbox" in text or "inbox full" in text:
        return {
            "answered": True,
            "article_id": "kb-mailbox-archive",
            "reply": "Archive mail older than 12 months from Outlook Mailbox Cleanup. The quota is 50 GB.",
        }
    return {"answered": False, "article_id": "", "reply": ""}


def _decide(lower: str, prompt: str) -> dict[str, Any]:
    text = _message(prompt) or lower
    first = text.strip().splitlines()[0].strip() if text.strip() else ""
    if "something is wrong" in text or first in {"help", "hi", "hello"}:
        return {"decision": "clarify", "reason": "The message does not say which app or device is involved."}
    if "kb_answered: true" in lower or "knowledge answered: true" in lower:
        return {"decision": "run", "reason": "A knowledge article answers this; send the article and close."}
    return {"decision": "run", "reason": "Anchors and a playbook are enough to proceed."}


def _fuzzy(lower: str, prompt: str) -> dict[str, Any]:
    ticket_blob = lower
    marker = "ticket:"
    idx = lower.find(marker)
    if idx != -1:
        ticket_blob = lower[idx:]
        hints = ticket_blob.find("\nhints:")
        if hints != -1:
            ticket_blob = ticket_blob[:hints]
    if "contractor" in ticket_blob and ("salesforce" in ticket_blob or "production" in ticket_blob or "netsuite" in ticket_blob):
        return {"verdict": "needs_approval", "risk": "R2", "reason": "Contractor access to a business system needs manager approval."}
    if "on behalf" in ticket_blob:
        return {"verdict": "needs_approval", "risk": "R2", "reason": "Access requested for someone else needs the subject's manager."}
    return {"verdict": "yes", "risk": "R1", "reason": "No elevated risk found in the remaining facts."}


def _policy_reason(lower: str, prompt: str) -> dict[str, Any]:
    match = re.search(r"rule reason:\s*(.+)", prompt, re.IGNORECASE)
    reason = match.group(1).strip() if match else "Policy reviewed."
    return {"reason": reason.splitlines()[0]}


def _pick_group(lower: str, prompt: str) -> dict[str, Any]:
    groups = re.findall(r'"?(figma|github|salesforce|slack|okta|vpn|zoom|netsuite|notion)-[a-z]+"?', lower)
    # Prefer admin group only when admin was requested.
    named = re.findall(r"[a-z]+-(?:admins|editors|viewers|users|members|all)", lower)
    access = ""
    marker = "access level:"
    idx = lower.find(marker)
    if idx != -1:
        access = lower[idx + len(marker) :].splitlines()[0].strip()
    if access == "admin":
        admin = next((g for g in named if g.endswith("admins")), None)
        if admin:
            return {"group": admin, "reason": "Admin requested; selected the admin group."}
    if access == "editor":
        editor = next((g for g in named if g.endswith("editors")), None)
        if editor:
            return {"group": editor, "reason": "Editor requested; selected the editor group."}
    if access == "viewer":
        viewer = next((g for g in named if g.endswith("viewers")), None)
        if viewer:
            return {"group": viewer, "reason": "Viewer requested; selected the viewer group."}
    preferred = next((g for g in named if not g.endswith("admins")), None) or (named[0] if named else "")
    return {"group": preferred, "reason": "Least privilege group that grants the requested access."}


def _root_cause(lower: str, prompt: str) -> dict[str, Any]:
    if "vpn" in lower:
        return {
            "cause": "Home path is landing on a degraded VPN gateway.",
            "confidence": 0.82,
            "remediation": "reroute",
            "evidence": ["vpn_gateway degraded or remote latency high"],
        }
    if "wifi" in lower or "wi-fi" in lower:
        return {
            "cause": "Office Wi-Fi packet loss.",
            "confidence": 0.77,
            "remediation": "restart",
            "evidence": ["packet_loss above baseline"],
        }
    if "slow" in lower or "laptop" in lower:
        return {
            "cause": "Low disk space and a degraded device health check.",
            "confidence": 0.8,
            "remediation": "clear_cache",
            "evidence": ["disk_free_gb low or health degraded"],
        }
    if "printer" in lower:
        return {
            "cause": "Stuck print queue on the floor printer.",
            "confidence": 0.74,
            "remediation": "restart",
            "evidence": ["printer playbook"],
        }
    return {"cause": "Unknown incident", "confidence": 0.4, "remediation": "handover", "evidence": []}


def _match_error(lower: str, prompt: str) -> dict[str, Any]:
    if "seat" in lower:
        return {"category": "capacity", "code": "SEAT_EXHAUSTED", "confidence": 0.88}
    if "timeout" in lower or "timed out" in lower:
        return {"category": "transient", "code": "UPSTREAM_TIMEOUT", "confidence": 0.8}
    if "complian" in lower:
        return {"category": "endpoint", "code": "DEVICE_NONCOMPLIANT", "confidence": 0.9}
    return {"category": "unknown", "code": "", "confidence": 0.3}


def _diagnose(lower: str, prompt: str) -> dict[str, Any]:
    return {"diagnosis": "Vendor returned an uncatalogued error.", "action": "handover", "confidence": 0.55}


def _explain(lower: str, prompt: str) -> dict[str, Any]:
    return {"explanation": "The playbook finished without meeting every definition-of-done check.", "missing": ["definition_of_done"]}


def _rerank(lower: str, prompt: str) -> dict[str, Any]:
    ids = re.findall(r'"id":\s*"([^"]+)"', prompt)
    ranked = [{"id": item, "score": 0.5, "why": "remaining candidate"} for item in ids[:3]]
    return {"ranked": ranked}


def _evidence(lower: str, prompt: str) -> dict[str, Any]:
    return {"supported": True, "gaps": []}


def _handover(lower: str, prompt: str) -> dict[str, Any]:
    return {
        "summary": "Help desk could not close this ticket automatically. Please review the anchors, policy decision, and actions already tried.",
        "queue": "identity",
        "priority": "normal",
    }


_HANDLERS = {
    "classify": _classify,
    "extract_anchors": _extract,
    "pick_match": _pick_match,
    "rank_playbooks": _rank,
    "knowledge_answer": _knowledge,
    "decide_route": _decide,
    "fuzzy_policy": _fuzzy,
    "policy_reason": _policy_reason,
    "pick_group": _pick_group,
    "root_cause": _root_cause,
    "match_error": _match_error,
    "diagnose_error": _diagnose,
    "explain_dod": _explain,
    "rerank_playbooks": _rerank,
    "check_evidence": _evidence,
    "handover_summary": _handover,
}
