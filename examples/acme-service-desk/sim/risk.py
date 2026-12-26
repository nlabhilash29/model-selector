"""Risk tiers R0-R3. Computation is code; scenarios exercise the modifiers."""

from __future__ import annotations

from typing import Any

TIER_ORDER = {"R0": 0, "R1": 1, "R2": 2, "R3": 3}
TIER_NAME = {0: "R0", 1: "R1", 2: "R2", 3: "R3"}


def compute_risk(
    *,
    base: str,
    facts: dict[str, Any],
    unsure: bool = False,
    second_attempt: bool = False,
) -> dict[str, Any]:
    level = TIER_ORDER.get(str(base).upper(), 1)
    reasons = [f"base {TIER_NAME[level]}"]
    bumps = []
    if str(facts.get("employment") or "").lower() == "contractor":
        bumps.append("contractor")
    if facts.get("confidential"):
        bumps.append("confidential data")
    if facts.get("live_system"):
        bumps.append("live system")
    if int(facts.get("affected_count") or 1) > 3:
        bumps.append("many affected")
    if unsure:
        bumps.append("AI unsure")
    if second_attempt:
        bumps.append("second attempt")
    if bumps:
        level = min(3, level + 1)
        reasons.append("+1 for " + ", ".join(bumps))
    return {"tier": TIER_NAME[level], "level": level, "reasons": reasons, "bumps": bumps}


def risk_gate(tier: str, *, confident: bool, first_attempt: bool, human_approved: bool) -> dict[str, Any]:
    """R0-R1 act. R2 acts only on a confident first attempt. R3 waits for a person."""
    name = str(tier).upper()
    if name in {"R0", "R1"}:
        return {"act": True, "wait_for_human": False, "reason": f"{name} may act"}
    if name == "R2":
        if confident and first_attempt:
            return {"act": True, "wait_for_human": False, "reason": "R2 confident first attempt"}
        return {"act": False, "wait_for_human": True, "reason": "R2 needs a confident first attempt"}
    if human_approved:
        return {"act": True, "wait_for_human": False, "reason": "R3 approved by a person"}
    return {"act": False, "wait_for_human": True, "reason": "R3 waits for a person"}
