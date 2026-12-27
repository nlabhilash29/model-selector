"""User-chosen ranking. The core has no default priority or limit policy."""

from __future__ import annotations

from typing import Any

PRIORITIES = ("accuracy", "speed", "cost", "custom")
LIMITS = ("accuracy", "cost", "latency")
HARDNESS = ("must_meet", "preferred")
_LIMIT_ALIASES = {
    "hard": "must_meet",
    "must_meet": "must_meet",
    "must-meet": "must_meet",
    "must meet": "must_meet",
    "soft": "preferred",
    "preferred": "preferred",
}

RANKING_HELP = """Choose how this run ranks models. Nothing is selected for you.
- accuracy: among models that meet the hard limits, higher accuracy wins. Cost, then speed, break ties.
- speed: among models that meet the hard limits, the faster reply wins. Accuracy, then cost, break ties.
- cost: among models that meet the hard limits, the lower cost wins. Accuracy, then speed, break ties.
- custom: set order, for example [accuracy, cost, speed], or weights for accuracy, cost, and speed.
Each limit is Must meet or Preferred. Must meet: a model that misses this is ruled out. Preferred: a model that misses this can still be picked; the report flags the miss.
Accuracy and speed targets stay the numbers you set. Cost is the optional production limit per agent run, not a per-step cap. This choice does not change those numbers.
"""


class RankingRequired(ValueError):
    pass


def require_ranking(cfg: dict[str, Any]) -> dict[str, Any]:
    raw = cfg.get("ranking")
    if not raw:
        raise RankingRequired(
            "ranking is required. Set ranking.priority and ranking.limits in the config, "
            "or choose them at the run-plan approval gate. There is no default.\n" + RANKING_HELP
        )
    return normalize_ranking(raw)


def normalize_ranking(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        raw = {"priority": raw}
    if not isinstance(raw, dict):
        raise RankingRequired("ranking must be a mapping with priority and limits")
    priority = str(raw.get("priority") or "").strip().lower()
    if priority not in PRIORITIES:
        raise RankingRequired("ranking.priority must be accuracy, speed, cost, or custom")
    limits = raw.get("limits") or {}
    if not isinstance(limits, dict):
        raise RankingRequired("ranking.limits must say Must meet or Preferred for accuracy, cost, and latency")
    normalized_limits = {}
    for name in LIMITS:
        value = str(limits.get(name) or "").strip().lower()
        mapped = _LIMIT_ALIASES.get(value)
        if mapped not in HARDNESS:
            raise RankingRequired(f"ranking.limits.{name} must be Must meet or Preferred")
        normalized_limits[name] = mapped
    order = [str(item).strip().lower() for item in (raw.get("order") or [])]
    weights = raw.get("weights") or {}
    if priority == "custom" and not order and not weights:
        raise RankingRequired("ranking.priority custom needs order or weights")
    if order and any(item not in {"accuracy", "speed", "cost"} for item in order):
        raise RankingRequired("ranking.order may only contain accuracy, speed, and cost")
    return {
        "priority": priority,
        "order": order or _order_for(priority),
        "weights": {k: float(weights[k]) for k in weights} if weights else {},
        "limits": normalized_limits,
    }


def _order_for(priority: str) -> list[str]:
    if priority == "speed":
        return ["speed", "accuracy", "cost"]
    if priority == "cost":
        return ["cost", "accuracy", "speed"]
    return ["accuracy", "cost", "speed"]


def limit_misses(row: dict[str, Any], *, accuracy: float, max_cost: float = 0.0, max_latency: float) -> list[str]:
    misses = []
    if float(row.get("quality") or 0.0) + 1e-12 < accuracy:
        misses.append("accuracy")
    latency = float(row.get("latency_p95_ms") or row.get("latency_ms") or row.get("latency_p50_ms") or 0.0)
    if max_latency > 0 and latency > max_latency + 1e-9:
        misses.append("latency")
    return misses


def eligible(row: dict[str, Any], policy: dict[str, Any], misses: list[str]) -> bool:
    if row.get("invalid"):
        return False
    limits = policy["limits"]
    return all(limits.get(name) != "must_meet" for name in misses)


def sort_key(row: dict[str, Any], policy: dict[str, Any]) -> tuple:
    weights = policy.get("weights") or {}
    if policy.get("priority") == "custom" and weights:
        score = (
            float(weights.get("accuracy") or 0.0) * float(row.get("quality") or 0.0)
            + float(weights.get("cost") or 0.0) * (1.0 / (1.0 + float(row.get("cost_usd") or 0.0)))
            + float(weights.get("speed") or 0.0) * (1.0 / (1.0 + float(row.get("latency_ms") or row.get("latency_p95_ms") or 0.0)))
        )
        return (-score,)
    parts = []
    for name in policy.get("order") or _order_for(policy.get("priority") or "accuracy"):
        if name == "accuracy":
            parts.append(-float(row.get("quality") or 0.0))
        elif name == "cost":
            parts.append(float(row.get("cost_usd") or 0.0))
        else:
            parts.append(float(row.get("latency_ms") or row.get("latency_p95_ms") or 0.0))
    return tuple(parts)


def flag_text(misses: list[str], policy: dict[str, Any], *, max_latency: float, max_cost: float, accuracy: float) -> str:
    bits = []
    limits = policy["limits"]
    if "latency" in misses and limits.get("latency") == "preferred":
        bits.append(f"slower than the {max_latency:.0f} ms limit")
    if "cost" in misses and limits.get("cost") == "preferred":
        bits.append("over the production cost limit per agent run")
    if "accuracy" in misses and limits.get("accuracy") == "preferred":
        bits.append(f"below the {accuracy:.2f} accuracy target")
    return "; ".join(bits)
