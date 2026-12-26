"""Model-evaluated runtime decisions, tiers, default candidates, and targets."""

from __future__ import annotations

from typing import Any

from model_selector.models import TaskSpec

# Illustrative Acme service desk labels map onto the tool's general classes.
TIER_CLASS = {"decision": "decision", "slm": "small", "llm": "frontier"}

DECISIONS: list[dict[str, Any]] = [
    {
        "id": "request-classify",
        "step": 1,
        "name": "Request: service request vs incident",
        "tier": "decision",
        "task_type": "pick_one",
        "choices": ["Service Request", "Incident"],
        "quality_bar": 0.90,
        "latency_budget_ms": 400,
        "fallback": "openai/gpt-4o-mini",
        "question": "Is this a Service Request or an Incident?",
    },
    {
        "id": "intent-extract",
        "step": 2,
        "name": "Extract intent and goal",
        "tier": "slm",
        "task_type": "extraction",
        "fields": ["intent", "goal"],
        "quality_bar": 0.80,
        "latency_budget_ms": 800,
        "fallback": "anthropic/claude-sonnet-4.6",
        "question": "Extract intent and goal from the free-text request.",
    },
    {
        "id": "anchor-extract",
        "step": 2,
        "name": "Extract anchors",
        "tier": "slm",
        "task_type": "extraction",
        "fields": ["person", "app", "device", "group"],
        "quality_bar": 0.80,
        "latency_budget_ms": 800,
        "fallback": "anthropic/claude-sonnet-4.6",
        "question": "Extract person, app, device, and group nouns from the free text.",
    },
    {
        "id": "anchor-object",
        "step": 2,
        "name": "Pick context-graph object",
        "tier": "decision",
        "task_type": "pick_one",
        "quality_bar": 0.85,
        "latency_budget_ms": 400,
        "fallback": "openai/gpt-4o-mini",
        "question": "Which context-graph object does this anchor refer to?",
    },
    {
        "id": "anchor-intent",
        "step": 2,
        "name": "Pick intent when several match",
        "tier": "decision",
        "task_type": "pick_one",
        "choices": ["request_access", "request_licence", "install_software", "report_incident", "how_to", "joiner", "other"],
        "quality_bar": 0.85,
        "latency_budget_ms": 400,
        "fallback": "openai/gpt-4o-mini",
        "question": "Which intent is this request?",
    },
    {
        "id": "knowledge-enough",
        "step": 3,
        "name": "Knowledge enough?",
        "tier": "decision",
        "task_type": "pick_one",
        "choices": ["answer_from_knowledge", "run_playbook"],
        "quality_bar": 0.85,
        "latency_budget_ms": 400,
        "fallback": "openai/gpt-4o-mini",
        "question": "Can Knowledge answer this how-to or known issue, or must a playbook run?",
    },
    {
        "id": "knowledge-answer",
        "step": 3,
        "name": "Knowledge answer quality",
        "tier": "slm",
        "task_type": "writing",
        "quality_bar": 0.75,
        "latency_budget_ms": 1200,
        "fallback": "anthropic/claude-sonnet-4.6",
        "question": "Answer the how-to or known issue from the Knowledge article.",
    },
    {
        "id": "playbook-rank",
        "step": 3,
        "name": "Rank playbooks from the library",
        "tier": "decision",
        "task_type": "rank",
        "quality_bar": 0.80,
        "latency_budget_ms": 600,
        "fallback": "openai/gpt-4o-mini",
        "question": "Rank every playbook in the library by fit. Work Context precedent is included.",
    },
    {
        "id": "playbook-action",
        "step": 3,
        "name": "Run, clarify, or hand over",
        "tier": "decision",
        "task_type": "pick_one",
        "choices": ["run", "clarify", "hand_over"],
        "quality_bar": 0.85,
        "latency_budget_ms": 400,
        "fallback": "openai/gpt-4o-mini",
        "question": "Should the runtime run the top playbook, ask a clarifying question, or hand over?",
    },
    {
        "id": "policy-fuzzy",
        "step": 5,
        "name": "Fuzzy policy check",
        "tier": "decision",
        "task_type": "pick_one",
        "choices": ["allow", "needs_approval", "limit", "block", "answer"],
        "quality_bar": 0.90,
        "latency_budget_ms": 400,
        "fallback": "openai/gpt-4o-mini",
        "question": "What is the rule outcome: allow, needs approval, limit, block, or answer?",
    },
    {
        "id": "rule-why",
        "step": 5,
        "name": "Plain-language rule why",
        "tier": "slm",
        "task_type": "writing",
        "quality_bar": 0.70,
        "latency_budget_ms": 1000,
        "fallback": "anthropic/claude-sonnet-4.6",
        "question": "Write the plain-language why for the rule that fired.",
    },
    {
        "id": "access-group",
        "step": 6,
        "name": "Which group grants access",
        "tier": "decision",
        "task_type": "pick_one",
        "quality_bar": 0.85,
        "latency_budget_ms": 400,
        "fallback": "openai/gpt-4o-mini",
        "question": "Which group or role grants the requested access?",
    },
    {
        "id": "root-cause",
        "step": 6,
        "name": "Incident root cause",
        "tier": "llm",
        "task_type": "diagnosis",
        "quality_bar": 0.85,
        "latency_budget_ms": 2500,
        "fallback": "openai/gpt-4.1",
        "handover_to_human": True,
        "question": "Combine app health, device health, and network latency and name the root cause.",
    },
    {
        "id": "error-category",
        "step": 7,
        "name": "Match messy error to a known category",
        "tier": "decision",
        "task_type": "pick_one",
        "choices": ["timeout", "permission", "not_found", "conflict", "quota", "dependency", "unknown"],
        "quality_bar": 0.85,
        "latency_budget_ms": 400,
        "fallback": "openai/gpt-4o-mini",
        "question": "Which known failure category is this messy error message?",
    },
    {
        "id": "unknown-error",
        "step": 7,
        "name": "Diagnose unknown error",
        "tier": "slm",
        "task_type": "diagnosis",
        "quality_bar": 0.75,
        "latency_budget_ms": 1200,
        "fallback": "anthropic/claude-sonnet-4.6",
        "question": "Diagnose this unknown error. An LLM is the backup.",
    },
    {
        "id": "dod-diagnose",
        "step": 9,
        "name": "Diagnose unmet Definition of Done",
        "tier": "slm",
        "task_type": "diagnosis",
        "quality_bar": 0.75,
        "latency_budget_ms": 1200,
        "fallback": "anthropic/claude-sonnet-4.6",
        "question": "The Definition of Done is not met. Diagnose why.",
    },
    {
        "id": "playbook-rerank",
        "step": 9,
        "name": "Re-rank remaining playbooks",
        "tier": "decision",
        "task_type": "rank",
        "quality_bar": 0.80,
        "latency_budget_ms": 600,
        "fallback": "openai/gpt-4o-mini",
        "question": "Re-rank the remaining playbooks given the diagnosis and Work Context.",
    },
    {
        "id": "handover-evidence",
        "step": 10,
        "name": "Is the diagnosis backed by evidence?",
        "tier": "decision",
        "task_type": "yes_no",
        "quality_bar": 0.85,
        "latency_budget_ms": 400,
        "fallback": "openai/gpt-4o-mini",
        "question": "Is the diagnosis backed by the collected evidence?",
    },
    {
        "id": "handover-summary",
        "step": 10,
        "name": "Handover summary",
        "tier": "slm",
        "task_type": "summarization",
        "quality_bar": 0.70,
        "latency_budget_ms": 1200,
        "fallback": "anthropic/claude-sonnet-4.6",
        "handover_to_human": True,
        "question": "Write the handover summary for the human owner.",
    },
]


def decision_by_id(task_id: str) -> dict[str, Any]:
    for row in DECISIONS:
        if row["id"] == task_id:
            return row
    raise KeyError(task_id)


def runtime_tasks() -> list[TaskSpec]:
    tasks = []
    for row in DECISIONS:
        klass = TIER_CLASS[row["tier"]]
        tasks.append(
            TaskSpec(
                id=row["id"],
                name=row["name"],
                task_type=row["task_type"],
                description=row["question"],
                question=row["question"],
                choices=list(row.get("choices") or []),
                fields=list(row.get("fields") or []),
                quality_bar=float(row["quality_bar"]),
                fallback=str(row["fallback"]),
                handover_to_human=bool(row.get("handover_to_human")),
                suggested_tiers=[klass, "mid", "frontier"] if klass != "frontier" else ["mid", "frontier"],
                volume="high" if row["tier"] != "llm" else "low",
                latency_budget_ms=row.get("latency_budget_ms"),
                cost_sensitivity="high" if row["tier"] != "llm" else "medium",
                reasoning_depth="high" if row["tier"] == "llm" else "low",
                custom={"runtime_tier": row["tier"], "runtime_step": row["step"]},
            )
        )
    return tasks


def default_candidates(*, offline: bool) -> dict[str, list[dict[str, Any]]]:
    """Sensible default candidates per tier. Offline uses the mock provider."""
    if offline:
        decision = [
            {"id": "mock-decision", "tier": "decision", "model": "mock-decision", "provider": "mock", "family": "decision", "supports_decisions": True, "cost_per_request": 0.0000165},
            {"id": "mock-slm", "tier": "small", "model": "mock-slm", "provider": "mock", "family": "openai", "cost_per_request": 0.0002},
        ]
        slm = [
            {"id": "mock-slm", "tier": "small", "model": "mock-slm", "provider": "mock", "family": "openai", "cost_per_request": 0.0002},
            {"id": "mock-slm-weak", "tier": "small", "model": "mock-slm-weak", "provider": "mock", "family": "openai", "cost_per_request": 0.0001},
            {"id": "mock-llm", "tier": "frontier", "model": "mock-llm", "provider": "mock", "family": "anthropic", "cost_per_request": 0.002},
        ]
        llm = [
            {"id": "mock-llm", "tier": "frontier", "model": "mock-llm", "provider": "mock", "family": "anthropic", "cost_per_request": 0.002},
            {"id": "mock-slm", "tier": "small", "model": "mock-slm", "provider": "mock", "family": "openai", "cost_per_request": 0.0002},
        ]
    else:
        decision = [
            {"id": "decision", "tier": "decision", "model": "cloudflare/clef-flash", "provider": "openrouter-decisions", "family": "decision", "supports_decisions": True, "cost_per_request": 0.0000165},
            {"id": "gpt-4o-mini", "tier": "small", "model": "openai/gpt-4o-mini", "provider": "litellm", "family": "openai", "input_cost_per_mtok": 0.15, "output_cost_per_mtok": 0.60},
        ]
        slm = [
            {"id": "gpt-4o-mini", "tier": "small", "model": "openai/gpt-4o-mini", "provider": "litellm", "family": "openai", "input_cost_per_mtok": 0.15, "output_cost_per_mtok": 0.60},
            {"id": "haiku", "tier": "small", "model": "anthropic/claude-haiku-4.5", "provider": "litellm", "family": "anthropic", "input_cost_per_mtok": 0.80, "output_cost_per_mtok": 4.00},
            {"id": "sonnet", "tier": "frontier", "model": "anthropic/claude-sonnet-4.6", "provider": "litellm", "family": "anthropic", "input_cost_per_mtok": 3.0, "output_cost_per_mtok": 15.0},
        ]
        llm = [
            {"id": "sonnet", "tier": "frontier", "model": "anthropic/claude-sonnet-4.6", "provider": "litellm", "family": "anthropic", "input_cost_per_mtok": 3.0, "output_cost_per_mtok": 15.0},
            {"id": "gpt-4.1", "tier": "frontier", "model": "openai/gpt-4.1", "provider": "litellm", "family": "openai", "input_cost_per_mtok": 2.0, "output_cost_per_mtok": 8.0},
            {"id": "gpt-4o-mini", "tier": "small", "model": "openai/gpt-4o-mini", "provider": "litellm", "family": "openai", "input_cost_per_mtok": 0.15, "output_cost_per_mtok": 0.60},
        ]
    out = {}
    for row in DECISIONS:
        out[row["id"]] = {"decision": decision, "slm": slm, "llm": llm}[row["tier"]]
    return out
