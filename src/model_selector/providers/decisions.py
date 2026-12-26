"""Pluggable decision-model adapters.

A decision model returns a typed answer and probabilities rather than prose.
The built-in backend is the OpenRouter Decisions API. Other backends can be
registered by name. The user picks one with the candidate `provider` field.
"""

from __future__ import annotations

from typing import Any, Protocol

from model_selector.models import Candidate, ModelOutput, TaskSpec
from model_selector.providers.decisions_api import DecisionsClient, SCHEMA_STATUS, parse_decision_response

__all__ = [
    "DecisionAdapter",
    "ADAPTERS",
    "register_decision_adapter",
    "decide_with_adapter",
    "normalize_decision_response",
    "parse_decision_response",
]


class DecisionAdapter(Protocol):
    name: str

    def decide(self, candidate: Candidate, task: TaskSpec, case_input: Any) -> ModelOutput:
        ...


class OpenRouterDecisionsAdapter:
    """OpenRouter POST /api/v1/decisions."""

    name = "openrouter-decisions"
    schema_status = SCHEMA_STATUS

    def __init__(self) -> None:
        self._client = DecisionsClient()

    def decide(self, candidate: Candidate, task: TaskSpec, case_input: Any) -> ModelOutput:
        output = self._client.decide(candidate, task, case_input)
        if output.raw is not None:
            output.raw = {**output.raw, "backend": "openrouter-decisions"}
        return output


ADAPTERS: dict[str, DecisionAdapter] = {}


def register_decision_adapter(name: str, adapter: DecisionAdapter) -> None:
    ADAPTERS[name] = adapter


def _install_defaults() -> None:
    if ADAPTERS:
        return
    register_decision_adapter("openrouter-decisions", OpenRouterDecisionsAdapter())
    register_decision_adapter("decisions", OpenRouterDecisionsAdapter())


def decide_with_adapter(candidate: Candidate, task: TaskSpec, case_input: Any) -> ModelOutput:
    _install_defaults()
    name = candidate.provider or "openrouter-decisions"
    if name in {"openrouter", "litellm", "router", "auto"}:
        name = "openrouter-decisions"
    adapter = ADAPTERS.get(name)
    if adapter is None and (candidate.supports_decisions or candidate.tier == "decision"):
        adapter = ADAPTERS.get("openrouter-decisions")
    if adapter is None:
        return ModelOutput(
            error=(
                f"No decision-model adapter registered for provider {name!r}. "
                "Use openrouter-decisions, or register another adapter."
            )
        )
    return adapter.decide(candidate, task, case_input)


def normalize_decision_response(task: TaskSpec, data: dict, latency_ms: float) -> ModelOutput:
    """Normalize an OpenRouter decision response to ModelOutput."""
    return parse_decision_response(task, data, latency_ms)
