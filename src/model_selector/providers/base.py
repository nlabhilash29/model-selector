"""Provider abstraction. Model calls never go to a gateway directly from modes."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

from model_selector.models import Candidate, ModelOutput, TaskSpec


class Provider(ABC):
    name: str = "base"

    @abstractmethod
    def complete(
        self,
        candidate: Candidate,
        task: TaskSpec,
        case_input: Any,
        prompt: str,
    ) -> ModelOutput:
        raise NotImplementedError

    def decide(
        self,
        candidate: Candidate,
        task: TaskSpec,
        case_input: Any,
    ) -> ModelOutput:
        """Decision-model path. Default: fall back to complete()."""
        return self.complete(candidate, task, case_input, task.prompt or task.question)


def get_provider(name: str | None = None, offline: bool = False) -> Provider:
    chosen = (name or os.environ.get("MODEL_SELECTOR_PROVIDER") or "").lower()
    if not offline and not chosen:
        from model_selector.providers.registry import list_configured

        keyed = [row["name"] for row in list_configured() if row.get("configured")]
        if len(keyed) == 1:
            chosen = str(keyed[0]).lower()
        elif keyed:
            from model_selector.providers.registry import RouterProvider

            return RouterProvider()
        else:
            raise RuntimeError(
                "No provider is set. Set provider in model-selector.yaml or MODEL_SELECTOR_PROVIDER. Nothing is chosen for you."
            )
    if offline or chosen == "mock":
        from model_selector.providers.mock import MockProvider

        return MockProvider()
    if chosen == "code":
        from model_selector.providers.code import CodeProvider

        return CodeProvider()
    # Live runs always dispatch by each candidate's provider field. A config
    # value such as provider: anthropic must not send Groq or OpenRouter
    # candidates through a different host, and must not fall back to OpenRouter
    # just because OPENROUTER_API_KEY is set.
    from model_selector.providers.registry import RouterProvider

    return RouterProvider()


def render_prompt(task: TaskSpec, case_input: Any, variant: str = "default") -> str:
    payload = case_input if isinstance(case_input, str) else _stringify(case_input)
    header = task.prompt or task.question or task.description or task.name
    if variant == "strict":
        header = header + "\nReply with only the answer. No explanation."
    elif variant == "cot":
        header = header + "\nThink briefly, then give the final answer on the last line."
    return f"{header}\n{answer_hint(task)}\n\nInput:\n{payload}".strip()


def answer_hint(task: TaskSpec) -> str:
    """How each kind of step should be answered, for steps whose own wording is not known."""
    return {
        "yes_no": "Answer yes or no. If you can, also give P(yes) as a number from 0 to 1.",
        "pick_one": (
            f"Pick exactly one of: {', '.join(task.choices) or 'the given options'}. "
            "Reply with only that option, copied exactly as written. "
            "Do not add an explanation, markdown, quotes, or punctuation."
        ),
        "rank": (
            "Return JSON with a ranked array ordered best-first. "
            'Each item must include the option letter in "option" or "id" (for example {\"option\": \"B\"}). '
            "Scores are optional. Prefer letters only; do not reply with long titles alone."
        ),
        "extraction": f"Extract fields: {', '.join(task.fields) or 'the requested fields'} as JSON.",
        "summarization": "Write a short factual summary.",
        "diagnosis": "Diagnose the cause from the signals. Be specific.",
        "writing": "Write the requested text.",
        "code": "Apply the rule and return the result.",
    }.get(task.task_type, "")


def _stringify(value: Any) -> str:
    import json

    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, indent=2)
    return str(value)
