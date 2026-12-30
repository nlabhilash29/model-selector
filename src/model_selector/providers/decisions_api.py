"""OpenRouter Decisions API client.

One decision-model transport among others. OpenRouter documents
POST https://openrouter.ai/api/v1/decisions with:
  model, state, questions{type: noul|choice|score, instructions, criteria}

The `model` field is whatever decision-model slug the user wants to test.
This client follows the published schema (docs as of the v1 build). If a
gateway changes field names, update this module and re-verify against a live
key. Live calls were not executed in the offline CI environment.
"""

from __future__ import annotations

import json
import time
from typing import Any

from model_selector.models import Candidate, ModelOutput, TaskSpec
from model_selector.pii import scrub_for_sending as scrub
from model_selector.providers.http_util import env_key, post_json
from model_selector.providers.model_ids import native_model_id

DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"

# Marked for operators: schema taken from OpenRouter Decisions API docs.
SCHEMA_STATUS = "verified-against-published-docs-not-live-called"


def build_questions(task: TaskSpec) -> dict[str, Any]:
    if task.task_type == "yes_no":
        return {
            "decision": {
                "type": "noul",
                "instructions": task.question or task.description or "Is this true?",
            }
        }
    if task.task_type == "pick_one":
        criteria = {choice: choice for choice in (task.choices or ["other"])}
        if task.custom.get("choice_criteria"):
            criteria = dict(task.custom["choice_criteria"])
        return {
            "decision": {
                "type": "choice",
                "instructions": task.question or task.description or "Which option fits?",
                "criteria": criteria,
            }
        }
    if task.task_type == "rank":
        # One score question per option is the ranking pattern. Callers that
        # already expanded options should pass them in task.custom["rank_options"].
        options = task.custom.get("rank_options") or task.choices or []
        rubric = task.rubric or [
            "0: No match",
            "1: Partly answers it",
            "2: Fully answers it",
        ]
        questions = {}
        if options:
            for i, option in enumerate(options):
                key = f"opt_{i}"
                questions[key] = {
                    "type": "score",
                    "instructions": (
                        f"How well does this option answer the query? Option: {option}"
                    ),
                    "criteria": rubric,
                }
        else:
            questions["decision"] = {
                "type": "score",
                "instructions": task.question or "How well does this match?",
                "criteria": rubric,
            }
        return questions
    raise ValueError(f"Decision adapter does not serve task type {task.task_type}")


def _clean_questions(questions: dict[str, Any]) -> dict[str, Any]:
    """Clean the wording. The criteria are answer labels and must come back unchanged."""
    return {key: {**row, "instructions": scrub(row.get("instructions") or "")} for key, row in questions.items()}


def parse_decision_response(task: TaskSpec, data: dict[str, Any], latency_ms: float) -> ModelOutput:
    answers = data.get("answers") or {}
    usage = data.get("usage") or {}
    cost_reported = isinstance(usage.get("cost"), (int, float))
    cost = float(usage.get("cost") or 0.0)
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)

    if task.task_type == "yes_no":
        ans = answers.get("decision") or next(iter(answers.values()), {})
        if ans.get("type") == "refusal":
            return ModelOutput(error="refusal", latency_ms=latency_ms, raw=data, cost_usd=cost, cost_reported=cost_reported)
        p_yes = float(ans.get("noul") if ans.get("noul") is not None else 0.5)
        answer = "yes" if p_yes >= 0.5 else "no"
        confidence = float(ans.get("confidence") if ans.get("confidence") is not None else max(p_yes, 1 - p_yes))
        parsed = {"answer": answer, "p_yes": p_yes}
        return ModelOutput(
            text=json.dumps(parsed),
            parsed=parsed,
            probabilities={"yes": p_yes, "no": 1.0 - p_yes},
            confidence=confidence,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            cost_reported=cost_reported,
            raw=data,
        )

    if task.task_type == "pick_one":
        ans = answers.get("decision") or next(iter(answers.values()), {})
        if ans.get("type") == "refusal":
            return ModelOutput(error="refusal", latency_ms=latency_ms, raw=data, cost_usd=cost, cost_reported=cost_reported)
        choice = str(ans.get("choice") or "")
        probs = {str(k): float(v) for k, v in (ans.get("probabilities") or {}).items()}
        confidence = float(ans.get("confidence") if ans.get("confidence") is not None else probs.get(choice, 0.0))
        parsed = {"choice": choice, "probabilities": probs}
        return ModelOutput(
            text=json.dumps(parsed),
            parsed=parsed,
            probabilities=probs,
            confidence=confidence,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            cost_reported=cost_reported,
            raw=data,
        )

    # rank: map opt_i scores back to option labels
    options = task.custom.get("rank_options") or task.choices or []
    scores: dict[str, float] = {}
    if options:
        for i, option in enumerate(options):
            ans = answers.get(f"opt_{i}") or {}
            scores[str(option)] = float(ans.get("score") or 0.0)
    else:
        ans = answers.get("decision") or next(iter(answers.values()), {})
        scores["decision"] = float(ans.get("score") or 0.0)
    ranking = sorted(scores, key=lambda k: scores[k], reverse=True)
    parsed = {"ranking": ranking, "scores": scores}
    return ModelOutput(
        text=json.dumps(parsed),
        parsed=parsed,
        confidence=None,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost,
        cost_reported=cost_reported,
        raw=data,
    )


class DecisionsClient:
    """HTTP client for a Decisions-compatible endpoint."""

    def __init__(self, url: str = DECISIONS_URL, api_key: str | None = None) -> None:
        self.url = url
        self.api_key = api_key or env_key("OPENROUTER_API_KEY")

    def decide(self, candidate: Candidate, task: TaskSpec, case_input: Any) -> ModelOutput:
        if not self.api_key:
            return ModelOutput(error="missing OPENROUTER_API_KEY", reached_provider=False)
        # Everything below, including the options to rank, is taken from the cleaned input.
        case_input = scrub(case_input)
        state = case_input
        if isinstance(state, str):
            state = f"<<<UNTRUSTED STATE>>>\n{state}\n<<<END UNTRUSTED STATE>>>"
        elif isinstance(state, dict):
            state = {"untrusted": True, "data": state}
        # Rank tasks may carry options on the input.
        task_for_q = task
        if task.task_type == "rank" and isinstance(case_input, dict):
            from model_selector.rankparse import rank_labels

            labels = rank_labels(case_input)
            task_for_q = TaskSpec.from_dict({**task.to_dict(), "custom": {**task.custom, "rank_options": labels}})
            # Keep the whole state, including diagnosis and work context, not only the query text.
            if isinstance(state, dict):
                state = {k: v for k, v in state.items() if k != "options"}
        if task.task_type == "pick_one" and not task.choices and isinstance(case_input, dict):
            options = case_input.get("options") or []
            labels = [o if isinstance(o, str) else str(o.get("id") or o.get("name") or o) for o in options]
            if labels:
                task_for_q = TaskSpec.from_dict({**task.to_dict(), "choices": labels})
        payload: dict[str, Any] = {
            "model": native_model_id(candidate.model, candidate.provider or "openrouter-decisions"),
            "state": state if isinstance(state, (str, dict, list)) else str(state),
            "questions": _clean_questions(build_questions(task_for_q)),
        }
        if candidate.provider_pin:
            payload["provider"] = {"only": [candidate.provider_pin], "allow_fallbacks": False}
        payload["usage"] = {"include": True}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        started = time.perf_counter()
        try:
            from model_selector.providers.params import call_with_param_fallback

            data = call_with_param_fallback(lambda body: post_json(self.url, headers, body), payload)
        except Exception as exc:  # noqa: BLE001 — surface provider errors to the runner
            latency = (time.perf_counter() - started) * 1000
            from model_selector.secrets import redact_text

            from model_selector.pricing import call_reached_provider

            message = redact_text(str(exc))
            return ModelOutput(
                error=message,
                latency_ms=latency,
                reached_provider=call_reached_provider(message),
            )
        latency = (time.perf_counter() - started) * 1000
        return parse_decision_response(task_for_q, data, latency)
