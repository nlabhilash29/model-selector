"""Optional single-key OpenRouter backend (chat + decisions)."""

from __future__ import annotations

import time
from typing import Any

from model_selector.models import Candidate, ModelOutput, TaskSpec
from model_selector.pii import scrub_for_sending as scrub
from model_selector.providers.base import Provider, render_prompt
from model_selector.providers.http_util import env_key, post_json
from model_selector.providers.decisions_api import DecisionsClient

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterProvider(Provider):
    name = "openrouter"

    def __init__(self) -> None:
        self.api_key = env_key("OPENROUTER_API_KEY")
        self.decisions = DecisionsClient(api_key=self.api_key)

    def complete(
        self,
        candidate: Candidate,
        task: TaskSpec,
        case_input: Any,
        prompt: str,
    ) -> ModelOutput:
        if candidate.supports_decisions or candidate.tier in {"decision"} or candidate.provider in {"openrouter-decisions", "decisions"}:
            return self.decide(candidate, task, case_input)
        if not self.api_key:
            return ModelOutput(error="missing OPENROUTER_API_KEY")
        if candidate.sent_as:
            return self._complete_as_code(candidate)
        body: dict[str, Any] = {
            "model": candidate.model,
            "messages": [{"role": "user", "content": scrub(prompt or render_prompt(task, case_input, candidate.prompt_variant))}],
        }
        if candidate.temperature is not None:
            body["temperature"] = candidate.temperature
        if candidate.max_tokens is not None:
            body["max_tokens"] = candidate.max_tokens
        if candidate.output_mode in {"json", "strict_schema"}:
            body["response_format"] = {"type": "json_object"}
        reasoning = _openrouter_reasoning(candidate)
        if reasoning:
            body["reasoning"] = reasoning
        if candidate.provider_pin:
            body["provider"] = {"only": [candidate.provider_pin], "allow_fallbacks": False}
        # Ask the gateway to include usage.cost. Deprecated flags are ignored when unsupported.
        body["usage"] = {"include": True}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        started = time.perf_counter()
        try:
            from model_selector.providers.params import call_with_param_fallback

            data = call_with_param_fallback(lambda payload: post_json(CHAT_URL, headers, payload), body)
        except Exception as exc:  # noqa: BLE001
            from model_selector.secrets import redact_text

            return ModelOutput(error=redact_text(str(exc)), latency_ms=(time.perf_counter() - started) * 1000)
        latency = (time.perf_counter() - started) * 1000
        return _from_chat(data, latency)

    def _complete_as_code(self, candidate: Candidate) -> ModelOutput:
        from model_selector.providers.code_call import chat_body, send

        body, added = chat_body(candidate, scrub, host="openrouter")
        if candidate.provider_pin:
            body["provider"] = {"only": [candidate.provider_pin], "allow_fallbacks": False}
        body["usage"] = {"include": True}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        started = time.perf_counter()
        try:
            data = send(lambda payload: post_json(CHAT_URL, headers, payload), body, added, candidate)
        except Exception as exc:  # noqa: BLE001
            from model_selector.secrets import redact_text

            return ModelOutput(error=redact_text(str(exc)), latency_ms=(time.perf_counter() - started) * 1000)
        return _from_chat(data, (time.perf_counter() - started) * 1000)

    def complete_vision(self, candidate: Candidate, task: TaskSpec, prompt: str, data_url: str) -> ModelOutput:
        if not self.api_key:
            return ModelOutput(error="missing OPENROUTER_API_KEY")
        body = {
            "model": candidate.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": scrub(prompt)},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        started = time.perf_counter()
        try:
            data = post_json(CHAT_URL, headers, body)
        except Exception as exc:  # noqa: BLE001
            from model_selector.secrets import redact_text

            return ModelOutput(error=redact_text(str(exc)), latency_ms=(time.perf_counter() - started) * 1000)
        return _from_chat(data, (time.perf_counter() - started) * 1000)

    def decide(self, candidate: Candidate, task: TaskSpec, case_input: Any) -> ModelOutput:
        return self.decisions.decide(candidate, task, case_input)


def _model_uses_reasoning_channel(model: str) -> bool:
    slug = str(model or "").lower()
    markers = ("qwen3.7", "qwen-3.7", "reasoner", "r1", "deepseek-r1", "o1", "o3", "thinking")
    return any(marker in slug for marker in markers)


def _openrouter_reasoning(candidate: Candidate) -> dict[str, Any] | None:
    if not (candidate.reasoning_effort or _model_uses_reasoning_channel(candidate.model)):
        return None
    effort = str(candidate.reasoning_effort or "low")
    if effort == "none":
        return {"enabled": False}
    return {"effort": effort, "exclude": True}


def _from_chat(data: dict[str, Any], latency_ms: float) -> ModelOutput:
    choices = data.get("choices") or []
    text = ""
    if choices:
        message = choices[0].get("message") or {}
        text = str(message.get("content") or "")
    usage = data.get("usage") or {}
    from model_selector.reasoner import parse_reasoning_json

    parsed = parse_reasoning_json(text)
    cost = 0.0
    cost_reported = isinstance(usage.get("cost"), (int, float))
    if cost_reported:
        cost = float(usage["cost"])
    return ModelOutput(
        text=text,
        parsed=parsed,
        latency_ms=latency_ms,
        input_tokens=int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        cost_usd=cost,
        cost_reported=cost_reported,
        raw=data,
    )
