"""Default gateway-neutral provider via LiteLLM, with an HTTP fallback."""

from __future__ import annotations

import os
import time
from typing import Any

from model_selector.models import Candidate, ModelOutput, TaskSpec
from model_selector.pii import scrub_for_sending as scrub
from model_selector.pricing import estimate_call_cost
from model_selector.providers.base import Provider, render_prompt
from model_selector.providers.code import CodeProvider
from model_selector.providers.http_util import env_key, post_json
from model_selector.providers.decisions import decide_with_adapter
from model_selector.providers.mock import MockProvider
from model_selector.providers.openrouter import OpenRouterProvider, _from_chat


class LiteLLMProvider(Provider):
    """Routes each candidate to code, mock, a decision adapter, LiteLLM, or OpenRouter."""

    name = "litellm"

    def __init__(self) -> None:
        self._code = CodeProvider()
        self._mock = MockProvider()
        self._openrouter = OpenRouterProvider()
        self._decide = decide_with_adapter

    def complete(
        self,
        candidate: Candidate,
        task: TaskSpec,
        case_input: Any,
        prompt: str,
    ) -> ModelOutput:
        if candidate.provider == "mock" or candidate.model.startswith("mock-"):
            return self._mock.complete(candidate, task, case_input, prompt)
        if candidate.tier == "code" or candidate.provider == "code":
            return self._code.complete(candidate, task, case_input, prompt)
        if (
            candidate.supports_decisions
            or candidate.tier in {"decision"}
            or candidate.provider in {"openrouter-decisions", "decisions"}
        ):
            return self.decide(candidate, task, case_input)
        host = (candidate.provider or "").strip().lower()
        if host in {
            "openai",
            "anthropic",
            "gemini",
            "groq",
            "azure",
            "bedrock",
            "vertex",
            "openai-compatible",
            "openrouter",
        }:
            from model_selector.providers.registry import get_plugin

            return get_plugin(host).complete(candidate, task, case_input, prompt)
        if host == "openrouter":
            return self._openrouter.complete(candidate, task, case_input, prompt)
        if host in {"", "router", "auto"}:
            return ModelOutput(error="This candidate has no gateway. Nothing was rerouted.")
        return self._complete_chat(candidate, task, case_input, prompt)

    def complete_vision(self, candidate: Candidate, task: TaskSpec, prompt: str, data_url: str) -> ModelOutput:
        host = (candidate.provider or "").strip().lower()
        if host == "openrouter" and env_key("OPENROUTER_API_KEY"):
            return self._openrouter.complete_vision(candidate, task, prompt, data_url)
        from model_selector.providers.registry import get_plugin

        try:
            if not host:
                return ModelOutput(error="No vision provider is set. Nothing is chosen for you.")
            plugin = get_plugin(host)
        except KeyError:
            return ModelOutput(error="configured vision host cannot send images")
        if not hasattr(plugin, "complete_vision"):
            return ModelOutput(error=f"{host} cannot send images")
        return plugin.complete_vision(candidate, task, prompt, data_url)

    def decide(self, candidate: Candidate, task: TaskSpec, case_input: Any) -> ModelOutput:
        if candidate.provider == "mock" or candidate.model.startswith("mock-"):
            return self._mock.decide(candidate, task, case_input)
        return self._decide(candidate, task, case_input)

    def _complete_chat(
        self,
        candidate: Candidate,
        task: TaskSpec,
        case_input: Any,
        prompt: str,
    ) -> ModelOutput:
        safe_prompt = scrub(prompt or render_prompt(task, case_input, candidate.prompt_variant))
        if _litellm_available():
            return _via_litellm(candidate, safe_prompt)
        base = os.environ.get("LITELLM_BASE_URL")
        if base:
            return _via_openai_compat(candidate, safe_prompt, base.rstrip("/") + "/chat/completions", env_key("LITELLM_API_KEY", "OPENAI_API_KEY"))
        if env_key("ANTHROPIC_API_KEY") and str(candidate.model).startswith(("anthropic/", "claude")):
            from model_selector.providers.registry import get_plugin

            from model_selector.providers.model_ids import native_model_id

            pinned = Candidate.from_dict({**candidate.to_dict(), "model": native_model_id(candidate.model, "anthropic")})
            return get_plugin("anthropic").complete(pinned, task, case_input, safe_prompt)
        if env_key("GROQ_API_KEY") and (
            candidate.provider == "groq" or str(candidate.model).startswith(("groq/", "openai/gpt-oss", "qwen/", "llama-"))
        ):
            from model_selector.providers.registry import get_plugin

            return get_plugin("groq").complete(candidate, task, case_input, safe_prompt)
        if env_key("OPENAI_API_KEY") and candidate.model.startswith(("openai/", "gpt-")):
            model = candidate.model.split("/", 1)[-1]
            pinned = Candidate.from_dict({**candidate.to_dict(), "model": model})
            return _via_openai_compat(pinned, safe_prompt, "https://api.openai.com/v1/chat/completions", env_key("OPENAI_API_KEY"))
        return ModelOutput(
            error=(
                "No chat backend available. Install the litellm extra, set LITELLM_BASE_URL, "
                "or set OPENROUTER_API_KEY / OPENAI_API_KEY."
            )
        )


def _direct_key_for_model(model: str) -> bool:
    name = str(model or "")
    if name.startswith(("anthropic/", "claude")) and env_key("ANTHROPIC_API_KEY"):
        return True
    if name.startswith(("openai/", "gpt-")) and env_key("OPENAI_API_KEY"):
        return True
    if env_key("GROQ_API_KEY") and name.startswith(("groq/", "openai/gpt-oss", "qwen/", "llama-")):
        return True
    return False


def _litellm_available() -> bool:
    try:
        import litellm  # noqa: F401

        return True
    except Exception:
        return False


def _litellm_as_code(candidate: Candidate) -> ModelOutput:
    import litellm

    from model_selector.providers.code_call import chat_body, send
    from model_selector.providers.http_util import request_timeout
    from model_selector.secrets import redact_text

    limit = request_timeout()
    body, added = chat_body(candidate, scrub, host="litellm")
    kept: dict[str, Any] = {}

    def post(payload: dict[str, Any]) -> dict[str, Any]:
        kept["response"] = litellm.completion(**payload, timeout=limit, request_timeout=limit)
        return {"choices": True}

    started = time.perf_counter()
    try:
        send(post, body, added, candidate)
    except Exception as exc:  # noqa: BLE001
        return ModelOutput(error=redact_text(str(exc)), latency_ms=(time.perf_counter() - started) * 1000)
    return _from_litellm(candidate, kept["response"], (time.perf_counter() - started) * 1000)


def _via_litellm(candidate: Candidate, prompt: str) -> ModelOutput:
    if candidate.sent_as:
        return _litellm_as_code(candidate)
    import litellm

    from model_selector.providers.http_util import request_timeout

    limit = request_timeout()
    kwargs: dict[str, Any] = {
        "model": candidate.model,
        "messages": [{"role": "user", "content": prompt}],
        "timeout": limit,
        "request_timeout": limit,
    }
    if candidate.temperature is not None:
        kwargs["temperature"] = candidate.temperature
    if candidate.max_tokens is not None:
        kwargs["max_tokens"] = candidate.max_tokens
    wants_json = candidate.output_mode in {"json", "strict_schema"}
    if wants_json:
        kwargs["response_format"] = {"type": "json_object"}
    if candidate.reasoning_effort:
        kwargs["reasoning_effort"] = candidate.reasoning_effort
    started = time.perf_counter()
    try:
        response = litellm.completion(**kwargs)
    except Exception as exc:  # noqa: BLE001
        from model_selector.providers.json_mode import looks_like_json_mode_failure
        from model_selector.secrets import redact_text

        from model_selector.providers.params import OPTIONAL_PARAMS, looks_like_unsupported_param, named_unsupported_params

        if looks_like_unsupported_param(exc) or (wants_json and looks_like_json_mode_failure(exc)):
            drop = named_unsupported_params(exc, kwargs) or [name for name in OPTIONAL_PARAMS if name in kwargs]
            for name in drop:
                kwargs.pop(name, None)
            try:
                response = litellm.completion(**kwargs)
            except Exception as retry_exc:  # noqa: BLE001
                return ModelOutput(error=redact_text(str(retry_exc)), latency_ms=(time.perf_counter() - started) * 1000)
        else:
            return ModelOutput(error=redact_text(str(exc)), latency_ms=(time.perf_counter() - started) * 1000)
    return _from_litellm(candidate, response, (time.perf_counter() - started) * 1000)


def _from_litellm(candidate: Candidate, response: Any, latency: float) -> ModelOutput:
    text = ""
    try:
        text = response.choices[0].message.content or ""
    except Exception:
        text = str(response)
    usage = getattr(response, "usage", None)
    in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
    out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    from model_selector.reasoner import parse_reasoning_json

    parsed = parse_reasoning_json(text)
    cost = estimate_call_cost(candidate, in_tok or 400, out_tok or 80)
    cost_reported = False
    hidden = getattr(response, "_hidden_params", None) or {}
    if isinstance(hidden, dict) and hidden.get("response_cost") is not None:
        cost = float(hidden["response_cost"])
        cost_reported = True
    return ModelOutput(
        text=text,
        parsed=parsed,
        latency_ms=latency,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=cost,
        cost_reported=cost_reported,
        raw={"provider": "litellm", **({"finish_reason": _litellm_finish(response)} if candidate.sent_as else {})},
    )


def _litellm_finish(response: Any) -> str:
    try:
        return str(response.choices[0].finish_reason or "")
    except (AttributeError, IndexError, TypeError):
        return ""


def _via_openai_compat(candidate: Candidate, prompt: str, url: str, api_key: str | None) -> ModelOutput:
    if not api_key:
        return ModelOutput(error=f"missing API key for {url}")
    if candidate.sent_as:
        from model_selector.providers.hosts import _chat_as_code

        return _chat_as_code(url, api_key, candidate)
    body: dict[str, Any] = {
        "model": candidate.model,
        "messages": [{"role": "user", "content": prompt}],
    }
    if candidate.temperature is not None:
        body["temperature"] = candidate.temperature
    if candidate.max_tokens is not None:
        body["max_tokens"] = candidate.max_tokens
    if candidate.output_mode in {"json", "strict_schema"}:
        body["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    started = time.perf_counter()
    try:
        from model_selector.providers.params import call_with_param_fallback

        data = call_with_param_fallback(lambda payload: post_json(url, headers, payload), body)
    except Exception as exc:  # noqa: BLE001
        from model_selector.secrets import redact_text

        return ModelOutput(error=redact_text(str(exc)), latency_ms=(time.perf_counter() - started) * 1000)
    return _from_chat(data, (time.perf_counter() - started) * 1000)
