"""OpenAI-compatible chat client. Every model call in the service goes through here."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from helpdesk.config import Config, StepModel
from helpdesk.mock_llm import mock_complete


@dataclass
class LLMResult:
    step: str
    model: str
    text: str
    latency_ms: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    mocked: bool

    def json(self) -> dict[str, Any]:
        raw = self.text.strip()
        if raw.startswith("```"):
            raw = raw.strip("`")
            raw = raw.split("\n", 1)[-1]
            if raw.endswith("```"):
                raw = raw[: raw.rfind("```")]
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1:
            raise ValueError(f"{self.step} did not return JSON: {self.text[:200]}")
        return json.loads(raw[start : end + 1])


class LLMClient:
    def __init__(self, config: Config) -> None:
        self.config = config

    def complete(self, step: str, prompt: str) -> LLMResult:
        spec = self.config.steps[step]
        started = time.perf_counter()
        if self.config.mock_llm():
            text = mock_complete(step, prompt)
            mocked = True
            usage = _estimate_usage(prompt, text)
        else:
            text, usage = self._live(spec, prompt)
            mocked = False
        latency_ms = int((time.perf_counter() - started) * 1000)
        if mocked:
            latency_ms = max(latency_ms, 12)
        cost = _cost(self.config, spec.model, usage["input"], usage["output"])
        return LLMResult(
            step=step,
            model=spec.model,
            text=text,
            latency_ms=latency_ms,
            input_tokens=usage["input"],
            output_tokens=usage["output"],
            cost_usd=cost,
            mocked=mocked,
        )

    def _live(self, spec: StepModel, prompt: str) -> tuple[str, dict[str, int]]:
        key = self.config.api_key()
        if not key:
            raise RuntimeError(
                f"No API key in {self.config.gateway.api_key_env}. Set MOCK_LLM=1 to run offline."
            )
        body = {
            "model": spec.model,
            "temperature": spec.temperature,
            "max_tokens": spec.max_tokens,
            "messages": [
                {"role": "system", "content": "You are a careful Acme IT help-desk assistant. Reply with JSON only."},
                {"role": "user", "content": prompt},
            ],
        }
        request = urllib.request.Request(
            f"{self.config.gateway.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
                **self.config.gateway.extra_headers,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.gateway.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM gateway HTTP {exc.code}: {detail[:400]}") from exc
        text = payload["choices"][0]["message"]["content"]
        usage = payload.get("usage") or {}
        return text, {
            "input": int(usage.get("prompt_tokens") or _estimate_usage(prompt, text)["input"]),
            "output": int(usage.get("completion_tokens") or _estimate_usage(prompt, text)["output"]),
        }


def _estimate_usage(prompt: str, text: str) -> dict[str, int]:
    return {"input": max(1, len(prompt) // 4), "output": max(1, len(text) // 4)}


def _cost(config: Config, model: str, input_tokens: int, output_tokens: int) -> float:
    price = config.pricing.get(model) or {"input": 0.0, "output": 0.0}
    return round((input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000, 6)
