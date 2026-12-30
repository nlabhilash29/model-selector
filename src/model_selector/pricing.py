"""Rough price table used for pre-run cost estimates."""

from __future__ import annotations

import re

from model_selector.models import Candidate

# USD per 1M tokens. Estimates only; the hard budget uses these before any paid call.
PRICE_TABLE: dict[str, tuple[float, float]] = {
    "openai/gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4o": (2.50, 10.00),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "anthropic/claude-sonnet-4": (3.00, 15.00),
    "anthropic/claude-sonnet-4.6": (3.00, 15.00),
    "anthropic/claude-sonnet-4-6": (3.00, 15.00),
    "anthropic/claude-3-5-haiku": (0.80, 4.00),
    "anthropic/claude-haiku-4.5": (0.80, 4.00),
    "anthropic/claude-haiku-4-5": (0.80, 4.00),
    "openai/gpt-oss-20b": (0.10, 0.50),
    "qwen/qwen3.8-27b": (0.20, 0.60),
    "google/gemma-4-31b-it:free": (0.0, 0.0),
    "google/gemma-4-31b-it": (0.069, 0.116),
    "google/gemini-2.0-flash": (0.10, 0.40),
    "mock-code": (0.0, 0.0),
    "mock-decision": (0.0, 0.0),
    "mock-slm": (0.0, 0.0),
    "mock-llm": (0.0, 0.0),
    "mock-slm-weak": (0.0, 0.0),
    "mock-judge": (0.0, 0.0),
    "mock-generator": (0.0, 0.0),
    "code": (0.0, 0.0),
}

# Fallback latency guesses (ms) for estimates and the mock provider.
LATENCY_MS = {
    "code": 2.0,
    "mock-code": 2.0,
    "mock-decision": 296.0,
    "liquid/d1.3": 300.0,
    "slm": 800.0,
    "mock-slm": 780.0,
    "mock-slm-weak": 420.0,
    "llm": 1500.0,
    "mock-llm": 1480.0,
    "openai/gpt-4o-mini": 700.0,
    "anthropic/claude-sonnet-4": 1600.0,
    "anthropic/claude-sonnet-4.6": 1600.0,
    "anthropic/claude-haiku-4.5": 700.0,
}


def _claude_price(model: str) -> tuple[float, float] | None:
    """Price Anthropic's own ids, such as claude-haiku-4-5, which carry no vendor prefix.

    Without this a Haiku call was estimated at the most expensive tier.
    """
    name = str(model or "")
    if not name.startswith("claude-"):
        return None
    listed = PRICE_TABLE.get("anthropic/" + re.sub(r"-\d{8}$", "", name))
    if listed:
        return listed
    if "haiku" in name:
        return (1.0, 5.0)
    if "sonnet" in name:
        return (3.0, 15.0)
    if "opus" in name:
        return (5.0, 25.0)
    return None


def token_prices(candidate: Candidate) -> tuple[float, float]:
    if candidate.input_cost_per_mtok is not None and candidate.output_cost_per_mtok is not None:
        return candidate.input_cost_per_mtok, candidate.output_cost_per_mtok
    if candidate.model in PRICE_TABLE:
        return PRICE_TABLE[candidate.model]
    claude = _claude_price(candidate.model)
    if claude:
        return claude
    if candidate.tier in {"decision"}:
        return (0.05, 0.0)
    if candidate.tier in {"small", "slm"}:
        return (0.20, 0.80)
    if candidate.tier == "mid":
        return (1.0, 4.0)
    if candidate.tier in {"frontier", "llm"}:
        return (3.0, 15.0)
    return (1.0, 3.0)


def estimate_call_cost(candidate: Candidate, input_tokens: int = 400, output_tokens: int = 80) -> float:
    if candidate.cost_per_request is not None:
        return float(candidate.cost_per_request)
    pin, pout = token_prices(candidate)
    return (input_tokens / 1_000_000) * pin + (output_tokens / 1_000_000) * pout


def conservative_estimate(candidate: Candidate, input_tokens: int = 400, output_tokens: int = 80) -> float:
    """Live estimates cannot be driven to zero by a hostile or mistaken config."""
    listed = _listed_estimate(candidate, input_tokens, output_tokens)
    if listed is not None:
        return listed
    declared = estimate_call_cost(candidate, input_tokens, output_tokens)
    if candidate.provider in {"mock", "code"} or str(candidate.model).startswith("mock-") or candidate.tier == "code":
        return declared
    floor_in, floor_out = _tier_floor(candidate)
    floor = (input_tokens / 1_000_000) * floor_in + (output_tokens / 1_000_000) * floor_out
    if candidate.cost_per_request is not None:
        floor = max(floor, 0.00001)
    return max(declared, floor)


def _listed_estimate(candidate: Candidate, input_tokens: int, output_tokens: int) -> float | None:
    """Cost at OpenRouter's own listed price, if this run already read the model list.

    The listed price is what the gateway charges, so no tier minimum is applied.
    Nothing is fetched here.
    """
    if candidate.provider != "openrouter" or candidate.cost_per_request is not None:
        return None
    from model_selector.catalog import load

    row = (load._OPENROUTER_CACHE or {}).get(candidate.model) or {}
    prompt, completion = row.get("prompt"), row.get("completion")
    if not prompt or not completion or prompt < 0 or completion < 0:
        return None
    return input_tokens * float(prompt) + output_tokens * float(completion)


def call_reached_provider(error: str | None, *, reached: bool = True) -> bool:
    """False when the call was stopped locally and never left this process."""
    if not reached:
        return False
    text = str(error or "").lower()
    if not text:
        return True
    blocked = (
        "network guard",
        "offline mode forbids",
        "refusing",
        "missing api key",
        "missing openrouter_api_key",
        "missing anthropic",
        "missing gemini",
        "missing groq",
    )
    return not any(marker in text for marker in blocked)


def billed_cost(
    candidate: Candidate,
    reported: float,
    input_tokens: int,
    output_tokens: int,
    *,
    offline: bool,
    cost_reported: bool = False,
    reached_provider: bool = True,
    error: str | None = None,
) -> float:
    reported = max(0.0, float(reported or 0.0))
    if offline or candidate.provider in {"mock", "code"} or str(candidate.model).startswith("mock-"):
        return reported
    if not call_reached_provider(error, reached=reached_provider):
        return 0.0
    # Prefer the gateway's own usage cost when the response included one.
    if cost_reported or reported > 0:
        return reported
    if error:
        return 0.0
    # No provider cost: use the price table, then the conservative floor for the cap.
    table = estimate_call_cost(candidate, input_tokens or 400, output_tokens or 80)
    floor = conservative_estimate(candidate, input_tokens or 400, output_tokens or 80)
    return max(table, floor)


def cost_source(*, offline: bool, cost_reported: bool, reported: float, error: str | None = None) -> str:
    if offline:
        return "offline"
    if error and not cost_reported:
        return "none"
    if cost_reported or float(reported or 0.0) > 0:
        return "provider"
    return "price-table"


def _tier_floor(candidate: Candidate) -> tuple[float, float]:
    if candidate.tier in {"decision"}:
        return (0.05, 0.0)
    if candidate.tier in {"small", "slm"}:
        return (0.10, 0.40)
    if candidate.tier == "mid":
        return (0.50, 1.50)
    if candidate.tier in {"frontier", "llm"}:
        return (1.00, 5.00)
    return (0.20, 0.80)


def guess_latency_ms(candidate: Candidate) -> float:
    if candidate.model in LATENCY_MS:
        return LATENCY_MS[candidate.model]
    if candidate.tier in LATENCY_MS:
        return LATENCY_MS[candidate.tier]
    return 1000.0
