"""Unsupported gateway parameters and provider usage cost."""

from __future__ import annotations

from model_selector.models import Candidate
from model_selector.pricing import billed_cost, cost_source
from model_selector.providers.params import call_with_param_fallback


def test_unsupported_param_is_dropped_and_retried():
    calls = []

    def send(body):
        calls.append(dict(body))
        if "temperature" in body or "response_format" in body or "max_tokens" in body:
            raise RuntimeError("provider returned HTTP 422 unsupported temperature")
        return {"ok": True}

    result = call_with_param_fallback(
        send,
        {"model": "liquid/d1.3", "temperature": 0, "max_tokens": 16, "response_format": {"type": "json_object"}},
    )
    assert result == {"ok": True}
    assert "temperature" not in calls[-1]
    assert calls[0]["model"] == "liquid/d1.3"


def test_provider_cost_beats_price_table_and_is_labeled():
    cand = Candidate(
        id="small",
        tier="small",
        model="openai/gpt-4o-mini",
        provider="openrouter",
        input_cost_per_mtok=0.15,
        output_cost_per_mtok=0.60,
    )
    charged = billed_cost(cand, 0.00031, 400, 80, offline=False, cost_reported=True)
    assert charged == 0.00031
    assert cost_source(offline=False, cost_reported=True, reported=0.00031) == "provider"
    fallback = billed_cost(cand, 0.0, 400, 80, offline=False, cost_reported=False)
    assert fallback > 0
    assert cost_source(offline=False, cost_reported=False, reported=0.0) == "price-table"
