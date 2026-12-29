"""Spending stays inside the cap, and the planning estimate is not low."""

from __future__ import annotations

import pytest

from model_selector.callguard import authorize_call, call_estimate, log_call, record_approval, set_spend_cap
from model_selector.firstrun import planning_estimate_usd


def test_six_suggestion_calls_cannot_pass_a_one_dollar_cap():
    set_spend_cap(1.0)
    record_approval("flow-send", {})
    spent_estimate = 0.0215
    log_call(model="anthropic/claude-sonnet-5.6", provider="openrouter", purpose="flow drafting", approval_id="flow-send-1", cost_usd=0.0215)
    refused = False
    for _ in range(6):
        try:
            with call_estimate(0.18):
                authorize_call(model="anthropic/claude-sonnet-5.6", provider="openrouter", purpose="candidate suggestion")
        except RuntimeError as exc:
            assert "Nothing was sent" in str(exc)
            refused = True
            break
        spent_estimate += 0.18
        log_call(model="anthropic/claude-sonnet-5.6", provider="openrouter", purpose="candidate suggestion", approval_id="flow-send-1", cost_usd=0.18)
    assert refused
    assert spent_estimate <= 1.0


def test_planning_estimate_is_positive_for_sonnet():
    assert planning_estimate_usd("anthropic/claude-sonnet-5.6", "openrouter") > 0
