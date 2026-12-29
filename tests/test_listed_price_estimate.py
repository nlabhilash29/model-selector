"""Estimates use the gateway's listed price when the model list has been read."""

from __future__ import annotations

import pytest

from model_selector.catalog import load
from model_selector.models import Candidate
from model_selector.pricing import conservative_estimate


def _cand(provider="openrouter", model="vendor/cheap"):
    return Candidate(id="c", tier="mid", model=model, provider=provider, input_cost_per_mtok=0.0, output_cost_per_mtok=0.0)


def test_listed_price_replaces_the_tier_minimum(monkeypatch):
    monkeypatch.setattr(load, "_OPENROUTER_CACHE", {"vendor/cheap": {"prompt": 3e-08, "completion": 3e-08}})
    assert conservative_estimate(_cand(), 1000, 1000) == pytest.approx(6e-05)


def test_tier_minimum_stays_without_a_listed_price(monkeypatch):
    floor = 1000 * 0.5e-6 + 1000 * 1.5e-6
    monkeypatch.setattr(load, "_OPENROUTER_CACHE", None)
    assert conservative_estimate(_cand(), 1000, 1000) == pytest.approx(floor)
    monkeypatch.setattr(load, "_OPENROUTER_CACHE", {"vendor/cheap": {"prompt": 0.0, "completion": 0.0}})
    assert conservative_estimate(_cand(), 1000, 1000) == pytest.approx(floor)
    monkeypatch.setattr(load, "_OPENROUTER_CACHE", {"vendor/cheap": {"prompt": 3e-08, "completion": 3e-08}})
    assert conservative_estimate(_cand(provider="litellm"), 1000, 1000) == pytest.approx(floor)


def test_a_declared_price_per_request_wins(monkeypatch):
    monkeypatch.setattr(load, "_OPENROUTER_CACHE", {"vendor/cheap": {"prompt": 3e-08, "completion": 3e-08}})
    cand = _cand()
    cand.cost_per_request = 0.05
    assert conservative_estimate(cand, 1000, 1000) == pytest.approx(0.05)
