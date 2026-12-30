"""Batch r17: catalog lookup through callguard, Q8 filter, prettified slugs."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from model_selector.callguard import authorize_call, call_purpose, record_approval, reset_calls
from model_selector.gateway_lists import openrouter_chat_rows, reset_gateway_lists_cache
from model_selector.modelcheck import filter_listed_candidates
from model_selector.models import Candidate, EvalCase, TaskSpec
from model_selector.modes import _run_plan_screen
from model_selector.providers.openrouter import _from_chat
from model_selector.report.render import plain_model_name, prettify_model_slug


@pytest.fixture(autouse=True)
def _fresh_catalog_cache():
    reset_calls()
    reset_gateway_lists_cache()
    yield
    reset_gateway_lists_cache()


def test_catalog_lookup_model_calls_need_allowlisted_http():
    from model_selector.callguard_catalog import authorize_catalog_http

    authorize_catalog_http(method="GET", url="https://openrouter.ai/api/v1/models")
    with call_purpose("catalog lookup"):
        with pytest.raises(RuntimeError, match="allowlisted"):
            authorize_call(model="gateway", provider="gateway", purpose="catalog lookup")


def test_openrouter_list_fetch_caches_once(mock_models_payload):
    with patch("model_selector.gateway_lists._fetch_openrouter_chat", return_value=mock_models_payload) as fetch:
        with call_purpose("catalog lookup"):
            first = openrouter_chat_rows()
            second = openrouter_chat_rows()
    assert first and first[0]["id"] == "mistralai/ministral-8b-2512"
    assert first is second
    assert fetch.call_count == 1


@pytest.fixture
def mock_models_payload():
    return [
        {"id": "mistralai/ministral-8b-2512", "name": "Ministral 8B"},
        {"id": "cloudflare/clef-flash", "name": "Clef Flash"},
    ]


def test_q8_drops_mercury_and_shows_plain_name(mock_models_payload):
    task = TaskSpec(id="group_3", name="Classify the request", task_type="pick_one")
    mercury = {
        "candidate": {
            "model": "inception/mercury-decide",
            "provider": "openrouter-decisions",
            "tier": "decision",
            "supports_decisions": True,
            "id": "group_3:decision-mercury",
        }
    }
    listed = {
        "candidate": {
            "model": "cloudflare/clef-flash",
            "provider": "openrouter-decisions",
            "tier": "decision",
            "supports_decisions": True,
        }
    }
    plan = {"tasks": [{"task_id": "group_3", "suggestions": [mercury, listed]}]}
    cases = [EvalCase(id="1", task_id="group_3", input="x", expected="Incident", source="synthetic")]
    record_approval("plan", {"tasks": ["group_3"]})

    decision_rows = [{"id": "cloudflare/clef-flash", "name": "Clef Flash"}]

    with patch("model_selector.gateway_lists._fetch_openrouter_decisions", return_value=decision_rows):
        with patch("model_selector.gateway_lists._fetch_openrouter_chat", return_value=mock_models_payload):
            screen, _total = _run_plan_screen(
                {"budget_usd": 5.0, "repeats": 1, "offline": False},
                [task],
                plan,
                {"group_3": cases},
            )

    # A skipped model is named in the notes, never among the models selected.
    assert "mercury" not in screen.lower().split("\nnotes", 1)[0]
    assert "Clef Flash" in screen
    assert screen.count("availability not checked") <= 1


def test_plain_name_from_gateway_list(monkeypatch: pytest.MonkeyPatch, mock_models_payload):
    with patch("model_selector.gateway_lists._fetch_openrouter_chat", return_value=mock_models_payload):
        with call_purpose("catalog lookup"):
            assert plain_model_name("mistralai/ministral-8b-2512", "small", "openrouter") == "Ministral 8B"


def test_prettify_slug_without_gateway_name():
    assert prettify_model_slug("mistralai/ministral-8b-2512") == "Ministral 8B"
    assert prettify_model_slug("qwen/qwen3.5-9b") == "Qwen3.5 9B"
    assert prettify_model_slug("deepseek/deepseek-v4.1-flash-1214") == "DeepSeek V4.1 Flash"


def test_openrouter_keeps_empty_content_without_reasoning_text():
    out = _from_chat(
        {"choices": [{"message": {"content": "", "reasoning": "internal chain"}}], "usage": {}},
        1.0,
    )
    assert out.text == ""


def test_why_explains_repeat_inconsistency():
    from model_selector.engine import _why
    from model_selector.models import CandidateResult

    winner = CandidateResult(
        candidate_id="m1",
        task_id="t",
        quality=0.98,
        pass_hat_k=0.4,
        cost_usd=0.01,
        latency_p50_ms=100,
        latency_p95_ms=200,
        n_cases=2,
        n_repeats=2,
    )
    text = _why(TaskSpec(id="t", name="t", task_type="summarization"), winner, None, 0.8, [])
    assert "between repeats" in text


def test_filter_announces_availability_once():
    rows = [Candidate(id="a", tier="small", model="openai/gpt-4o-mini", provider="openrouter")]

    def boom(_provider: str):
        return None

    _, messages = filter_listed_candidates(rows * 3, offline=False, list_ids=boom)
    assert sum("availability not checked" in msg for msg in messages) == 1