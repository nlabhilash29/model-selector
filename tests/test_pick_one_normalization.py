"""Pick-one grading normalization, prompt tightening, pacing and error reasons."""

from __future__ import annotations

import httpx

from model_selector.graders.registry import grade
from model_selector.models import EvalCase, ModelOutput, TaskSpec
from model_selector.providers import http_util
from model_selector.providers.base import render_prompt

APPROVAL = ["no approval needed", "manager only", "manager then cost-centre owner", "sponsor then IT Security", "app owner"]
POLICY = ["Allow", "Needs confirmation", "Needs approval", "Hand off", "Block"]


def _grade(text, expected, choices):
    task = TaskSpec(id="t", name="t", task_type="pick_one", choices=choices)
    case = EvalCase(id="c", task_id="t", input="x", expected=expected)
    return grade(task, case, ModelOutput(text=text, parsed=None, latency_ms=1, cost_usd=0.0))


def test_markdown_answer_is_accepted():
    assert _grade("**No approval needed.**\n\n**Reasoning:**\n- The policy answer is Allow", "no approval needed", APPROVAL).passed


def test_trailing_period_quotes_and_case_are_ignored():
    assert _grade("No approval needed.", "no approval needed", APPROVAL).passed
    assert _grade('"Manager only"', "manager only", APPROVAL).passed
    assert _grade("`needs approval`", "Needs approval", POLICY).passed
    assert _grade("  HAND OFF  ", "Hand off", POLICY).passed


def test_single_option_inside_short_sentence_is_accepted():
    assert _grade("The answer is manager then cost-centre owner.", "manager then cost-centre owner", APPROVAL).passed
    assert _grade("## Answer\n\n**proceed to provide**", "proceed to provide", ["proceed to provide", "ticket laptop requirements", "offer repair already installed", "send to Software Asset Management"]).passed


def test_longer_label_wins_over_label_contained_in_it():
    assert _grade("Route: manager then cost-centre owner", "manager then cost-centre owner", APPROVAL).passed
    assert not _grade("Route: manager then cost-centre owner", "manager only", APPROVAL).passed


def test_two_different_options_are_not_accepted():
    assert not _grade("Either Allow or Block could apply.", "Allow", POLICY).passed


def test_wrong_option_stays_wrong():
    assert not _grade("**Block.**", "Allow", POLICY).passed
    assert not _grade("I cannot decide.", "Allow", POLICY).passed


def test_negated_option_is_not_accepted():
    assert not _grade("This is not Allow.", "Allow", POLICY).passed


def test_json_answer_still_works():
    task = TaskSpec(id="gw", name="gw", task_type="pick_one", choices=["Service Request", "Incident"])
    case = EvalCase(id="c", task_id="gw", input="x", expected="Service Request")
    assert grade(task, case, ModelOutput(text='{"type": "Service Request"}', parsed={"type": "Service Request"})).passed


def test_pick_one_prompt_asks_for_only_the_option():
    task = TaskSpec(id="t", name="t", task_type="pick_one", question="Who approves?", choices=APPROVAL)
    prompt = render_prompt(task, {"app": "Claude"})
    assert "Reply with only that option" in prompt
    assert "Do not add an explanation, markdown, quotes, or punctuation." in prompt


class _Resp:
    def __init__(self, status, text="", headers=None):
        self.status_code = status
        self.text = text
        self.headers = headers or {}
        self.content = text.encode()

    def json(self):
        return {"ok": True}


def test_daily_quota_429_is_not_retried(monkeypatch):
    calls = []

    def fake_send(method, url, headers, timeout, json_body=None, params=None):
        calls.append(url)
        return _Resp(429, '{"error":{"message":"Rate limit reached ... on requests per day (RPD): Limit 100, Used 100"}}')

    monkeypatch.setattr(http_util, "_send", fake_send)
    monkeypatch.setattr(http_util, "_check_url", lambda url: None)
    monkeypatch.setattr(http_util.time if hasattr(http_util, "time") else __import__("time"), "sleep", lambda s: None)
    from model_selector.callguard import call_purpose, record_approval

    record_approval("plan", {})
    record_approval("spend", {})
    try:
        with call_purpose("benchmark"):
            http_util.post_json("https://api.groq.com/openai/v1/chat/completions", {}, {})
    except RuntimeError as exc:
        assert "daily quota exhausted" in str(exc)
    else:
        raise AssertionError("expected failure")
    assert len(calls) == 1


def test_transient_429_is_retried_with_backoff(monkeypatch):
    calls = []
    sleeps = []

    def fake_send(method, url, headers, timeout, json_body=None, params=None):
        calls.append(url)
        if len(calls) < 2:
            return _Resp(429, '{"error":"slow down"}', {"retry-after": "2"})
        return _Resp(200, "{}")

    monkeypatch.setattr(http_util, "_send", fake_send)
    monkeypatch.setattr(http_util, "_check_url", lambda url: None)
    monkeypatch.setattr(__import__("time"), "sleep", lambda s: sleeps.append(s))
    from model_selector.callguard import call_purpose, record_approval

    record_approval("plan", {})
    record_approval("spend", {})
    with call_purpose("benchmark"):
        assert http_util.post_json("https://openrouter.ai/api/v1/chat/completions", {}, {}) == {"ok": True}
    assert len(calls) == 2
    assert any(s >= 2 for s in sleeps)


def test_error_reason_labels():
    from model_selector.engine import _error_reason

    assert _error_reason("provider returned HTTP 429 (daily quota exhausted)") == "daily quota exhausted (HTTP 429)"
    assert _error_reason("provider returned HTTP 429") == "rate limited (HTTP 429)"
    assert _error_reason("provider returned HTTP 400") == "provider HTTP 400"
    assert _error_reason("no_code_rule") == "no code rule registered"
    assert _error_reason("took longer than 60 seconds") == "took longer than 60 seconds"
