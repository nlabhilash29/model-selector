"""Empty-answer retry, failed-call reasons, plain names, and catalog hosts."""

from __future__ import annotations

import pytest

from model_selector.budget import SpendTracker
from model_selector.callguard_catalog import authorize_catalog_http
from model_selector.display_names import finalize_display_name
from model_selector.engine import _error_detail, _run_candidate
from model_selector.models import Candidate, EvalCase, ModelOutput, TaskSpec
from model_selector.report.render import _failed_calls_note, render_html, render_markdown


class _Scripted:
    """Returns empty text until the request has the room it asks for."""

    def __init__(self, needs_tokens: int | None, error: str | None = None) -> None:
        self.needs_tokens = needs_tokens
        self.error = error
        self.seen: list[tuple[int, str | None]] = []

    def complete(self, candidate, task, case_input, prompt):
        self.seen.append((int(candidate.max_tokens or 0), candidate.reasoning_effort))
        if self.error:
            return ModelOutput(error=self.error)
        if self.needs_tokens is None or (candidate.max_tokens or 0) < self.needs_tokens:
            return ModelOutput(text="")
        return ModelOutput(text="A")


def _run(provider, n=8):
    task = TaskSpec(id="step", name="Diagnosis", task_type="pick_one", choices=["A", "B"])
    cases = [EvalCase(id=str(i), task_id="step", input=f"case {i}", expected="A", source="synthetic") for i in range(n)]
    cand = Candidate(id="c", tier="small", model="vendor/model", provider="mock")
    return _run_candidate(task, cases, cand, 1, provider, SpendTracker(1.0), {"early_prune": False}, offline=True)


def test_empty_answer_is_retried_with_more_room():
    provider = _Scripted(needs_tokens=4096)
    result = _run(provider)
    assert result.n_scored == 8
    assert result.metrics.get("empty_answers") is None
    assert result.metrics["empty_retries"] == 1
    # One wasted call, then every later case starts with the larger allowance.
    assert len(provider.seen) == 9
    assert provider.seen[0] == (512, None)
    assert set(provider.seen[1:]) == {(4096, "low")}


def test_retries_stop_when_they_do_not_help():
    provider = _Scripted(needs_tokens=None)
    result = _run(provider)
    assert result.metrics["empty_answers"] == 8
    assert result.metrics["empty_retries"] == 2
    assert len(provider.seen) == 10
    assert result.invalid


def test_mostly_empty_model_is_not_eligible():
    class _OneAnswer(_Scripted):
        def complete(self, candidate, task, case_input, prompt):
            return ModelOutput(text="A" if "case 0" in str(case_input) else "")

    result = _run(_OneAnswer(needs_tokens=None))
    assert result.n_scored == 1
    assert result.invalid
    assert not result.clears_bar


@pytest.mark.parametrize(
    "error, expected",
    [
        ("provider returned HTTP 401", "the API key was rejected (HTTP 401)"),
        ("provider returned HTTP 402", "not enough credit (HTTP 402)"),
        ("provider returned HTTP 400 unsupported temperature", "the request was rejected (HTTP 400, unsupported temperature)"),
        ("provider returned HTTP 503", "provider error (HTTP 503)"),
        ("provider returned HTTP 429 unsupported provider", "rate limited (HTTP 429)"),
        ("missing OPENROUTER_API_KEY", "missing OPENROUTER_API_KEY"),
        ("took longer than 60 seconds", "timed out"),
    ],
)
def test_error_detail(error, expected):
    assert _error_detail(error) == expected


def test_reports_say_why_calls_failed():
    result = _run(_Scripted(needs_tokens=None, error="provider returned HTTP 402"))
    row = result.to_dict()
    row["model"] = "vendor/model"
    assert "not enough credit (HTTP 402): 8" in _failed_calls_note(row)
    run = {"decisions": [{"task_id": "step", "task_type": "pick_one", "name": "Diagnosis", "evidence": {"candidates": [row]}, "pick": {}}]}
    assert "not enough credit (HTTP 402)" in render_markdown(run, title="t")
    assert "not enough credit (HTTP 402)" in render_html(run, title="t")


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Gemma 4 26B A4b It", "Gemma 4 26B A4B IT"),
        ("R1 0528", "R1"),
        ("Claude Sonnet 4 20250514", "Claude Sonnet 4"),
        ("GPT-4o (2024-08-06)", "GPT-4o"),
        ("Gemini 2.5 Pro Preview 05-06", "Gemini 2.5 Pro Preview"),
        ("Kimi K2 2507", "Kimi K2"),
        ("Llama 3.3 70B Instruct", "Llama 3.3 70B Instruct"),
        ("GPT-5.6 Luna", "GPT-5.6 Luna"),
    ],
)
def test_plain_names(raw, expected):
    assert finalize_display_name(raw) == expected


def test_catalog_rejects_unknown_hosts():
    for url in ("https://attacker.example/v1/models", "https://attacker.example/openai/models?api-version=1"):
        with pytest.raises(RuntimeError, match="catalog lookup"):
            authorize_catalog_http(method="GET", url=url)


def test_catalog_allows_configured_gateway_only_on_its_own_path(monkeypatch):
    monkeypatch.setenv("LITELLM_BASE_URL", "http://localhost:4000/v1")
    authorize_catalog_http(method="GET", url="http://localhost:4000/v1/models")
    for url in ("http://localhost:4001/v1/models", "http://localhost:4000/other/models"):
        with pytest.raises(RuntimeError, match="catalog lookup"):
            authorize_catalog_http(method="GET", url=url)


def test_a_retried_case_counts_both_calls_and_keeps_the_bigger_limit():
    from model_selector.engine import decide_task

    class _Timed(_Scripted):
        def complete(self, candidate, task, case_input, prompt):
            output = super().complete(candidate, task, case_input, prompt)
            output.latency_ms = 100.0
            return output

    result = _run(_Timed(needs_tokens=4096), n=1)
    assert result.latency_p50_ms == 200.0
    assert result.metrics["answered_with"] == {"max_tokens": 4096, "reasoning_effort": "low"}
    task = TaskSpec(id="step", name="Diagnosis", task_type="pick_one", choices=["A", "B"], quality_bar=0.8)
    cand = Candidate(id="c", tier="small", model="vendor/model", provider="mock")
    decision = decide_task(task, [result], {}, [cand])
    assert decision.pick["max_tokens"] == 4096
    assert decision.pick["reasoning_effort"] == "low"
