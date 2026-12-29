"""Flag likely wrong expected answers, and price Anthropic's own model ids."""

from __future__ import annotations

from model_selector.models import Candidate
from model_selector.pricing import token_prices
from model_selector.report.render import render_html, render_markdown, suspect_cases, write_report


def _row(model, answers):
    return {
        "task_id": "classify",
        "candidate_id": model,
        "outputs": [
            {"case_id": case, "expected": want, "answer": got, "passed": got == want, "error": None}
            for case, want, got in answers
        ],
    }


def _run(first, second):
    return {"results": [_row("a", first), _row("b", second)], "decisions": []}


def test_a_case_every_model_answers_differently_is_flagged(tmp_path, capsys):
    run = _run(
        [("1", "billing", '{"answer": "bug"}'), ("2", "bug", "bug")],
        [("1", "billing", "bug"), ("2", "bug", "bug")],
    )
    notes = suspect_cases(run)
    assert [(n["case"], n["expected"], n["answered"]) for n in notes] == [("1", "billing", "bug")]
    write_report(tmp_path, run)
    assert "Check this test case" in capsys.readouterr().err
    assert "## Check these test cases" in render_markdown(run, title="t")
    assert "Check these test cases" in render_html(run, title="t")


def test_disagreement_or_a_single_model_is_not_flagged():
    split = _run([("1", "billing", "bug"), ("2", "bug", "bug")], [("1", "billing", "billing"), ("2", "bug", "bug")])
    assert not suspect_cases(split)
    alone = {"results": [_row("a", [("1", "billing", "bug"), ("2", "bug", "bug")])]}
    assert not suspect_cases(alone)


def test_anthropic_ids_are_not_priced_as_the_top_tier():
    def price(model):
        return token_prices(Candidate(id="x", tier="frontier", model=model, provider="anthropic"))

    assert price("claude-haiku-4-5")[1] <= 5.0
    assert price("claude-haiku-4-5-20251001") == price("claude-haiku-4-5")
    assert price("claude-sonnet-4-6") == (3.0, 15.0)
