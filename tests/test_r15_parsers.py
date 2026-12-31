"""Batch r15: ranking shapes, extraction flatten, gateway filter, Q8 budget keys."""

from __future__ import annotations

import json

from model_selector.adapters.code_edit import CodeEditAdapter
from model_selector.engine import _candidate_for_call, _error_reason, _model_unavailable_on_gateway
from model_selector.graders.registry import grade
from model_selector.modelcheck import filter_listed_candidates
from model_selector.models import Candidate, EvalCase, ModelOutput, TaskSpec
from model_selector.modes import _plan_screen_actions, _run_plan_screen
from model_selector.taskshape import ranking_list


def _rank_case() -> tuple[TaskSpec, EvalCase]:
    task = TaskSpec(id="rank", name="Rank playbooks", task_type="rank")
    case = EvalCase(
        id="1",
        task_id="rank",
        input={"options": ["A", "B", "C"]},
        expected=["B", "C", "A"],
        source="synthetic",
    )
    return task, case


def test_ranking_option_letter_wins_over_playbook_title():
    task, case = _rank_case()
    payload = {
        "ranked": [
            {"option": "B", "playbook": "Long title for B"},
            {"option": "C", "playbook": "Long title for C"},
            {"option": "A", "playbook": "Long title for A"},
        ]
    }
    score = grade(task, case, ModelOutput(text=json.dumps(payload)))
    assert score.score == 1.0, score.detail


def test_ranking_accepts_score_pairs_best_first():
    task, case = _rank_case()
    case.expected = ["C", "A", "B"]
    payload = [["C", 5], ["A", 2], ["B", 1]]
    score = grade(task, case, ModelOutput(text=json.dumps(payload)))
    assert score.score == 1.0, score.detail


def test_ranking_accepts_score_dict_best_first():
    ordered = ranking_list({"C": 5, "A": 2, "B": 1}, ["A", "B", "C"])
    assert ordered == ["C", "A", "B"]


def test_extraction_alex_rivera_figma_nested_and_wrapped():
    task = TaskSpec(id="extract", name="Extract person and app", task_type="extraction")
    case = EvalCase(
        id="alex-figma",
        task_id="extract",
        input="Jordan Hale needs admin access to Figma",
        expected={"person": {"name": "Alex Rivera"}, "app": "Figma"},
        source="synthetic",
    )
    fenced = (
        '```json\n'
        '{"result": {"person": {"name": "Alex Rivera", "email": "alex@example.com"}, "app": "Figma"}}'
        "\n```"
    )
    score = grade(task, case, ModelOutput(text=fenced))
    assert score.passed, score.detail


def test_mercury_dropped_before_q8_listing():
    kept, messages = filter_listed_candidates(
        [
            Candidate(
                id="group_3:decision-mercury",
                tier="decision",
                model="decision-mercury",
                provider="openrouter-decisions",
            )
        ],
        offline=False,
        list_ids=lambda name: ["cloudflare/clef-flash"] if name == "openrouter-decisions" else [],
    )
    assert not kept
    assert messages


def test_single_404_marks_model_unavailable():
    assert _model_unavailable_on_gateway("provider returned HTTP 404")


def test_cut_off_error_reason_is_plain():
    assert "cut off" in _error_reason("answer was cut off")


def test_rank_tasks_raise_max_tokens_floor():
    task = TaskSpec(id="rank", name="Rank", task_type="rank")
    cand = Candidate(id="c", tier="small", model="openai/gpt-4o-mini", provider="openrouter", max_tokens=512)
    bumped = _candidate_for_call(cand, task)
    assert (bumped.max_tokens or 0) >= 2400


def test_over_budget_plan_screen_offers_y_for_fewer_cases():
    task = TaskSpec(id="group_1", name="Classify", task_type="pick_one")
    cases = [EvalCase(id=str(i), task_id="group_1", input=f"case {i}", expected="Incident") for i in range(10)]
    plan = {
        "tasks": [
            {
                "task_id": "group_1",
                "suggestions": [{"candidate": {"model": "openai/gpt-4o", "provider": "openrouter", "cost_per_request": 0.05}}],
            }
        ]
    }
    _screen, total = _run_plan_screen({"budget_usd": 0.2, "repeats": 1, "offline": True}, [task], plan, {"group_1": cases})
    keys = {key for key, _label in _plan_screen_actions({"budget_usd": 0.2, "repeats": 1}, [task], plan, {"group_1": cases}, total)}
    assert "f" in keys and "y" in keys  # f fits the budget; y accepts a new one.


def test_apply_review_step_names_still_plain():
    review = CodeEditAdapter(repo=__import__("pathlib").Path(".")).review(
        {"tasks": [{"task_id": "group_4", "pick": {"model": "openai/gpt-4o-mini"}, "why": "ok"}]}
    )
    assert "group_4" not in review.split("\n")[4]