"""Batch r16: generic extraction matching, Q8 gateway filter, display names, empty answers."""

from __future__ import annotations

import json

import pytest

from model_selector.engine import _error_reason
from model_selector.graders.registry import grade
from model_selector.modelcheck import filter_listed_candidates
from model_selector.models import Candidate, EvalCase, ModelOutput, TaskSpec
from model_selector.modes import _run_plan_screen
from model_selector.providers.openrouter import _from_chat
from model_selector.report.render import plain_model_name


def _extract_task() -> TaskSpec:
    return TaskSpec(id="extract", name="Extract person and app", task_type="extraction")


def test_extraction_extracted_data_person_name_and_app_object():
    task = _extract_task()
    case = EvalCase(
        id="ministral-1",
        task_id="extract",
        input="request",
        expected={"person.name": "Alex Rivera", "app": "Figma"},
        source="synthetic",
    )
    payload = {
        "extracted_data": {
            "person": {"name": "Alex Rivera", "email": "alex@example.com"},
            "app": {"name": "Figma", "id": "figma"},
        }
    }
    score = grade(task, case, ModelOutput(text=json.dumps(payload)))
    assert score.passed, score.detail


def test_extraction_extractions_list_of_records():
    task = _extract_task()
    case = EvalCase(
        id="ministral-2",
        task_id="extract",
        input="request",
        expected={"person": "Ben", "app": "Salesforce"},
        source="synthetic",
    )
    payload = {"extractions": [{"person": "Ben", "app": "Salesforce", "goal": "admin"}]}
    score = grade(task, case, ModelOutput(text=json.dumps(payload)))
    assert score.passed, score.detail


def test_extraction_deep_single_key_wrappers():
    task = _extract_task()
    case = EvalCase(
        id="deep-wrap",
        task_id="extract",
        input="request",
        expected={"person.name": "Alex Rivera"},
        source="synthetic",
    )
    payload = {"response": {"output": {"person": {"name": "Alex Rivera"}}}}
    score = grade(task, case, ModelOutput(text=json.dumps(payload)))
    assert score.passed, score.detail


def test_extraction_list_of_one_under_random_key():
    task = _extract_task()
    case = EvalCase(
        id="list-one",
        task_id="extract",
        input="request",
        expected={"app": "Figma"},
        source="synthetic",
    )
    payload = {"xyzzy": [{"app": "Figma"}]}
    score = grade(task, case, ModelOutput(text=json.dumps(payload)))
    assert score.passed, score.detail


def test_extraction_marks_unexpected_shape_when_fields_unreadable():
    task = _extract_task()
    case = EvalCase(
        id="shape",
        task_id="extract",
        input="request",
        expected={"person.name": "Alex Rivera", "app": "Figma"},
        source="synthetic",
    )
    score = grade(task, case, ModelOutput(text=json.dumps({"totally": {"other": {"keys": 1}}})))
    assert score.detail.get("unexpected_shape") is True


def test_q8_hides_model_missing_from_gateway_list():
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
    clef = {
        "candidate": {
            "model": "cloudflare/clef-flash",
            "provider": "openrouter-decisions",
            "tier": "decision",
            "supports_decisions": True,
        }
    }
    plan = {"tasks": [{"task_id": "group_3", "suggestions": [mercury, clef]}]}
    cases = [EvalCase(id="1", task_id="group_3", input="x", expected="Incident", source="synthetic")]

    def listed(provider: str):
        if provider == "openrouter-decisions":
            return ["cloudflare/clef-flash"]
        return ["cloudflare/clef-flash"]

    import model_selector.modes as modes

    original = modes._drop_unlisted_models

    def patched(suggestions, *, offline):
        from model_selector.models import Candidate

        built = []
        for item in suggestions:
            cand = item.get("candidate") or {}
            built.append(
                Candidate.from_dict(
                    {
                        **cand,
                        "tier": cand.get("tier", "decision"),
                        "id": cand.get("id") or f"{cand.get('model')}:{cand.get('provider')}",
                    }
                )
            )
        kept_rows, messages = filter_listed_candidates(built, offline=False, list_ids=listed)
        kept_keys = {(c.model, c.provider) for c in kept_rows}
        kept, dropped = [], []
        for item in suggestions:
            cand = item.get("candidate") or {}
            key = (str(cand.get("model")), str(cand.get("provider")))
            if key in kept_keys:
                kept.append(item)
            else:
                dropped.append({"model": cand.get("model"), "reason": "not listed"})
        return kept, dropped, messages

    modes._drop_unlisted_models = patched
    try:
        screen, _total = _run_plan_screen({"budget_usd": 5.0, "repeats": 1, "offline": False}, [task], plan, {"group_3": cases})
    finally:
        modes._drop_unlisted_models = original

    # A skipped model is named in the notes, never among the models selected.
    assert "mercury" not in screen.lower().split("\nnotes", 1)[0]
    assert "Clef" in screen or "clef" in screen.lower()


def test_plain_model_name_uses_gateway_label(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "model_selector.display_names.gateway_model_display_names",
        lambda _provider: {"mistralai/ministral-8b-2512": "Ministral 8B"},
    )
    assert plain_model_name("mistralai/ministral-8b-2512", "small", "openrouter") == "Ministral 8B"


def test_openrouter_does_not_use_reasoning_when_content_empty():
    from model_selector.providers.openrouter import _from_chat

    message = {"content": "", "reasoning": "The summary is complete."}
    out = _from_chat({"choices": [{"message": message}], "usage": {}}, 1.0)
    assert out.text == ""


def test_empty_answer_error_is_plain():
    assert _error_reason("returned empty answers") == "returned empty answers"