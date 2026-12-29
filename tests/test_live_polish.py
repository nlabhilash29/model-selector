"""Small live-run polish: plain labels, ranking titles, gateway skips."""

from __future__ import annotations

import json
from pathlib import Path

from model_selector.adapters.code_edit import CodeEditAdapter
from model_selector.graders.registry import grade
from model_selector.modelcheck import filter_listed_candidates
from model_selector.models import Candidate, EvalCase, ModelOutput, TaskSpec
from model_selector.modes import _failed_call_phrase
from model_selector.report.render import plain_answer_label, render_markdown
from model_selector.workspace import write_eval_files


def test_report_answer_labels_use_step_and_plain_model():
    run = {
        "decisions": [
            {
                "task_id": "group_1",
                "group_name": "Classify the request",
                "task_type": "pick_one",
                "pick": {"model": "decision-clef"},
                "tested_with": [
                    {
                        "input": "VPN is down",
                        "expected": "Incident",
                        "from": "synthetic",
                        "answers": [{"model": "group_1:decision-clef", "answer": "Incident"}],
                    }
                ],
            }
        ]
    }
    text = render_markdown(run, title="t")
    assert "group_1:decision-clef" not in text
    assert "Classify the request, Clef Flash" in text


def test_plain_answer_label_helper():
    assert plain_answer_label("group_3:decision-mercury", "Rank the playbooks") == "Rank the playbooks, Mercury Decide"


def test_apply_review_uses_plain_step_not_group_id():
    doc = {
        "tasks": [
            {
                "task_id": "group_2",
                "group_name": "group_2",
                "pick": {"model": "openai/gpt-4o-mini"},
                "why": "Met the target.",
                "call_sites": [{"file": "a.py", "line": 1, "model": "openai/gpt-4o"}],
            }
        ]
    }
    review = CodeEditAdapter(repo=Path(".")).review(doc)
    assert "group_2" not in review.split("| ---")[0]
    assert "Step 2" in review


def test_ranking_maps_titles_to_option_letters():
    task = TaskSpec(id="rank", name="Rank", task_type="rank")
    case = EvalCase(
        id="1",
        task_id="rank",
        input={
            "options": [
                {"id": "A", "title": "Playbook Alpha"},
                {"id": "B", "title": "Playbook Beta"},
                {"id": "C", "title": "Playbook Gamma"},
            ]
        },
        expected=["B", "C", "A"],
        source="synthetic",
    )
    payload = {
        "ranked": [
            {"title": "Playbook Beta"},
            {"title": "Playbook Gamma"},
            {"title": "Playbook Alpha"},
        ]
    }
    score = grade(task, case, ModelOutput(text=json.dumps(payload)))
    assert score.score == 1.0, score.detail


def test_model_unavailable_on_gateway_detects_404():
    from model_selector.engine import _model_unavailable_on_gateway

    assert _model_unavailable_on_gateway("provider returned HTTP 404")


def test_decision_models_use_decisions_gateway_list():
    kept, messages = filter_listed_candidates(
        [Candidate(id="group_1:decision-mercury", tier="decision", model="inception/mercury-decide", provider="openrouter-decisions")],
        offline=False,
        list_ids=lambda name: ["cloudflare/clef-flash"] if name == "openrouter-decisions" else None,
    )
    assert kept == []
    assert messages and "mercury-decide" in messages[0].lower()


def test_failed_call_phrase_singular():
    assert _failed_call_phrase(1) == "1 call failed"
    assert _failed_call_phrase(2) == "2 calls failed"


def test_extraction_flattens_nested_person_name():
    task = TaskSpec(id="extract", name="Extract", task_type="extraction")
    case = EvalCase(
        id="1",
        task_id="extract",
        input="note",
        expected={"person": "Jordan Hale", "app": "Figma"},
        source="synthetic",
    )
    score = grade(
        task,
        case,
        ModelOutput(text=json.dumps({"person": {"name": "Jordan Hale"}, "app": "Figma"})),
    )
    assert score.passed, score.detail


def test_manifest_tasks_use_fakify_not_name_placeholder(tmp_path: Path):
    task = TaskSpec(id="group_1", name="Jordan Hale asked for access", task_type="extraction")
    cases = [
        EvalCase(
            id="1",
            task_id="group_1",
            input="Jordan Hale needs admin access to Figma",
            expected={"person": "Jordan Hale", "app": "Figma"},
            source="synthetic",
        )
    ]
    write_eval_files(tmp_path / "evals", [task], {"group_1": cases})
    manifest = json.loads((tmp_path / "evals" / "manifest.json").read_text(encoding="utf-8"))
    blob = json.dumps(manifest)
    assert "[NAME]" not in blob
    assert "Jordan Hale" not in blob
    assert any(name in blob for name in ("Alex Rivera", "Casey Nguyen", "Morgan Patel", "Quinn Adler", "Riley Chen"))