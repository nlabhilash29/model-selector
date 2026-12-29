"""Derived pick-one labels and watch with nothing to run."""

from __future__ import annotations

import pytest

from model_selector.engine import _fill_missing_choices
from model_selector.gates import configure
from model_selector.models import EvalCase, TaskSpec


def _cases(*expected):
    return {"a": [EvalCase(id=str(i), task_id="a", input="x", expected=value) for i, value in enumerate(expected)]}


def test_pick_one_takes_labels_from_cases():
    task = TaskSpec(id="a", name="Classify", task_type="pick_one")
    _fill_missing_choices([task], _cases("bug", "question", "bug"))
    assert task.choices == ["bug", "question"]


@pytest.mark.parametrize("expected", [("bug", "bug"), ("x" * 80, "y"), ({"label": "a"}, "b")])
def test_no_labels_are_guessed_from_unsuitable_cases(expected):
    task = TaskSpec(id="a", name="Classify", task_type="pick_one")
    _fill_missing_choices([task], _cases(*expected))
    assert not task.choices


def test_watch_stops_without_cases(tmp_path):
    from model_selector.modes import watch

    configure(flags={"watch"}, approver="test", audit_path=tmp_path / "a.jsonl")
    with pytest.raises(RuntimeError, match="No saved test cases"):
        watch(tmp_path / "missing", tmp_path / "none.yaml", out_dir=tmp_path / "out", offline=True)


def test_watch_takes_models_from_the_decisions_file():
    from model_selector.modes import _candidates_from_decisions

    previous = {
        "tasks": [
            {
                "task_id": "a",
                "pick": {"model": "vendor/one", "provider": "openrouter", "tier": "small"},
                "fallback": {"model": "vendor/two"},
                "evidence": {"candidates": [{"candidate_id": "a:vendor/three"}, {"candidate_id": "a:vendor/one"}]},
            }
        ]
    }
    found = _candidates_from_decisions(previous, [TaskSpec(id="a", name="A", task_type="pick_one")], {})
    assert [c.model for c in found["a"]] == ["vendor/one", "vendor/two", "vendor/three"]
    assert {c.provider for c in found["a"]} == {"openrouter"}
