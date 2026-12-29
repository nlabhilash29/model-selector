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


def test_cases_per_step_flag_trims_only_when_given():
    from model_selector.runstate import limit_to_cases_override, set_cases_override

    cases = {"a": [1, 2, 3]}
    assert limit_to_cases_override(cases) == cases
    set_cases_override(2)
    try:
        assert limit_to_cases_override(cases) == {"a": [1, 2]}
    finally:
        set_cases_override(None)


def test_another_providers_key_does_not_stand_in(monkeypatch):
    from model_selector.runstate import require_live_credentials

    for name in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    with pytest.raises(RuntimeError, match="API key"):
        require_live_credentials({"provider": "openai"})
    require_live_credentials({"provider": "bedrock"})
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    require_live_credentials({"provider": "openai", "candidates": [{"provider": "openrouter"}]})


def test_a_gateway_declared_in_the_config_counts(monkeypatch):
    from model_selector.providers import registry
    from model_selector.runstate import require_live_credentials

    monkeypatch.setattr(registry, "list_configured", lambda: [{"name": "my-gateway", "configured": True}])
    require_live_credentials({"provider": "openai", "providers": [{"name": "my-gateway"}]})
    require_live_credentials({"provider": "openai", "models": [{"provider": "my-gateway"}]})
