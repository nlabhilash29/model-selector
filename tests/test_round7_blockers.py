"""Round 7 blockers: ranking shapes, name consistency, and mock config."""

from __future__ import annotations

from pathlib import Path

from model_selector.engine import _case_input_for_model
from model_selector.firstrun import confirm_setup, reject_mock_provider
from model_selector.graders.registry import grade
from model_selector.models import EvalCase, ModelOutput, TaskSpec
from model_selector.pii import fakify_written_case, redact_real_case


def _rank_task() -> TaskSpec:
    return TaskSpec(id="rank", name="Rank the playbooks", task_type="rank")


def test_ranking_live_shapes_score_in_order():
    task = _rank_task()
    case = EvalCase(
        id="1",
        task_id="rank",
        input={"options": ["B", "A", "C", "D"]},
        expected=["B", "A", "C"],
        source="synthetic",
    )
    shapes = [
        '[{"playbook": "B", "why": "first"}, {"playbook": "A"}, {"playbook": "C"}]',
        '[{"id": "B"}, {"id": "A"}, {"id": "C"}]',
        "B: Re-enrol MFA on the new phone\nA: Reset the password\nC: Check the VPN",
        '{"rankings": [{"playbook": "B"}, {"playbook": "A"}, {"playbook": "C"}]}',
        '{"ranked_playbooks": ["B", "A", "C"]}',
        '["B", "A", "C"]',
    ]
    for text in shapes:
        score = grade(task, case, ModelOutput(text=text))
        assert score.score == 1.0, text
        assert score.passed, text
    wrong = grade(task, case, ModelOutput(text="C: Check the VPN\nB: Re-enrol MFA\nA: Reset the password"))
    assert wrong.score < 1.0


def test_list_expected_answers_do_not_crash_case_choice():
    from model_selector.case_format import case_fits, step_format

    task = TaskSpec(id="rank", name="Rank the playbooks", task_type="rank", prompt="Rank the playbooks.")
    fmt = step_format(task)
    assert case_fits(["B", "A", "C"], fmt)
    from model_selector.modes import _distinct_cases

    cases = [
        EvalCase(id="1", task_id="rank", input="one", expected=["B", "A", "C"], source="synthetic"),
        EvalCase(id="2", task_id="rank", input="two", expected=["C", "B", "A"], source="synthetic"),
    ]
    assert len(_distinct_cases(cases)) == 2


def test_scorer_sees_the_same_names_the_model_saw():
    from model_selector.engine import _case_input_for_model
    from model_selector.pii import scrub_secrets

    written = EvalCase(
        id="1",
        task_id="extract",
        input="Alex Rivera asked for access",
        expected={"person": "Alex Rivera"},
        source="synthetic",
    )
    shown = _case_input_for_model(written)
    assert shown == written.input
    assert "[NAME]" not in str(scrub_secrets(shown))
    real = EvalCase(
        id="2",
        task_id="extract",
        input="Maria Gomez asked for access",
        expected={"person": "Maria Gomez"},
        source="real",
    )
    safe_input, safe_expected = redact_real_case(real.input, real.expected)
    assert _case_input_for_model(real) == safe_input
    assert safe_expected["person"] in str(safe_input) or "Person_1" in str(safe_expected)


def test_ranking_scores_object_lists_against_arrow_text():
    task = _rank_task()
    case = EvalCase(id="1", task_id="rank", input="vpn down", expected="C > B > A", source="synthetic")
    shapes = [
        '[{"id": "C"}, {"id": "B"}, {"id": "A"}]',
        '[{"label": "C"}, {"label": "B"}, {"label": "A"}]',
        '[{"name": "C"}, {"name": "B"}, {"name": "A"}]',
        '["C", "B", "A"]',
        "C > B > A",
        "C, B, A",
        '["C", "B", "A", "D"]',
    ]
    for text in shapes:
        score = grade(task, case, ModelOutput(text=text))
        assert score.score == 1.0, text
        assert score.passed, text


def test_written_cases_keep_the_same_fake_names_and_are_not_marked_name():
    incoming, expected = fakify_written_case(
        "Maria Gomez asked Ben Ortiz to call Sam Lee",
        {"person": "Maria Gomez", "owner": "Ben Ortiz"},
    )
    assert "[NAME]" not in str(incoming)
    assert "[NAME]" not in str(expected)
    assert "Maria Gomez" not in str(incoming)
    assert expected["person"] in str(incoming)
    case = EvalCase(id="1", task_id="extract", input=incoming, expected=expected, source="synthetic")
    assert _case_input_for_model(case) == incoming


def test_real_case_redacts_input_and_expected_the_same_way():
    safe_input, safe_expected = redact_real_case(
        "Maria Gomez asked for VPN access",
        {"person": "Maria Gomez"},
    )
    assert "Maria Gomez" not in str(safe_input)
    assert "Maria Gomez" not in str(safe_expected)
    assert safe_expected["person"] in str(safe_input) or safe_expected["person"] == "Person_1"
    case = EvalCase(
        id="1",
        task_id="extract",
        input="Maria Gomez asked for VPN access",
        expected={"person": "Maria Gomez"},
        source="real",
    )
    shown = _case_input_for_model(case)
    assert "Maria Gomez" not in str(shown)


def test_config_file_is_announced_and_mock_is_refused(tmp_path: Path, capsys):
    path = tmp_path / "model-selector.yaml"
    cfg = {
        "budget_usd": 2.0,
        "provider": "mock",
        "reasoning_model": "mock-frontier",
        "targets": {"default": {"accuracy": 0.8, "latency_ms": 2000}},
        "ranking": {"priority": "accuracy", "limits": {"accuracy": "must_meet"}},
    }
    confirm_setup(cfg, repos=[], offline=True, interactive=False, config_path=path)
    shown = capsys.readouterr().out
    assert "Using settings from model-selector.yaml" in shown
    assert "provider: mock" in shown
    from model_selector.modes import audit

    path.write_text(
        "budget_usd: 2.0\nprovider: mock\nreasoning_model: mock-frontier\n"
        "targets:\n  default:\n    accuracy: 0.8\n    latency_ms: 2000\n"
        "ranking:\n  priority: accuracy\n  limits: {accuracy: must_meet, cost: must_meet, latency: must_meet}\n",
        encoding="utf-8",
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("print('hi')\n", encoding="utf-8")
    try:
        audit(repo, out_dir=tmp_path / "out", config_path=path, offline=False)
        refused = ""
    except RuntimeError as exc:
        refused = str(exc)
    printed = capsys.readouterr().out
    assert "Using settings from model-selector.yaml" in printed
    assert "test-only" in refused
    try:
        reject_mock_provider(cfg, offline=False)
        raised = False
    except RuntimeError as exc:
        raised = "test-only" in str(exc)
    assert raised
    reject_mock_provider(cfg, offline=True)
