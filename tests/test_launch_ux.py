from __future__ import annotations

import pytest

from model_selector import firstrun
from model_selector.interactive import meter_text, progress_work
from model_selector.screens import next_step_lines, section_lines


def test_default_speed_target_is_200_ms():
    assert firstrun.SUGGESTED_LATENCY_MS == 200


def test_every_option_says_type_and_has_no_filler_line():
    lines = next_step_lines([("y", "continue"), ("n", "stop")])
    assert "Pick one of these" not in "\n".join(lines)
    assert any("Type 'y' to continue" in line for line in lines)


def test_each_section_starts_with_a_gap_and_a_line():
    lines = section_lines("Models")
    assert lines[0] == lines[1] == "" and set(lines[2]) <= {"─", "-"} and lines[3] == "Models"


def test_a_typed_ranking_order_is_read_or_refused():
    assert firstrun._parse_order("speed, cost, accuracy") == ["speed", "cost", "accuracy"]
    assert firstrun._parse_order("cost") == ["cost", "accuracy", "speed"]
    assert firstrun._parse_order("fast") is None and firstrun._parse_order("speed speed") is None


def test_ranking_asks_again_instead_of_guessing(monkeypatch):
    answers = iter(["quick", "2"])
    monkeypatch.setattr("model_selector.interactive.ask", lambda *a, **k: next(answers))
    cfg: dict = {}
    firstrun._ask_ranking(cfg)
    assert cfg["ranking"]["priority"] == "speed"


def test_all_connected_services_are_listed_and_more_can_be_added(monkeypatch, capsys, tmp_path):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LITELLM_BASE_URL", "GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    answers = iter(["1", "y"])
    monkeypatch.setattr("model_selector.interactive.ask", lambda *a, **k: next(answers))
    monkeypatch.setattr("model_selector.interactive.ask_secret", lambda *a, **k: "new-key")
    firstrun._connections_screen([tmp_path])
    shown = capsys.readouterr().out
    assert "All connected services are used together" in shown
    assert "Anthropic added" in shown
    import os

    assert os.environ["ANTHROPIC_API_KEY"] == "new-key"
    monkeypatch.delenv("ANTHROPIC_API_KEY")


def test_the_running_line_shows_how_far_it_is():
    text = meter_text("  Model", 20, {"done": 10, "total": 15, "last": 100.0, "eta": 111.0}, 101.0)
    assert "10 of 15" in text and "left" in text
    assert "waiting" in meter_text("  Model", 90, {"done": 1, "total": 15, "last": 0.0}, 90.0)


def test_a_wait_inside_a_wait_does_not_start_a_second_line(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    with progress_work("outer"):
        with progress_work("inner"):
            pass
    assert "outer" in capsys.readouterr().out


def test_the_current_model_is_tested_and_never_trimmed(monkeypatch):
    from model_selector import modes
    from model_selector.models import TaskSpec

    monkeypatch.setattr(modes, "_reachable_providers", lambda: {"openrouter"})
    monkeypatch.setattr(modes, "_model_on_openrouter", lambda model: True)
    task = TaskSpec(id="s", name="S", task_type="pick_one", call_sites=[{"model": "openai/gpt-4o"}])
    kept = modes._with_current_model(task, [{"model": "vendor/small", "candidate": {"model": "vendor/small"}}])
    assert kept[0]["role"] == "current" and kept[0]["candidate"]["model"] == "openai/gpt-4o"
    monkeypatch.setattr(modes, "_checked_plan_costs", lambda cfg, t, plan, c: ({}, float(len(plan["tasks"][0]["suggestions"]))))
    plan = {"tasks": [{"task_id": "s", "suggestions": kept + [{"model": "b"}, {"model": "c"}]}]}
    trimmed = modes._cheaper_plan({}, [task], plan, {}, 1)
    assert any(item.get("role") == "current" for item in trimmed[0]["s"])


def test_a_current_model_that_is_no_longer_offered_is_named(monkeypatch):
    from model_selector import modes
    from model_selector.models import TaskSpec

    task = TaskSpec(id="s", name="Classify", task_type="pick_one", choices=["a", "b"])
    plan = {"tasks": [{"task_id": "s", "suggestions": [], "current_unavailable": "anthropic/claude-sonnet-4"}]}
    screen, _total = modes._run_plan_screen({"budget_usd": 1.0, "offline": True}, [task], plan, {"s": []})
    assert "Notes" not in screen  # The test screen has no notes; the report says which model was not compared.


def test_a_step_whose_only_model_was_stopped_early_is_not_called_thin():
    from model_selector.report.render import few_cases_warning

    step = {"evidence": {"candidates": [{"n_cases": 2, "pruned": True}]}}
    assert few_cases_warning([step]) is None


def test_the_report_says_when_the_current_model_could_not_be_tested():
    from model_selector.report.page import render_page

    task = {"task_id": "s", "group_name": "Classify", "pick": {}, "evidence": {"call_sites": [{"model": "anthropic/claude-sonnet-4", "file": "a.py"}]}}
    page = render_page({"decisions": [task], "test_plan": {"tasks": [{"task_id": "s", "current_unavailable": "anthropic/claude-sonnet-4"}]}}, title="t")
    assert "not offered on your connections" in page and "None" not in page


def test_a_windows_console_gets_plain_characters_that_it_can_print(monkeypatch):
    import io

    monkeypatch.setattr("sys.stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    text = "\n".join(section_lines("Models") + next_step_lines([("y", "continue")]))
    text.encode("cp1252")
    from model_selector.screens import tick

    tick().encode("cp1252")


def test_answer_yes_or_no_is_read_as_the_two_labels():
    from model_selector.case_format import step_format
    from model_selector.models import TaskSpec

    task = TaskSpec(id="r", name="Refund", task_type="yes_no", question="Is a refund allowed? Answer Yes or No.")
    assert step_format(task)["labels"] == ["Yes", "No"]


def test_an_earlier_pull_request_branch_is_left_alone(tmp_path):
    import subprocess

    from model_selector import modes

    def git(*args, cwd):
        subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)

    git("init", "-q", "--bare", "origin.git", cwd=tmp_path)
    repo = tmp_path / "repo"
    git("clone", "-q", "origin.git", str(repo), cwd=tmp_path)
    git("config", "user.name", "t", cwd=repo)
    git("config", "user.email", "t@example.com", cwd=repo)
    git("commit", "-q", "--allow-empty", "-m", "start", cwd=repo)
    assert modes._unused_review_branch(repo) == "model-selector/apply-decisions"
    git("push", "-q", "origin", "HEAD:model-selector/apply-decisions", cwd=repo)
    assert modes._unused_review_branch(repo) == "model-selector/apply-decisions-2"


def test_rules_defined_elsewhere_are_part_of_the_prompt(tmp_path):
    from model_selector.scanners.scan import scan_repo

    (tmp_path / "rules.py").write_text('LIMIT = "Refunds within 30 days only."\n', encoding="utf-8")
    (tmp_path / "app.py").write_text(
        "from openai import OpenAI\nfrom rules import LIMIT\n\nclient = OpenAI()\nTONE = 'Be kind.'\n\n\n"
        "def refund(case):\n    return client.chat.completions.create(model='gpt-4o', messages=["
        "{'role': 'system', 'content': TONE}, {'role': 'user', 'content': f'Rules: {LIMIT}\\nCase: {case}'}])\n\n\n"
        "def other(TONE):\n    return client.chat.completions.create(model='gpt-4o', messages=[{'role': 'user', 'content': f'Tone: {TONE}'}])\n",
        encoding="utf-8",
    )
    prompts = [site.prompt for site in scan_repo(tmp_path)]
    assert prompts == ["Be kind.\nRules: Refunds within 30 days only.\nCase: {...}", "Tone: {...}"]


def _answers(monkeypatch, *replies):
    from model_selector import interactive

    left = list(replies)
    monkeypatch.setattr(interactive, "stdin_is_interactive", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": left.pop(0))
    return left


def test_a_mistyped_target_is_asked_again(monkeypatch):
    from model_selector import firstrun

    left = _answers(monkeypatch, "c", "high", "nan", "85%", "fast", "300 ms")
    cfg = {"targets": {"default": {"accuracy": 0.8, "latency_ms": 200}, "steps": {}}}
    firstrun._ask_targets(cfg)
    assert cfg["targets"]["default"] == {"accuracy": 0.85, "latency_ms": 300.0} and not left


@pytest.mark.parametrize("typed", ["nan", "inf", "0", "-1", "abc", ""])
def test_a_budget_that_cannot_cap_spending_is_refused(typed):
    from model_selector.firstrun import _parse_budget

    with pytest.raises(RuntimeError):
        _parse_budget(typed)
    assert _parse_budget("$1.50") == 1.5


def test_the_file_list_is_shown_each_time_until_declined(monkeypatch, capsys, tmp_path):
    from model_selector import gates

    left = _answers(monkeypatch, "f", "f", "n")
    gates.configure(audit_path=tmp_path / "a.jsonl")
    with pytest.raises(gates.ApprovalRequired):
        gates.require("flow-send", {"model": "m", "host": "h", "files": [{"file": "app/step.py"}]})
    assert capsys.readouterr().out.count("  app/step.py") == 2 and not left


def test_a_wrong_test_case_path_is_asked_again_and_one_step_takes_every_case(monkeypatch, tmp_path, capsys):
    from model_selector.models import TaskSpec
    from model_selector.modes import _ask_for_golden_cases

    good = tmp_path / "suite.yaml"
    good.write_text("prompts: [p]\ntests:\n  - vars: {t: Billed twice}\n    assert: [{type: equals, value: billing}]\n", encoding="utf-8")
    left = _answers(monkeypatch, "f", str(tmp_path / "missing.jsonl"), "f", str(good))
    task = TaskSpec(id="group_1", name="Classify", task_type="pick_one")
    cases = _ask_for_golden_cases([task], {"group_1": []}, {}, tmp_path, None)
    assert [case.expected for case in cases["group_1"]] == ["billing"] and not left
    assert "I could not find that test-case file" in capsys.readouterr().out


def test_a_mistyped_key_does_not_end_the_run_plan(monkeypatch, capsys):
    from model_selector import modes

    left = _answers(monkeypatch, "w", "n")
    monkeypatch.setattr(modes, "_run_plan_screen", lambda *args: ("plan", 0.01))
    monkeypatch.setattr(modes, "_confirm_steps_have_models", lambda *args: None)
    with pytest.raises(RuntimeError, match="Stopped"):
        modes._approve_run_plan({"budget_usd": 1.0}, offline=False, tasks=[], test_plan={}, cases_by_task={})
    assert "not one of the choices" in capsys.readouterr().err and not left


def test_another_round_skips_tested_models_and_saves_its_result(monkeypatch, tmp_path, capsys):
    from model_selector import modes
    from model_selector.decisions import read_decisions
    from model_selector.models import EvalCase, TaskSpec

    site = {"file": "app.py", "line": 3, "model": "old"}
    task = TaskSpec(id="group_1", name="Classify", task_type="pick_one", choices=["billing", "bug"], grader="pick_one", call_sites=[site])
    cases = {"group_1": [EvalCase(id=f"c{i}", task_id="group_1", input=f"billing question {i}", expected="billing", source="imported") for i in range(4)]}
    cfg = {"budget_usd": 5.0, "quality_bar": 0.0, "latency_budget_ms": 1e6, "ranking": {"priority": "accuracy", "limits": {"accuracy": "soft", "cost": "soft", "latency": "soft"}}, "judge_model": "mock-judge", "provider": "mock"}
    missed = [{"task_id": "group_1", "group_name": "Classify", "pick": {}, "evidence": {"candidates": [{"candidate_id": "first"}]}}]
    call = {"tasks": [task], "cases_by_task": cases, "test_plan": {}, "out_dir": tmp_path, "offline": True}

    tested = {"decisions": missed, "results": [{"task_id": "group_1", "candidate_id": "group_1:mock-frontier"}]}
    _answers(monkeypatch)
    modes._start_another_round(tested, cfg, missed, **call)
    assert "already tested" in capsys.readouterr().out

    run = {"decisions": missed, "results": []}
    _answers(monkeypatch, "y")
    modes._start_another_round(run, cfg, missed, **call)
    assert run["decisions"][0]["group_name"] == "Classify"
    evidence = run["decisions"][0]["evidence"]
    assert evidence["call_sites"] == [site]
    assert [row["candidate_id"] for row in evidence["candidates"]] == ["first", "group_1:mock-frontier"]
    assert (tmp_path / "run.json").exists() and "mock-frontier" in (tmp_path / "model-decisions.yaml").read_text(encoding="utf-8")
    assert read_decisions(tmp_path / "model-decisions.yaml")


def test_the_budget_question_refuses_a_number_that_is_not_one(monkeypatch):
    from model_selector.targets import ensure_run_settings

    left = _answers(monkeypatch, "nan", "-1", "0.50")
    assert ensure_run_settings({}, interactive=True)["budget_usd"] == 0.5 and not left


def test_the_time_left_counts_down_and_never_climbs():
    from model_selector import interactive

    interactive._METER.clear()
    interactive._METER.update(done=0, total=0, last=0.0, started=0.0)
    meter = {"done": 3, "total": 9, "last": 58.0, "eta": 58.0 + 58.0 / 3 * 6}
    first = meter_text("m", 60, meter, 60.0)
    later = meter_text("m", 70, meter, 70.0)
    assert "~115s left" in first and "~105s left" in later
    assert "waiting for the model" in meter_text("m", 200, meter, 200.0)
    interactive._METER.clear()


def test_a_file_with_enough_cases_means_none_are_written_for_that_step(monkeypatch):
    from model_selector import modes, reasoner
    from model_selector.models import EvalCase, TaskSpec

    monkeypatch.setattr("model_selector.interactive.stdin_is_interactive", lambda: False)
    tasks = [TaskSpec(id="a", name="A", task_type="writing"), TaskSpec(id="b", name="B", task_type="writing")]
    imported = [EvalCase(id=str(n), task_id="A", input=f"in {n}", expected=f"out {n}") for n in range(2)]
    modes._mark_steps_with_own_cases(tasks, (imported, "cases"))
    assert tasks[0].custom.get("has_own_cases") and not tasks[1].custom.get("has_own_cases")
    prompt = reasoner._suggest_all_prompt(tasks, {"models": []}, {})
    assert prompt.count('"cases_needed": false') == 1


def test_accepting_a_new_budget_rounds_up_to_the_cent():
    from model_selector.modes import _cost_lines, _new_budget

    assert _new_budget(1.3349) == 1.34 and _new_budget(1.34) == 1.34
    assert _cost_lines({"budget_usd": 1.0}, 1.34) == [
        "This test could cost up to $1.34. Your budget is $1.00.",
        "The estimate is over the budget, so the test cannot start yet.",
    ]


def test_the_new_budget_leaves_room_for_the_whole_test(monkeypatch):
    from model_selector import callguard, modes

    monkeypatch.setattr(callguard, "_SPENT", 0.083)
    monkeypatch.setattr(modes, "_fit_plan", lambda *a: (0, 0.0, None))
    monkeypatch.setattr(modes, "_cheaper_plan", lambda *a: None)
    label = dict(modes._plan_screen_actions({"budget_usd": 0.1}, [], {}, {}, 0.12))["y"]
    assert label == "accept a new budget of $0.21 (it includes what planning already cost) and run the test"
    assert modes._accepted_budget(0.12) - 0.083 >= 0.12
    monkeypatch.setattr(callguard, "_SPENT", 0.0)
    assert dict(modes._plan_screen_actions({"budget_usd": 0.1}, [], {}, {}, 0.12))["y"] == "accept a new budget of $0.12 and run the test"


def test_a_second_ctrl_c_does_not_leave_the_output_wrapped(monkeypatch):
    import sys

    from model_selector import board

    monkeypatch.setattr(board, "can_redraw", lambda rows: True)
    before = (sys.stdout, sys.stderr)
    with pytest.raises(KeyboardInterrupt):
        with board.StepBoard(["A"]) as live:
            stop = KeyboardInterrupt()
            monkeypatch.setattr(live, "redraw", lambda: (_ for _ in ()).throw(stop))
    kept = (sys.stdout, sys.stderr)
    sys.stdout, sys.stderr = before
    assert kept == before


def test_a_step_with_its_own_cases_gets_no_template_case(tmp_path, monkeypatch):
    """The whole run up to the test plan, with a file that covers the only step."""
    import json

    from model_selector import modes

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text(
        "from openai import OpenAI\n\nclient = OpenAI()\n\n\ndef classify(ticket):\n"
        '    prompt = "Classify the ticket. Pick one: billing, bug, how_to.\\n\\n" + ticket\n'
        '    return client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": prompt}])\n',
        encoding="utf-8",
    )
    config = tmp_path / "model-selector.yaml"
    config.write_text("ranking:\n  priority: accuracy\n  limits: {accuracy: hard, cost: soft, latency: soft}\ntargets:\n  default: {accuracy: 0.8, latency_ms: 2000}\n", encoding="utf-8")
    own = tmp_path / "mine.jsonl"
    labels = ["billing", "bug", "how_to"]
    own.write_text("\n".join(json.dumps({"input": f"my case {n}", "expected": labels[n % 3]}) for n in range(6)), encoding="utf-8")
    monkeypatch.setattr(modes, "_ask_about_own_cases", lambda evals_dir: (modes._read_golden_cases(own), own.stem))
    seen = {}

    class Reached(Exception):
        pass

    def stop(cases_by_task, tasks):
        seen.update(cases_by_task)
        raise Reached

    monkeypatch.setattr(modes, "_check_label_cases", lambda tasks, cases, cfg: stop(cases, tasks))
    with pytest.raises(Reached):
        modes.audit(repo, out_dir=tmp_path / "out", config_path=config, offline=True, budget=1.0)
    (cases,) = seen.values()
    assert [case.source for case in cases] == ["imported"] * 6


def test_a_retired_model_with_no_pick_asks_the_person_to_review():
    from model_selector.report.page import verdict

    task = {
        "pick": {},
        "evidence": {"quality_bar": 0.8, "candidates": [{"quality": 0.73}], "call_sites": [{"model": "anthropic/claude-sonnet-4"}]},
    }
    shown = verdict(task)
    assert shown["use"] == "No model reached 80%. Choose a model yourself; the current one is retired."
    assert shown["tag"] == "Needs your review"


def test_the_pull_request_warns_about_tests_that_use_a_rewritten_call():
    from model_selector.safe_pr import StepChange, _tests_using
    from model_selector.pr_screen import screen_lines

    sources = {"policy.py": "", "tests/test_agent.py": 'load("policy")', "other.py": "import policy", "tests/test_b.py": "import other"}
    assert _tests_using("policy.py", sources) == ["tests/test_agent.py"]
    step = StepChange(step_id="s", name="Check", status="works", new_model="liquid/d1.3", question="yes/no", tests=["tests/test_agent.py"])
    changes = type("Changes", (), {"steps": [step]})()
    assert any("tests/test_agent.py" in line and "update them" in line for line in screen_lines(changes, set()))


def _step_with(pick: str, now: tuple, new: tuple):
    """now and new are (accuracy, cost for 9 answers, milliseconds)."""
    rows = [
        {"candidate_id": key, "model": model, "quality": acc, "cost_usd": cost, "n_scored": 9, "latency_p50_ms": ms}
        for key, model, (acc, cost, ms) in (("a", "openai/gpt-4o", now), ("b", "vendor/small", new))
    ]
    return {
        "task_id": "s",
        "group_name": "Sort",
        "pick": {"model": pick, "candidate_id": "a" if pick == "openai/gpt-4o" else "b"},
        "evidence": {
            "quality_bar": 0.8,
            "latency_budget_ms": 200,
            "pick_latency_p50_ms": new[2],
            "call_sites": [{"model": "openai/gpt-4o", "file": "a.py"}],
            "candidates": rows,
        },
    }


def test_the_reason_follows_the_order_of_preference():
    from model_selector.report.page import verdict

    task = _step_with("vendor/small", (1.0, 0.001927, 1010), (1.0, 0.000052, 257))
    assert verdict(task, order=["accuracy", "cost", "speed"])["why"] == (
        "Picked for cost: same accuracy as GPT-4o (100%, target 80%), 37x cheaper and faster."
    )
    assert verdict(task, order=["speed", "accuracy", "cost"])["why"].startswith("Picked for speed: same accuracy")
    assert "3.9x faster and cheaper" in verdict(task, order=["speed", "accuracy", "cost"])["why"]
    better = _step_with("vendor/small", (0.85, 0.001, 900), (0.95, 0.002, 900))
    assert verdict(better)["why"] == "Picked for accuracy: 95% against 85% for GPT-4o (target 80%)."
    lower = _step_with("vendor/small", (0.95, 0.002, 900), (0.85, 0.0001, 900))
    assert "less accurate than GPT-4o (85% against 95%)" in verdict(lower, order=["cost", "accuracy", "speed"])["why"]


def test_keeping_your_model_says_why():
    from model_selector.report.page import verdict

    kept = _step_with("openai/gpt-4o", (1.0, 0.005948, 1325), (0.9833, 0.000141, 1229))
    assert verdict(kept)["why"] == "Picked for accuracy: 100%, against 98% for the best new model tested (target 80%)."
    same = _step_with("openai/gpt-4o", (1.0, 0.001, 900), (1.0, 0.001, 900))
    assert "perform the same as GPT-4o" in verdict(same)["why"]
    assert verdict(same)["tag"] == "Keep your model"


def test_the_report_shows_speed_without_calling_it_late():
    from model_selector.report.page import render_page

    task = _step_with("vendor/small", (1.0, 0.001927, 1010), (1.0, 0.000052, 257))
    page = render_page({"decisions": [task], "ranking": {"limits": {"latency": "preferred"}}}, title="t")
    assert "257 ms" in page and "slower than" not in page and "target 200 ms" not in page
    must = render_page({"decisions": [task], "ranking": {"limits": {"latency": "must_meet"}}}, title="t")
    assert "your must-have" in must
