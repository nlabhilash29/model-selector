"""Regressions from the box verification of the live audit screens."""

from __future__ import annotations

import json
from pathlib import Path

from model_selector.catalog.load import openrouter_chat_models
from model_selector.call_groups import _code_view, group_calls
from model_selector.firstrun import _strength, confirm_setup
from model_selector.live_catalog import short_catalog
from model_selector.modes import _require_real_cases, _run_plan_screen
from model_selector.models import EvalCase, TaskSpec
from model_selector.screens import next_step_lines

ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads((ROOT / "tests" / "fixtures" / "recorded" / "models.json").read_text(encoding="utf-8"))


def test_real_cases_are_required_and_filled():
    task = TaskSpec(id="group_1", name="Classify request", task_type="pick_one")
    cases = [
        EvalCase(id="a", task_id="group_1", input="one", expected="billing"),
        EvalCase(id="b", task_id="group_1", input="two", expected="account"),
    ]
    filled = _require_real_cases([task], {"group_1": cases})
    assert len(filled["group_1"]) == 2
    assert all(case.expected != "placeholder expected output" for case in filled["group_1"])


def test_one_case_stops_plainly():
    task = TaskSpec(id="group_1", name="Classify request", task_type="pick_one")
    case = EvalCase(id="a", task_id="group_1", input="one", expected="billing")
    try:
        _require_real_cases([task], {"group_1": [case]})
    except RuntimeError as exc:
        assert "fewer than 2 real test cases" in str(exc)
    else:
        raise AssertionError("a single case should stop the run")


def test_batch_models_are_excluded(monkeypatch):
    listed = {}
    for row in MODELS["data"]:
        listed[row["id"]] = {
            "prompt": float(row["pricing"]["prompt"]),
            "completion": float(row["pricing"]["completion"]),
            "context_length": row["context_length"],
            "modality": row["architecture"]["modality"],
        }
    monkeypatch.setattr("model_selector.catalog.load.public_openrouter_models", lambda: listed)
    ids = [row["id"] for row in openrouter_chat_models()]
    assert "mistralai/ministral-8b-2512:batch" not in ids
    assert "openai/gpt-oss-120b:batch" not in ids
    from model_selector.catalog.load import plain_model_id

    assert not plain_model_id("google/gemma-4-26b-a4b-it:tee")
    assert not plain_model_id("~deepseek/deepseek-v4-flash-latest")
    assert not plain_model_id("openai/gpt-4o:free")
    assert plain_model_id("openai/gpt-4o-mini")
    assert "google/lyria-4" not in ids
    short = short_catalog({"models": [{"model": "openai/gpt-oss-120b:batch", "provider": "openrouter", "live_output_cost_per_mtok": 1, "context_window": 8000}]})
    assert short == []


def test_golden_file_is_imported_and_gap_filled_to_ten(tmp_path: Path):
    from model_selector.modes import _ask_for_golden_cases, _fill_to_cases_per_step

    path = tmp_path / "cases.jsonl"
    path.write_text(
        '{"task_id":"classify","input":"printer down","expected":"Incident"}\n'
        '{"task_id":"classify","input":"need a laptop","expected":"Service Request"}\n',
        encoding="utf-8",
    )
    task = TaskSpec(
        id="classify",
        name="Classify the request",
        task_type="pick_one",
        choices=["Service Request", "Incident", "Problem", "Change"],
        prompt="Pick one: Service Request, Incident, Problem, or Change.",
        custom={"type_from_code": True},
    )
    cases = _ask_for_golden_cases([task], {"classify": []}, {}, tmp_path, path)
    filled = _fill_to_cases_per_step([task], cases, {"cases_per_step": 10})
    assert len(filled["classify"]) == 10
    assert sum(1 for case in filled["classify"] if case.source == "imported") == 2
    assert all(case.expected in task.choices for case in filled["classify"])
    assert len({str(case.input) for case in filled["classify"]}) == 10


def test_edited_test_cases_are_read_back(tmp_path: Path):
    from model_selector.cases_file import read_test_cases, write_test_cases

    task = TaskSpec(id="classify", name="Classify the request", task_type="pick_one")
    write_test_cases(
        tmp_path / "test-cases.md",
        [task],
        {"classify": [EvalCase(id="1", task_id="classify", input="printer down", expected="Incident", source="imported")]},
    )
    text = (tmp_path / "test-cases.md").read_text(encoding="utf-8").replace("printer down", "laptop will not boot")
    (tmp_path / "test-cases.md").write_text(text, encoding="utf-8")
    loaded = read_test_cases(tmp_path / "test-cases.md", [task])
    assert loaded["classify"][0].input == "laptop will not boot"


def test_example_and_all_case_views(capsys):
    from model_selector.modes import _show_cases

    task = TaskSpec(id="classify", name="Classify the request", task_type="pick_one")
    cases = [
        EvalCase(id=str(i), task_id="classify", input=f"case {i}", expected="Incident")
        for i in range(4)
    ]
    _show_cases([task], {"classify": cases}, examples_only=True)
    shown = capsys.readouterr().out
    assert "Input    : case 0" in shown and "Input    : case 3" in shown and "Input    : case 1" not in shown
    _show_cases([task], {"classify": cases}, examples_only=False)
    shown = capsys.readouterr().out
    assert "case 1" in shown and "case 2" in shown


def test_ranking_reads_object_lists_and_comma_lists():
    from model_selector.graders.registry import grade
    from model_selector.models import ModelOutput

    task = TaskSpec(id="rank", name="Rank", task_type="rank")
    expected = {"ranking": ["B", "A", "C"]}
    answers = [
        '[{"id": "B"}, {"id": "A"}, {"name": "C"}]',
        '["B", "A", "C"]',
        "B, A, C",
        "1. B\n2. A\n3. C",
    ]
    for text in answers:
        score = grade(task, EvalCase(id="1", task_id="rank", input="rank these", expected=expected), ModelOutput(text=text))
        assert score.score == 1.0, text


def test_must_meet_speed_rules_out_a_slow_model():
    from model_selector.engine import decide_task
    from model_selector.models import Candidate, CandidateResult

    task = TaskSpec(id="diagnose", name="Diagnose", task_type="diagnosis", quality_bar=0.8, latency_budget_ms=2000)
    slow = CandidateResult(candidate_id="slow", task_id="diagnose", quality=0.95, pass_hat_k=0.9, cost_usd=0.01, latency_p50_ms=7127, latency_p95_ms=8000, n_cases=3, n_repeats=1, clears_bar=False)
    decision = decide_task(
        task,
        [slow],
        {"quality_bar": 0.8, "ranking": {"priority": "accuracy", "limits": {"accuracy": "must_meet", "latency": "must_meet", "cost": "must_meet"}}},
        candidates=[Candidate(id="slow", tier="frontier", model="anthropic/claude-sonnet-5.6", provider="openrouter")],
    )
    assert not (decision.pick or {}).get("model")
    assert "No model met the targets" in decision.why


def test_synthetic_names_are_not_redacted_and_team_names_stay():
    from model_selector.engine import _case_input_for_model
    from model_selector.pii import redact_real_case, scrub_text

    case = EvalCase(id="1", task_id="extract", input="Hi, this is Aisha Khan from Design Operations", expected={"person": "Aisha Khan"}, source="synthetic")
    assert _case_input_for_model(case) == case.input
    assert "Design Operations" in scrub_text("Design Operations")
    safe_input, safe_expected = redact_real_case(case.input, case.expected)
    assert "Aisha Khan" not in str(safe_input)
    assert safe_expected["person"] in str(safe_input)


def test_classify_prompt_lists_every_label():
    from model_selector.providers.base import render_prompt

    task = TaskSpec(
        id="classify",
        name="Classify the request",
        task_type="pick_one",
        prompt="Pick one: Service Request, Incident, Problem, or Change.",
        choices=["Service Request", "Incident", "Problem", "Change"],
    )
    prompt = render_prompt(task, "printer is down")
    for label in task.choices:
        assert label in prompt


def test_r_starts_another_round(monkeypatch):
    from model_selector.modes import _offer_next_round

    asked = []

    def fake_ask(prompt, optional=False):
        asked.append(prompt)
        if prompt.startswith("Next choice"):
            return "r"
        return "n"

    monkeypatch.setattr("model_selector.interactive.stdin_is_interactive", lambda: True)
    monkeypatch.setattr("model_selector.interactive.ask", fake_ask)
    run = {
        "decisions": [{"task_id": "group_1", "group_name": "Classify", "pick": {}}],
        "results": [{"model": "openai/gpt-4o-mini", "candidate_id": "group_1:openai/gpt-4o-mini"}],
    }
    task = TaskSpec(id="group_1", name="Classify", task_type="pick_one")
    cases = [EvalCase(id="a", task_id="group_1", input="one", expected="Incident", source="synthetic")]
    _offer_next_round(
        run,
        {"budget_usd": 5.0, "ranking": {"priority": "accuracy", "limits": {"accuracy": "must_meet"}}, "quality_bar": 0.8},
        tasks=[task],
        cases_by_task={"group_1": cases},
        test_plan={"tasks": []},
        offline=True,
    )
    assert any(prompt.startswith("Your choice") for prompt in asked)


def test_over_budget_plan_does_not_offer_yes():
    task = TaskSpec(id="group_1", name="Classify the request", task_type="pick_one")
    cases = [EvalCase(id="a", task_id="group_1", input="one", expected="Incident")]
    plan = {"tasks": [{"task_id": "group_1", "suggestions": [{"candidate": {"model": "openai/gpt-4o-mini", "provider": "openrouter", "tier": "small"}}]}]}
    screen, total = _run_plan_screen({"budget_usd": 0.0001, "repeats": 1}, [task], plan, {"group_1": cases})
    assert total > 0.0001
    assert "Your budget is" in screen
    assert "Type 'y' to run the test" not in screen
    assert "Type 'c'" in screen
    assert "Type 'b'" in screen


def test_perfect_answers_score_one_for_each_step_type():
    from model_selector.graders.registry import grade
    from model_selector.models import EvalCase, ModelOutput

    cases = [
        (TaskSpec(id="c", name="Classify", task_type="pick_one", choices=["Incident", "Change"]), "Incident"),
        (TaskSpec(id="y", name="Policy", task_type="yes_no"), "Yes"),
        (TaskSpec(id="e", name="Extract", task_type="extraction", fields=["person", "app"]), {"person": "Ada", "app": "vpn"}),
        (TaskSpec(id="s", name="Summarise", task_type="summarization"), "The VPN is down and the owner should call the desk."),
        (TaskSpec(id="d", name="Diagnose", task_type="diagnosis"), "The root cause is a failed disk in the database host."),
        (TaskSpec(id="r", name="Rank", task_type="rank"), {"ranking": ["network", "access"]}),
    ]
    for task, expected in cases:
        text = json.dumps(expected) if isinstance(expected, dict) else str(expected)
        score = grade(task, EvalCase(id="1", task_id=task.id, input="x", expected=expected), ModelOutput(text=text, parsed=expected if isinstance(expected, dict) else None))
        assert score.score == 1.0, task.task_type


def test_run_plan_estimate_matches_the_budget_check():
    from model_selector.modes import _checked_plan_costs

    task = TaskSpec(id="group_1", name="Classify the request", task_type="pick_one")
    cases = [EvalCase(id="a", task_id="group_1", input="one", expected="Incident")]
    plan = {"tasks": [{"task_id": "group_1", "suggestions": [{"candidate": {"id": "group_1:openai/gpt-4o-mini", "model": "openai/gpt-4o-mini", "provider": "openrouter", "tier": "small"}}]}]}
    _costs, total = _checked_plan_costs({"budget_usd": 5.0, "repeats": 1}, [task], plan, {"group_1": cases})
    screen, shown = _run_plan_screen({"budget_usd": 5.0, "repeats": 1}, [task], plan, {"group_1": cases})
    assert shown == total
    assert "This test could cost up to" in screen


def test_run_plan_lists_each_model_under_its_step():
    task = TaskSpec(
        id="group_5",
        name="Check the request against policy",
        task_type="yes_no",
        call_sites=[{"prompt": "Yes/No: is this person allowed?", "agent": "Sample Repo"}],
    )
    screen, _total = _run_plan_screen(
        {"budget_usd": 5.0, "repeats": 1},
        [task],
        {
            "tasks": [
                {
                    "task_id": "group_5",
                    "suggestions": [
                        {"candidate": {"model": "openai/gpt-4o-mini", "provider": "openrouter", "cost_per_request": 0.01}},
                        {"candidate": {"model": "anthropic/claude-sonnet-5.6", "provider": "openrouter", "cost_per_request": 0.01}},
                    ],
                }
            ]
        },
        {"group_5": [EvalCase(id="a", task_id="group_5", input="x", expected="Yes")]},
    )
    assert "Question 8 of 8: Run the test?" in screen
    assert "Each one now has models to test and test cases." in screen
    assert "Check the request against policy" in screen
    from model_selector.report.render import plain_model_name

    assert plain_model_name("openai/gpt-4o-mini") in screen
    assert plain_model_name("anthropic/claude-sonnet-5.6") in screen
    assert "Type 'y' to run the test" in screen
    assert "Type 'c' to change how many test cases each step uses" in screen
    assert "Type 'o' to open the test cases in your editor" in screen
    assert "Type 'e' to see 2 example test cases per step" in screen
    assert "Type 'v' to view all test cases" in screen
    assert "Type 'n' to stop here (nothing more is spent)" in screen
    assert all(len(line) <= 80 for line in screen.splitlines())
    model_lines = [
        line
        for line in screen.splitlines()
        if plain_model_name("openai/gpt-4o-mini") in line or plain_model_name("anthropic/claude-sonnet-5.6") in line
    ]
    assert len(model_lines) == 1 and "Models selected" in model_lines[0]


def test_total_under_a_cent_says_less_than_one_cent():
    task = TaskSpec(id="group_1", name="Classify request", task_type="pick_one")
    screen, _total = _run_plan_screen(
        {"budget_usd": 0.20, "repeats": 1},
        [task],
        {"tasks": [{"task_id": "group_1", "suggestions": [{"candidate": {"model": "openai/gpt-4o-mini", "provider": "openrouter", "cost_per_request": 0.0001}}]}]},
        {"group_1": [EvalCase(id="a", task_id="group_1", input="x", expected="y")]},
    )
    assert "$0.00" not in screen
    assert "less than $0.01" in screen
    from model_selector.report.render import plain_model_name

    assert plain_model_name("openai/gpt-4o-mini") in screen
    assert all(len(line) <= 80 for line in screen.splitlines())


def test_budget_enter_asks_again(monkeypatch):
    answers = iter(["", "0.20", "y", "y", "y"])
    monkeypatch.setattr("model_selector.interactive.ask", lambda prompt, optional=False: next(answers))
    cfg = {}
    confirm_setup(cfg, repos=[], offline=True, design=None, interactive=True)
    assert cfg["budget_usd"] == 0.20


def test_strongest_prefers_the_flagship_list():
    rows = [
        {"model": "openai/gpt-5.6-luna-pro", "planning_cost_usd": 0.20, "context_window": 400000},
        {"model": "anthropic/claude-sonnet-5.6", "planning_cost_usd": 0.06, "context_window": 200000},
    ]
    assert max(rows, key=_strength)["model"] == "anthropic/claude-sonnet-5.6"
    assert len(MODELS["data"]) >= 100


def test_code_view_shows_lines_and_plain_additions():
    repo = ROOT / "examples" / "three-agents" / "triage"
    lines = _code_view({"file": "handover.py", "function": "summarise_handover", "line": 7, "repo": str(repo), "found": True}, [repo])
    assert lines[0].strip() == "handover.py"
    assert any("|" in line for line in lines)
    missing = _code_view({"found": False, "description": "a call not written yet", "line": 0}, [repo])
    assert missing == ["  Added by you, not found in code: a call not written yet"]


def test_stop_message_uses_real_spend(monkeypatch):
    from model_selector import callguard

    callguard.reset_calls()
    callguard.log_call(model="openai/gpt-4o", provider="openrouter", purpose="flow", approval_id="a", cost_usd=0.04)
    callguard.log_call(model="openai/gpt-4o", provider="openrouter", purpose="candidates", approval_id="b", cost_usd=0.0219)
    assert abs(callguard.spent_usd() - 0.0619) < 1e-9
    callguard.reset_calls()


def test_realistic_reasoning_reply_keeps_distinct_cases():
    from model_selector.reasoner import _cases_by_step, parse_reasoning_json

    reply = """Here is the plan:
```json
{"steps":[
  {"id":"group_1","name":"Rank the playbooks","cases":[
    {"input":"Rank playbooks for a VPN outage","expected":"network, access, hardware"},
    {"input":"Rank playbooks for a locked account","expected":"access, network, hardware"}
  ]},
  {"id":"ranking","name":"ranking","cases":[
    {"input":"Rank the laptop request playbooks","expected":"hardware first"},
    {"input":"Rank the phishing playbooks","expected":"security first"}
  ]}
]}
```
"""
    parsed = parse_reasoning_json(reply)
    cases = _cases_by_step(parsed)
    assert len(cases["group_1"]) >= 2
    assert len({json.dumps(row, sort_keys=True) for row in cases["group_1"]}) >= 2
    assert len(cases["ranking"]) >= 2
    from model_selector.case_format import case_fits, step_format
    from model_selector.models import TaskSpec

    classify = TaskSpec(
        id="group_1",
        name="Classify the request",
        task_type="classification",
        call_sites=[{"prompt": "Pick one: Service Request, Incident, Problem, or Change."}],
    )
    fmt = step_format(classify)
    assert case_fits("Incident", fmt)
    assert not case_fits("access_request", fmt)
    extract = TaskSpec(
        id="group_2",
        name="Extract the person, app and goal",
        task_type="extraction",
        call_sites=[{"prompt": "Extract person, app, intent, and goal as JSON."}],
    )
    extract_fmt = step_format(extract)
    assert case_fits({"person": "Ada", "app": "vpn", "intent": "reset", "goal": "access"}, extract_fmt)
    assert not case_fits("mon-01", extract_fmt)
    summary = TaskSpec(
        id="group_3",
        name="Summarise the handover",
        task_type="summarization",
        call_sites=[{"prompt": "Write a short handover summary for the human owner."}],
    )
    summary_fmt = step_format(summary)
    assert case_fits("The VPN is down and the owner should call the desk.", summary_fmt)
    assert not case_fits("B", summary_fmt)


def test_mixed_jobs_stay_in_separate_groups():
    from model_selector.scanners.scan import scan_repo

    repo = ROOT / "examples" / "acme-itsm" / "sample-repo"
    sites = scan_repo(repo)
    groups = group_calls(
        sites,
        [repo],
        {},
        [{"name": "classification", "calls": [site.to_dict() | {"function": site.enclosing or site.function} for site in sites]}],
    )
    names = [group["name"] for group in groups]
    assert "Classify the request" in names
    assert "Check the request against policy" in names
    assert "classification" not in names
    functions = [{call["function"] for call in group["calls"]} for group in groups]
    assert all(len(item) == 1 for item in functions)


def test_next_step_keys_use_y_n_and_c():
    text = "\n".join(next_step_lines([("y", "keep this model"), ("c", "type another model name"), ("n", "stop")]))
    assert "Type 'y'" in text and "Type 'c'" in text and "Type 'n'" in text
