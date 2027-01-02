"""A model can pass on average and still get one case wrong every time. The person is told."""

from __future__ import annotations

from model_selector.report.page import _warning
from model_selector.safe_pr import _failure_lines, repeat_failures


def _answer(passed, tries=3, error=None, model="x/new"):
    return {"model": model, "passed": passed, "tries": tries, "error": error}


def _task(*answers, **extra):
    cases = [{"input": f"case {number}", "answers": [answer] if answer else []} for number, answer in enumerate(answers, start=1)]
    return {"pick": {"model": "x/new"}, "tested_with": cases, **extra}


def test_only_a_case_wrong_on_every_try_is_named():
    task = _task(_answer(True), _answer("sometimes"), _answer(False), _answer(True, model="other"), None)
    assert repeat_failures(task, "x/new") == ([(3, "case 3")], 3, 3)


def test_one_try_or_an_errored_call_says_nothing_about_every_time():
    assert repeat_failures(_task(_answer(False, tries=1), _answer(False, error="provider error")), "x/new")[0] == []


def test_the_pull_request_and_report_say_it_only_when_there_is_something_to_say():
    assert _failure_lines(_task(_answer(True)), "x/new") == [] and _warning(_task(_answer(True)), True) == ""
    task = _task(_answer(True), _answer(False))
    assert _failure_lines(task, "x/new")[0].startswith("- ⚠ Failed every time on 1 of 2 test cases:")
    assert '`"case 2"`' in _failure_lines(task, "x/new")[1]
    assert "failed test case 2 on all 3 tries. Check it before you switch." in _warning(task, True)
    assert "before you switch" not in _warning(task, False)


def test_a_long_or_marked_up_input_cannot_disturb_the_pull_request():
    task = _task(*[_answer(False)] * 5)
    for number, case in enumerate(task["tested_with"]):
        case["input"] = f"@someone `rm` see #{number}\n\n## heading " + "x" * 300
    lines = _failure_lines(task, "x/new")
    assert len(lines) == 5 and "and 2 more" in lines[-1]
    for line in lines[1:-1]:
        text = line.strip()
        assert text.startswith('`"') and text.endswith('"`') and text.count("`") == 2 and "\n" not in line and len(line) < 140


def test_the_warning_follows_the_model_that_goes_in_the_pull_request():
    task = _task(_answer(False, model="x/backup"))
    assert _failure_lines(task, "x/new") == [] and _failure_lines(task, "x/backup")
