"""The whole-flow check: the same final result with new models, or the change is not offered."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from model_selector import flow_check as flows


def _step(step_id, *models):
    return flows.Step(step_id, step_id, {}, "gpt-4o", [{"model": model} for model in models])


def _scores(rule):
    """An evaluator that gives a good count out of 15 for a mix, and remembers what it was asked."""
    asked = []

    def evaluate(mix):
        asked.append({key: value["model"] for key, value in mix.items()})
        return flows.Score(rule(asked[-1]), 15)

    return evaluate, asked


def test_all_changes_are_kept_when_the_result_holds():
    evaluate, asked = _scores(lambda mix: 14)
    outcome = flows.search([_step("a", "x"), _step("b", "y")], evaluate, all_up_to=0)
    assert set(outcome.chosen) == {"a", "b"} and not outcome.dropped
    both = {"a": "x", "b": "y"}
    assert asked == [{}, {}, both, both] and outcome.mix.total == outcome.today.total  # Each side twice.


def test_the_step_that_lowers_the_result_is_dropped():
    evaluate, _asked = _scores(lambda mix: 9 if mix.get("b") else 14)
    outcome = flows.search([_step("a", "x"), _step("b", "y"), _step("c", "z")], evaluate, all_up_to=0)
    assert set(outcome.chosen) == {"a", "c"} and outcome.dropped == ["b"]
    assert (outcome.everything.good, outcome.mix.good, outcome.mix.total, outcome.today.total) == (9, 28, 30, 30)


def test_the_backup_is_used_when_it_holds():
    evaluate, _asked = _scores(lambda mix: 9 if mix.get("b") == "y" else 14)
    outcome = flows.search([_step("a", "x"), _step("b", "y", "y2")], evaluate, all_up_to=0)
    assert outcome.chosen["b"]["model"] == "y2" and not outcome.dropped


def test_the_offered_mix_was_always_run_together():
    # Each change is fine alone, but the two together are not.
    evaluate, asked = _scores(lambda mix: 9 if len(mix) == 2 else 14)
    outcome = flows.search([_step("a", "x"), _step("b", "y")], evaluate)
    assert {key: value["model"] for key, value in outcome.chosen.items()} in asked
    assert set(outcome.chosen) == {"a"} and outcome.dropped == ["b"]


def test_nothing_is_offered_when_no_change_holds():
    evaluate, _asked = _scores(lambda mix: 9 if mix else 14)
    outcome = flows.search([_step("a", "x", "x2")], evaluate)
    assert outcome.chosen == {} and outcome.dropped == ["a"] and outcome.mix.good == 28


def test_one_answer_short_is_run_again():
    results = iter([14, 14, 13, 14])
    asked = []

    def evaluate(mix):
        asked.append(bool(mix))
        return flows.Score(next(results), 15)

    outcome = flows.search([_step("a", "x")], evaluate)
    assert asked == [False, False, True, True]  # Today's score from the start is reused.
    # 27 of 30 is still below 28 of 30, so the change is not kept, and the real counts are shown.
    assert outcome.chosen == {} and (outcome.everything.good, outcome.everything.total) == (27, 30)


def test_money_running_out_offers_only_what_was_checked():
    calls = []

    def evaluate(mix):
        calls.append(mix)
        if len(calls) > 4:
            return None
        return flows.Score(9 if mix.get("b") else 14, 15)

    outcome = flows.search([_step("a", "x"), _step("b", "y"), _step("c", "z")], evaluate, all_up_to=0)
    assert set(outcome.chosen) == {"a"} and outcome.unchecked == ["b", "c"] and outcome.unconfirmed


def test_a_flow_with_no_good_answer_today_is_not_compared():
    evaluate, _asked = _scores(lambda mix: 0)
    with pytest.raises(flows.FlowStopped):
        flows.search([_step("a", "x")], evaluate)


def test_replacements_meet_the_steps_own_targets():
    def row(model, quality, clears):
        return {"model": model, "provider": "openrouter", "quality": quality, "cost_usd": 0.1, "clears_bar": clears}

    task = {
        "pick": {"model": "a/pick", "provider": "openrouter"},
        "fallback": {"model": "a/backup"},
        "evidence": {"candidates": [row("a/pick", 1.0, True), row("a/weak", 0.5, False), row("a/third", 0.9, True), row("a/backup", 0.85, True)]},
    }
    assert [pick["model"] for pick in flows.options_for(task, ["accuracy"], "gpt-4o")] == ["a/pick", "a/backup", "a/third"]


def test_the_program_runs_and_reports_the_functions_it_used(tmp_path):
    repo = tmp_path / "app"
    repo.mkdir()
    (repo / "steps.py").write_text("def shout(text):\n    return text.upper()\n", encoding="utf-8")
    (repo / "secrets.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "main.py").write_text("from steps import shout\n\ndef handle(text):\n    return shout(text) + '!'\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    python = flows.find_python([repo], repo / "main.py", "handle", work, sys.executable)
    out = flows.run_flow(python, [repo], repo / "main.py", "handle", ["hi"], work)
    assert [row["output"] for row in out["results"]] == ["HI!"] * flows.RUNS
    assert [0, "steps.py", "shout"] in out["called"]


def test_the_copy_takes_the_changes_and_leaves_the_repository_alone(tmp_path):
    repo = tmp_path / "app"
    repo.mkdir()
    (repo / "a.py").write_text("MODEL = 'old'\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    patch = "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-MODEL = 'old'\n+MODEL = 'new'\n"
    copies, start = flows.copy_with([repo], [patch], repo / "a.py", tmp_path)
    assert start.read_text() == "MODEL = 'new'\n" and start.parent == copies[0]
    assert (repo / "a.py").read_text() == "MODEL = 'old'\n"


@pytest.mark.parametrize("typed", ["handle", "../x.py:handle", "missing.py:handle", "main.js:handle"])
def test_a_start_that_cannot_be_used_is_explained(tmp_path, typed):
    (tmp_path / "main.js").write_text("", encoding="utf-8")
    with pytest.raises(flows.FlowStopped):
        flows.find_entry(typed, [tmp_path])


def _run(tmp_path, source, monkeypatch):
    monkeypatch.setenv("MODEL_SELECTOR_FLOW_WAITS", "0,0")
    repo = tmp_path / "app"
    repo.mkdir()
    (repo / "main.py").write_text(source, encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    return flows.run_flow(sys.executable, [repo], repo / "main.py", "handle", ["hi"], work)["results"]


def test_a_busy_service_is_tried_again(tmp_path, monkeypatch):
    source = "SEEN = []\n\ndef handle(text):\n    SEEN.append(1)\n    if len(SEEN) % 2:\n        raise RuntimeError('Error code: 429 - Rate limit exceeded')\n    return 'ok'\n"
    assert [row.get("output") for row in _run(tmp_path, source, monkeypatch)] == ["ok"] * flows.RUNS


def test_a_service_that_stays_busy_is_not_counted_as_a_bad_answer(tmp_path, monkeypatch):
    rows = _run(tmp_path, "def handle(text):\n    raise RuntimeError('Rate limit exceeded')\n", monkeypatch)
    assert all(row["busy"] for row in rows)


def test_a_mistake_in_the_program_is_an_ordinary_failure(tmp_path, monkeypatch):
    rows = _run(tmp_path, "def handle(text):\n    raise KeyError('kind')\n", monkeypatch)
    assert all(row["error"].startswith("KeyError") and not row.get("busy") for row in rows)


def _two_repos(tmp_path):
    one, two = tmp_path / "sorting", tmp_path / "replying"
    for repo, name, body in ((one, "triage.py", "def sort(text):\n    return 'Refund'\n"), (two, "replies.py", "def reply(kind):\n    return 'About your ' + kind\n")):
        repo.mkdir()
        (repo / name).write_text(body, encoding="utf-8")
    return one, two


def test_a_file_that_chains_two_repositories_runs_both(tmp_path):
    one, two = _two_repos(tmp_path)
    start = tmp_path / "flow.py"
    start.write_text("from triage import sort\nfrom replies import reply\n\ndef handle(text):\n    return reply(sort(text))\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    file, function = flows.find_entry(f"{start}:handle", [one, two])
    copies, copied = flows.copy_with([one, two], ["", ""], file, work)
    out = flows.run_flow(sys.executable, copies, copied, function, ["hi"], work)
    assert {row["output"] for row in out["results"]} == {"About your Refund"}
    assert [0, "triage.py", "sort"] in out["called"] and [1, "replies.py", "reply"] in out["called"]


def test_the_same_imported_name_in_two_repositories_is_not_guessed(tmp_path):
    one, two = _two_repos(tmp_path)
    for repo in (one, two):
        (repo / "utils.py").write_text("X = 1\n", encoding="utf-8")
    (one / "triage.py").write_text("import utils\n", encoding="utf-8")
    assert flows.shared_names([one, two]) == ["utils"]


def test_async_clients_kept_by_the_program_keep_working(tmp_path, monkeypatch):
    source = (
        "import asyncio\n\nLOOP = []\n\nasync def handle(text):\n    LOOP.append(asyncio.get_running_loop())\n"
        "    assert LOOP[0] is LOOP[-1], 'Event loop is closed'\n    return 'ok'\n"
    )
    assert [row.get("output") for row in _run(tmp_path, source, monkeypatch)] == ["ok"] * flows.RUNS


def test_a_refused_key_is_not_counted_as_a_bad_answer(tmp_path, monkeypatch):
    source = "class AuthenticationError(Exception):\n    pass\n\ndef handle(text):\n    raise AuthenticationError('bad key')\n"
    assert all(row["refused"] for row in _run(tmp_path, source, monkeypatch))


def test_an_installed_package_under_src_still_runs_from_the_copy(tmp_path):
    repo = tmp_path / "app"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "pkg" / "model.py").write_text("MODEL = 'old'\n", encoding="utf-8")
    (repo / "main.py").write_text("from pkg.model import MODEL\n\ndef handle(text):\n    return MODEL\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    copies, start = flows.copy_with([repo], [""], repo / "main.py", work)
    (copies[0] / "src" / "pkg" / "model.py").write_text("MODEL = 'new'\n", encoding="utf-8")
    out = flows.run_flow(sys.executable, copies, start, "handle", ["hi"], work, [repo])
    assert {row["output"] for row in out["results"]} == {"new"} and not out["leaked"]


def test_a_file_in_a_package_and_a_dataclass_can_start_a_flow(tmp_path):
    repo = tmp_path / "app"
    (repo / "bot").mkdir(parents=True)
    (repo / "bot" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "bot" / "steps.py").write_text("def shout(text):\n    return text.upper()\n", encoding="utf-8")
    (repo / "bot" / "main.py").write_text(
        "from __future__ import annotations\nfrom dataclasses import dataclass\nfrom .steps import shout\n\n"
        "@dataclass\nclass Note:\n    text: str\n\ndef handle(text):\n    return shout(Note(text).text)\n",
        encoding="utf-8",
    )
    work = tmp_path / "work"
    work.mkdir()
    flows.find_python([repo], repo / "bot" / "main.py", "handle", work, sys.executable)


def test_loading_the_program_does_not_write_into_the_repository(tmp_path):
    repo = tmp_path / "app"
    repo.mkdir()
    (repo / "main.py").write_text("open('app.log', 'w').write('x')\n\ndef handle(text):\n    return text\n", encoding="utf-8")
    work = tmp_path / "work"
    work.mkdir()
    flows.find_python([repo], repo / "main.py", "handle", work, sys.executable)
    assert sorted(path.name for path in repo.iterdir()) == ["main.py"]


def test_a_step_with_a_call_that_never_ran_is_said_to_be_partly_run():
    task = {"call_sites": [{"file": "main.py", "enclosing": "one"}, {"file": "main.py", "enclosing": "two"}]}
    flow = flows.Flow.__new__(flows.Flow)
    flow.called = {(0, "main.py", "one")}
    step = flows.Step("a", "a", task, "gpt-4o", [], homes=[(0, task)])
    assert flow.in_flow(step) and flow.partly(step)
    flow.called.add((0, "main.py", "two"))
    assert not flow.partly(step)


def test_the_persons_own_priority_orders_the_replacements():
    order = flows.ranking_order({"priority": "cost", "limits": {"accuracy": "Must meet", "cost": "Preferred", "latency": "Preferred"}})
    assert order[0] == "cost"


def test_a_change_that_could_not_be_run_shows_no_score():
    def evaluate(mix):
        return flows.Score(0, 0, verdict=False) if mix else flows.Score(14, 15)

    outcome = flows.search([_step("a", "x")], evaluate)
    assert outcome.chosen == {} and outcome.everything.total == 0


def test_the_pull_request_only_claims_the_mix_that_ran(tmp_path):
    from model_selector.safe_pr import SafeChanges, StepChange, _flow_lines

    changes = SafeChanges(tmp_path, [], offline=True, practice=False)
    changes.steps = [StepChange("a", "Sort", "works", new_model="x"), StepChange("b", "Reply", "works", new_model="y")]
    flow = {"start": "app.py:handle", "inputs": 5, "today": [10, 15], "mix": [12, 15], "repos": {str(tmp_path): {"tested": {"a": "x"}, "outside": ["b"]}}}
    said = "\n".join(_flow_lines(changes, flow))
    assert "12 of 15" in said and "Not run by that check" in said and "Reply" in said
    changes.steps = [StepChange("b", "Reply", "works", new_model="y")]  # The checked change was left out afterwards.
    assert "does not apply" in "\n".join(_flow_lines(changes, flow))


def test_a_model_that_cannot_run_is_never_chosen():
    def evaluate(mix):
        if not mix:
            return flows.Score(14, 15)
        return flows.Score(0, 0, verdict=False) if mix["a"]["model"] == "broken" else flows.Score(9, 15)

    outcome = flows.search([_step("a", "worse", "broken")], evaluate)
    assert outcome.chosen == {} and outcome.dropped == ["a"] and outcome.untried == []
    assert not flows.holds(flows.Score(0, 0), flows.Score(14, 15)) and not flows.close(flows.Score(0, 0), flows.Score(14, 15))


def test_the_claim_falls_when_another_repository_leaves_a_step_out(tmp_path):
    from model_selector.safe_pr import SafeChanges, StepChange, _flow_lines

    changes = SafeChanges(tmp_path, [], offline=True, practice=False)
    changes.steps = [StepChange("a", "Sort", "works", new_model="x")]
    repos = {str(tmp_path): {"tested": {"a": "x"}, "outside": []}, "other": {"tested": {"b": "y"}, "outside": []}}
    flow = {"start": "app.py:handle", "inputs": 5, "today": [10, 15], "mix": [12, 15], "repos": repos}
    assert "12 of 15" in "\n".join(_flow_lines(changes, flow))
    flow["offered"] = {str(tmp_path): {"a": "x"}, "other": {}}
    assert "does not apply" in "\n".join(_flow_lines(changes, flow))


# --- services run by Docker Compose -------------------------------------------------


@pytest.mark.parametrize("typed", ["http://api.example.com/handle", "https://localhost/x", "ftp://localhost/x", "http://localhost:abc/", "http://me:pw@localhost/x"])
def test_inputs_are_only_sent_to_this_computer(typed):
    from model_selector import flow_compose as compose

    with pytest.raises(flows.FlowStopped):
        compose.local_address(typed)
    assert compose.local_address("localhost:8000/handle") == "http://localhost:8000/handle"
    assert "secret" not in compose.shown_address("http://localhost:8000/h?token=secret")


def _service(tmp_path, **extra):
    return {"build": {"context": str(tmp_path / "base" / "app")}, **extra}


@pytest.mark.parametrize(
    "config",
    [
        {"volumes": {"pg": {"external": True}}},
        {"volumes": {"pg": {"driver_opts": {"device": "/srv/pg"}}}},
        {"networks": {"live": {"external": True}}},
        {"services": {"db": {"volumes": [{"type": "bind", "source": "/srv/pgdata", "target": "/var/lib/pg"}]}}},
        {"services": {"api": {"volumes": [{"type": "bind", "source": "/var/run/docker.sock", "target": "/s"}]}}},
        {"services": {"api": {"privileged": True}}},
        {"services": {"api": {"volumes_from": ["container:prod"]}}},
        {"services": {"api": {"build": {"context": "/home/me/code"}}}},
    ],
)
def test_anything_shared_with_the_persons_other_work_stops_the_check(tmp_path, config):
    from model_selector import flow_compose as compose

    assert compose.unsafe_parts(config, tmp_path / "base")


def test_the_check_has_its_own_volumes_networks_and_images(tmp_path):
    from model_selector import flow_compose as compose

    config = {
        "name": "prod",
        "volumes": {"pg": {"name": "prod_pgdata"}},
        "networks": {"default": {"name": "prod_default"}},
        "services": {
            "api": _service(
                tmp_path,
                image="me/app",
                container_name="api",
                environment={"MISTRAL_API_KEY": "sk-from-env-file", "PASSWORD": "pa$$word", "PYTHONPATH": "/app"},
            ),
            "worker": {"image": "me/app:latest"},
            "db": {"image": "postgres"},
        },
    }
    config["services"]["api"]["build"].update(tags=["me/app:stable"], args={"TOKEN": "build-secret"})
    assert compose.unsafe_parts(config, tmp_path / "base") == []
    made, values = compose.isolated(config, tmp_path / "base", tmp_path / "trace", "check-1")
    written = str(made)
    assert not any(secret in written for secret in ("sk-from-env-file", "pa$", "build-secret", "prod", "me/app:stable"))
    assert "pa$word" in values.values() and "build-secret" in values.values()
    api, worker, db = (made["services"][name] for name in ("api", "worker", "db"))
    assert api["image"] == worker["image"] == "check-1/api" and db["image"] == "postgres" and "container_name" not in api
    assert api["environment"]["PYTHONUNBUFFERED"] == "1" and api["environment"]["OPENROUTER_API_KEY"] is None
    assert "OPENROUTER_API_KEY" not in db["environment"]  # Keys go only to the person's own services.


@pytest.mark.parametrize("mode", ["host", "live_net", "container:prod", "service:db"])
def test_a_service_on_another_network_of_the_computer_stops_the_check(tmp_path, mode):
    from model_selector import flow_compose as compose

    assert compose.unsafe_parts({"services": {"api": {"network_mode": mode}}}, tmp_path)


def test_which_log_lines_mean_what():
    from model_selector import flow_compose as compose

    assert not compose._MODEL_LOG.search("FileNotFoundError: cache miss") and not compose._MODEL_LOG.search("ModuleNotFoundError: x")
    assert compose._MODEL_LOG.search('HTTP Request: POST https://api.openai.com/v1/chat/completions "HTTP/1.1 404 Not Found"')
    assert compose._BUSY_LOG.search("Error code: 529 - overloaded_error") and not compose._MODEL_LOG.search("Error code: 429")
    assert compose._BUSY_LOG.search('POST https://openrouter.ai/api/v1 "HTTP/1.1 502 Bad Gateway"')


def test_the_address_must_be_one_of_these_services():
    from model_selector import flow_compose as compose

    config = {"services": {"api": {"ports": [{"published": "18231"}]}}}
    compose.check_address(config, "http://localhost:18231/x")
    with pytest.raises(flows.FlowStopped):
        compose.check_address(config, "http://localhost:18232/x")


def test_a_changed_repository_that_no_service_is_built_from_stops_the_check(tmp_path):
    from model_selector import flow_compose as compose

    copies = [tmp_path / "one", tmp_path / "two"]
    config = {"services": {"api": {"build": {"context": str(copies[0])}}}}
    compose.check_covers(config, ["diff", ""], copies)
    with pytest.raises(flows.FlowStopped):
        compose.check_covers(config, ["diff", "diff"], copies)


def test_a_step_counts_only_when_the_changed_file_itself_ran(tmp_path):
    from model_selector import flow_compose as compose

    repo, copy = tmp_path / "repo", tmp_path / "copy"
    for folder, text in ((repo, "MODEL = 'old'\n"), (copy, "MODEL = 'new'\n")):
        folder.mkdir()
        (folder / "main.py").write_text(text, encoding="utf-8")
    new, old = compose.fingerprint(copy / "main.py"), compose.fingerprint(repo / "main.py")
    assert compose.what_ran({(new, "sort")}, [(0, "main.py")], [repo], [copy]) == [(0, "main.py", "sort")]
    assert compose.what_ran({("another", "sort")}, [(0, "main.py")], [repo], [copy]) == []
    with pytest.raises(flows.FlowStopped):
        compose.what_ran({(old, "sort")}, [(0, "main.py")], [repo], [copy])


def test_a_service_notes_the_contents_of_what_ran(tmp_path):
    import subprocess as sp

    from model_selector import flow_compose as compose

    trace = tmp_path / "trace"
    (trace / "calls").mkdir(parents=True)
    (trace / "sitecustomize.py").write_text((Path(flows.__file__).with_name("flow_trace.py")).read_text(encoding="utf-8"), encoding="utf-8")
    app = tmp_path / "app"
    app.mkdir()
    (app / "main.py").write_text("def sort(text):\n    return text\n\nsort('x')\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(trace), "MODEL_SELECTOR_TRACE_OUT": str(trace / "calls"), "MODEL_SELECTOR_SERVICE": "api"}
    sp.run([sys.executable, str(app / "main.py")], env=env, check=True)
    assert (compose.fingerprint(app / "main.py"), "sort") in compose.read_trace(trace)


def test_a_rate_limit_a_service_logged_means_the_input_is_sent_again(monkeypatch):
    from model_selector import flow_compose as compose

    monkeypatch.setenv("MODEL_SELECTOR_FLOW_WAITS", "0,0")
    monkeypatch.setattr(compose, "_send", lambda url, field, text: {"output": "fallback answer", "tries": 1})
    logs = iter([["api | openai.RateLimitError: Error code: 429"], []])
    row, said = compose._try_input("u", "m", "hi", lambda: next(logs))
    assert row["tries"] == 2 and not row.get("busy") and not said
    row, _said = compose._try_input("u", "m", "hi", lambda: ["api | Rate limit exceeded"])
    assert row["busy"]
    _row, said = compose._try_input("u", "m", "hi", lambda: ["api | openai.NotFoundError: model not found"])
    assert "NotFoundError" in said


def test_a_failed_second_run_is_not_averaged_away():
    results = iter([flows.Score(12, 12), flows.Score(11, 12), flows.Score(0, 0, verdict=False), flows.Score(10, 12), flows.Score(0, 0, verdict=False)])
    outcome = flows.search([_step("a", "x")], lambda mix: next(results))
    assert outcome.chosen == {}


def test_a_changed_step_that_stops_running_fails_the_mix():
    task = {"call_sites": [{"file": "main.py", "enclosing": "one"}]}
    flow = flows.Flow.__new__(flows.Flow)
    flow.steps = [flows.Step("a", "a", task, "gpt-4o", [], homes=[(0, task)])]
    flow.today_ran = {(0, "main.py", "one")}
    assert flow.missing({"a": {}}, set()) and not flow.missing({"a": {}}, {(0, "main.py", "one")}) and not flow.missing({}, set())


def test_a_key_filled_into_a_command_or_label_is_not_written(tmp_path):
    from model_selector import flow_compose as compose

    (tmp_path / ".env").write_text("REDIS_PASSWORD='only-in-env-file'\n# X=comment\n", encoding="utf-8")
    secrets = compose.env_file_values([tmp_path])
    config = {
        "services": {
            "api": {"environment": {"API_KEY": "key-value-123"}, "command": ["serve", "--key", "key-value-123"], "labels": {"k": "key-value-123"}},
            "cache": {"image": "redis", "command": "redis-server --requirepass only-in-env-file", "healthcheck": {"test": "ping -a only-in-env-file"}},
        }
    }
    made, values = compose.isolated(config, tmp_path, tmp_path, "p", secrets=secrets)
    assert "key-value-123" not in str(made) and "only-in-env-file" not in str(made)
    assert "only-in-env-file" in values.values()


def test_only_ordinary_mounts_are_allowed(tmp_path):
    from model_selector import flow_compose as compose

    assert compose.unsafe_parts({"services": {"a": {"volumes": [{"type": "npipe", "source": "x", "target": "y"}]}}}, tmp_path)


# --- what is shown while it runs and afterwards ---------------------------------------


# --- one change at a time: nothing may lower the best score so far ------------------------


def test_a_change_that_lowers_the_best_score_so_far_is_not_kept():
    def evaluate(mix):
        if not mix:
            return flows.Score(6, 15)  # Today: 40%.
        if "c" in mix and len(mix) == 3:
            return flows.Score(3, 15)  # All together is worse, so they are added one at a time.
        if len(mix) == 2:
            return flows.Score(8, 15)  # Above today, but below a alone.
        return flows.Score(11 if "a" in mix else 3, 15)

    outcome = flows.search([_step("a", "x"), _step("b", "y"), _step("c", "z")], evaluate, all_up_to=0)
    assert set(outcome.chosen) == {"a"} and outcome.mix.total == 30


# --- every combination ------------------------------------------------------------------


def _steps(*names):
    return [_step(name, f"{name}-new") for name in names]


def _table(scores, today=14):
    """An evaluator that answers from a table keyed by the changed steps, such as "ac"."""
    asked = []

    def evaluate(mix):
        name = "".join(sorted(mix))
        asked.append(name)
        if not mix:
            return flows.Score(today, 15)
        found = scores.get(name, 0)
        if isinstance(found, list):
            found = found.pop(0) if len(found) > 1 else found[0]
        return None if found is None else flows.Score(found, 15)

    return evaluate, asked


def test_every_combination_is_tried_and_the_best_two_run_again():
    evaluate, asked = _table({"a": 15, "ac": 15, "c": 14, "abc": 5, "b": 5, "ab": 5, "bc": 5})
    outcome = flows.search(_steps("a", "b", "c"), evaluate)
    assert asked == ["", "", "abc", "a", "b", "c", "ab", "ac", "bc", "a", "ac"]
    assert set(outcome.chosen) == {"a"} and outcome.every and outcome.planned == 7 and not outcome.skipped
    assert outcome.mix.total == 30 and outcome.dropped == ["b", "c"]


def test_the_best_may_be_a_mix_one_at_a_time_would_miss():
    evaluate, _asked = _table({"c": 15, "a": 14, "abc": 5, "b": 5, "ab": 5, "ac": 5, "bc": 5})
    assert set(flows.search(_steps("a", "b", "c"), evaluate).chosen) == {"c"}


def test_when_neither_of_the_best_two_holds_again_the_next_is_run():
    evaluate, asked = _table({"a": [15, 5], "b": [15, 5], "ab": [14, 14]})
    outcome = flows.search(_steps("a", "b"), evaluate)
    assert set(outcome.chosen) == {"a", "b"} and asked[-3:] == ["a", "b", "ab"]


def test_nothing_is_offered_when_no_combination_holds():
    evaluate, asked = _table({})
    outcome = flows.search(_steps("a", "b"), evaluate)
    assert outcome.chosen == {} and outcome.dropped == ["a", "b"] and outcome.mix is outcome.today
    assert asked == ["", "", "ab", "a", "b"]  # Nothing was worth a second run.


def test_the_second_model_is_tried_only_for_a_step_that_never_helped():
    def evaluate(mix):
        if not mix:
            return flows.Score(14, 15)
        asked.append({key: pick["model"] for key, pick in mix.items()})
        return flows.Score({"bad": 5, "fine": 15}.get(mix.get("b", {}).get("model"), 14), 15)

    asked = []
    outcome = flows.search([_step("a", "x", "x2"), _step("b", "bad", "fine")], evaluate)
    assert not any("x2" in mix.values() for mix in asked)
    assert {"a": "x", "b": "fine"} in asked
    assert outcome.chosen["b"]["model"] == "fine" and outcome.chosen["a"]["model"] == "x"


def test_two_models_for_each_step_can_be_asked_for():
    steps = [_step("a", "x", "x2"), _step("b", "y", "y2")]
    assert len(flows.combinations(steps, 1)) == 3 and len(flows.combinations(steps, 2)) == 8
    assert flows.combinations(steps, 2)[0] == {"a": {"model": "x"}, "b": {"model": "y"}}


@pytest.mark.parametrize(
    "cfg,found",
    [
        ({}, (3, 1)),
        ({"flow_check": {"all_combinations_up_to": 5, "models_per_step": 2}}, (5, 2)),
        ({"flow_check": {"all_combinations_up_to": "many", "models_per_step": 9}}, (3, 3)),
        ({"flow_check": None}, (3, 1)),
    ],
)
def test_the_two_settings(cfg, found):
    assert flows.limits(cfg) == found


def test_money_running_out_part_way_says_what_was_not_tried():
    evaluate, _asked = _table({"abc": 5, "a": 15, "b": [None]})
    outcome = flows.search(_steps("a", "b", "c"), evaluate)
    assert set(outcome.chosen) == {"a"} and outcome.unconfirmed and outcome.skipped == 5


def test_a_model_that_cannot_run_is_not_said_to_have_lowered_anything():
    def evaluate(mix):
        return flows.Score(0, 0, verdict=False) if mix else flows.Score(14, 15)

    outcome = flows.search([_step("a", "x")], evaluate)
    assert outcome.chosen == {} and outcome.untried == ["a"]


# --- what is shown ----------------------------------------------------------------------


class _FlowStub:
    def __init__(self, steps):
        self.steps, self.cases = steps, [{"input": "hi", "good": "ok"}] * 5

    def partly(self, step):
        return False

    def estimate(self, mix):
        return 0.1


def _named(step_id, name, *models):
    return flows.Step(step_id, name, {}, "openai/gpt-4o", [{"model": model} for model in models])


def _three():
    return [_named("a", "Sort message", "x/sort"), _named("b", "Diagnose the root cause", "x/why"), _named("c", "Draft reply", "x/reply")]


def test_the_plan_lists_every_combination_before_anything_runs(capsys, monkeypatch):
    from model_selector import callguard, flow_screen

    monkeypatch.setattr(callguard, "spend_cap", lambda: 1.77)
    needed = flow_screen._plan(_FlowStub(_three()), 3, 1)
    out = capsys.readouterr().out
    assert "How the check will go" in out and "The top recommendation for each step is shown below." in out
    assert "This is the test plan." in out and "this is the score to match or beat" in out
    assert "The other 7 combinations: every mix of old and new," in out
    for stage in ("Stage 1", "Stage 2", "Stage 3"):
        assert stage in out
    assert "About 11 runs · likely about $1.10 · your budget is $1.77" in out and needed == pytest.approx(1.1)
    assert "             8       old    NEW    NEW" in out


def test_the_plan_for_many_steps_says_one_change_at_a_time(capsys):
    from model_selector import flow_screen

    flow_screen._plan(_FlowStub(_three()), 2, 1)
    out = capsys.readouterr().out
    assert "at a time" in out and "At least 4 runs" in out and "combinations" not in out


def _drive(monkeypatch, steps, evaluate, **settings):
    from model_selector import callguard, flow_screen

    monkeypatch.setattr(callguard, "spend_cap", lambda: 1.77)
    monkeypatch.setattr(callguard, "spent_usd", lambda: 0.72)
    board = flow_screen.Board(steps, 1)
    today = flows.Score(13, 30)
    board.today_running()
    board.today_ran(today, done=True)
    board.steps_are(steps, every=True)
    outcome = flows.search(steps, evaluate, board, today, **settings)
    board.close()
    return outcome


def test_a_log_gets_each_line_once_as_it_finishes(capsys, monkeypatch):
    evaluate, _asked = _table({"a": 11, "c": 8, "ac": 12}, today=6)
    _drive(monkeypatch, _three(), evaluate)
    out = capsys.readouterr().out
    assert out.count("Checking your whole flow") == 1 and "\x1b" not in out
    assert out.count("score to match or beat") == 1
    for row in ("All new", "Only A", "A and C", "B and C"):
        finished = [line for line in out.splitlines() if row in line and "%" in line and "again" not in line]
        assert len(finished) == 1, row
    assert "A and C, again" in out and "best so far" in out
    assert "Time to finish shown after this run · $0.72 of $1.77 used" in out
    assert "min to finish · $0.72 of $1.77 used" in out
    assert "Elapsed" not in out and "Iteration" not in out


def test_a_terminal_redraws_the_list_where_it_is(monkeypatch):
    import io

    from model_selector import flow_screen

    class Terminal(io.StringIO):
        def isatty(self):
            return True

    screen = Terminal()
    monkeypatch.setattr(flow_screen.sys, "stdout", screen)
    monkeypatch.setattr(flow_screen.shutil, "get_terminal_size", lambda *_a: __import__("os").terminal_size((120, 60)))
    evaluate, _asked = _table({"a": 15})
    _drive(monkeypatch, _three(), evaluate)
    assert "\x1b[" in screen.getvalue()


def test_the_result_names_the_mix_and_shows_today_beside_after(monkeypatch):
    from model_selector import flow_screen

    monkeypatch.setattr(flows, "_SETTINGS", {})
    evaluate, _asked = _table({"a": 11, "ac": 12}, today=6)
    steps = _three()
    outcome = flows.search(steps, evaluate)
    lines, offered = flow_screen.result_lines([], _FlowStub(steps), outcome, [])
    text = "\n".join(lines)
    assert offered == 2 and "Best of all 8 combinations of today's and the top models" in text
    assert "Recommended" in text and "Next best" in text and "Today's models" in text
    assert "Change  Sort message: GPT-4o" in text and "Keep    Diagnose the root cause on" in text
    assert "After the recommended changes" in text
    for row in ("Accuracy", "Cost per 1,000 customer messages", "Median time to answer 1 message"):
        assert row in text
    assert "clearly worse" not in text and "says little" not in text


def test_a_result_with_nothing_to_change_has_no_after_table(monkeypatch):
    from model_selector import flow_screen

    monkeypatch.setattr(flows, "_SETTINGS", {})
    evaluate, _asked = _table({})
    steps = _three()
    lines, offered = flow_screen.result_lines([], _FlowStub(steps), flows.search(steps, evaluate), [])
    text = "\n".join(lines)
    assert offered == 0 and "No combination did as well as today's models." in text
    assert "After the recommended changes" not in text


@pytest.mark.parametrize("typed,more", [("2.00", True), ("1.40", False), ("n", False), ("", False)])
def test_running_out_of_budget_asks_for_more(capsys, monkeypatch, typed, more):
    from model_selector import callguard, flow_screen, interactive

    asked = []
    monkeypatch.setattr(callguard, "spend_cap", lambda: 1.5)
    monkeypatch.setattr(callguard, "spent_usd", lambda: 1.48)
    monkeypatch.setattr(callguard, "choose_cap", asked.append)
    monkeypatch.setattr(interactive, "ask", lambda *a, **k: typed)
    board = flow_screen.Board(_three(), 1)
    board.planned(flows.combinations(_three(), 1))
    for row in board.rows[:3]:
        row["state"] = "done"
    assert board.ask_for_more(0.2) is more
    out = capsys.readouterr().out
    assert "Budget reached during the whole-flow check" in out and "3 of 7 combinations" in out
    assert "at least $0.80 more" in out
    assert asked == ([2.0] if more else [])


# --- why a request was turned down, and what each step shows -----------------------------


class _Refused:
    def __init__(self, code, text):
        self.status_code, self.text = code, text


@pytest.mark.parametrize(
    "code,text,reason",
    [
        (403, '{"error":{"message":"Key limit exceeded (total limit)"}}', "your API key has reached its spending limit"),
        (402, '{"error":{"message":"Insufficient credits"}}', "your account is out of credit"),
        (401, "", "your API key was not accepted"),
        (403, "forbidden", "provider error"),
    ],
)
def test_a_refusal_says_why_without_copying_the_response(code, text, reason):
    from model_selector.engine import _error_reason
    from model_selector.providers.http_util import _refusal_hint

    message = f"provider returned HTTP {code}{_refusal_hint(_Refused(code, text))}"
    assert _error_reason(message) == reason
    assert "total limit" not in message and "forbidden" not in message


def test_each_step_shows_its_accuracy_and_median_time():
    from model_selector.modes import _pick_figures

    lines = _pick_figures({}, {"pick_quality": 0.95, "pick_latency_p50_ms": 640, "latency_budget_ms": 200})
    assert lines == ["  Accuracy: 95%", "  Median time: 640 ms   (your limit: 200 ms)"]
    assert _pick_figures({}, {"pick_quality": 1.0, "pick_latency_p50_ms": 1500}) == ["  Accuracy: 100%", "  Median time: 1.5 s"]


def test_a_setting_that_makes_no_sense_is_refused(tmp_path):
    from model_selector.config import load_config

    path = tmp_path / "model-selector.yaml"
    path.write_text("flow_check:\n  models_per_step: 7\n", encoding="utf-8")
    with pytest.raises(Exception, match="models_per_step"):
        load_config(path)


# --- whatever the scores, what is offered holds ------------------------------------------


@pytest.mark.parametrize("count,all_up_to", [(1, 3), (2, 3), (3, 3), (2, 0), (4, 3), (5, 3)])
def test_what_is_offered_holds_was_run_and_says_if_only_once(count, all_up_to):
    import random

    for seed in range(1500):
        pick = random.Random(seed)
        today_good = pick.choice([6, 12, 14, 15])
        money = pick.choice([None, None, pick.randint(3, 20)])
        seen, calls = [], []
        steps = [_step(chr(97 + number), "x", "y") for number in range(count)]

        def evaluate(mix):
            calls.append(1)
            if money is not None and len(calls) > money:
                return None
            if not mix:
                return flows.Score(today_good, 15)
            seen.append(flows.mix_key(mix))
            if pick.random() < 0.05:
                return flows.Score(0, 0, verdict=False)
            return flows.Score(pick.choice([3, today_good - 1, today_good, 15, pick.randint(0, 15)]) % 16, 15)

        try:
            outcome = flows.search(steps, evaluate, all_up_to=all_up_to)
        except flows.FlowStopped:
            continue
        assert len(calls) <= 60, seed
        if outcome.chosen:
            assert flows.holds(outcome.mix, outcome.today), seed
            assert flows.mix_key(outcome.chosen) in seen, seed
            assert outcome.mix.total >= outcome.today.total or outcome.unconfirmed, seed
        else:
            assert outcome.mix is outcome.today and not outcome.unconfirmed, seed
        left = [*outcome.dropped, *outcome.unchecked]
        assert sorted([*outcome.chosen, *left]) == [step.id for step in steps], seed


def test_a_mix_is_not_run_again_when_that_cannot_help():
    assert not flows.close(flows.Score(14, 15), flows.Score(30, 30))
    assert flows.close(flows.Score(13, 15), flows.Score(28, 30))


def test_too_many_combinations_are_tried_one_change_at_a_time():
    steps = [_step(str(number), "x", "y", "z") for number in range(12)]
    assert not flows.every_combination(steps, 12, 3) and flows.every_combination(steps[:3], 3, 1)


def test_money_running_out_leaves_no_row_still_running(capsys, monkeypatch):
    evaluate, _asked = _table({"abc": [None]})
    _drive(monkeypatch, _three(), evaluate)
    last = capsys.readouterr().out.split("$0.72 of $1.77 used")[-2]
    assert "not run" in last


def test_the_list_is_redrawn_without_eating_what_is_above_it(monkeypatch):
    import io

    from model_selector import flow_screen

    board = flow_screen.Board(_three(), 1)
    board.drawn = 10
    board.line_started()
    assert board.drawn == 11  # Only a running line that was shown is gone over.
    board.printed_below()
    board.line_started()
    assert board.drawn == 0


# --- Docker is found and checked as soon as it is chosen ----------------------------------


def test_docker_is_found_in_its_usual_folder(tmp_path, monkeypatch):
    import os

    from model_selector import flow_compose as compose

    tool = tmp_path / ("docker.exe" if os.name == "nt" else "docker")  # Windows finds a command by its extension.
    tool.write_text("#!/bin/sh\n", encoding="utf-8")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(compose, "_usual_folders", lambda: [tmp_path])
    assert os.path.normcase(compose._docker()) == os.path.normcase(str(tool))
    assert os.environ["PATH"].split(os.pathsep)[-1] == str(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(compose, "_usual_folders", lambda: [])
    with pytest.raises(flows.FlowStopped, match="not found"):
        compose._docker()


@pytest.mark.parametrize(
    "answers,said",
    [((1, ""), "not running"), ((0, ""), "not running"), ((0, "28.0"), "Compose did not respond")],
)
def test_a_docker_problem_is_said_plainly(monkeypatch, answers, said):
    from model_selector import flow_compose as compose

    def run(command, **_):
        code, out = (1, "") if "compose" in command else answers
        return subprocess.CompletedProcess(command, code, out, "")

    monkeypatch.setattr(compose, "_docker", lambda: "docker")
    monkeypatch.setattr(compose, "_run", run)
    with pytest.raises(flows.FlowStopped, match=said):
        compose.check_docker()


def test_a_docker_problem_brings_back_the_question_before_any_other(capsys, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from model_selector import flow_compose as compose
    from model_selector import flow_screen, interactive

    asked, typed = [], iter(["d", "s"])

    def stopped():
        raise flows.FlowStopped("Docker is installed but not running.")

    monkeypatch.setattr(compose, "check_docker", stopped)
    monkeypatch.setattr(interactive, "ask", lambda prompt, **_: asked.append(prompt) or next(typed))
    assert flow_screen._start([SimpleNamespace(repo=tmp_path, changes=None)], tmp_path) is None
    assert asked == ["Flow starts at: ", "Flow starts at: "]
    assert "not running" in capsys.readouterr().out


def test_a_flow_that_cannot_start_is_asked_for_again(capsys, monkeypatch, tmp_path):
    from model_selector import callguard, flow_screen

    starts = iter([("compose",), ("compose",), None])
    kept = []

    def checked(run, parts, started, folder, written):
        kept.append(written)
        raise flow_screen._CouldNotStart("Your services did not build: boom")

    monkeypatch.setattr(flow_screen, "_start", lambda parts, folder: next(starts))
    monkeypatch.setattr(flow_screen, "_checked", checked)
    assert flow_screen._check({}, [], tmp_path) is True
    assert len(kept) == 2 and kept[0] is kept[1]  # Inputs already written are kept.
    assert "did not build" in capsys.readouterr().out


# --- other fields and a login header -------------------------------------------------------


def test_the_other_fields_and_login_header_reach_the_service_and_nothing_else_sees_the_value():
    import json as _json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from model_selector import flow_compose as compose

    got = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            got.append((_json.loads(body), self.headers.get("Authorization"), self.headers.get("Content-Type")))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"you sent tok-secret-123")

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/x"
        flow = compose.ComposeFlow([], __import__("pathlib").Path("c.yml"), url, "message", None, {}, {"channel": "web"}, ("Authorization", "Bearer tok-secret-123"))
        row, _said = compose._try_input(url, "message", "hi", lambda: [], **flow.request)
    finally:
        server.shutdown()
    assert got == [({"channel": "web", "message": "hi"}, "Bearer tok-secret-123", "application/json")]
    assert row["output"] == "you sent [hidden]"


def _compose_answers(monkeypatch, typed, secret=""):
    from model_selector import flow_compose as compose
    from model_selector import flow_screen, interactive

    answers = iter(typed)
    monkeypatch.setattr(compose, "check_docker", lambda: None)
    monkeypatch.setattr(compose, "find_compose", lambda text, repos: text)
    monkeypatch.setattr(compose.ComposeFlow, "check_file", lambda self: None)
    monkeypatch.setattr(interactive, "ask", lambda *_a, **_k: next(answers))
    monkeypatch.setattr(flow_screen, "_read_hidden", lambda *_a: secret.pop(0) if isinstance(secret, list) else secret)
    return flow_screen._start_compose([], None)


def test_each_new_question_says_what_to_type_and_shows_an_example(capsys, monkeypatch):
    found = _compose_answers(
        monkeypatch, ["c.yml", "localhost:8000/h", "message", '{"a": }', "[1]", '{"message": 1}', '{"id": "t"}', "Authorization: Bearer x", "Authorization"], "Bearer abc123"
    )
    assert found == ("compose", "c.yml", "http://localhost:8000/h", "message", {"id": "t"}, ("Authorization", "Bearer abc123"))
    out = capsys.readouterr().out
    for said in ("Example: message", 'Example: {"customer_id": "test-1", "channel": "web"}', "Example: Authorization", "Example: Bearer my-test-token"):
        assert said in out
    assert "not valid JSON" in out and "inside { }" in out and "already holds the input" in out and "only the header's name" in out
    assert "abc123" not in out


def test_enter_skips_what_is_not_needed(monkeypatch):
    assert _compose_answers(monkeypatch, ["c.yml", "localhost:8000/h", "message", "", ""])[3:] == ("message", {}, None)
    # Plain text has no room for other fields, so they are not asked for.
    assert _compose_answers(monkeypatch, ["c.yml", "localhost:8000/h", "", ""])[3:] == ("", {}, None)


@pytest.mark.parametrize(
    "value,echo",
    [
        ("Bearer abcdefgh12:SECRETtail", "x" * 250 + " Bearer abcdefgh12:SECRETtail"),
        ("session=SECRETsess123; theme=dark", "hello session SECRETsess123"),
        ('Digest k="SECRETq1value"', '{"got": "Digest k=\\"SECRETq1value\\""}'),
        ("Basic dXNlcjpTRUNSRVRwYXNz", "user SECRETpass"),
        ("SECRET" + "z" * 3000, "NotFoundError " + "y" * 500 + " SECRET" + "z" * 3000),
    ],
)
def test_no_part_of_a_login_value_is_left_to_show(value, echo):
    from model_selector import flow_compose as compose

    left = compose.hide(echo, compose.private_parts(value))
    assert "SECRET" not in left and "zzzzzzzz" not in left


def test_a_short_login_value_leaves_ordinary_words_alone():
    from model_selector import flow_compose as compose

    assert compose.hide("the latest test", compose.private_parts("test")) == "the latest [hidden]"


def test_enter_at_the_header_value_goes_back(monkeypatch, capsys):
    found = _compose_answers(monkeypatch, ["c.yml", "localhost:8000/h", "message", "", "Authorization", ""], secret=[""])
    assert found[-1] is None and "No value typed" in capsys.readouterr().out


def test_a_service_that_turns_the_login_down_says_so():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from model_selector import flow_compose as compose

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b"bad token tok-secret-123")

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        row = compose._send(f"http://127.0.0.1:{server.server_port}/x", "message", "hi", login=("Authorization", "tok-secret-123"))
    finally:
        server.shutdown()
    assert row["turned_down"] and "tok-secret-123" not in row["error"]
