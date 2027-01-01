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
    outcome = flows.search([_step("a", "x"), _step("b", "y")], evaluate)
    assert set(outcome.chosen) == {"a", "b"} and not outcome.dropped
    assert len(asked) == 2  # Today's models, then everything.


def test_the_step_that_lowers_the_result_is_dropped():
    evaluate, _asked = _scores(lambda mix: 9 if mix.get("b") else 14)
    outcome = flows.search([_step("a", "x"), _step("b", "y"), _step("c", "z")], evaluate)
    assert set(outcome.chosen) == {"a", "c"} and outcome.dropped == ["b"]
    assert (outcome.everything.good, outcome.mix.good) == (9, 14)


def test_the_backup_is_used_when_it_holds():
    evaluate, _asked = _scores(lambda mix: 9 if mix.get("b") == "y" else 14)
    outcome = flows.search([_step("a", "x"), _step("b", "y", "y2")], evaluate)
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
    assert outcome.chosen == {} and outcome.dropped == ["a"] and outcome.mix.good == 14


def test_one_answer_short_is_run_again():
    results = iter([14, 13, 14, 14])
    asked = []

    def evaluate(mix):
        asked.append(bool(mix))
        return flows.Score(next(results), 15)

    outcome = flows.search([_step("a", "x")], evaluate)
    assert asked == [False, True, True, False]
    # 27 of 30 is still below 14 of 15, so the change is not kept, and the real counts are shown.
    assert outcome.chosen == {} and (outcome.everything.good, outcome.everything.total) == (27, 30)


def test_money_running_out_offers_only_what_was_checked():
    calls = []

    def evaluate(mix):
        calls.append(mix)
        if len(calls) > 3:
            return None
        return flows.Score(9 if mix.get("b") else 14, 15)

    outcome = flows.search([_step("a", "x"), _step("b", "y"), _step("c", "z")], evaluate)
    assert set(outcome.chosen) == {"a"} and outcome.unchecked == ["b", "c"]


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
