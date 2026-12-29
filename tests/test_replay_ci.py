"""Recorded replay for CI. No network and no real keys."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

from model_selector.call_groups import agent_suffix
from model_selector.gates import configure
from model_selector.interactive import ask_secret, progress
from model_selector.modes import audit
from model_selector.screens import next_step_lines

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "acme-itsm" / "sample-repo"
AGENTS = ROOT / "examples" / "three-agents"
RECORDED = Path(__file__).resolve().parent / "fixtures" / "recorded"


_EXPECTED: dict[str, object] = {}


def _cases_for(prompt: str, step_id: str) -> list[dict]:
    marker = "Steps: "
    at = prompt.find(marker)
    row = {}
    if at >= 0:
        raw = prompt[at + len(marker) :]
        end = raw.find("\nCatalog:")
        try:
            row = next(item for item in json.loads(raw[:end] if end >= 0 else raw) if str(item.get("id")) == step_id)
        except (json.JSONDecodeError, StopIteration):
            row = {}
    labels = row.get("labels") or []
    keys = row.get("json_keys") or []
    cases = []
    for index in range(1, 5):
        if labels:
            expected = labels[index % len(labels)]
        elif keys:
            expected = {key: f"{key}-{index}" for key in keys}
        elif row.get("output") == "rank" or "rank" in str(row.get("name") or "").lower():
            expected = ["B", "A", "C"]
        elif row.get("output") == "text":
            expected = f"A short free-text answer for case {index}."
        else:
            expected = f"answer-{index}"
        incoming = f"Example {index} for {step_id}"
        cases.append({"input": incoming, "expected": expected})
        _EXPECTED[incoming] = expected
    return cases


def _answer_for(prompt: str) -> str:
    import re

    text = prompt or ""
    for incoming, expected in _EXPECTED.items():
        if incoming in text:
            return json.dumps(expected) if isinstance(expected, (dict, list)) else str(expected)
    match = re.search(r"Example (\d+) for ", text)
    index = int(match.group(1)) if match else 1
    if "Extract fields:" in text:
        listed = text.split("Extract fields:", 1)[1].split(" as JSON", 1)[0]
        keys = [part.strip() for part in listed.split(",") if part.strip()]
        return json.dumps({key: f"{key}-{index}" for key in keys})
    if "Pick exactly one of:" in text:
        listed = text.split("Pick exactly one of:", 1)[1].split(".", 1)[0]
        labels = [part.strip() for part in listed.split(",") if part.strip() and part.strip() != "the given options"]
        if labels:
            return labels[index % len(labels)]
        return "Incident"
    if "Answer yes or no" in text:
        return "No" if index % 2 else "Yes"
    if "ranked list" in text or "Rank" in text:
        return f"network, access, hardware, case {index}"
    return f"A short free-text answer for case {index}."


def _chat(prompt: str) -> dict:
    if prompt.startswith("Draft the agent flow"):
        content = {
            "steps": [
                {"id": "gateway-classify", "purpose": "Classify the request.", "task_type": "pick_one", "from_steps": ["gateway-classify"], "feeds": []},
                {"id": "handover-summary", "purpose": "Summarize the handover.", "task_type": "summarization", "from_steps": ["handover-summary"], "feeds": []},
            ],
            "links": [],
            "mismatches": [],
        }
    elif prompt.startswith("You help an engineer choose"):
        ids = []
        marker = "Steps: "
        at = prompt.find(marker)
        if at >= 0:
            raw = prompt[at + len(marker) :]
            end = raw.find("\nCatalog:")
            try:
                ids = [str(row.get("id")) for row in json.loads(raw[:end] if end >= 0 else raw)]
            except json.JSONDecodeError:
                ids = []
        content = {
            "steps": [
                {
                    "id": step_id,
                    "candidates": [
                        {"model": "openai/gpt-4o-mini", "provider": "openrouter", "why": "A small model is enough to try first."},
                        {"model": "anthropic/claude-sonnet-5.6", "provider": "openrouter", "why": "A stronger model can check the harder cases."},
                    ],
                    "cases": _cases_for(prompt, step_id),
                }
                for step_id in (ids or ["group_1"])
            ]
        }
    else:
        payload = json.loads((RECORDED / "chat.json").read_text(encoding="utf-8"))
        if "Score 0-1" in prompt or '"score"' in prompt:
            payload["choices"][0]["message"]["content"] = json.dumps({"score": 1.0, "pass": True, "reason": "The answer matches."})
        else:
            payload["choices"][0]["message"]["content"] = _answer_for(prompt)
        return payload
    payload = json.loads((RECORDED / "chat.json").read_text(encoding="utf-8"))
    payload["choices"][0]["message"]["content"] = json.dumps(content)
    return payload


def _install_replay(monkeypatch, models):
    def fake_post(url, headers, payload, timeout=60.0):
        prompt = payload["messages"][0]["content"]
        if isinstance(prompt, list):
            prompt = " ".join(str(part.get("text") or "") for part in prompt if isinstance(part, dict))
        return _chat(str(prompt))

    def blocked(*_args, **_kwargs):
        raise AssertionError("The replay must not open a network connection.")

    monkeypatch.setattr("model_selector.providers.http_util.post_json", fake_post)
    monkeypatch.setattr("model_selector.providers.openrouter.post_json", fake_post)
    monkeypatch.setattr("model_selector.providers.hosts.get_json", lambda *a, **k: models)
    monkeypatch.setattr("model_selector.providers.http_util.get_json", blocked)
    monkeypatch.setattr(
        "model_selector.catalog.load.public_openrouter_models",
        lambda: {
            row["id"]: {
                "prompt": float(row["pricing"]["prompt"]),
                "completion": float(row["pricing"]["completion"]),
                "context_length": row["context_length"],
                "modality": "text",
            }
            for row in models["data"]
        },
    )


def _drive(monkeypatch, secrets):
    def fake_ask(prompt, optional=False):
        if prompt.startswith("Test cases"):
            return "w"
        if prompt.startswith("Next choice"):
            return "n"
        if prompt.startswith("Your choice") or prompt.startswith("Type y"):
            return "y"
        return ""

    def fake_secret(prompt):
        secrets.append(prompt)
        return "replay-key"

    monkeypatch.setattr("model_selector.interactive.stdin_is_interactive", lambda: True)
    monkeypatch.setattr("model_selector.interactive.ask", fake_ask)
    monkeypatch.setattr("model_selector.interactive.ask_secret", fake_secret)
    monkeypatch.setattr("model_selector.firstrun.ask_secret", fake_secret, raising=False)
    monkeypatch.setattr("model_selector.gates.stdin_is_interactive", lambda: True, raising=False)


def _config(path: Path) -> None:
    path.write_text(
        "budget_usd: 5.0\n"
        "provider: openrouter\n"
        "targets:\n  default:\n    accuracy: 0.8\n    latency_ms: 2000\n"
        "ranking:\n  priority: accuracy\n  limits: {accuracy: must_meet, cost: must_meet, latency: must_meet}\n",
        encoding="utf-8",
    )


def test_single_agent_replay_reaches_the_report(tmp_path: Path, monkeypatch):
    repo = tmp_path / "sample-repo"
    shutil.copytree(SAMPLE, repo)
    config = tmp_path / "model-selector.yaml"
    _config(config)
    models = json.loads((RECORDED / "models.json").read_text(encoding="utf-8"))
    secrets = []
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_SELECTOR_REASONING_MODEL", raising=False)
    monkeypatch.delenv("MODEL_SELECTOR_REASONING_PROVIDER", raising=False)
    _install_replay(monkeypatch, models)
    _drive(monkeypatch, secrets)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("getpass.getpass", lambda prompt: secrets.append(prompt) or "replay-key")
    hidden = ask_secret("Paste your OpenRouter key. It stays hidden and is not saved: ")
    monkeypatch.setenv("OPENROUTER_API_KEY", hidden)
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    audit(repo, out_dir=tmp_path / "audit", config_path=config, offline=False, budget=5.0)
    assert secrets, "hidden key entry was not asked"
    assert (tmp_path / "audit" / "report.md").exists()
    report = (tmp_path / "audit" / "report.md").read_text(encoding="utf-8")
    assert "Classify the request" in report
    assert "Extract the person, app and goal" in report
    assert "placeholder" not in report.lower()
    assert "pass^k" not in report
    assert "Closest is None" not in report
    assert "Models suggested and tested: None" not in report
    assert (tmp_path / "audit" / "test-cases.md").exists()
    assert "What we tested with" in report
    assert "What we tested with" in (tmp_path / "audit" / "report.html").read_text(encoding="utf-8")
    cases_text = (tmp_path / "audit" / "test-cases.md").read_text(encoding="utf-8")
    assert cases_text.count("### Case ") >= 10
    assert (tmp_path / "audit" / "answers.json").exists()
    answers = json.loads((tmp_path / "audit" / "answers.json").read_text(encoding="utf-8"))
    assert answers and all("[NAME]" not in str(row.get("answer") or "") for row in answers)
    rank_scores = [row.get("score") for row in answers if str(row.get("step")) == "group_4"]
    assert rank_scores and max(rank_scores) == 1.0
    flow = (tmp_path / "audit" / "flow.yaml").read_text(encoding="utf-8")
    assert "groups:" in flow


def test_multi_agent_replay_reaches_the_report(tmp_path: Path, monkeypatch):
    repos = [AGENTS / "triage", AGENTS / "access", AGENTS / "incident"]
    config = tmp_path / "model-selector.yaml"
    _config(config)
    models = json.loads((RECORDED / "models.json").read_text(encoding="utf-8"))
    secrets = []
    monkeypatch.setenv("OPENROUTER_API_KEY", "replay-key")
    monkeypatch.delenv("MODEL_SELECTOR_REASONING_MODEL", raising=False)
    monkeypatch.delenv("MODEL_SELECTOR_REASONING_PROVIDER", raising=False)
    _install_replay(monkeypatch, models)
    _drive(monkeypatch, secrets)
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    audit(repos, out_dir=tmp_path / "audit", config_path=config, offline=False, budget=5.0)
    report = (tmp_path / "audit" / "report.md").read_text(encoding="utf-8")
    flow = (tmp_path / "audit" / "flow.yaml").read_text(encoding="utf-8")
    assert "Triage" in flow and "Access" in flow and "Incident" in flow
    assert "+ " not in report
    assert (tmp_path / "audit" / "report.md").exists()


def test_multi_agent_replay_report_names_the_steps(tmp_path: Path, monkeypatch):
    repos = [AGENTS / "triage", AGENTS / "access", AGENTS / "incident"]
    config = tmp_path / "model-selector.yaml"
    _config(config)
    models = json.loads((RECORDED / "models.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "replay-key")
    _install_replay(monkeypatch, models)
    _drive(monkeypatch, [])
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    audit(repos, out_dir=tmp_path / "audit", config_path=config, offline=False, budget=5.0)
    report = (tmp_path / "audit" / "report.md").read_text(encoding="utf-8")
    assert "Classify the request" in report
    assert "placeholder" not in report.lower()


def test_resume_reuses_checkpoint_without_new_calls(tmp_path: Path, monkeypatch):
    repo = tmp_path / "sample-repo"
    shutil.copytree(SAMPLE, repo)
    config = tmp_path / "model-selector.yaml"
    _config(config)
    models = json.loads((RECORDED / "models.json").read_text(encoding="utf-8"))
    calls = {"n": 0}
    monkeypatch.setenv("OPENROUTER_API_KEY", "replay-key")
    _install_replay(monkeypatch, models)
    original = __import__("model_selector.providers.http_util", fromlist=["post_json"]).post_json

    def counting(url, headers, payload, timeout=60.0):
        calls["n"] += 1
        return original(url, headers, payload, timeout)

    monkeypatch.setattr("model_selector.providers.http_util.post_json", counting)
    monkeypatch.setattr("model_selector.providers.openrouter.post_json", counting)
    _drive(monkeypatch, [])
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    audit(repo, out_dir=tmp_path / "audit", config_path=config, offline=False, budget=5.0)
    first = calls["n"]
    configure(flags=set(), audit_path=tmp_path / "approvals2.jsonl")
    audit(repo, out_dir=tmp_path / "audit", config_path=config, offline=False, budget=5.0)
    assert calls["n"] - first < 10
    assert (tmp_path / "audit" / "checkpoint.json").exists()
    report = (tmp_path / "audit" / "report.md").read_text(encoding="utf-8")
    assert "Spent: $0.00" in report or "Spent: $0.000" in report


def test_budget_stop_prints_spend(tmp_path: Path, monkeypatch, capsys):
    from model_selector.callguard import set_spend_cap

    repo = tmp_path / "sample-repo"
    shutil.copytree(SAMPLE, repo)
    config = tmp_path / "model-selector.yaml"
    _config(config)
    models = json.loads((RECORDED / "models.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "replay-key")
    _install_replay(monkeypatch, models)
    _drive(monkeypatch, [])
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    set_spend_cap(0.00005)
    audit(repo, out_dir=tmp_path / "audit", config_path=config, offline=False, budget=5.0)
    text = capsys.readouterr().out + capsys.readouterr().err
    assert "Spent so far" in text or "budget" in text.lower()
    assert (tmp_path / "audit" / "report.md").exists()


def test_openrouter_only_replay_runs_without_a_config(tmp_path: Path, monkeypatch):
    repo = tmp_path / "sample-repo"
    shutil.copytree(SAMPLE, repo)
    models = json.loads((RECORDED / "models.json").read_text(encoding="utf-8"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "replay-key")
    monkeypatch.delenv("MODEL_SELECTOR_REASONING_MODEL", raising=False)
    monkeypatch.delenv("MODEL_SELECTOR_REASONING_PROVIDER", raising=False)
    monkeypatch.delenv("MODEL_SELECTOR_PROVIDER", raising=False)
    _install_replay(monkeypatch, models)
    _drive(monkeypatch, [])
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    audit(repo, out_dir=tmp_path / "audit", config_path=None, offline=False, budget=5.0)
    report = (tmp_path / "audit" / "report.md").read_text(encoding="utf-8")
    assert "Classify the request" in report
    assert "No provider is set" not in report


def test_hidden_key_entry_uses_getpass(monkeypatch):
    seen = []

    def fake_getpass(prompt):
        seen.append(prompt)
        return "hidden-key"

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("getpass.getpass", fake_getpass)
    assert ask_secret("Paste the key: ") == "hidden-key"
    assert seen == ["Paste the key: "]


def _plan_fixture(tmp_path: Path):
    from model_selector.cases_file import write_test_cases
    from model_selector.models import EvalCase, TaskSpec

    out = tmp_path / "out"
    out.mkdir()
    task = TaskSpec(id="classify", name="Classify the request", task_type="pick_one", choices=["Incident", "Change"])
    cases = [
        EvalCase(id=f"u{i}", task_id="classify", input=f"user case {i}", expected="Incident", source="imported")
        for i in range(2)
    ] + [
        EvalCase(id=f"w{i}", task_id="classify", input=f"written case {i}", expected="Change", source="synthetic")
        for i in range(8)
    ]
    write_test_cases(out / "test-cases.md", [task], {"classify": cases})
    cfg = {
        "budget_usd": 5.0,
        "repeats": 1,
        "provider": "mock",
        "reasoning_model": "mock-frontier",
        "reasoning_provider": "mock",
        "_out_dir": str(out),
        "cases_per_step": 10,
    }
    plan = {
        "tasks": [
            {
                "task_id": "classify",
                "suggestions": [{"candidate": {"model": "mock-small", "provider": "mock", "cost_per_request": 0.01}}],
            }
        ]
    }
    return cfg, task, {"classify": cases}, plan, out


def _drive_plan(monkeypatch, answers):
    replies = iter(answers)

    def fake_ask(prompt, optional=False):
        return next(replies)

    monkeypatch.setattr("model_selector.interactive.stdin_is_interactive", lambda: True)
    monkeypatch.setattr("model_selector.interactive.ask", fake_ask)
    monkeypatch.setattr("model_selector.gates.stdin_is_interactive", lambda: True, raising=False)


def test_replay_edit_file_then_return_to_the_run_plan(tmp_path: Path, monkeypatch, capsys):
    from model_selector.gates import configure
    from model_selector.modes import _approve_run_plan

    cfg, task, cases, plan, out = _plan_fixture(tmp_path)
    path = out / "test-cases.md"
    path.write_text(path.read_text(encoding="utf-8").replace("user case 0", "edited printer jam"), encoding="utf-8")
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    _drive_plan(monkeypatch, ["e", "y"])
    _approve_run_plan(cfg, offline=False, tasks=[task], test_plan=plan, cases_by_task=cases)
    shown = capsys.readouterr().err
    assert shown.count("Question 8 of 8: Run the test?") >= 2
    assert "Type 'o' to open the test cases in your editor" in shown
    assert cases["classify"][0].input == "edited printer jam"


def test_replay_change_count_from_ten_to_five(tmp_path: Path, monkeypatch, capsys):
    from model_selector.gates import configure
    from model_selector.modes import _approve_run_plan

    cfg, task, cases, plan, out = _plan_fixture(tmp_path)
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    _drive_plan(monkeypatch, ["c", "5", "", "y"])
    _approve_run_plan(cfg, offline=False, tasks=[task], test_plan=plan, cases_by_task=cases)
    shown = capsys.readouterr().err
    assert "5 test cases" in shown
    assert len(cases["classify"]) == 5
    assert sum(1 for case in cases["classify"] if case.source == "imported") == 2
    assert "written case" not in "".join(str(case.input) for case in cases["classify"] if case.source == "imported")


def test_replay_several_run_plan_actions_in_a_row(tmp_path: Path, monkeypatch, capsys):
    from model_selector.gates import configure
    from model_selector.modes import _approve_run_plan

    cfg, task, cases, plan, out = _plan_fixture(tmp_path)
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    monkeypatch.setattr("model_selector.cases_file.open_test_cases", lambda path: None)
    _drive_plan(monkeypatch, ["e", "v", "o", "c", "5", "", "y"])
    _approve_run_plan(cfg, offline=False, tasks=[task], test_plan=plan, cases_by_task=cases)
    shown = capsys.readouterr().err
    assert shown.count("Question 8 of 8: Run the test?") >= 5
    assert shown.count("Type 'v' to view all test cases") >= 5
    assert len(cases["classify"]) == 5


def test_replay_malformed_edit_points_to_the_line(tmp_path: Path, monkeypatch, capsys):
    from model_selector.gates import configure
    from model_selector.modes import _approve_run_plan

    cfg, task, cases, plan, out = _plan_fixture(tmp_path)
    path = out / "test-cases.md"
    text = path.read_text(encoding="utf-8")
    broken = text.replace("Expected:\nIncident", "Expected:\n", 1)
    path.write_text(broken, encoding="utf-8")
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    _drive_plan(monkeypatch, ["v", "n"])
    try:
        _approve_run_plan(cfg, offline=False, tasks=[task], test_plan=plan, cases_by_task=cases)
    except RuntimeError as exc:
        assert "Stopped" in str(exc)
    captured = capsys.readouterr()
    shown = captured.out + captured.err
    assert "Line " in shown
    assert "missing an expected answer" in shown
    assert shown.count("Question 8 of 8: Run the test?") >= 2


def test_ascii_console_uses_plain_bullets(monkeypatch):
    stream = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    monkeypatch.setattr("sys.stdout", stream)
    lines = next_step_lines([("y", "continue"), ("n", "stop")])
    text = "\n".join(lines)
    assert "•" not in text
    assert "- Type 'y' to continue" in text
    assert "'" in text


def test_long_agent_list_wraps_and_names_every_agent():
    agents = ["Triage", "Access", "Onboarding", "Offboarding", "Human Resources", "Incident", "Change"]
    lines = agent_suffix(agents, width=36, prefix="  1. Classify the request")
    text = "\n".join(lines)
    assert lines[0].endswith("(7 agents)")
    assert "+ " not in text
    for name in agents:
        assert name in text
    assert len(lines) > 2


def test_progress_spinner_falls_back_on_a_plain_console(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    progress("Reading your code…")
    assert "Reading your code" in capsys.readouterr().out
