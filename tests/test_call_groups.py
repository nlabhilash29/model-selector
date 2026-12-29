"""Grouped model-call review, full agent names, and per-agent overrides."""

from __future__ import annotations

from pathlib import Path

from model_selector.call_groups import agent_suffix, group_calls, per_agent_overrides, review_groups, review_lines
from model_selector.models import EvalCase
from model_selector.scanners.scan import CallSite, scan_repo

ROOT = Path(__file__).resolve().parents[1]
AGENTS = ROOT / "examples" / "three-agents"


def _site(repo: str, file: str, function: str, line: int = 7) -> CallSite:
    return CallSite(file=file, line=line, language="python", sdk="openai", model=None, prompt=None, function=function, enclosing=function, repo=repo)


def test_agent_names_are_never_shortened():
    agents = ["Triage", "Access", "Onboarding", "Offboarding", "HR", "Incident", "Change"]
    lines = agent_suffix(agents, width=40, prefix="  1. Classify the request")
    text = "\n".join(lines)
    assert "+ " not in text
    assert "more" not in text
    for name in agents:
        assert name in text
    assert lines[0].endswith("(7 agents)")


def test_short_agent_list_stays_on_the_group_line():
    lines = agent_suffix(["Access"], width=80, prefix="  4. Check access policy")
    assert lines == ["  4. Check access policy"]
    lines = agent_suffix(["Triage", "Access"], width=80, prefix="  1. Classify the request")
    assert lines == ["  1. Classify the request (Triage, Access)"]


def test_three_agents_share_classify_and_keep_unique_work():
    repos = [AGENTS / "triage", AGENTS / "access", AGENTS / "incident"]
    sites = []
    for repo in repos:
        sites.extend(scan_repo(repo))
    groups = group_calls(sites, repos, {})
    shared = [group for group in groups if group["shared"]]
    unique = [group for group in groups if not group["shared"]]
    assert shared
    assert set(shared[0]["agents"]) == {"Triage", "Access", "Incident"}
    assert unique
    screen = "\n".join(review_lines(groups, call_count=len(sites), agent_count=3, width=80))
    assert "Did I find all your model calls?" in screen
    assert "Shared by several agents" in screen
    assert "Triage, Access, Incident" in screen
    assert "+ " not in screen


def test_add_and_move_call(monkeypatch):
    repos = [AGENTS / "access"]
    sites = scan_repo(repos[0])
    groups = group_calls(sites, repos, {})
    answers = iter(["a", "not written yet", "1", "y"])
    monkeypatch.setattr("model_selector.interactive.ask", lambda prompt, optional=False: next(answers))
    updated = review_groups(groups, sites, repos, {})
    labels = [call for group in updated for call in group["calls"] if not call.get("found", True)]
    assert labels
    assert labels[0]["function"] == "not written yet"

    answers = iter(["m", "missing", "1", "y"])
    monkeypatch.setattr("model_selector.interactive.ask", lambda prompt, optional=False: next(answers))
    review_groups(updated, sites, repos, {})


def test_per_agent_override_when_another_model_scores_better():
    cases = [
        EvalCase(id="a1", task_id="group_1", input="x", expected="y", metadata={"agent": "Access"}),
        EvalCase(id="t1", task_id="group_1", input="x", expected="y", metadata={"agent": "Triage"}),
    ]
    results = [
        {"model": "small", "outputs": [{"case_id": "a1", "score": 0.2}, {"case_id": "t1", "score": 0.9}]},
        {"model": "strong", "outputs": [{"case_id": "a1", "score": 0.95}, {"case_id": "t1", "score": 0.8}]},
    ]
    overrides = per_agent_overrides(cases, results, "small")
    assert overrides == [{"agent": "Access", "model": "strong"}]
