"""Live OpenRouter findings: model ids, code rules, rank parsing, and spend."""

from __future__ import annotations

import pytest

from model_selector.engine import _candidates_for_task, run_eval
from model_selector.gates import configure
from model_selector.graders.registry import grade
from model_selector.modelcheck import filter_listed_candidates
from model_selector.models import Candidate, EvalCase, ModelOutput, TaskSpec
from model_selector.pricing import billed_cost
from model_selector.providers.code import CodeProvider, has_code_rule
from model_selector.providers.model_ids import native_model_id
from model_selector.rankparse import rank_labels
from model_selector.suggest import suggest_for_tasks


def test_mercury_display_name_maps_to_decisions_slug():
    assert native_model_id("mercury decide", "openrouter-decisions") == "inception/mercury-decide"
    assert native_model_id("inception/mercury", "openrouter-decisions") == "inception/mercury-decide"
    assert native_model_id("liquid/d1", "openrouter-decisions") == "liquid/d1.3"


def test_unknown_gateway_model_is_dropped_before_spend():
    mercury = Candidate(
        id="decision-mercury",
        tier="decision",
        model="mercury decide",
        provider="openrouter-decisions",
        supports_decisions=True,
    )
    decision = Candidate(
        id="decision-decision",
        tier="decision",
        model="cloudflare/clef-flash",
        provider="openrouter-decisions",
        supports_decisions=True,
    )

    def listed(provider: str):
        assert provider == "openrouter-decisions"
        return ["cloudflare/clef-flash", "liquid/d1.3"]

    kept, messages = filter_listed_candidates([mercury, decision], offline=False, list_ids=listed)
    assert [cand.id for cand in kept] == ["decision-decision"]
    assert any("inception/mercury-decide" in message and "not on the" in message for message in messages)


def test_code_rule_is_not_offered_without_a_registered_rule():
    task = TaskSpec(
        id="rank-playbooks",
        name="rank-playbooks",
        task_type="rank",
        code_eligible=True,
        suggested_tiers=["code", "decision", "small"],
    )
    assert has_code_rule(task.id) is False
    code = Candidate(id="code-rule", tier="code", model="code", provider="code")
    small = Candidate(id="small", tier="small", model="openai/gpt-4o-mini", provider="mock")
    chosen = _candidates_for_task(task, [code, small])
    assert all(cand.tier != "code" for cand in chosen)
    plan = suggest_for_tasks([task], offline=True)
    offered = [
        (row.get("candidate") or {}).get("id")
        for step in plan.get("tasks") or []
        for row in step.get("suggestions") or []
    ]
    assert "code-rule" not in offered
    output = CodeProvider().complete(code, task, {"message": "slow laptop"}, "rank")
    # The provider still reports the missing rule if called directly. A normal
    # run must not call it, which the candidate filter above guarantees.
    assert output.error == "no_code_rule"


def test_live_ranked_json_scores_against_playbook_ids():
    task = TaskSpec(id="rank-playbooks", name="rank-playbooks", task_type="rank", grader="rank")
    case = EvalCase(
        id="c1",
        task_id="rank-playbooks",
        input={
            "message": "I need Figma admin access",
            "playbooks": (
                '[{"id": "grant_app_access", "title": "Grant application access"},'
                ' {"id": "install_app", "title": "Install an application"}]'
            ),
        },
        expected={"ranked": [{"id": "grant_app_access"}, {"id": "install_app"}]},
    )
    text = """```json
{"ranked": [{"id": "Grant application access", "score": 0.9, "why": "access"}, {"id": "install-app", "score": 0.2, "why": "other"}]}
```"""
    scored = grade(task, case, ModelOutput(text=text))
    assert scored.score >= 0.9
    assert scored.detail["predicted"][0] == "grant_app_access"
    assert rank_labels(case.input) == ["grant_app_access", "install_app"]


def test_network_guard_does_not_count_as_spend(tmp_path):
    class Blocked:
        name = "blocked"

        def complete(self, candidate, task, case_input, prompt):
            return ModelOutput(error="provider URL was refused by the network guard", reached_provider=False)

        def decide(self, candidate, task, case_input):
            return self.complete(candidate, task, case_input, "")

    configure(flags={"send", "spend"}, audit_path=tmp_path / "approvals.jsonl")
    task = TaskSpec(id="t", name="t", task_type="writing", grader="exact", suggested_tiers=["small"])
    cases = {"t": [EvalCase(id="c1", task_id="t", input="hello", expected="ok")]}
    cfg = {
        "budget_usd": 1.0,
        "repeats": 1,
        "candidates": [
            {
                "id": "small",
                "tier": "small",
                "model": "openai/gpt-4o-mini",
                "provider": "openai",
                "family": "openai",
                "input_cost_per_mtok": 0.15,
                "output_cost_per_mtok": 0.60,
            }
        ],
    }
    run = run_eval([task], cases, cfg, offline=False, provider=Blocked())
    assert run["budget"]["spent_usd"] == 0.0


def test_optional_prompt_eof_does_not_fail_a_configured_run(monkeypatch):
    from model_selector.targets import ensure_run_settings

    def ended(_prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", ended)
    cfg = {
        "budget_usd": 2.0,
        "targets": {"default": {"accuracy": 0.8, "latency_ms": 2000}, "steps": {}},
    }
    resolved = ensure_run_settings(cfg, interactive=True)
    assert resolved["budget_usd"] == 2.0
    assert resolved["targets"]["default"]["accuracy"] == 0.8
    with pytest.raises(RuntimeError, match="budget"):
        ensure_run_settings({"targets": {"default": {"accuracy": 0.8, "latency_ms": 2000}}}, interactive=True)


def test_provider_usage_cost_is_preferred_over_the_estimate():
    cand = Candidate(
        id="small",
        tier="small",
        model="openai/gpt-4o-mini",
        provider="openrouter",
        input_cost_per_mtok=0.15,
        output_cost_per_mtok=0.60,
    )
    charged = billed_cost(
        cand,
        0.0004,
        400,
        80,
        offline=False,
        cost_reported=True,
    )
    assert charged == 0.0004
    blocked = billed_cost(
        cand,
        0.0,
        400,
        80,
        offline=False,
        error="offline mode forbids network calls",
        reached_provider=False,
    )
    assert blocked == 0.0
