"""A live model call must have an approval from this run."""

from __future__ import annotations

from pathlib import Path

import pytest

from model_selector.callguard import authorize_call, record_approval, reset_calls
from model_selector.gates import configure, require, set_preapprovals
from model_selector.models import Candidate, TaskSpec
from model_selector.providers.registry import RouterProvider


def test_provider_guard_blocks_a_call_with_no_approval():
    reset_calls()
    configure(flags=set())
    provider = RouterProvider()
    candidate = Candidate(id="live", tier="small", model="openai/gpt-4o-mini", provider="openai")
    task = TaskSpec(id="t", name="t", task_type="writing")
    with pytest.raises(RuntimeError, match="approval"):
        provider.complete(candidate, task, "hello", "hello")


def test_plan_and_spend_cover_benchmark_and_judge_calls():
    reset_calls()
    record_approval("plan", {"model": "openai/gpt-4o-mini", "gateway": "openai"})
    with pytest.raises(RuntimeError, match="spend"):
        authorize_call(model="openai/gpt-4o-mini", provider="openai", purpose="benchmark")
    record_approval("spend", {"cap_usd": 1.0})
    assert authorize_call(model="openai/gpt-4o-mini", provider="openai", purpose="benchmark")
    assert authorize_call(model="openai/gpt-4o-mini", provider="openai", purpose="judge")


def test_send_approval_covers_reasoning_calls():
    reset_calls()
    record_approval("flow-send", {"model": "reasoner", "host": "openrouter"})
    assert authorize_call(model="reasoner", provider="openrouter", purpose="flow drafting")
    assert authorize_call(model="reasoner", provider="openrouter", purpose="candidate suggestion")


def test_saved_preapproval_skips_the_prompt(tmp_path: Path, monkeypatch):
    configure(flags=set(), audit_path=tmp_path / "a.jsonl")
    set_preapprovals(
        [{"gate": "plan", "model": "reasoner", "gateway": "openrouter", "purpose": "benchmark", "cap": 2.0}]
    )
    asked = []
    monkeypatch.setattr("model_selector.interactive.stdin_is_interactive", lambda: True)
    monkeypatch.setattr("model_selector.interactive.ask", lambda prompt, optional=False: asked.append(prompt) or "n")
    require("plan", {"model": "reasoner", "gateway": "openrouter", "purpose": "benchmark", "cap_usd": 2.0})
    require("plan", {"model": "reasoner", "gateway": "openrouter", "purpose": "benchmark", "cap_usd": 2.0})
    assert asked == []


def test_plan_audit_and_watch_do_not_call_without_approval_declined(tmp_path: Path, monkeypatch):
    """Plan, Audit, and Watch stop before a live call when the covering gate is missing."""
    from model_selector.modes import audit, plan, watch

    configure(flags=set(), audit_path=tmp_path / "a.jsonl")
    monkeypatch.setattr("model_selector.runstate.require_live_credentials", lambda cfg: None)
    design = tmp_path / "design.md"
    design.write_text("# Agent\n\n### Choose\n- task_type: pick_one\n", encoding="utf-8")
    cfg = tmp_path / "model-selector.yaml"
    cfg.write_text(
        "budget_usd: 1\nprovider: openai\nreasoning_model: openai/gpt-4o-mini\nreasoning_provider: openai\n"
        "ranking:\n  priority: accuracy\n  limits: {accuracy: hard, cost: soft, latency: soft}\n"
        "targets:\n  default: {accuracy: 0.8, latency_ms: 2000}\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="approv|No plan|design-send|flow"):
        plan(design, out_dir=tmp_path / "plan", config_path=cfg, offline=False, budget=1.0, suggest_only=True)
    import shutil

    repo = tmp_path / "repo"
    shutil.copytree(Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "parcel-router", repo, ignore=shutil.ignore_patterns("calibration.yaml"))
    with pytest.raises(Exception, match="approv|No plan|flow-send|declined"):
        audit(repo, out_dir=tmp_path / "audit", config_path=repo / "model-selector.yaml", offline=False, suggest_only=True)
    with pytest.raises(Exception, match="approv|watch"):
        watch(tmp_path / "evals", tmp_path / "missing.yaml", out_dir=tmp_path / "watch", config_path=cfg, offline=False, budget=1.0)
