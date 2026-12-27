"""Live runs need a reasoning model. Rules do not fill that gap."""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from model_selector.gates import configure
from model_selector.modes import audit, plan
from model_selector.reasoner import ensure_reasoning_model, resolve_reasoning
from model_selector.reasoned_flow import _live_draft, draft_design_flow

ROOT = Path(__file__).resolve().parents[1]
PARCEL = ROOT / "tests" / "fixtures" / "parcel-router"


def _live_cfg(path: Path, *, reasoning: bool = False) -> Path:
    text = (
        "budget_usd: 1\nprovider: mock\n"
        "ranking:\n  priority: accuracy\n  limits: {accuracy: hard, cost: soft, latency: soft}\n"
        "targets:\n  default: {accuracy: 0.8, latency_ms: 2000}\n"
    )
    if reasoning:
        text += "reasoning_model: mock-reasoner\nreasoning_provider: mock\n"
    path.write_text(text, encoding="utf-8")
    return path


def test_env_and_config_resolve_the_same_way(monkeypatch):
    monkeypatch.delenv("MODEL_SELECTOR_REASONING_MODEL", raising=False)
    monkeypatch.delenv("MODEL_SELECTOR_REASONING_PROVIDER", raising=False)
    cfg = {"reasoning_model": "from-config", "reasoning_provider": "openrouter", "judge_model": "judge", "provider": "litellm"}
    first = resolve_reasoning(cfg)
    assert first["model"] == "from-config"
    assert first["provider"] == "openrouter"
    assert first["model_source"] == "config reasoning_model"
    monkeypatch.setenv("MODEL_SELECTOR_REASONING_MODEL", "from-env")
    monkeypatch.setenv("MODEL_SELECTOR_REASONING_PROVIDER", "anthropic")
    second = resolve_reasoning(cfg)
    assert second["model"] == "from-env"
    assert second["model_source"] == "env var MODEL_SELECTOR_REASONING_MODEL"
    assert second["provider"] == "anthropic"
    monkeypatch.delenv("MODEL_SELECTOR_REASONING_MODEL")
    monkeypatch.delenv("MODEL_SELECTOR_REASONING_PROVIDER")
    judge_only = resolve_reasoning({"judge_model": "judge-model", "provider": "openai"})
    assert judge_only["model"] == "judge-model"
    assert judge_only["model_source"] == "judge_model"
    assert judge_only["provider_source"] == "config provider"
    assert resolve_reasoning({})["model"] == ""


def test_missing_model_noninteractive_writes_no_plan(tmp_path: Path, monkeypatch):
    repo = tmp_path / "app"
    shutil.copytree(PARCEL, repo, ignore=shutil.ignore_patterns("calibration.yaml"))
    cfg = yaml.safe_load((repo / "model-selector.yaml").read_text(encoding="utf-8"))
    cfg.pop("reasoning_model", None)
    cfg.pop("reasoning_provider", None)
    cfg["judge_model"] = ""
    cfg["provider"] = ""
    (repo / "model-selector.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr("model_selector.runstate.require_live_credentials", lambda cfg: None)
    configure(flags={"flow-send", "flow", "design-send"}, approver="test", audit_path=tmp_path / "a.jsonl")
    try:
        audit(repo, out_dir=tmp_path / "audit", config_path=repo / "model-selector.yaml", offline=False, suggest_only=True)
        audit_raised = False
    except RuntimeError as exc:
        audit_raised = "reasoning" in str(exc).lower() or "missing" in str(exc).lower()
    assert audit_raised
    assert not (tmp_path / "audit" / "flow.yaml").exists()
    assert not (tmp_path / "audit" / "test-plan.yaml").exists()

    design = tmp_path / "design.md"
    design.write_text("# Agent\n\n### Choose a lane\n- task_type: pick_one\n", encoding="utf-8")
    plan_cfg = _live_cfg(tmp_path / "plan.yaml")
    try:
        plan(design, out_dir=tmp_path / "plan", config_path=plan_cfg, offline=False, budget=1.0, suggest_only=True)
        plan_raised = False
    except RuntimeError as exc:
        plan_raised = "reasoning" in str(exc).lower() or "missing" in str(exc).lower()
    assert plan_raised
    assert not (tmp_path / "plan" / "flow.yaml").exists()
    assert not (tmp_path / "plan" / "test-plan.yaml").exists()


def test_missing_model_interactive_asks_once(tmp_path: Path, monkeypatch):
    answers = iter(["asked-model", "openrouter", "n"])
    prompts = []

    def fake_ask(prompt, optional=False):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("model_selector.interactive.stdin_is_interactive", lambda: True)
    monkeypatch.setattr("model_selector.interactive.ask", fake_ask)
    cfg = {"provider": ""}
    first = ensure_reasoning_model(cfg, offline=False)
    second = ensure_reasoning_model(cfg, offline=False)
    assert first["model"] == "asked-model"
    assert second["provider"] == "openrouter"
    assert cfg["_reasoning_model_source"] == "answer given this run"
    assert prompts.count("Which model should read your code? ") == 1
    assert prompts.count("Which gateway should it use, for example openrouter? ") == 1


def test_live_gate_order_asks_before_send_declined(tmp_path: Path, monkeypatch):
    design = tmp_path / "design.md"
    design.write_text("# Agent\n\n### Choose a lane\n- task_type: pick_one\n", encoding="utf-8")
    cfg = _live_cfg(tmp_path / "model-selector.yaml", reasoning=True)
    text = cfg.read_text(encoding="utf-8").replace("ranking:\n  priority: accuracy\n  limits: {accuracy: hard, cost: soft, latency: soft}\n", "")
    cfg.write_text(text, encoding="utf-8")
    order = []

    def fake_ask(prompt, optional=False):
        order.append(prompt)
        if prompt.startswith("Type y"):
            return "n"
        if "key" in prompt.lower():
            return "test-key"
        if prompt.startswith("Type y"):
            return "n"
        return ""

    monkeypatch.setattr("model_selector.interactive.stdin_is_interactive", lambda: True)
    monkeypatch.setattr("model_selector.interactive.ask", fake_ask)
    monkeypatch.setattr("model_selector.gates.stdin_is_interactive", lambda: True, raising=False)
    monkeypatch.setattr("model_selector.runstate.require_live_credentials", lambda cfg: None)
    configure(flags=set(), audit_path=tmp_path / "a.jsonl")
    try:
        plan(design, out_dir=tmp_path / "plan", config_path=cfg, offline=False, budget=1.0, suggest_only=True)
    except RuntimeError:
        pass
    summary_at = next(i for i, item in enumerate(order) if "keep this model" in item)
    send_at = next(i for i, item in enumerate(order) if item.startswith("Type y to send"))
    assert summary_at < send_at
    assert sum(1 for item in order if "keep this model" in item) == 1


def test_empty_model_output_writes_no_plan(tmp_path: Path, monkeypatch):
    repo = tmp_path / "app"
    shutil.copytree(PARCEL, repo, ignore=shutil.ignore_patterns("calibration.yaml"))
    configure(flags={"flow-send", "flow"}, approver="test", audit_path=tmp_path / "a.jsonl")
    monkeypatch.setattr("model_selector.runstate.require_live_credentials", lambda cfg: None)
    monkeypatch.setattr("model_selector.reasoned_flow._live_draft", lambda *args, **kwargs: None)
    try:
        audit(repo, out_dir=tmp_path / "audit", config_path=repo / "model-selector.yaml", offline=False, suggest_only=True)
        raised = False
    except RuntimeError as exc:
        raised = "No plan was written" in str(exc)
    assert raised
    assert not (tmp_path / "audit" / "test-plan.yaml").exists()


def test_yaml_steps_stay_exact_on_live_plan(tmp_path: Path, monkeypatch):
    design = tmp_path / "design.md"
    design.write_text(
        "# Agent\n\n```yaml\ntasks:\n  - id: choose-lane\n    task_type: pick_one\n    choices: [ground, air]\n```\n",
        encoding="utf-8",
    )
    cfg = _live_cfg(tmp_path / "model-selector.yaml", reasoning=True)
    configure(flags={"design-send", "flow"}, approver="test", audit_path=tmp_path / "a.jsonl")
    monkeypatch.setattr("model_selector.runstate.require_live_credentials", lambda cfg: None)
    monkeypatch.setattr(
        "model_selector.modes._live_candidate_plan",
        lambda tasks, cfg: {"version": 1, "tasks": [{"task_id": task.id, "suggestions": []} for task in tasks]},
    )
    monkeypatch.setattr(
        "model_selector.reasoned_flow._live_design_draft",
        lambda design_text, cfg, sites: {
            "steps": [{"id": "choose-lane", "purpose": "Choose.", "task_type": "writing"}],
            "links": [],
            "mismatches": [],
        },
    )
    result = plan(design, out_dir=tmp_path / "plan", config_path=cfg, offline=False, budget=1.0, suggest_only=True)
    assert result["tasks"] == ["choose-lane"]
    tasks = yaml.safe_load((tmp_path / "plan" / "test-plan.yaml").read_text(encoding="utf-8"))
    assert tasks["tasks"][0]["task_id"] == "choose-lane"


def test_send_summary_names_model_and_gateway(tmp_path: Path, monkeypatch):
    seen = {}

    def capture(gate, summary):
        seen[gate] = summary

    monkeypatch.setattr("model_selector.gates.require", capture)
    monkeypatch.setattr(
        "model_selector.reasoned_flow._live_design_draft",
        lambda design_text, cfg, sites: {"steps": [{"id": "choose", "purpose": "Choose.", "task_type": "pick_one"}], "links": [], "mismatches": []},
    )
    cfg = {
        "reasoning_model": "mock-reasoner",
        "reasoning_provider": "mock",
        "flow_max_chars": 2000,
        "_out_dir": str(tmp_path),
    }
    draft_design_flow("Design text", cfg=cfg, offline=False, out_dir=tmp_path)
    assert seen["flow-send"]["model"] == "mock-reasoner"
    assert seen["flow-send"]["host"] == "mock"


def test_reasoning_call_is_logged(tmp_path: Path, monkeypatch):
    class _Out:
        parsed = {"steps": [{"id": "choose", "task_type": "pick_one"}]}
        text = ""
        error = None
        cost_usd = 0.02

    class _Router:
        def complete(self, candidate, task, case_input, prompt):
            return _Out()

    monkeypatch.setattr("model_selector.providers.registry.RouterProvider", _Router)
    cfg = {
        "reasoning_model": "mock-reasoner",
        "reasoning_provider": "mock",
        "_out_dir": str(tmp_path),
    }
    drafted = _live_draft([], cfg, None)
    assert drafted["steps"]
    log = (tmp_path / "reasoning-calls.jsonl").read_text(encoding="utf-8")
    assert "mock-reasoner" in log
    assert "flow drafting" in log
    assert "0.02" in log
    manifest = (tmp_path / "reasoning-manifest.json").read_text(encoding="utf-8")
    assert "mock-reasoner" in manifest
    assert "mock" in manifest


def test_run_plan_names_reasoning_source(tmp_path: Path, monkeypatch):
    from model_selector.modes import _approve_run_plan
    from model_selector.models import TaskSpec

    seen = {}

    def capture(gate, summary):
        seen.update(summary)

    monkeypatch.setattr("model_selector.gates.require", capture)
    cfg = {
        "reasoning_model": "mock-reasoner",
        "reasoning_provider": "mock",
        "_reasoning_model_source": "config reasoning_model",
        "_reasoning_provider_source": "config reasoning_provider",
    }
    _approve_run_plan(cfg, offline=False, tasks=[TaskSpec(id="choose", name="choose", task_type="pick_one")])
    assert seen["reasoning_model"] == "mock-reasoner"
    assert seen["reasoning_provider"] == "mock"
    assert seen["reasoning_model_source"] == "config reasoning_model"
