"""Sample runtime plugin, calibration, and product fixes. The sample is not the core."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from model_selector.cli import main
from model_selector.engine import _judge_host_and_model, decide_task
from model_selector.gates import configure
from model_selector.models import Candidate, CandidateResult, TaskSpec
from model_selector.pii import allow_catalog_terms, scrub_text
from model_selector.providers.model_ids import native_model_id
from model_selector.runtime.calibration import build_calibration, propose_handling, unapproved_steps
from model_selector.runtime.pipeline import CalibrationRequired
from model_selector.runtime.plugin import load_plugin

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "acme-service-desk"


def _sample():
    if str(EXAMPLE) not in sys.path:
        sys.path.insert(0, str(EXAMPLE))
    from sim.load import load_runtime

    return load_runtime(EXAMPLE)


def test_sample_runtime_has_library_and_scenarios():
    bundle = _sample()
    assert len(bundle["playbooks"]) >= 15
    assert len(bundle["scenarios"]) >= 30


def test_calibration_prefers_code_and_blocks_unapproved_runs(tmp_path: Path):
    plugin = load_plugin(EXAMPLE, allow_plugin=True)
    draft = build_calibration(plugin.units(), stored={})
    assert draft["pending"] > 0
    assert unapproved_steps(draft)
    assert propose_handling({"id": "lookup", "text": "Look up the account id in the local table"})["handling"] == "code"
    assert propose_handling({"id": "reason", "text": "Combine the inputs and reason over them"})["handling"] == "frontier"
    with pytest.raises(CalibrationRequired):
        plugin.run(offline=True, out_dir=tmp_path, require_calibration=True) if False else _unapproved_copy(tmp_path)


def _unapproved_copy(tmp_path: Path) -> None:
    for name in (
        "context-graph.yaml",
        "playbooks.yaml",
        "policies.yaml",
        "knowledge.yaml",
        "work-context.yaml",
        "agents.yaml",
        "scenarios.yaml",
        "plugin.py",
        "allowlist.yaml",
    ):
        (tmp_path / name).write_text((EXAMPLE / name).read_text(encoding="utf-8"), encoding="utf-8")
    sim = tmp_path / "sim"
    sim.mkdir()
    for src in (EXAMPLE / "sim").glob("*.py"):
        (sim / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    load_plugin(tmp_path, allow_plugin=True).run(offline=True, out_dir=tmp_path / "out", require_calibration=True)


def test_changed_step_needs_reapproval():
    plugin = load_plugin(EXAMPLE, allow_plugin=True)
    stored = __import__("yaml").safe_load((EXAMPLE / "calibration.yaml").read_text(encoding="utf-8"))
    units = list(plugin.units())
    units[0] = dict(units[0])
    steps = [dict(s) for s in units[0]["steps"]]
    steps[0]["text"] = steps[0]["text"] + " Updated wording."
    units[0]["steps"] = steps
    rebuilt = build_calibration(units, stored)
    missing = unapproved_steps(rebuilt)
    assert any(item.startswith(units[0]["id"] + ".") for item in missing)
    assert len(missing) < 5


def test_judge_maps_openrouter_haiku_id_for_direct_anthropic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anth-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    host, model = _judge_host_and_model({"provider": "router", "judge_model": "anthropic/claude-haiku-4.5"})
    assert host == "anthropic"
    assert model == "claude-haiku-4-5"
    assert native_model_id("anthropic/claude-haiku-4.5", "anthropic") == "claude-haiku-4-5"


def test_judge_failure_is_loud_not_overlap():
    from model_selector.budget import SpendTracker
    from model_selector.engine import _score_case
    from model_selector.models import EvalCase, ModelOutput

    class Boom:
        def complete(self, candidate, task, case_input, prompt):
            return ModelOutput(error="provider returned HTTP 404")

    task = TaskSpec(id="ho", name="ho", task_type="summarization", grader="llm_judge")
    case = EvalCase(id="c1", task_id="ho", input="notes", expected={"text": "Handover summary text here."})
    from model_selector.callguard import record_approval

    record_approval("plan", {})
    record_approval("spend", {})
    score = _score_case(
        task,
        case,
        ModelOutput(text="Handover summary text here."),
        Boom(),
        {"judge_family": "anthropic", "generator_family": "openai", "judge_model": "anthropic/claude-haiku-4.5", "provider": "openrouter"},
        offline=False,
        tracker=SpendTracker(5.0),
    )
    assert score.detail.get("judge_failed") is True
    assert score.passed is False


def test_scrubber_keeps_user_allowlist_and_still_redacts_names():
    allow_catalog_terms(["Northwind Desk", "employee"])
    assert "[NAME]" not in scrub_text("Northwind Desk request")
    assert scrub_text("Jordan Hale asked for access") == "[NAME] asked for access"


def test_fallback_names_a_real_model_and_handover_is_separate():
    task = TaskSpec(id="diagnose", name="diagnose", task_type="diagnosis", fallback="human", quality_bar=0.85)
    assert task.fallback not in {"human", "frontier"}
    assert task.handover_to_human is True
    cheap = CandidateResult(candidate_id="small", task_id=task.id, quality=0.4, pass_hat_k=0.4, cost_usd=0.001, latency_p50_ms=10, latency_p95_ms=12, n_cases=1, n_repeats=1, clears_bar=False)
    strong = CandidateResult(candidate_id="frontier", task_id=task.id, quality=0.9, pass_hat_k=0.9, cost_usd=0.01, latency_p50_ms=20, latency_p95_ms=22, n_cases=1, n_repeats=1, clears_bar=True)
    decision = decide_task(
        task,
        [cheap, strong],
        {"weights": {"quality": 0.55, "cost": 0.25, "latency": 0.2}, "quality_bar": 0.85},
        candidates=[
            Candidate(id="small", tier="small", model="openai/gpt-4o-mini", provider="mock"),
            Candidate(id="frontier", tier="frontier", model="anthropic/claude-sonnet-4.6", provider="mock"),
        ],
    )
    assert decision.fallback.get("model") in {None, "anthropic/claude-sonnet-4.6"}
    assert decision.fallback.get("model") not in {"human", "frontier"}
    assert decision.handover_to_human is True


def test_runtime_dry_run_prints_calibration_first(tmp_path: Path, capsys):
    configure(flags={"calibration", "plan", "spend"}, approver="test", audit_path=tmp_path / "a.jsonl")
    code = main([
        "runtime",
        "--example", str(EXAMPLE),
        "--allow-plugin",
        "--offline",
        "--dry-run",
        "--out", str(tmp_path / "out"),
    ])
    assert code == 0
    err = capsys.readouterr().err
    assert err.find("Step calibration") < err.find("Run plan and cost estimate")
