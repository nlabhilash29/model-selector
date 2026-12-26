"""Test budget, optional per-run cost, and global or per-step targets."""

from __future__ import annotations

from pathlib import Path

import yaml

from model_selector.config import load_config
from model_selector.loop import decide_against_targets
from model_selector.models import Candidate, TaskSpec
from model_selector.report.render import render_markdown
from model_selector.runcost import evaluate_run_limit
from model_selector.targets import apply_targets, ensure_run_settings, migrate_config


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_same_for_all_targets_apply_to_every_step(tmp_path: Path):
    cfg_path = _write(
        tmp_path / "model-selector.yaml",
        """
budget_usd: 1.5
targets:
  default:
    accuracy: 0.81
    latency_ms: 900
ranking:
  priority: accuracy
  limits: {accuracy: hard, cost: hard, latency: soft}
""",
    )
    cfg = load_config(cfg_path, offline=True)
    ensure_run_settings(cfg, interactive=False)
    tasks = [
        TaskSpec(id="classify", name="classify", task_type="pick_one"),
        TaskSpec(id="extract", name="extract", task_type="extraction"),
    ]
    apply_targets(tasks, cfg)
    assert [task.quality_bar for task in tasks] == [0.81, 0.81]
    assert [task.latency_budget_ms for task in tasks] == [900, 900]


def test_per_step_override_replaces_only_that_step(tmp_path: Path):
    cfg_path = _write(
        tmp_path / "model-selector.yaml",
        """
budget_usd: 1.5
targets:
  default:
    accuracy: 0.80
    latency_ms: 2000
  steps:
    classify:
      accuracy: 0.90
      latency_ms: 400
ranking:
  priority: accuracy
  limits: {accuracy: hard, cost: hard, latency: soft}
""",
    )
    cfg = load_config(cfg_path, offline=True)
    tasks = [
        TaskSpec(id="classify", name="classify", task_type="pick_one"),
        TaskSpec(id="extract", name="extract", task_type="extraction"),
    ]
    apply_targets(tasks, cfg)
    by_id = {task.id: task for task in tasks}
    assert by_id["classify"].quality_bar == 0.90
    assert by_id["classify"].latency_budget_ms == 400
    assert by_id["extract"].quality_bar == 0.80
    assert by_id["extract"].latency_budget_ms == 2000


def test_legacy_quality_and_latency_become_default_targets(tmp_path: Path):
    cfg_path = _write(
        tmp_path / "model-selector.yaml",
        "budget_usd: 2.0\nquality_bar: 0.77\nlatency_budget_ms: 1500\nweights: {quality: 0.5, cost: 0.3, latency: 0.2}\n",
    )
    cfg = load_config(cfg_path, offline=True)
    assert cfg["targets"]["default"]["accuracy"] == 0.77
    assert cfg["targets"]["default"]["latency_ms"] == 1500


def test_legacy_per_step_cost_warns_and_is_ignored(tmp_path: Path, capsys):
    cfg_path = _write(
        tmp_path / "model-selector.yaml",
        """
budget_usd: 2.0
quality_bar: 0.8
latency_budget_ms: 2000
max_cost_usd_per_run: 0.01
weights: {quality: 0.5, cost: 0.3, latency: 0.2}
""",
    )
    cfg = load_config(cfg_path, offline=True)
    err = capsys.readouterr().err
    assert "Ignoring legacy field max_cost_usd_per_run" in err
    assert "max_cost_usd_per_run" not in cfg
    step = {
        "accuracy_target": 0.80,
        "max_latency_ms": 500,
        "ranking": {"priority": "accuracy", "limits": {"accuracy": "hard", "cost": "hard", "latency": "soft"}},
    }
    cand = Candidate(id="ok", tier="small", model="mock-small", provider="mock")
    decision = decide_against_targets(
        step,
        [{"candidate_id": "ok", "quality": 0.91, "cost_usd": 0.50, "latency_p95_ms": 100, "invalid": False}],
        [cand],
    )
    assert decision["status"] == "met"


def test_missing_targets_are_an_error_not_a_default():
    cfg = {"budget_usd": 1.0, "targets": {"default": {}, "steps": {}}}
    try:
        ensure_run_settings(cfg, interactive=False)
        assert False, "missing targets should fail"
    except RuntimeError as exc:
        assert "no default" in str(exc).lower() or "required" in str(exc).lower()


def test_per_run_limit_fit_and_no_fit():
    tasks = [
        TaskSpec(id="a", name="a", task_type="pick_one", custom={"call_frequency": 1}),
        TaskSpec(id="b", name="b", task_type="yes_no", custom={"call_frequency": 1}),
    ]
    decisions = [
        {"task_id": "a", "pick": {"candidate_id": "cheap-a", "model": "mock-small"}},
        {"task_id": "b", "pick": {"candidate_id": "dear-b", "model": "mock-frontier"}},
    ]
    results = {
        "a": [
            {"candidate_id": "cheap-a", "model": "mock-small", "cost_usd": 0.002, "n_cases": 2, "clears_bar": True, "meets_target": True, "quality": 0.9},
            {"candidate_id": "dear-a", "model": "mock-frontier", "cost_usd": 0.02, "n_cases": 2, "clears_bar": True, "meets_target": True, "quality": 0.95},
        ],
        "b": [
            {"candidate_id": "dear-b", "model": "mock-frontier", "cost_usd": 0.04, "n_cases": 2, "clears_bar": True, "meets_target": True, "quality": 0.95},
            {"candidate_id": "cheap-b", "model": "mock-small", "cost_usd": 0.002, "n_cases": 2, "clears_bar": True, "meets_target": True, "quality": 0.9},
        ],
    }
    fit = evaluate_run_limit(decisions, results, tasks, {"a": [1, 2], "b": [1, 2]}, 0.01)
    assert fit["fits"] is True
    assert decisions[1]["pick"]["candidate_id"] == "cheap-b"

    blocked = [
        {"task_id": "a", "pick": {"candidate_id": "dear-a", "model": "mock-frontier"}},
        {"task_id": "b", "pick": {"candidate_id": "dear-b", "model": "mock-frontier"}},
    ]
    only_dear = {
        "a": [{"candidate_id": "dear-a", "model": "mock-frontier", "cost_usd": 0.04, "n_cases": 2, "clears_bar": True, "meets_target": True}],
        "b": [{"candidate_id": "dear-b", "model": "mock-frontier", "cost_usd": 0.04, "n_cases": 2, "clears_bar": True, "meets_target": True}],
    }
    miss = evaluate_run_limit(blocked, only_dear, tasks, {"a": [1, 2], "b": [1, 2]}, 0.001)
    assert miss["fits"] is False
    assert "No combination fits" in miss["message"]
    assert miss["closest"]


def test_test_budget_cap_is_required_and_used():
    cfg = {"targets": {"default": {"accuracy": 0.8, "latency_ms": 1000}, "steps": {}}}
    try:
        ensure_run_settings(cfg, interactive=False)
        assert False
    except RuntimeError as exc:
        assert "budget_usd" in str(exc)
    cfg["budget_usd"] = 0.25
    ensure_run_settings(cfg, interactive=False)
    assert cfg["budget_usd"] == 0.25


def test_report_header_shows_budget_limit_and_overrides():
    report = render_markdown(
        {
            "test_budget_usd": 2.0,
            "per_run_cost_limit_usd": 0.02,
            "targets": {
                "default": {"accuracy": 0.8, "latency_ms": 2000},
                "steps": {"classify": {"accuracy": 0.9, "latency_ms": 400}},
            },
            "decisions": [],
        },
        title="Audit report",
    )
    assert "Test budget: $2.0000" in report
    assert "Production cost limit per agent run: $0.0200" in report
    assert "Global targets: accuracy 0.8, speed 2000 ms" in report
    assert "classify: accuracy 0.9, speed 400 ms" in report
    assert "cost target" not in report


def test_migrate_config_records_warning():
    cfg = {"budget_usd": 1, "max_cost_usd_per_run": 0.2, "quality_bar": 0.8, "latency_budget_ms": 1000}
    warnings = migrate_config(cfg, cfg)
    assert warnings
    assert cfg["targets"]["default"]["accuracy"] == 0.8
