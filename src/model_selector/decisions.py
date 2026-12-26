"""Neutral, versioned model-decisions.yaml."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from model_selector.config import dump_yaml, load_yaml
from model_selector.models import TaskDecision

SCHEMA_VERSION = 1


def empty_decisions() -> dict[str, Any]:
    return {
        "version": SCHEMA_VERSION,
        "kind": "model-decisions",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "weights": {},
        "quality_bar": None,
        "tasks": [],
    }


def write_decisions(
    path: Path,
    decisions: list[TaskDecision],
    *,
    weights: dict[str, float] | None = None,
    quality_bar: float | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    doc = empty_decisions()
    doc["weights"] = weights or {}
    doc["quality_bar"] = quality_bar
    if run_id:
        doc["run_id"] = run_id
    doc["tasks"] = [_slim_decision(d.to_dict()) for d in decisions]
    dump_yaml(path, doc)
    return doc


def read_decisions(path: Path) -> dict[str, Any]:
    data = load_yaml(path)
    version = int(data.get("version") or 0)
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported model-decisions version {version}; this tool reads version {SCHEMA_VERSION}"
        )
    if data.get("kind") not in (None, "model-decisions"):
        raise ValueError(f"{path} is not a model-decisions file")
    if not isinstance(data.get("tasks"), list):
        raise ValueError(f"{path} is missing a tasks list")
    return data


def task_map(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(t.get("task_id")): t for t in doc.get("tasks") or []}


def _slim_decision(task: dict[str, Any]) -> dict[str, Any]:
    """Keep the decision file readable: drop per-case outputs (they stay in run.json)."""
    evidence = dict(task.get("evidence") or {})
    slim_cands = []
    for cand in evidence.get("candidates") or []:
        slim_cands.append({k: v for k, v in cand.items() if k != "outputs"})
    evidence["candidates"] = slim_cands
    task = dict(task)
    task["evidence"] = evidence
    return task
