"""Discover newly released models from configured providers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from model_selector.catalog.load import load_catalog
from model_selector.models import TaskSpec


def snapshot_path(out_dir: Path) -> Path:
    return out_dir / "known-models.json"


def load_snapshot(path: Path) -> set[str]:
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return set(data.get("models") or [])


def save_snapshot(path: Path, models: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"models": sorted(set(models))}, indent=2), encoding="utf-8")


def classify_model(model_id: str) -> str:
    name = model_id.lower()
    if any(token in name for token in ("decide", "decision", "clef", "d1")):
        return "decision"
    if any(token in name for token in ("mini", "flash", "haiku", "small", "lite", "nano")):
        return "small"
    if any(token in name for token in ("opus", "sonnet", "gpt-4.1", "gpt-5", "ultra", "large")):
        return "frontier"
    return "mid"


def new_candidates(
    live_models: list[dict[str, Any]],
    tasks: list[TaskSpec],
    *,
    known: set[str],
    catalog: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    catalog = catalog or load_catalog(live=False)
    catalog_ids = {str(m.get("model")) for m in catalog.get("models") or []}
    added = []
    for row in live_models:
        model_id = str(row.get("id") or "")
        if not model_id or row.get("error"):
            continue
        key = f"{row.get('provider')}:{model_id}"
        if key in known or model_id in catalog_ids:
            continue
        klass = classify_model(model_id)
        for task in tasks:
            if klass not in task.suggested_tiers and not (
                klass == "decision" and task.task_type in {"yes_no", "pick_one", "rank"}
            ):
                continue
            if task.latency_budget_ms and task.latency_budget_ms <= 500 and klass == "frontier":
                continue
            added.append(
                {
                    "task_id": task.id,
                    "provider": row.get("provider"),
                    "model": model_id,
                    "class": klass,
                    "why": (
                        f"Newly listed by {row.get('provider')} and matches class {klass} "
                        f"for this step. Catalog and prior runs did not include it."
                    ),
                }
            )
    return added
