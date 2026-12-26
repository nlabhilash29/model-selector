"""Import Braintrust dataset exports and, when credentials exist, fetch a dataset.

Documented record shape: input, expected, metadata.
https://docs.braintrust.dev/annotate/export

Live fetch uses POST /v1/dataset/{dataset_id}/fetch with BRAINTRUST_API_KEY.
That path is covered by fixtures matching the docs; it was not called live here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from model_selector.importers.base import EvalImporter
from model_selector.models import EvalCase
from model_selector.providers.http_util import post_json

SCORER_TO_GRADER = {
    "exact": "exact",
    "exactmatch": "exact",
    "factuality": "llm_judge",
    "closedqa": "llm_judge",
    "answer_relevancy": "llm_judge",
    "json": "extraction",
    "valid_json": "extraction",
}


class BraintrustImporter(EvalImporter):
    name = "braintrust"
    suffixes = (".braintrust.json", ".braintrust.jsonl")

    def can_load(self, path: Path) -> bool:
        name = path.name.lower()
        if name.endswith((".braintrust.json", ".braintrust.jsonl")):
            return True
        if path.suffix not in {".json", ".jsonl"}:
            return False
        try:
            rows = _read_rows(path)
        except Exception:
            return False
        return bool(rows) and all(_looks_like_braintrust(row) for row in rows[:5])

    def load(self, path: Path, task_id: str = "") -> list[EvalCase]:
        return [_case(row, i, task_id or path.stem) for i, row in enumerate(_read_rows(path))]


def fetch_dataset(dataset_id: str, *, limit: int = 100) -> list[EvalCase]:
    key = os.environ.get("BRAINTRUST_API_KEY")
    if not key:
        raise RuntimeError("BRAINTRUST_API_KEY is required to fetch a Braintrust dataset")
    host = (os.environ.get("BRAINTRUST_API_URL") or "https://api.braintrust.dev").rstrip("/")
    data = post_json(
        f"{host}/v1/dataset/{dataset_id}/fetch",
        {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        {"limit": limit},
    )
    rows = data.get("events") or data.get("data") or []
    return [_case(row, i, dataset_id) for i, row in enumerate(rows) if isinstance(row, dict)]


def _read_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl" or path.name.endswith(".jsonl"):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = json.loads(text)
        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict):
            rows = data.get("events") or data.get("records") or data.get("data") or []
        else:
            rows = []
    return [row for row in rows if isinstance(row, dict)]


def _looks_like_braintrust(row: dict[str, Any]) -> bool:
    if "input" not in row or "expected" not in row:
        return False
    return any(key in row for key in ("metadata", "scores", "span_id", "_xact_id", "tags"))


def _case(row: dict[str, Any], index: int, task_id: str) -> EvalCase:
    metadata = dict(row.get("metadata") or {})
    scores = row.get("scores") or metadata.get("scores") or {}
    grader = _grader_from_scores(scores, metadata)
    if grader:
        metadata["grader"] = grader
    metadata["importer"] = "braintrust"
    if scores:
        metadata["scores"] = scores
    return EvalCase(
        id=str(row.get("id") or row.get("span_id") or f"{task_id}-bt-{index+1}"),
        task_id=str(metadata.get("task_id") or task_id),
        input=row.get("input"),
        expected=row.get("expected"),
        source="imported",
        metadata=metadata,
    )


def _grader_from_scores(scores: Any, metadata: dict[str, Any]) -> str | None:
    names: list[str] = []
    if isinstance(scores, dict):
        names.extend(str(k) for k in scores)
    scorer = metadata.get("scorer") or metadata.get("scorers")
    if isinstance(scorer, str):
        names.append(scorer)
    elif isinstance(scorer, list):
        names.extend(str(s) for s in scorer)
    for name in names:
        mapped = SCORER_TO_GRADER.get(name.lower().replace(" ", "").replace("-", ""))
        if mapped:
            return mapped
        mapped = SCORER_TO_GRADER.get(name.lower())
        if mapped:
            return mapped
    return None
