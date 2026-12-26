"""Import DeepEval goldens and test cases.

Documented JSON / JSONL goldens use `input` and `expected_output`.
https://deepeval.com/docs/evaluation-datasets

LLMTestCase rows may also carry `actual_output`. Metrics named on the row
are mapped onto internal graders where the mapping is unambiguous.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from model_selector.importers.base import EvalImporter
from model_selector.models import EvalCase

METRIC_TO_GRADER = {
    "exactmatchmetric": "exact",
    "exactmatch": "exact",
    "jsoncorrectnessmetric": "extraction",
    "geval": "llm_judge",
    "answerrelevancymetric": "llm_judge",
    "faithfulnessmetric": "llm_judge",
    "summarizationmetric": "llm_judge",
}


class DeepEvalImporter(EvalImporter):
    name = "deepeval"
    suffixes = (".deepeval.json", ".deepeval.jsonl", ".deepeval.csv")

    def can_load(self, path: Path) -> bool:
        name = path.name.lower()
        if "deepeval" in name or path.suffix == ".deepeval":
            return True
        if path.suffix not in {".json", ".jsonl", ".csv"}:
            return False
        try:
            rows = _read_rows(path)
        except Exception:
            return False
        return bool(rows) and all(_looks_like_deepeval(row) for row in rows[:5])

    def load(self, path: Path, task_id: str = "") -> list[EvalCase]:
        cases = []
        for i, row in enumerate(_read_rows(path)):
            cases.append(_case(row, i, task_id or path.stem))
        return cases


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".csv" or path.name.endswith(".csv"):
        with path.open(encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl" or path.name.endswith(".jsonl"):
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        data = json.loads(text)
        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict):
            rows = data.get("goldens") or data.get("test_cases") or data.get("testCases") or []
        else:
            rows = []
    return [row for row in rows if isinstance(row, dict)]


def _looks_like_deepeval(row: dict[str, Any]) -> bool:
    return "input" in row and ("expected_output" in row or "expectedOutput" in row)


def _case(row: dict[str, Any], index: int, task_id: str) -> EvalCase:
    expected = row.get("expected_output", row.get("expectedOutput", row.get("expected")))
    metrics = row.get("metrics") or row.get("metric") or []
    grader = _grader_from_metrics(metrics)
    metadata = {
        "importer": "deepeval",
        "context": row.get("context"),
        "retrieval_context": row.get("retrieval_context") or row.get("retrievalContext"),
        "actual_output": row.get("actual_output") or row.get("actualOutput"),
    }
    if grader:
        metadata["grader"] = grader
    if metrics:
        metadata["metrics"] = metrics
    return EvalCase(
        id=str(row.get("name") or row.get("id") or f"{task_id}-de-{index+1}"),
        task_id=str(row.get("task_id") or task_id),
        input=row.get("input"),
        expected=expected,
        source="imported",
        metadata=metadata,
    )


def _grader_from_metrics(metrics: Any) -> str | None:
    names: list[str] = []
    if isinstance(metrics, str):
        names = [metrics]
    elif isinstance(metrics, list):
        for item in metrics:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict):
                names.append(str(item.get("name") or item.get("type") or ""))
    for name in names:
        key = name.lower().replace(" ", "").replace("_", "")
        if key in METRIC_TO_GRADER:
            return METRIC_TO_GRADER[key]
    return None
