from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from model_selector.datasources.base import DataSource


class JsonlSource(DataSource):
    name = "jsonl"

    def fetch(self, **kwargs: Any) -> list[dict[str, Any]]:
        path = Path(kwargs["path"])
        records = []
        from model_selector.limits import MAX_LOG_BYTES, read_text_limited

        if not path.exists():
            raise FileNotFoundError(f"Log file is missing: {path}")
        text = read_text_limited(path, MAX_LOG_BYTES)
        if not text.strip():
            raise RuntimeError(f"Log file is empty: {path}")
        if path.suffix == ".json":
            try:
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Malformed JSON in {path}: {exc}") from exc
            rows = data if isinstance(data, list) else data.get("records") or data.get("data") or []
        else:
            rows = []
            for line_no, line in enumerate(text.splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Malformed JSONL in {path} line {line_no}: {exc}") from exc
        mapping = kwargs.get("mapping") or {}
        missing_steps = 0
        missing_output = 0
        for row in rows:
            if isinstance(row, dict):
                steps_field = str(mapping.get("steps_field") or "steps")
                if steps_field not in row or not isinstance(row.get(steps_field), list):
                    if not (row.get("input") is not None or row.get("task_id") or row.get("step") or row.get("task")):
                        missing_steps += 1
                    elif steps_field in row:
                        missing_steps += 1
                expanded = _expand(row, mapping)
                for record in expanded:
                    if record.get("expected") is None and record.get("input") is not None:
                        missing_output += 1
                records.extend(expanded)
        if missing_steps:
            print(f"WARNING: {missing_steps} records in {path} have no usable steps list.", file=__import__("sys").stderr)
        if missing_output:
            print(f"WARNING: {missing_output} log records in {path} are missing an output/expected answer.", file=__import__("sys").stderr)
        self.warnings = {"missing_steps": missing_steps, "missing_output": missing_output}
        return records


class CsvSource(DataSource):
    name = "csv"

    def fetch(self, **kwargs: Any) -> list[dict[str, Any]]:
        path = Path(kwargs["path"])
        records = []
        mapping = kwargs.get("mapping") or {}
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                records.append(_normalise(row, mapping))
        return records


def _expand(row: dict[str, Any], mapping: dict[str, Any]) -> list[dict[str, Any]]:
    steps_field = str(mapping.get("steps_field") or "steps")
    nested = row.get(steps_field)
    if not isinstance(nested, list):
        return [_normalise(row, mapping)]
    records = []
    step_field = str(mapping.get("step_field") or "step")
    for item in nested:
        if not isinstance(item, dict):
            continue
        merged = dict(item)
        merged.setdefault("text", row.get("text"))
        record = _normalise(merged, mapping)
        record["task_id"] = item.get(step_field) or item.get("task_id") or record.get("task_id")
        records.append(record)
    return records


def _normalise(row: dict[str, Any], mapping: dict[str, Any] | None = None) -> dict[str, Any]:
    mapping = mapping or {}
    input_field = mapping.get("input_field")
    expected_field = mapping.get("expected_field")
    inp = row.get(input_field) if input_field else row.get("input", row.get("prompt", row.get("messages", row.get("text"))))
    expected = row.get(expected_field) if expected_field else row.get("expected", row.get("output"))
    step_field = mapping.get("step_field")
    task_id = row.get(step_field) if step_field else None
    return {
        "input": inp,
        "expected": expected,
        "task_id": task_id or row.get("task_id") or row.get("task") or row.get("step") or row.get("name"),
        "model": row.get("model"),
        "source": row.get("source") or "real",
        "raw": row,
    }
