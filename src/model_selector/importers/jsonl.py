from __future__ import annotations

import json
from pathlib import Path

from model_selector.importers.base import EvalImporter
from model_selector.models import EvalCase


class JsonlImporter(EvalImporter):
    name = "jsonl"
    suffixes = (".jsonl", ".json")

    def can_load(self, path: Path) -> bool:
        return path.suffix in {".jsonl", ".json"} and not path.name.endswith(
            (".braintrust.json", ".deepeval.json")
        )

    def load(self, path: Path, task_id: str = "") -> list[EvalCase]:
        cases: list[EvalCase] = []
        if path.suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            rows = data if isinstance(data, list) else data.get("cases") or data.get("tests") or []
        else:
            rows = []
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            case = EvalCase.from_dict(row)
            if not case.id:
                case.id = f"{path.stem}-{i+1}"
            if not case.task_id:
                case.task_id = task_id or path.stem
            case.source = case.source or "imported"
            cases.append(case)
        return cases
