from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from model_selector.importers.base import EvalImporter
from model_selector.models import EvalCase


class PromptfooImporter(EvalImporter):
    name = "promptfoo"
    suffixes = (".yaml", ".yml")

    def can_load(self, path: Path) -> bool:
        if path.suffix not in {".yaml", ".yml"}:
            return False
        name = path.name.lower()
        if "promptfoo" in name or name in {"promptfooconfig.yaml", "promptfooconfig.yml"}:
            return True
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:
            return False
        return isinstance(data, dict) and "tests" in data and ("prompts" in data or "providers" in data)

    def load(self, path: Path, task_id: str = "") -> list[EvalCase]:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        tests = data.get("tests") or []
        if isinstance(tests, str):
            from model_selector.pathsafety import inside

            tests_path = inside(path.parent, path.parent / tests)
            return self.load(tests_path, task_id=task_id)
        cases: list[EvalCase] = []
        for i, test in enumerate(tests):
            if not isinstance(test, dict):
                continue
            vars_ = test.get("vars") or {}
            expected = _expected_from_assert(test.get("assert") or [])
            case_input: Any = vars_.get("input", vars_)
            cases.append(
                EvalCase(
                    id=str(test.get("description") or f"{path.stem}-{i+1}"),
                    task_id=task_id or path.stem,
                    input=case_input,
                    expected=expected if expected is not None else vars_.get("expected"),
                    source="imported",
                    metadata={"importer": "promptfoo", "vars": vars_},
                )
            )
        return cases


def _expected_from_assert(asserts: list) -> Any:
    for item in asserts:
        if not isinstance(item, dict):
            continue
        if item.get("type") in {"equals", "contains", "icontains", "starts-with"}:
            return item.get("value")
        if item.get("type") in {"is-json", "contains-json"}:
            return item.get("value")
    return None
