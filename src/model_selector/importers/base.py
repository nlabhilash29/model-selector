"""Importer interface. Existing evals are imported, not replaced."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from model_selector.models import EvalCase


class EvalImporter(ABC):
    name: str = "base"
    suffixes: tuple[str, ...] = ()

    @abstractmethod
    def can_load(self, path: Path) -> bool:
        raise NotImplementedError

    @abstractmethod
    def load(self, path: Path, task_id: str = "") -> list[EvalCase]:
        raise NotImplementedError


def default_importers() -> list[EvalImporter]:
    from model_selector.importers.braintrust import BraintrustImporter
    from model_selector.importers.deepeval import DeepEvalImporter
    from model_selector.importers.jsonl import JsonlImporter
    from model_selector.importers.promptfoo import PromptfooImporter

    # Specific formats before the generic JSONL loader.
    return [PromptfooImporter(), BraintrustImporter(), DeepEvalImporter(), JsonlImporter()]


def import_evals(path: Path, task_id: str = "") -> list[EvalCase]:
    path = Path(path)
    if path.is_dir():
        cases: list[EvalCase] = []
        for child in sorted(path.rglob("*")):
            if child.is_file():
                try:
                    cases.extend(import_evals(child, task_id=task_id or child.stem))
                except NotImplementedError:
                    continue
                except ValueError:
                    continue
        return cases
    for importer in default_importers():
        if importer.can_load(path):
            return importer.load(path, task_id=task_id)
    raise ValueError(f"No importer for {path}")
