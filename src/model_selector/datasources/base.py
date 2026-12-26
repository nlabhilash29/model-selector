"""Read-only data source adapters. Keys come from env vars."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from model_selector.pii import scrub


class DataSource(ABC):
    name: str = "base"

    @abstractmethod
    def fetch(self, **kwargs: Any) -> list[dict[str, Any]]:
        """Return records with at least `input` and optional `task_id` / `model`."""
        raise NotImplementedError


def load_inputs(
    paths: list[Path] | None = None,
    *,
    langfuse: bool = False,
    otel_path: Path | None = None,
    langsmith: bool = False,
    helicone: bool = False,
    openrouter_logs: bool = False,
    start: str | None = None,
    end: str | None = None,
    model: str | None = None,
    generation_ids: list[str] | None = None,
    openrouter_export: Path | None = None,
    limit: int = 50,
    scrub_pii: bool = True,
    mapping: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    from model_selector.datasources.files import CsvSource, JsonlSource
    from model_selector.datasources.helicone import HeliconeSource
    from model_selector.datasources.langfuse import LangfuseSource
    from model_selector.datasources.langsmith import LangSmithSource
    from model_selector.datasources.openrouter_logs import OpenRouterLogsSource
    from model_selector.datasources.otel import OtelGenAISource

    window = {"start": start, "end": end, "model": model, "limit": limit}
    for path in paths or []:
        path = Path(path)
        if path.suffix.lower() == ".csv":
            records.extend(CsvSource().fetch(path=path, mapping=mapping or {}))
        else:
            records.extend(JsonlSource().fetch(path=path, mapping=mapping or {}))
    if langfuse:
        records.extend(LangfuseSource().fetch(limit=limit))
    if otel_path:
        records.extend(OtelGenAISource().fetch(path=Path(otel_path)))
    if langsmith:
        records.extend(LangSmithSource().fetch(**window))
    if helicone:
        records.extend(HeliconeSource().fetch(**window))
    if openrouter_logs:
        records.extend(
            OpenRouterLogsSource().fetch(
                **window,
                generation_ids=generation_ids or [],
                export_path=openrouter_export,
            )
        )
    if scrub_pii:
        records = [scrub(r) for r in records]
    else:
        # Explicit opt-out only. Callers must pass the documented flag.
        records = list(records)
    return records
