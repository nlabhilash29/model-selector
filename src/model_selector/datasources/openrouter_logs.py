"""Read-only OpenRouter generation logs.

Documented endpoints, both keyed by generation id:
- GET /api/v1/generation?id=...
- GET /api/v1/generation/content?id=...  (requires Input & Output Logging)

https://openrouter.ai/docs/guides/features/logs

The public API reference does not document a list-by-time-window endpoint.
Pass generation ids, or a JSON export of generation records. A time window
filters that export by created_at when the field is present.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from model_selector.datasources.base import DataSource
from model_selector.providers.http_util import get_json

BASE = "https://openrouter.ai/api/v1"


class OpenRouterLogsSource(DataSource):
    name = "openrouter-logs"

    def fetch(self, **kwargs: Any) -> list[dict[str, Any]]:
        export = kwargs.get("export_path") or os.environ.get("OPENROUTER_LOG_EXPORT")
        if export:
            return _from_export(Path(export), kwargs)
        ids = list(kwargs.get("generation_ids") or [])
        env_ids = os.environ.get("OPENROUTER_GENERATION_IDS")
        if env_ids:
            ids.extend(part.strip() for part in env_ids.split(",") if part.strip())
        if not ids:
            raise RuntimeError(
                "OpenRouter's documented generation API fetches one id at a time. "
                "Pass generation ids or OPENROUTER_LOG_EXPORT with a JSON export."
            )
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is required")
        headers = {"Authorization": f"Bearer {key}"}
        records = []
        for gen_id in ids:
            meta = get_json(f"{BASE}/generation", headers, params={"id": gen_id})
            content = None
            try:
                content = get_json(f"{BASE}/generation/content", headers, params={"id": gen_id})
            except Exception:
                content = None
            records.append(_record(meta, content))
        return _filter_window(records, kwargs)


def _from_export(path: Path, kwargs: dict[str, Any]) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data.get("data") or data.get("records") or []
    records = []
    for row in rows:
        if isinstance(row, str):
            records.append({"input": None, "expected": None, "model": None, "generation_id": row, "source": "real"})
        elif isinstance(row, dict):
            records.append(_record({"data": row} if "model" in row or "id" in row else row, row.get("content")))
    return _filter_window(records, kwargs)


def _record(meta: dict[str, Any] | None, content: dict[str, Any] | None) -> dict[str, Any]:
    data = (meta or {}).get("data") if isinstance(meta, dict) and "data" in meta else (meta or {})
    body = (content or {}).get("data") if isinstance(content, dict) and "data" in (content or {}) else (content or {})
    inp = None
    out = None
    if isinstance(body, dict):
        incoming = body.get("input") or {}
        outgoing = body.get("output") or {}
        inp = incoming.get("messages") or incoming.get("prompt")
        out = outgoing.get("completion")
    return {
        "input": inp,
        "expected": out,
        "task_id": data.get("session_id"),
        "model": data.get("model"),
        "latency_ms": data.get("latency") or data.get("generation_time"),
        "cost_usd": data.get("total_cost") or data.get("usage"),
        "created_at": data.get("created_at"),
        "generation_id": data.get("id"),
        "source": "real",
        "raw": {"generation": data, "content": body},
    }


def _filter_window(records: list[dict[str, Any]], kwargs: dict[str, Any]) -> list[dict[str, Any]]:
    start = kwargs.get("start")
    end = kwargs.get("end")
    model = kwargs.get("model")
    out = []
    for rec in records:
        created = rec.get("created_at")
        if start and created and str(created) < str(start):
            continue
        if end and created and str(created) > str(end):
            continue
        if model and rec.get("model") and model not in str(rec.get("model")):
            continue
        out.append(rec)
    limit = kwargs.get("limit")
    return out[: int(limit)] if limit else out
