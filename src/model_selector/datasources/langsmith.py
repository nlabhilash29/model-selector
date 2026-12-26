"""Read-only LangSmith run source.

POST /api/v2/runs/query with X-API-Key, falling back to POST /api/v1/runs/query.
https://docs.langchain.com/langsmith/smith-api/runs/query-runs

Env: LANGSMITH_API_KEY, optional LANGSMITH_PROJECT, LANGSMITH_PROJECT_ID,
LANGSMITH_ENDPOINT (default https://api.smith.langchain.com).
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

from model_selector.datasources.base import DataSource
from model_selector.providers.http_util import get_json, post_json


class LangSmithSource(DataSource):
    name = "langsmith"

    def fetch(self, **kwargs: Any) -> list[dict[str, Any]]:
        key = os.environ.get("LANGSMITH_API_KEY")
        if not key:
            raise RuntimeError("LANGSMITH_API_KEY is required")
        host = (os.environ.get("LANGSMITH_ENDPOINT") or "https://api.smith.langchain.com").rstrip("/")
        headers = {"X-API-Key": key, "Content-Type": "application/json", "Accept": "application/json"}
        project_id = kwargs.get("project_id") or os.environ.get("LANGSMITH_PROJECT_ID")
        if not project_id:
            project_id = _resolve_project(host, headers, kwargs.get("project") or os.environ.get("LANGSMITH_PROJECT"))
        limit = int(kwargs.get("limit") or 50)
        body: dict[str, Any] = {
            "project_ids": [project_id],
            "page_size": min(limit, 100),
            "selects": [
                "ID",
                "NAME",
                "RUN_TYPE",
                "START_TIME",
                "END_TIME",
                "INPUTS",
                "OUTPUTS",
                "EXTRA",
                "TOTAL_COST",
                "PROMPT_TOKENS",
                "COMPLETION_TOKENS",
            ],
        }
        if kwargs.get("start"):
            body["min_start_time"] = kwargs["start"]
        if kwargs.get("end"):
            body["max_start_time"] = kwargs["end"]
        filters = ['eq(run_type, "llm")']
        if kwargs.get("model"):
            model = str(kwargs["model"])
            if any(ch in model for ch in '"\\\n\r'):
                raise RuntimeError("model filter contains unsafe characters")
            filters.append(f'eq(name, "{model}")')
        body["filter"] = " and ".join(filters) if kwargs.get("legacy_filter") else "run_type:llm"
        try:
            data = post_json(f"{host}/api/v2/runs/query", headers, body)
            rows = data.get("items") or []
        except Exception:
            v1 = {
                "session": [project_id],
                "limit": min(limit, 100),
                "run_type": "llm",
            }
            if kwargs.get("start"):
                v1["start_time"] = kwargs["start"]
            data = post_json(f"{host}/api/v1/runs/query", headers, v1)
            rows = data.get("runs") or []
        records = [_record(row) for row in rows if isinstance(row, dict)]
        model = kwargs.get("model")
        if model:
            records = [r for r in records if not r.get("model") or model in str(r.get("model"))]
        return records[:limit]


def _resolve_project(host: str, headers: dict[str, str], name: str | None) -> str:
    params = {"limit": 1}
    if name:
        params["name"] = name
    data = get_json(f"{host}/api/v1/sessions", headers, params=params)
    rows = data if isinstance(data, list) else data.get("items") or data.get("sessions") or []
    if not rows:
        raise RuntimeError("No LangSmith project found. Set LANGSMITH_PROJECT or LANGSMITH_PROJECT_ID.")
    return str(rows[0].get("id"))


def _record(row: dict[str, Any]) -> dict[str, Any]:
    extra = row.get("extra") or {}
    invocation = extra.get("invocation_params") or extra.get("metadata") or {}
    model = (
        invocation.get("model")
        or invocation.get("model_name")
        or (row.get("serialized") or {}).get("kwargs", {}).get("model")
        or row.get("name")
    )
    return {
        "input": row.get("inputs"),
        "expected": row.get("outputs"),
        "task_id": row.get("name"),
        "model": model,
        "latency_ms": _latency_ms(row.get("start_time"), row.get("end_time")),
        "cost_usd": row.get("total_cost"),
        "source": "real",
        "raw": row,
    }


def _latency_ms(start: Any, end: Any) -> float | None:
    if not start or not end:
        return None
    try:
        s = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
        e = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
        return max(0.0, (e - s).total_seconds() * 1000)
    except ValueError:
        return None
