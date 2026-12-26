"""Read-only Helicone request logs.

POST /v1/request/query-clickhouse for time windows.
https://docs.helicone.ai/rest/request/post-v1requestquery

Env: HELICONE_API_KEY, optional HELICONE_HOST (default https://api.helicone.ai;
EU accounts use https://eu.api.helicone.ai).
"""

from __future__ import annotations

import os
from typing import Any

from model_selector.datasources.base import DataSource
from model_selector.providers.http_util import post_json


class HeliconeSource(DataSource):
    name = "helicone"

    def fetch(self, **kwargs: Any) -> list[dict[str, Any]]:
        key = os.environ.get("HELICONE_API_KEY")
        if not key:
            raise RuntimeError("HELICONE_API_KEY is required")
        host = (os.environ.get("HELICONE_HOST") or "https://api.helicone.ai").rstrip("/")
        limit = int(kwargs.get("limit") or 50)
        body: dict[str, Any] = {
            "filter": _filter(kwargs),
            "limit": limit,
            "offset": int(kwargs.get("offset") or 0),
            "includeInputs": True,
        }
        data = post_json(
            f"{host}/v1/request/query-clickhouse",
            {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            body,
        )
        rows = data.get("data") if isinstance(data, dict) else data
        records = [_record(row) for row in rows or [] if isinstance(row, dict)]
        model = kwargs.get("model")
        if model:
            records = [r for r in records if not r.get("model") or model in str(r.get("model"))]
        return records


def _filter(kwargs: dict[str, Any]) -> Any:
    leaves = []
    if kwargs.get("start"):
        leaves.append({"request_response_rmt": {"request_created_at": {"gte": kwargs["start"]}}})
    if kwargs.get("end"):
        leaves.append({"request_response_rmt": {"request_created_at": {"lte": kwargs["end"]}}})
    if kwargs.get("model"):
        leaves.append({"request_response_rmt": {"model": {"contains": kwargs["model"]}}})
    if not leaves:
        return "all"
    node: Any = leaves[0]
    for leaf in leaves[1:]:
        node = {"left": node, "operator": "and", "right": leaf}
    return node


def _record(row: dict[str, Any]) -> dict[str, Any]:
    request = row.get("request_body") or row.get("request") or {}
    response = row.get("response_body") or row.get("response") or {}
    model = row.get("model") or (request.get("model") if isinstance(request, dict) else None)
    return {
        "input": _input_from_request(request),
        "expected": _output_from_response(response),
        "task_id": row.get("prompt_id") or (row.get("properties") or {}).get("task_id"),
        "model": model,
        "latency_ms": row.get("latency") or row.get("delay_ms"),
        "cost_usd": row.get("cost"),
        "source": "real",
        "raw": row,
    }


def _input_from_request(request: Any) -> Any:
    if not isinstance(request, dict):
        return request
    if request.get("messages"):
        return request["messages"]
    if request.get("prompt") is not None:
        return request["prompt"]
    return request


def _output_from_response(response: Any) -> Any:
    if not isinstance(response, dict):
        return response
    choices = response.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        return message.get("content") or choices[0].get("text")
    return response.get("content") or response
