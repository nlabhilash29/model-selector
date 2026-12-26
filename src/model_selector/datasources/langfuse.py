"""Langfuse read-only adapter (Observations API v2, with v1 fallback)."""

from __future__ import annotations

import os
from typing import Any

from model_selector.datasources.base import DataSource
from model_selector.providers.http_util import get_json


class LangfuseSource(DataSource):
    name = "langfuse"

    def fetch(self, **kwargs: Any) -> list[dict[str, Any]]:
        public = os.environ.get("LANGFUSE_PUBLIC_KEY")
        secret = os.environ.get("LANGFUSE_SECRET_KEY")
        host = (os.environ.get("LANGFUSE_HOST") or "https://cloud.langfuse.com").rstrip("/")
        if not public or not secret:
            raise RuntimeError("LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are required")
        limit = int(kwargs.get("limit") or 50)
        headers = {"Accept": "application/json"}
        # Basic auth via httpx is set by encoding the header ourselves.
        import base64

        token = base64.b64encode(f"{public}:{secret}".encode()).decode()
        headers["Authorization"] = f"Basic {token}"
        params = {
            "type": "GENERATION",
            "limit": min(limit, 100),
            "fields": "core,basic,io,model,usage,metrics",
        }
        url_v2 = f"{host}/api/public/v2/observations"
        try:
            data = get_json(url_v2, headers, params=params)
        except Exception:
            data = get_json(f"{host}/api/public/observations", headers, params={"type": "GENERATION", "limit": limit})
        rows = data.get("data") if isinstance(data, dict) else data
        records = []
        for row in rows or []:
            records.append(
                {
                    "input": row.get("input"),
                    "expected": row.get("output"),
                    "task_id": row.get("name") or (row.get("metadata") or {}).get("task_id"),
                    "model": row.get("model") or row.get("providedModelName"),
                    "source": "real",
                    "raw": row,
                }
            )
        return records
