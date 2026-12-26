"""OpenTelemetry GenAI-convention traces export (JSON or JSONL)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from model_selector.datasources.base import DataSource

# Common GenAI semantic-convention attribute keys.
_INPUT_KEYS = (
    "gen_ai.prompt",
    "gen_ai.input.messages",
    "gen_ai.request.input",
    "input",
)
_MODEL_KEYS = ("gen_ai.request.model", "gen_ai.response.model", "model")
_OUTPUT_KEYS = ("gen_ai.completion", "gen_ai.output.messages", "output")


class OtelGenAISource(DataSource):
    name = "otel"

    def fetch(self, **kwargs: Any) -> list[dict[str, Any]]:
        path = Path(kwargs["path"])
        text = path.read_text(encoding="utf-8")
        spans = _load_spans(text)
        records = []
        for span in spans:
            attrs = _attrs(span)
            if not any(k.startswith("gen_ai.") for k in attrs) and "gen_ai" not in json.dumps(attrs):
                # Keep spans that look like model calls even without the prefix.
                if not any(k in attrs for k in _MODEL_KEYS):
                    continue
            records.append(
                {
                    "input": _first(attrs, _INPUT_KEYS),
                    "expected": _first(attrs, _OUTPUT_KEYS),
                    "task_id": attrs.get("gen_ai.operation.name") or span.get("name"),
                    "model": _first(attrs, _MODEL_KEYS),
                    "source": "real",
                    "raw": span,
                }
            )
        return records


def _load_spans(text: str) -> list[dict[str, Any]]:
    text = text.strip()
    if not text:
        return []
    if text[0] == "{":
        data = json.loads(text)
        return _extract_spans(data)
    spans = []
    for line in text.splitlines():
        if line.strip():
            spans.extend(_extract_spans(json.loads(line)))
    return spans


def _extract_spans(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        out = []
        for item in data:
            out.extend(_extract_spans(item))
        return out
    if not isinstance(data, dict):
        return []
    if "resourceSpans" in data:
        spans = []
        for rs in data["resourceSpans"]:
            for ss in rs.get("scopeSpans") or rs.get("instrumentationLibrarySpans") or []:
                spans.extend(ss.get("spans") or [])
        return spans
    if "spans" in data:
        return list(data["spans"])
    if "name" in data or "attributes" in data:
        return [data]
    return []


def _attrs(span: dict[str, Any]) -> dict[str, Any]:
    raw = span.get("attributes") or {}
    if isinstance(raw, dict):
        return raw
    out = {}
    for item in raw:
        key = item.get("key")
        value = item.get("value") or {}
        if isinstance(value, dict):
            out[key] = next(iter(value.values()), None)
        else:
            out[key] = value
    return out


def _first(attrs: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in attrs and attrs[key] not in (None, ""):
            return attrs[key]
    return None
