"""Match logged step names to scanned steps and pick the scored answer field.

Log files and source call sites often spell the same step differently
(`extract_anchors` vs `extract-anchors`). Matching is case-insensitive and
treats hyphens and underscores as the same separator. An explicit map in
config overrides that normalization.
"""

from __future__ import annotations

import re
from typing import Any

_LABEL_KEYS = (
    "kind",
    "label",
    "decision",
    "verdict",
    "group",
    "category",
    "choice",
    "answer",
    "route",
    "supported",
    "answered",
    "diagnosis",
    "summary",
    "value",
)

_PROSE_KEYS = ("cause", "reason", "explanation", "summary", "diagnosis", "reply", "text")

_RANK_KEYS = ("ranking", "ranked", "order", "items")


def normalize_step_id(name: str | None) -> str:
    text = str(name or "").strip().lower().replace("_", "-")
    text = re.sub(r"[^a-z0-9-]+", "-", text)
    return re.sub(r"-{2,}", "-", text).strip("-")


def resolve_step_id(name: str | None, known: set[str], mapping: dict[str, Any] | None = None) -> str | None:
    raw = str(name or "")
    step_map = {}
    if isinstance(mapping, dict):
        step_map = mapping.get("step_map") or mapping.get("steps") or {}
        if not isinstance(step_map, dict):
            step_map = {}
    if raw in step_map:
        raw = str(step_map[raw])
    wanted = normalize_step_id(raw)
    if not wanted:
        return None
    by_norm = {normalize_step_id(item): item for item in known}
    return by_norm.get(wanted)


def select_expected(value: Any, field: str | None = None) -> Any:
    """Return the field that should be scored. Whole JSON is kept only when no label field exists."""
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{") and text.endswith("}"):
            try:
                import json

                value = json.loads(text)
            except json.JSONDecodeError:
                return value
    if not isinstance(value, dict):
        return value
    if field and field in value:
        return value[field]
    for key in _RANK_KEYS:
        item = value.get(key)
        if isinstance(item, list):
            return value
    # A short id, optionally with a written reason, is a pick.
    keys = {str(key) for key in value}
    if keys <= {"id", "reason", "why", "confidence"} and isinstance(value.get("id"), (str, int)) and str(value.get("id")).strip():
        return str(value.get("id")).strip()
    reply = value.get("reply")
    if isinstance(reply, str) and reply.strip():
        return reply.strip()
    for key in _LABEL_KEYS:
        item = value.get(key)
        if item is not None and not isinstance(item, (dict, list)):
            return item
    for key in _PROSE_KEYS:
        item = value.get(key)
        if isinstance(item, str) and item.strip():
            return item.strip()
    return value


def same_step(left: str | None, right: str | None) -> bool:
    return bool(normalize_step_id(left) and normalize_step_id(left) == normalize_step_id(right))


def align_cases_to_tasks(tasks, cases_by_task: dict) -> dict:
    """Attach cases whose task id differs only by hyphen, underscore, or case."""
    aligned = {task.id: list(cases_by_task.get(task.id) or []) for task in tasks}
    known = {task.id for task in tasks}
    for key, rows in (cases_by_task or {}).items():
        resolved = resolve_step_id(str(key), known)
        if not resolved:
            continue
        if aligned.get(resolved):
            continue
        aligned[resolved] = list(rows)
        for case in aligned[resolved]:
            case.task_id = resolved
    return aligned


def expected_field_for(step_id: str, cfg: dict[str, Any] | None) -> str | None:
    cfg = cfg or {}
    fields = cfg.get("expected_fields") or {}
    if isinstance(fields, dict) and step_id in fields:
        return str(fields[step_id])
    mapping = cfg.get("log_mapping") or {}
    nested = mapping.get("expected_fields") if isinstance(mapping, dict) else None
    if isinstance(nested, dict) and step_id in nested:
        return str(nested[step_id])
    return None
