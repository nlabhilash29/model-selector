"""Detect logged cases that cannot be scored honestly.

Truncated or invalid JSON, empty rankings, and missing answers are reported
and left out of the score. They are not treated as a silent zero.
"""

from __future__ import annotations

import json
from typing import Any

from model_selector.models import EvalCase
from model_selector.taskshape import ranking_list

_TRUNCATION_MARKS = ("…", "...")


def looks_truncated(value: Any) -> bool:
    if isinstance(value, dict):
        return any(looks_truncated(item) for item in value.values())
    if isinstance(value, list):
        return any(looks_truncated(item) for item in value)
    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text:
        return False
    clipped = text.endswith(_TRUNCATION_MARKS) or text.endswith("…")
    looks_json = text.startswith("{") or (text.startswith("[") and (len(text) == 1 or text[1] in '{["-0123456789'))
    if looks_json:
        try:
            json.loads(text)
        except json.JSONDecodeError:
            return True
    return bool(clipped and looks_json)


def degenerate_reason(case: EvalCase) -> str | None:
    if case.expected is None or case.expected == "":
        return "missing expected answer"
    if looks_truncated(case.input):
        return "truncated or invalid logged input"
    if looks_truncated(case.expected):
        return "truncated or invalid logged answer"
    if isinstance(case.expected, dict) and any(key in case.expected for key in ("ranked", "ranking", "order")):
        if not ranking_list(case.expected):
            return "empty ranking"
    if isinstance(case.expected, list) and not case.expected:
        return "empty ranking"
    return None


def split_scorable(cases: list[EvalCase]) -> tuple[list[EvalCase], list[dict[str, str]]]:
    kept = []
    skipped = []
    for case in cases:
        reason = degenerate_reason(case)
        if reason:
            case.metadata = dict(case.metadata or {})
            case.metadata["unscored"] = reason
            case.metadata["low_confidence"] = True
            skipped.append({"case_id": case.id, "task_id": case.task_id, "reason": reason})
            continue
        kept.append(case)
    return kept, skipped
