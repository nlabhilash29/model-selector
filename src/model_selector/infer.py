"""Infer task type and a suggested grader from a prompt or design step."""

from __future__ import annotations

import re

from model_selector.models import GRADER_FOR_TASK

_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("yes_no", re.compile(r"\b(yes/?no|is this|whether|true or false|entitled|allowed|reopen|same issue|supported|check evidence)\b", re.I)),
    ("pick_one", re.compile(r"\b(pick one|pick|classify|which (one|category|option)|route|incident or|service request)\b", re.I)),
    ("rank", re.compile(r"\b(rank|score|rubric|best option|how well)\b", re.I)),
    ("extraction", re.compile(r"\b(extract|pull out|anchors?|named entit|fields?)\b", re.I)),
    ("summarization", re.compile(r"\b(summar(y|ise|ize)|handover|hand[- ]over)\b", re.I)),
    ("diagnosis", re.compile(r"\b(diagnos|root cause|why (it|the) fail)\b", re.I)),
    ("writing", re.compile(r"\b(draft|write|compose)\b", re.I)),
    ("code", re.compile(r"\b(structured|clear rule|verify in)\b", re.I)),
]


def infer_task_type(text: str, default: str = "writing") -> str:
    blob = text or ""
    for task_type, pattern in _RULES:
        if pattern.search(blob):
            return task_type
    return default


def suggested_grader(task_type: str) -> str:
    return GRADER_FOR_TASK.get(task_type, "exact")


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug or "task"
