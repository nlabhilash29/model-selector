"""Word each results-table step from the request being tested and the step purpose.

The template path is the default and stays offline. An optional wording model can
rewrite the same sentence after the send gate. The wording never depends on a
product name in the core.
"""

from __future__ import annotations

import re
from typing import Any


_LEAD = re.compile(
    r"^(please\s+|i need\s+|i want\s+|can you\s+|could you\s+)",
    re.IGNORECASE,
)


def request_subject(request: str) -> str:
    """Turn a request into the short subject a step sentence can use."""
    text = " ".join(str(request or "").split()).strip().strip("\"'")
    text = _LEAD.sub("", text).strip(" .")
    return text or "this request"


def word_step(purpose: str, request: str, *, number: int | None = None) -> str:
    """Fill a step purpose with the request under test."""
    subject = request_subject(request)
    sentence = str(purpose or "Carry out this step").strip()
    sentence = sentence.replace("{request}", str(request).strip()).replace("{subject}", subject)
    if str(request).strip() and "{subject}" not in str(purpose) and "{request}" not in str(purpose):
        if subject.lower() not in sentence.lower() and str(request).strip().lower() not in sentence.lower():
            sentence = f"{sentence.rstrip('.')} for the request \"{str(request).strip()}\""
    sentence = sentence[0].upper() + sentence[1:] if sentence else sentence
    if number is None:
        return sentence
    return f"{number}. {sentence}"


def build_scenario_tables(
    scenario_types: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build one full numbered table per scenario type. Never a diff."""
    from model_selector.runstate import canonical_step_id as normalize_step_id

    by_id = {}
    for row in decisions:
        task_id = str(row.get("task_id") or "")
        by_id[task_id] = row
        by_id[normalize_step_id(task_id)] = row
    tables = []
    for group in scenario_types:
        request = str(group.get("request") or "")
        rows = []
        for index, step in enumerate(group.get("steps") or [], start=1):
            task_id = str(step.get("task_id") or step.get("id") or "")
            decision = by_id.get(task_id) or by_id.get(normalize_step_id(task_id)) or {}
            handling = str(step.get("handling") or "")
            rows.append(
                {
                    "number": index,
                    "step": word_step(str(step.get("purpose") or step.get("text") or task_id), request, number=index),
                    "task_id": task_id,
                    "handling": handling,
                    "decision": decision,
                }
            )
        tables.append(
            {
                "scenario_type": group.get("scenario_type") or "Request",
                "request": request,
                "steps": rows,
            }
        )
    return tables
