"""Keep test cases in the same shape the step's code asks for."""

from __future__ import annotations

import json
import re
from typing import Any

_LABELS = re.compile(r"Pick one:\s*([^.]+)", re.I)
_JSON_KEYS = re.compile(r"as JSON|JSON with|Extract ([^.]+)", re.I)


def step_format(task: Any) -> dict[str, Any]:
    """Read the step's prompt, output shape, and labels from its call sites."""
    prompts = []
    for site in getattr(task, "call_sites", None) or []:
        if isinstance(site, dict) and site.get("prompt"):
            prompts.append(str(site.get("prompt")))
    if getattr(task, "question", None):
        prompts.append(str(task.question))
    blob = " ".join(prompts)
    labels = []
    match = _LABELS.search(blob)
    if match:
        labels = [part.strip(" .") for part in re.split(r",| or ", match.group(1)) if part.strip(" .")]
    elif re.search(r"yes\s*/\s*no|\b(?:answer|reply|respond)\b[^.?!\n]{0,20}\byes or no\b", blob, re.I):
        labels = ["Yes", "No"]
    guessed = (getattr(task, "custom", None) or {}).get("choices_from_cases")
    if not labels and not guessed and getattr(task, "task_type", "") in {"pick_one", "classification", "yes_no"}:
        # A design file lists the allowed answers as "choices". Answers only seen in a few cases are not a full list.
        labels = [str(choice) for choice in getattr(task, "choices", None) or []]
    keys = []
    extracted = re.search(r"Extract ([A-Za-z0-9_, ]+?) as JSON", blob, re.I)
    if extracted:
        keys = [part.strip() for part in re.split(r",| and ", extracted.group(1)) if part.strip()]
    kind = "text"
    task_type = str(getattr(task, "task_type", "") or "")
    lowered = blob.lower()
    if labels:
        kind = "label"
    elif keys or "as json" in lowered:
        kind = "json"
    elif any(word in lowered for word in ("summary", "summar", "handover", "diagnose", "write a")):
        kind = "text"
    elif task_type in {"pick_one", "classification", "yes_no"}:
        kind = "label"
    elif task_type == "extraction":
        kind = "json"
    elif task_type == "rank" or "rank" in lowered:
        kind = "rank"
    return {"kind": kind, "labels": labels, "keys": keys, "prompt": blob[:500]}


def case_fits(expected: Any, fmt: dict[str, Any]) -> bool:
    """True when the expected output matches the step's labels, keys, or free text."""
    kind = fmt.get("kind")
    if kind == "label" and fmt.get("labels"):
        text = str(expected or "").strip().lower()
        return text in {label.lower() for label in fmt["labels"]}
    if kind == "json" and fmt.get("keys"):
        payload = expected
        if isinstance(expected, str):
            try:
                payload = json.loads(expected)
            except json.JSONDecodeError:
                return False
        if not isinstance(payload, dict):
            return False
        return all(key in payload for key in fmt["keys"])
    if kind == "text":
        text = str(expected or "").strip()
        if not text or text.upper() in {"A", "B", "C", "D"}:
            return False
        if text.lower().startswith("pick "):
            return False
        return True
    return expected is not None and expected != ""


def judge_note(fmt: dict[str, Any]) -> str:
    if fmt.get("kind") == "text":
        return "Free-text answers are judged on whether they say the same thing as the expected answer."
    if fmt.get("kind") == "json":
        keys = ", ".join(fmt.get("keys") or [])
        return f"Answers are judged on the JSON fields {keys}." if keys else "Answers are judged as JSON."
    if fmt.get("labels"):
        return "Answers are judged against these labels: " + ", ".join(fmt["labels"]) + "."
    return ""
