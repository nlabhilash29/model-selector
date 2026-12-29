"""Read ranked lists from model output and match ids across common spellings."""

from __future__ import annotations

import json
import re
from typing import Any

_OPTION_KEYS = ("options", "playbooks", "candidates", "items", "choices")


def rank_options(case_input: Any) -> list[Any]:
    if not isinstance(case_input, dict):
        return []
    for key in _OPTION_KEYS:
        parsed = _as_list(case_input.get(key))
        if parsed:
            return parsed
    for value in case_input.values():
        parsed = _as_list(value)
        if parsed:
            return parsed
    return []


def rank_labels(case_input: Any) -> list[str]:
    labels = []
    for option in rank_options(case_input):
        if isinstance(option, str):
            labels.append(option)
        elif isinstance(option, dict):
            labels.append(str(option.get("id") or option.get("title") or option.get("name") or option))
        elif option is not None:
            labels.append(str(option))
    return labels


def normalize_rank_id(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def option_id_for_label(label: str, case_input: Any) -> str | None:
    """Map a ranked item (letter, id, or title) onto the case option id."""
    raw = str(label or "").strip()
    if not raw:
        return None
    norm = normalize_rank_id(raw)
    for option in rank_options(case_input):
        if isinstance(option, str):
            if option == raw or normalize_rank_id(option) == norm:
                return option
            continue
        if not isinstance(option, dict):
            continue
        ident = str(
            option.get("id")
            or option.get("playbook_id")
            or option.get("label")
            or option.get("option")
            or option.get("playbook")
            or ""
        )
        if not ident:
            continue
        for field in ("id", "playbook_id", "label", "option", "playbook", "title", "name"):
            val = option.get(field)
            if val is None or val == "":
                continue
            text = str(val)
            if text == raw or normalize_rank_id(text) == norm:
                return ident
    return None


def rank_aliases(case_input: Any) -> dict[str, str]:
    """Map normalised ids and titles onto the option id used in the expected ranking."""
    aliases: dict[str, str] = {}
    for option in rank_options(case_input):
        if isinstance(option, str):
            key = normalize_rank_id(option)
            if key:
                aliases[key] = option
            continue
        if not isinstance(option, dict):
            continue
        ident = str(
            option.get("id")
            or option.get("playbook_id")
            or option.get("playbook")
            or option.get("label")
            or option.get("option")
            or option.get("title")
            or option.get("name")
            or ""
        )
        if not ident:
            continue
        for field in ("id", "playbook_id", "playbook", "title", "name", "label", "option", "key"):
            raw = option.get(field)
            if raw:
                aliases[normalize_rank_id(str(raw))] = ident
    return aliases


def canonical_ranking(items: list[str], case_input: Any = None) -> list[str]:
    aliases = rank_aliases(case_input) if case_input is not None else {}
    out = []
    for item in items:
        mapped = None
        if case_input is not None:
            mapped = option_id_for_label(item, case_input)
        key = normalize_rank_id(item)
        out.append(mapped or aliases.get(key) or key or item)
    return out


def _as_list(value: Any) -> list[Any]:
    parsed = value
    if isinstance(value, str) and value.strip().startswith("["):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
    if isinstance(parsed, list) and parsed:
        return parsed
    return []
