"""Derive grader type, choices, and fields from logged answers and calibration.

Step names alone often fall through to writing. Logged answers and the approved
handling are the generic signals: a boolean is yes/no, a short label set is
pick-one, and a ranked list is rank. Choices come from that step's answers.
"""

from __future__ import annotations

import json
import re
from typing import Any

from model_selector.infer import suggested_grader
from model_selector.models import EvalCase, TaskSpec
from model_selector.runtime.calibration import load_calibration
def normalize_step_id(name: str | None) -> str:
    from model_selector.runstate import canonical_step_id

    return canonical_step_id(name)


def resolve_step_id(name: str | None, known: set[str], mapping: dict | None = None) -> str | None:
    from model_selector.runstate import resolve_logged_step

    return resolve_logged_step(name, known, mapping)

_YES = {"yes", "true", "1", "y"}
_NO = {"no", "false", "0", "n"}
_RANK_KEYS = ("ranking", "ranked", "order", "items", "results", "rankings", "ranked_playbooks", "ranked_list")
_LETTER_RANK_KEYS = ("option", "letter", "id", "choice", "label", "key", "playbook_id")
_TITLE_RANK_KEYS = ("playbook", "title", "name", "playbook_title", "text")
_RANK_ID_KEYS = _LETTER_RANK_KEYS + _TITLE_RANK_KEYS
_HANDLING_TYPES = {
    "decision": None,
    "small": None,
    "frontier": "diagnosis",
}


def _split_ranking_text(text: str) -> list[str]:
    """Read a comma list or a numbered list. A single token stays one item."""
    raw = (text or "").strip()
    if not raw:
        return []
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(lines) > 1:
        items = []
        for line in lines:
            items.append(re.sub(r"^\s*(?:\d+[\).\:-]|[-*])\s*", "", line).strip())
        return [item for item in items if item]
    if ">" in raw:
        return [part.strip() for part in raw.split(">") if part.strip()]
    if "," in raw or ";" in raw:
        return [part.strip() for part in re.split(r"[,;]", raw) if part.strip()]
    numbered = re.findall(r"(?:^|\s)\d+[\).\:-]\s*([A-Za-z0-9][A-Za-z0-9 _/-]*)", raw)
    if len(numbered) > 1:
        return [item.strip() for item in numbered]
    return [raw]


def _all_lists(value: Any) -> list[list[Any]]:
    found: list[list[Any]] = []
    if isinstance(value, list) and value:
        found.append(value)
        for item in value:
            found.extend(_all_lists(item))
        return found
    if isinstance(value, dict):
        for key in _RANK_KEYS:
            if key in value:
                found.extend(_all_lists(value.get(key)))
        for key, item in value.items():
            if key not in _RANK_KEYS:
                found.extend(_all_lists(item))
    return found


def _first_list(value: Any, known: list[str] | None = None) -> list[Any] | None:
    lists = _all_lists(value)
    if not lists:
        return None
    if known:
        def score(rows: list[Any]) -> int:
            return sum(1 for item in rows if _known_option(_rank_item_id(item, None), known) or _known_option(str(item if not isinstance(item, dict) else ""), known))
        lists = sorted(lists, key=score, reverse=True)
    return lists[0]


def _known_option(text: str, known: list[str] | None) -> str | None:
    raw = (text or "").strip()
    if not raw or not known:
        return None
    lowered = raw.lower()
    for option in known:
        opt = str(option).strip()
        if not opt:
            continue
        if lowered == opt.lower():
            return opt
        if re.match(rf"^{re.escape(opt.lower())}\s*[\).\:]", lowered) or lowered.startswith(opt.lower() + " ") or lowered.startswith(opt.lower() + " -"):
            return opt
    return None


def _option_letter(value: Any, known: list[str] | None) -> str | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    matched = _known_option(raw, known)
    if matched:
        return matched
    if known:
        upper = {str(opt).upper(): str(opt) for opt in known}
        if len(raw) == 1 and raw.upper() in upper:
            return upper[raw.upper()]
        return None
    if len(raw) == 1 and raw.isalnum():
        return raw
    return None


def _rank_item_id(item: Any, known: list[str] | None = None, case_input: Any = None) -> str:
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        return _rank_pair_item(item, known, case_input)
    if isinstance(item, dict):
        for key in _LETTER_RANK_KEYS:
            raw = item.get(key)
            if raw in (None, ""):
                continue
            letter = _option_letter(raw, known)
            if letter:
                return letter
            if key in ("option", "letter", "choice", "id", "playbook_id", "key", "label"):
                text = str(raw).strip()
                if text:
                    matched = _known_option(text, known)
                    return matched or text
        for key in _TITLE_RANK_KEYS:
            raw = item.get(key)
            if raw in (None, ""):
                continue
            letter = _option_letter(raw, known)
            if letter:
                return letter
            if known or case_input is not None:
                from model_selector.rankparse import option_id_for_label

                mapped = option_id_for_label(str(raw), case_input if case_input is not None else {"options": known})
                if mapped:
                    return mapped
            matched = _known_option(str(raw), known)
            if matched:
                return matched
        return ""
    text = str(item or "").strip()
    matched = _known_option(text, known)
    if matched:
        return matched
    lead = re.match(r"^([A-Za-z0-9])\s*[\).\:\-]", text) or re.match(r"^([A-Za-z0-9][A-Za-z0-9_]*)\s*[\).\:]", text)
    if lead:
        return lead.group(1)
    return text


def _rank_pair_item(pair: list | tuple, known: list[str] | None, case_input: Any = None) -> str:
    a, b = pair[0], pair[1]
    if isinstance(a, (int, float)) and not isinstance(b, (int, float)):
        return _rank_item_id(b, known, case_input)
    if isinstance(b, (int, float)) and not isinstance(a, (int, float)):
        return _rank_item_id(a, known, case_input)
    letter = _option_letter(a, known) or _option_letter(b, known)
    if letter:
        return letter
    return _rank_item_id(a, known, case_input) or _rank_item_id(b, known, case_input)


def _score_ranked_dict(value: dict[str, Any]) -> list[str] | None:
    if not value or any(key in value for key in _RANK_KEYS):
        return None
    if all(isinstance(v, (int, float)) for v in value.values()):
        return sorted(value.keys(), key=lambda key: value[key], reverse=True)
    return None


def _score_ranked_pairs(items: list[Any], known: list[str] | None = None, case_input: Any = None) -> list[str] | None:
    if not items or not isinstance(items[0], (list, tuple)):
        return None
    scored: list[tuple[str, float, int]] = []
    for index, pair in enumerate(items):
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        a, b = pair[0], pair[1]
        if isinstance(a, (int, float)) and not isinstance(b, (int, float)):
            letter, score = _rank_item_id(b, known, case_input), float(a)
        elif isinstance(b, (int, float)) and not isinstance(a, (int, float)):
            letter, score = _rank_item_id(a, known, case_input), float(b)
        else:
            letter = _rank_item_id(a, known, case_input) or _rank_item_id(b, known, case_input)
            score = 0.0
        if letter:
            scored.append((letter, score, index))
    if not scored:
        return None
    if any(score for _, score, _ in scored):
        scored.sort(key=lambda row: (-row[1], row[2]))
    return [row[0] for row in scored]


def _explicit_rank_list(value: Any) -> list[Any] | None:
    """Prefer keys that name a ranking over option lists in the same object."""
    if not isinstance(value, dict):
        return None
    for key in _RANK_KEYS:
        raw = value.get(key)
        if isinstance(raw, list) and raw:
            return raw
    return None


def ranking_list(value: Any, known: list[str] | None = None, case_input: Any = None) -> list[str]:
    """Read a ranking from any nested list, object ids, or plain ranked text."""
    if isinstance(value, dict):
        scored = _score_ranked_dict(value)
        if scored is not None:
            return [_rank_item_id(item, known, case_input) or item for item in scored if _rank_item_id(item, known, case_input) or item]
        explicit = _explicit_rank_list(value)
        if explicit is not None:
            return [item_id for item_id in (_rank_item_id(item, known, case_input) for item in explicit) if item_id]
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text).strip()
        if text.startswith("{") or text.startswith("["):
            try:
                value = json.loads(text)
            except json.JSONDecodeError:
                start = min([i for i in (text.find("["), text.find("{")) if i >= 0], default=-1)
                if start >= 0:
                    try:
                        value = json.loads(text[start:])
                    except json.JSONDecodeError:
                        return [_rank_item_id(part, known, case_input) for part in _split_ranking_text(text)]
                else:
                    return [_rank_item_id(part, known, case_input) for part in _split_ranking_text(text)]
        else:
            parts = _split_ranking_text(text)
            if len(parts) == 1 and "\n" not in text:
                lines = [line.strip() for line in text.splitlines() if line.strip()]
                if len(lines) > 1:
                    parts = lines
            return [_rank_item_id(part, known, case_input) for part in parts if _rank_item_id(part, known, case_input)]
    if isinstance(value, list):
        paired = _score_ranked_pairs(value, known, case_input)
        if paired is not None:
            return [_rank_item_id(item, known, case_input) or item for item in paired if _rank_item_id(item, known, case_input) or item]
    found = _first_list(value, known)
    if found is not None:
        paired = _score_ranked_pairs(found, known, case_input)
        if paired is not None:
            return [_rank_item_id(item, known, case_input) or item for item in paired if _rank_item_id(item, known, case_input) or item]
        return [item_id for item_id in (_rank_item_id(item, known, case_input) for item in found) if item_id]
    if value is None:
        return []
    item_id = _rank_item_id(value, known, case_input)
    return [item_id] if item_id else []


def looks_like_ranking(value: Any) -> bool:
    if isinstance(value, list) and value:
        return True
    if isinstance(value, dict) and _first_list(value):
        return True
    if isinstance(value, str) and (">" in value or "," in value or value.strip().startswith("[")):
        return len(ranking_list(value)) > 1
    return False


def looks_like_yes_no(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)) and value in {0, 1}:
        return True
    text = str(value).strip().lower()
    return text in _YES or text in _NO


def _scalar_label(value: Any) -> str | None:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str) and value.strip() and len(value.strip()) <= 80:
        return value.strip()
    return None


def infer_type_from_answers(cases: list[EvalCase]) -> str | None:
    values = [case.expected for case in cases if case.expected is not None]
    if not values:
        return None
    if all(looks_like_ranking(value) for value in values):
        return "rank"
    if all(looks_like_yes_no(value) for value in values):
        return "yes_no"
    labels = [_scalar_label(value) for value in values]
    if all(label is not None for label in labels):
        unique = {label.lower() for label in labels if label}
        if unique and unique <= (_YES | _NO):
            return "yes_no"
        if 1 <= len(unique) <= 12 and all(_looks_like_choice(label) for label in unique):
            return "pick_one"
        if any(len(str(label).split()) > 4 or len(str(label)) > 40 for label in labels if label):
            return "writing"
    dicts = [value for value in values if isinstance(value, dict)]
    if dicts and len(dicts) == len(values):
        if all(looks_like_ranking(value) for value in dicts):
            return "rank"
        if all(_prose_answer(value) for value in dicts):
            return "writing"
        field_counts = [len([k for k, v in value.items() if not isinstance(v, (dict, list))]) for value in dicts]
        if field_counts and min(field_counts) >= 2 and all(_looks_like_extraction(value) for value in dicts):
            return "extraction"
    return None


def _looks_like_choice(label: str) -> bool:
    text = str(label).strip()
    return bool(text) and len(text) <= 40 and len(text.split()) <= 4 and not text.endswith(".")


def _prose_answer(value: dict[str, Any]) -> bool:
    for key in ("cause", "reason", "explanation", "summary", "diagnosis"):
        item = value.get(key)
        if isinstance(item, str) and item.strip():
            return True
    return False


def _looks_like_extraction(value: dict[str, Any]) -> bool:
    if _prose_answer(value):
        return False
    scalars = [item for item in value.values() if not isinstance(item, (dict, list))]
    return len(scalars) >= 2 and all(not isinstance(item, str) or len(item) <= 80 for item in scalars)


def choices_from_cases(cases: list[EvalCase]) -> list[str]:
    found: list[str] = []
    seen = set()
    for case in cases:
        label = _scalar_label(case.expected)
        if not label:
            continue
        key = label.lower()
        if key in seen:
            continue
        seen.add(key)
        found.append(label)
    return found


def fields_from_cases(cases: list[EvalCase]) -> list[str]:
    keys: list[str] = []
    seen = set()
    for case in cases:
        if not isinstance(case.expected, dict):
            continue
        for key, value in case.expected.items():
            if isinstance(value, (dict, list)):
                continue
            if key in seen:
                continue
            seen.add(key)
            keys.append(str(key))
    return keys


def approved_handling(root) -> dict[str, str]:
    path = root / "calibration.yaml" if hasattr(root, "__truediv__") else None
    if path is None or not path.exists():
        return {}
    stored = load_calibration(path)
    found: dict[str, str] = {}
    for units in (stored.get("groups") or {}).values():
        for unit in units:
            for step in unit.get("steps") or []:
                if step.get("id") and step.get("handling"):
                    found[str(step["id"])] = str(step["handling"])
                    found[normalize_step_id(step.get("id"))] = str(step["handling"])
    return found


def handling_for(task_id: str, handling: dict[str, str]) -> str | None:
    if task_id in handling:
        return handling[task_id]
    return handling.get(normalize_step_id(task_id))


def refine_task(task: TaskSpec, cases: list[EvalCase], handling: str | None = None) -> TaskSpec:
    inferred = infer_type_from_answers(cases)
    current = task.task_type or "writing"
    chosen = current
    if (task.custom or {}).get("type_from_code"):
        chosen = current
    elif inferred in {"yes_no", "pick_one", "rank"}:
        chosen = inferred
    elif inferred == "writing" and current in {"writing", "summarization", "pick_one", ""}:
        chosen = "writing"
    elif inferred == "extraction" and current in {"writing", "extraction", ""}:
        chosen = "extraction"
    elif handling == "decision" and current in {"writing", "summarization", ""}:
        chosen = "pick_one"
    elif handling == "frontier" and current == "writing":
        chosen = "diagnosis"
    if chosen != current:
        task.task_type = chosen
        task.grader = suggested_grader(chosen)
        task.suggested_tiers = []
        task.__post_init__()
    if task.task_type == "pick_one":
        derived = choices_from_cases(cases)
        known = {str(choice).lower() for choice in task.choices or []}
        # A listed answer stays allowed even when no case uses it.
        listed = len(known) >= 2 and ((task.custom or {}).get("type_from_code") or {label.lower() for label in derived} <= known)
        if derived and not listed:
            task.choices = derived
            task.custom = {**(task.custom or {}), "choices_from_cases": True}
    if task.task_type == "extraction":
        derived_fields = fields_from_cases(cases)
        if derived_fields:
            task.fields = derived_fields
    if handling:
        task.custom = dict(task.custom or {})
        task.custom["handling"] = handling
        if handling in {"decision", "small", "frontier"} and handling not in task.suggested_tiers:
            task.suggested_tiers = [handling, *[tier for tier in task.suggested_tiers if tier != handling]]
    return task


def refine_tasks(
    tasks: list[TaskSpec],
    cases_by_task: dict[str, list[EvalCase]],
    *,
    handling: dict[str, str] | None = None,
) -> list[TaskSpec]:
    handling = handling or {}
    known = {task.id for task in tasks}
    for task in tasks:
        cases = list(cases_by_task.get(task.id) or [])
        if not cases:
            for key, rows in cases_by_task.items():
                if resolve_step_id(key, known) == task.id or normalize_step_id(key) == normalize_step_id(task.id):
                    cases = list(rows)
                    break
        refine_task(task, cases, handling_for(task.id, handling))
    return tasks
