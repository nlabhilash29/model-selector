"""Generic extraction parsing: unwrap nested wrappers and match fields by path suffix."""

from __future__ import annotations

import re
from typing import Any

_SCALAR_KEYS = ("name", "full_name", "value", "label", "title", "text")


def unwrap_extraction_root(payload: Any) -> Any:
    """Descend single-key dict wrappers and single-element lists until content fans out."""
    current = payload
    while True:
        if isinstance(current, list):
            if len(current) == 1:
                current = current[0]
                continue
            if current and all(isinstance(item, dict) for item in current):
                current = current[0]
                continue
            break
        if isinstance(current, dict) and len(current) == 1:
            only_val = next(iter(current.values()))
            if isinstance(only_val, dict) and not _is_scalar_leaf_dict(only_val):
                current = only_val
                continue
            if isinstance(only_val, list):
                current = only_val
                continue
        break
    return current


def flatten_extraction_tree(payload: Any) -> dict[str, Any]:
    """Map dotted paths to scalar leaves; collapse {name: ...} onto the parent path."""
    root = unwrap_extraction_root(payload)
    flat: dict[str, Any] = {}

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            scalar = _scalar_from_object(value)
            if scalar is not None and prefix:
                flat[prefix] = scalar
            for key, child in value.items():
                path = f"{prefix}.{key}" if prefix else str(key)
                if isinstance(child, (dict, list)):
                    walk(path, child)
                else:
                    flat[path] = child
            return
        if isinstance(value, list):
            if len(value) == 1:
                walk(prefix, value[0])
            return
        if prefix:
            flat[prefix] = value

    if isinstance(root, dict):
        for key, val in root.items():
            walk(str(key), val)
    elif root is not None and root != "":
        flat["value"] = root

    for path, val in list(flat.items()):
        if "." in path:
            parent, leaf = path.rsplit(".", 1)
            if leaf in _SCALAR_KEYS and parent:
                flat.setdefault(parent, val)
    return flat


def flatten_expected_fields(expected: dict[str, Any]) -> dict[str, Any]:
    return flatten_extraction_tree(expected)


def pick_field_by_suffix(flat: dict[str, Any], key: str) -> Any:
    if not flat:
        return None
    want = _path_parts(key)
    if not want:
        return None
    dotted = ".".join(want)
    if dotted in flat:
        return flat[dotted]
    underscore = dotted.replace(".", "_")
    if underscore in flat:
        return flat[underscore]
    best: tuple[int, str] | None = None
    for path, val in flat.items():
        parts = _path_parts(path)
        if len(parts) >= len(want) and parts[-len(want) :] == want:
            rank = len(parts)
            if best is None or rank < best[0]:
                best = (rank, path)
    if best:
        return flat[best[1]]
    if len(want) == 1:
        leaf = want[0]
        for path, val in flat.items():
            if _path_parts(path)[-1:] == want:
                return val
    return None


def values_match(predicted: Any, expected: Any) -> bool:
    pred = _coerce_scalar(predicted)
    exp = _coerce_scalar(expected)
    if pred is None and exp is None:
        return True
    if pred is None or exp is None:
        return False
    return _norm(pred) == _norm(exp) or _same_short_phrase(pred, exp)


def _same_short_phrase(predicted: Any, expected: Any) -> bool:
    """"request_access" and "access request" say the same thing; so do "team's projects" and "team projects".

    Only short phrases of words. Numbers, dates and identifiers must still match exactly.
    """
    if not (isinstance(predicted, str) and isinstance(expected, str)):
        return False
    left, right = _phrase_words(predicted), _phrase_words(expected)
    return left is not None and left == right


def _phrase_words(value: str) -> list[str] | None:
    text = re.sub(r"['\u2019]s\b", "", value.lower()).replace("_", " ")
    words = text.strip().rstrip(".").split()
    if not 2 <= len(words) <= 6 or not all(word.isalpha() for word in words):
        return None
    return sorted(words)


def field_f1_matched(projected: dict[str, Any], expected: dict[str, Any]) -> dict[str, float]:
    keys = set(expected)
    if not keys:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    tp = fp = fn = 0
    for key in keys:
        pv = projected.get(key)
        ev = expected.get(key)
        if values_match(pv, ev):
            if ev is not None and _coerce_scalar(ev) is not None:
                tp += 1
        elif _coerce_scalar(pv) is not None:
            fp += 1
            if _coerce_scalar(ev) is not None:
                fn += 1
        elif _coerce_scalar(ev) is not None:
            fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def extraction_unexpected_shape(flat_predicted: dict[str, Any], expected: dict[str, Any], projected: dict[str, Any]) -> bool:
    """True when the model returned structured data but no expected field could be read."""
    if not flat_predicted:
        return False
    if not expected:
        return False
    for key in expected:
        if values_match(projected.get(key), expected.get(key)):
            return False
        if pick_field_by_suffix(flat_predicted, key) is not None:
            return False
    return True


def _path_parts(key: str) -> list[str]:
    text = str(key or "").strip()
    if not text:
        return []
    return [part for part in text.replace("_", ".").split(".") if part]


def _is_scalar_leaf_dict(value: dict[str, Any]) -> bool:
    if not value:
        return False
    return all(not isinstance(v, (dict, list)) for v in value.values())


def _scalar_from_object(value: dict[str, Any]) -> str | None:
    for name in _SCALAR_KEYS:
        raw = value.get(name)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    strings = [v for v in value.values() if isinstance(v, str) and v.strip()]
    if len(strings) == 1 and len(value) <= 2:
        return strings[0].strip()
    return None


def _coerce_scalar(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, dict):
        return _scalar_from_object(value)
    return None


def _norm(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()