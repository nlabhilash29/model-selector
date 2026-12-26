"""JSON-mode support detection and a plain-text fallback.

Some hosts reject `response_format: json_object` with HTTP 400. Callers retry
once without JSON mode and grade the plain-text body.
"""

from __future__ import annotations

from typing import Any


def wants_json_mode(candidate: Any) -> bool:
    return str(getattr(candidate, "output_mode", "") or "") in {"json", "strict_schema"}


def looks_like_json_mode_failure(exc: BaseException | str) -> bool:
    text = str(exc).lower()
    if "400" not in text and "json" not in text and "response_format" not in text:
        return False
    markers = (
        "400",
        "response_format",
        "json_object",
        "json mode",
        "json_mode",
        "not support",
        "unsupported",
    )
    return any(marker in text for marker in markers)


def without_json_mode(body: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(body)
    cleaned.pop("response_format", None)
    return cleaned
