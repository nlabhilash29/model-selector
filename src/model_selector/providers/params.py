"""Retry a provider call after dropping parameters the model rejected."""

from __future__ import annotations

from typing import Any, Callable

# Optional request fields. A 400 or 422 often means the model does not take one of these.
OPTIONAL_PARAMS = (
    "response_format",
    "temperature",
    "max_tokens",
    "reasoning",
    "reasoning_effort",
    "provider",
    "usage",
)


def looks_like_unsupported_param(exc: BaseException | str) -> bool:
    text = str(exc).lower()
    if "took longer than" in text:  # "400 seconds" is not an HTTP 400.
        return False
    return "422" in text or "400" in text or "unsupported" in text or "not support" in text


def named_unsupported_params(exc: BaseException | str, body: dict[str, Any]) -> list[str]:
    text = str(exc).lower()
    return [
        name
        for name in OPTIONAL_PARAMS
        if name in body and (name in text or name.replace("_", " ") in text)
    ]


def without_params(body: dict[str, Any], names: list[str]) -> dict[str, Any]:
    cleaned = dict(body)
    for name in names:
        cleaned.pop(name, None)
    return cleaned


def call_with_param_fallback(
    send: Callable[[dict[str, Any]], Any],
    body: dict[str, Any],
) -> Any:
    """Send once, then retry without optional parameters the provider rejected."""
    try:
        return send(body)
    except Exception as exc:
        if not looks_like_unsupported_param(exc):
            raise
        named = named_unsupported_params(exc, body)
        # One retry only. Drop the named optional parameters, or every optional one.
        drop = named or [name for name in OPTIONAL_PARAMS if name in body]
        if not drop:
            raise
        return send(without_params(body, drop))
