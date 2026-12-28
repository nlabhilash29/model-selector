"""In-memory cache of gateway model lists (read-only catalog lookups)."""

from __future__ import annotations

from typing import Any

_CACHE: dict[str, list[dict[str, Any]] | None] = {}
_AVAIL_NOTE_SHOWN: set[str] = set()


def openrouter_chat_rows() -> list[dict[str, Any]] | None:
    return _rows("openrouter")


def openrouter_decision_rows() -> list[dict[str, Any]] | None:
    return _rows("openrouter-decisions")


def openrouter_chat_ids() -> list[str] | None:
    rows = openrouter_chat_rows()
    if rows is None:
        return None
    return [str(row.get("id")) for row in rows if row.get("id")]


def openrouter_decision_ids() -> list[str] | None:
    rows = openrouter_decision_rows()
    if rows is None:
        return None
    return [str(row.get("id")) for row in rows if row.get("id")]


def availability_note_once(provider: str) -> str | None:
    key = str(provider or "").strip().lower() or "gateway"
    if key in _AVAIL_NOTE_SHOWN:
        return None
    _AVAIL_NOTE_SHOWN.add(key)
    from model_selector.modelcheck import _gateway_label

    return f"{_gateway_label(key)}: availability not checked (model list could not be read)."


def reset_gateway_lists_cache() -> None:
    _CACHE.clear()
    _AVAIL_NOTE_SHOWN.clear()


def _rows(provider: str) -> list[dict[str, Any]] | None:
    key = str(provider or "").strip().lower()
    if key in _CACHE:
        return _CACHE[key]
    from model_selector.callguard import call_purpose

    with call_purpose("catalog lookup"):
        try:
            if key in {"openrouter", "litellm", "router", "auto"}:
                _CACHE[key] = _fetch_openrouter_chat()
            elif key in {"openrouter-decisions", "decisions"}:
                _CACHE[key] = _fetch_openrouter_decisions()
            else:
                from model_selector.providers.registry import get_plugin

                plugin = get_plugin(key)
                listed = plugin.list_models()
                _CACHE[key] = [{"id": row.get("id"), "name": row.get("name")} for row in listed if row.get("id")]
        except Exception:  # nosec B110
            _CACHE[key] = None
    return _CACHE[key]


def _fetch_openrouter_chat() -> list[dict[str, Any]]:
    from model_selector.providers.http_util import env_key, get_json

    headers = {}
    key = env_key("OPENROUTER_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = get_json("https://openrouter.ai/api/v1/models", headers)
    return list(data.get("data") or [])


def _fetch_openrouter_decisions() -> list[dict[str, Any]]:
    from model_selector.providers.http_util import env_key, get_json

    headers = {}
    key = env_key("OPENROUTER_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = get_json("https://openrouter.ai/api/v1/models?output_modalities=decisions", headers)
    return list(data.get("data") or [])