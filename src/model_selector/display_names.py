"""Human-readable model names from gateway listings and catalog."""

from __future__ import annotations

from typing import Any

_CACHE: dict[str, dict[str, str]] = {}


def gateway_model_display_names(provider: str) -> dict[str, str]:
    key = str(provider or "").strip().lower()
    if not key:
        return {}
    if key in _CACHE:
        return _CACHE[key]
    names: dict[str, str] = {}
    try:
        from model_selector.modelcheck import gateway_model_ids

        if key in {"openrouter", "litellm", "router", "auto"}:
            rows = _openrouter_rows()
            for row in rows:
                ident = str(row.get("id") or "")
                label = str(row.get("name") or "").strip()
                if ident and label:
                    names[ident] = label
        elif key in {"openrouter-decisions", "decisions"}:
            ids = gateway_model_ids("openrouter-decisions") or []
            for ident in ids:
                names[ident] = _prettify_slug(ident)
    except Exception:  # nosec B110
        names = {}
    _CACHE[key] = names
    return names


def display_name_for_model(model: str, provider: str | None = None, *, tier: Any = None) -> str | None:
    text = str(model or "").strip()
    if not text:
        return None
    from model_selector.providers.model_ids import native_model_id

    mapped = native_model_id(text, provider or "openrouter")
    for prov in (provider, "openrouter", "openrouter-decisions"):
        if not prov:
            continue
        hit = gateway_model_display_names(str(prov)).get(mapped) or gateway_model_display_names(str(prov)).get(text)
        if hit:
            return hit
    return None


def _openrouter_rows() -> list[dict[str, Any]]:
    from model_selector.providers.http_util import env_key, get_json

    headers = {}
    key = env_key("OPENROUTER_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = get_json("https://openrouter.ai/api/v1/models", headers)
    return list(data.get("data") or [])


def _prettify_slug(model: str) -> str:
    from model_selector.report.render import plain_model_name_fallback

    return plain_model_name_fallback(model)