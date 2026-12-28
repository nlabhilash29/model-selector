"""Human-readable model names from gateway listings and catalog."""

from __future__ import annotations

from typing import Any


def gateway_model_display_names(provider: str) -> dict[str, str]:
    key = str(provider or "").strip().lower()
    if not key:
        return {}
    names: dict[str, str] = {}
    try:
        from model_selector import gateway_lists

        if key in {"openrouter", "litellm", "router", "auto"}:
            rows = gateway_lists.openrouter_chat_rows() or []
            for row in rows:
                ident = str(row.get("id") or "")
                label = str(row.get("name") or "").strip()
                if ident and label:
                    names[ident] = label
        elif key in {"openrouter-decisions", "decisions"}:
            rows = gateway_lists.openrouter_decision_rows() or []
            for row in rows:
                ident = str(row.get("id") or "")
                label = str(row.get("name") or "").strip()
                if ident:
                    names[ident] = label or prettify_model_slug(ident)
    except Exception:  # nosec B110
        return {}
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


def prettify_model_slug(model: str) -> str:
    from model_selector.report.render import prettify_model_slug as _render_prettify

    return _render_prettify(model)