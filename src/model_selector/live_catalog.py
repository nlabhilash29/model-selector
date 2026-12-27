"""Live catalog view for candidate suggestion: models, prices, and context sizes."""

from __future__ import annotations

from typing import Any

from model_selector.catalog.load import load_catalog
from model_selector.suggest import _offline_catalog

# Priors used only when a catalog row has no context size yet.
_DEFAULT_CONTEXT = {
    "code": 0,
    "decision": 8192,
    "small": 128000,
    "mid": 128000,
    "frontier": 200000,
}


def build_live_catalog(*, offline: bool = False, live: bool = True) -> dict[str, Any]:
    """Return catalog rows with prices and context sizes. Offline stays local."""
    if offline:
        catalog = _offline_catalog()
    else:
        catalog = load_catalog(live=live)
        catalog = _merge_discovered(catalog)
    models = []
    for row in catalog.get("models") or []:
        item = dict(row)
        if not item.get("context_window"):
            item["context_window"] = _DEFAULT_CONTEXT.get(str(item.get("class") or "small"), 32000)
        item.setdefault("price_source", "catalog-prior")
        models.append(item)
    catalog = dict(catalog)
    catalog["models"] = models
    return catalog


_KNOWN_FAMILIES = (
    "openai",
    "anthropic",
    "google",
    "gemini",
    "meta",
    "qwen",
    "mistral",
    "deepseek",
    "x-ai",
    "amazon",
)


def short_catalog(catalog: dict[str, Any], *, limit: int = 30) -> list[dict[str, Any]]:
    """Keep a short priced chat list. The prompt never gets the full live list."""
    rows = []
    for row in catalog.get("models") or []:
        if row.get("available") is False:
            continue
        model = str(row.get("model") or row.get("id") or "")
        if not model or model == "code" or str(row.get("provider") or "") == "code":
            continue
        from model_selector.catalog.load import plain_model_id

        if not plain_model_id(model):
            continue
        price_in = row.get("live_input_cost_per_mtok", row.get("input_cost_per_mtok"))
        price_out = row.get("live_output_cost_per_mtok", row.get("output_cost_per_mtok"))
        if price_in is None and price_out is None and row.get("prior_cost_per_request") is None:
            continue
        if price_out is not None and float(price_out) > 75:
            continue
        family = model.split("/", 1)[0].lower()
        rows.append(
            {
                "id": model,
                "price": price_out if price_out is not None else row.get("prior_cost_per_request"),
                "context": row.get("context_window") or 0,
                "_known": family in _KNOWN_FAMILIES or any(name in model.lower() for name in _KNOWN_FAMILIES),
                "_price": float(price_out or price_in or row.get("prior_cost_per_request") or 0.0),
            }
        )
    from model_selector.discover import classify_model

    rows.sort(key=lambda item: (not item["_known"], item["_price"]))
    chosen = []
    for tier in ("small", "mid", "frontier", "decision"):
        tier_rows = [row for row in rows if classify_model(row["id"]) == tier]
        chosen.extend(tier_rows[:8])
    for row in rows:
        if len(chosen) >= min(limit, 30):
            break
        if row not in chosen:
            chosen.append(row)
    return [{"id": row["id"], "price": row["price"], "context": row["context"]} for row in chosen[: min(limit, 30)]]


def catalog_brief(catalog: dict[str, Any]) -> list[dict[str, Any]]:
    """Compact rows the reasoning model can read. No secrets."""
    brief = []
    for row in catalog.get("models") or []:
        if row.get("available") is False:
            continue
        brief.append(
            {
                "id": row.get("id"),
                "model": row.get("model"),
                "provider": row.get("provider"),
                "class": row.get("class"),
                "family": row.get("family"),
                "context_window": row.get("context_window"),
                "input_cost_per_mtok": row.get("live_input_cost_per_mtok", row.get("input_cost_per_mtok")),
                "output_cost_per_mtok": row.get("live_output_cost_per_mtok", row.get("output_cost_per_mtok")),
                "prior_cost_per_request": row.get("prior_cost_per_request"),
                "prior_latency_ms": row.get("prior_latency_ms"),
                "supports_decisions": bool(row.get("supports_decisions")),
            }
        )
    return brief


def find_catalog_model(catalog: dict[str, Any], model: str, provider: str | None = None) -> dict[str, Any] | None:
    model = str(model or "")
    provider = str(provider or "")
    for row in catalog.get("models") or []:
        ids = {str(row.get("model") or ""), str(row.get("id") or "")}
        ids.update(str(a) for a in row.get("aliases") or [])
        if model not in ids:
            continue
        if provider and str(row.get("provider") or "") not in {provider, ""}:
            continue
        return row
    for row in catalog.get("models") or []:
        ids = {str(row.get("model") or ""), str(row.get("id") or "")}
        if model in ids:
            return row
    return None


def _merge_discovered(catalog: dict[str, Any]) -> dict[str, Any]:
    try:
        from model_selector.discover import classify_model
        from model_selector.providers.registry import discover_models

        from model_selector.callguard import approved_gates, call_purpose

        if not ({"plan", "watch"} & approved_gates()):
            return catalog
        with call_purpose("catalog lookup"):
            live = discover_models()
    except Exception:
        return catalog
    known = {str(m.get("model")) for m in catalog.get("models") or []}
    models = list(catalog.get("models") or [])
    for row in live:
        model_id = row.get("id")
        if not model_id or model_id in known or row.get("error"):
            continue
        klass = classify_model(str(model_id))
        models.append(
            {
                "id": f"{row.get('provider')}-{model_id}",
                "class": klass,
                "model": model_id,
                "provider": row.get("provider"),
                "family": row.get("provider") or "unknown",
                "supports_decisions": klass == "decision",
                "context_window": row.get("context_window") or row.get("context_length"),
                "notes": "Discovered from a configured provider.",
            }
        )
        known.add(model_id)
    catalog = dict(catalog)
    catalog["models"] = models
    return catalog
