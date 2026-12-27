"""Load the curated catalog and optionally overlay live gateway prices."""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

CATALOG_PATH = Path(__file__).with_name("models.yaml")


def load_catalog(path: Path | None = None, *, live: bool = True) -> dict[str, Any]:
    catalog_path = Path(path) if path else CATALOG_PATH
    with catalog_path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    data = deepcopy(data)
    data["_path"] = str(catalog_path)
    data["live_overlay"] = {"attempted": False, "updated": 0, "source": None, "error": None}
    data.setdefault("warnings", [])
    if live:
        from model_selector.callguard import approved_gates

        if not ({"plan", "watch"} & approved_gates()):
            data["live_overlay"] = {
                "attempted": False,
                "updated": 0,
                "source": None,
                "error": "Live catalog lookup was not approved.",
            }
            data.setdefault("warnings", []).append(
                "Live price and model-list lookup skipped until the run plan is approved."
            )
        else:
            overlay_live_pricing(data)
            refresh_from_providers(data)
    _merge_config_models(data)
    return data


def _merge_config_models(catalog: dict[str, Any]) -> None:
    """Add models declared in model-selector.yaml. Prices on those rows are user priors."""
    try:
        from model_selector.config import find_config, load_yaml

        path = find_config()
        if not path:
            return
        overlay = load_yaml(path)
    except Exception:
        return
    models = list(catalog.get("models") or [])
    seen = {str(row.get("model")) for row in models}
    for item in overlay.get("models") or []:
        if not isinstance(item, dict) or not item.get("model"):
            continue
        if not str(item.get("provider") or "").strip():
            raise RuntimeError(
                f"Config model {item.get('model')} has no gateway. "
                "Set provider on that model in model-selector.yaml, for example provider: openrouter."
            )
        row = dict(item)
        row.setdefault("id", str(row.get("model")))
        row.setdefault("class", row.get("tier") or "small")
        row["price_source"] = "config"
        if str(row.get("model")) not in seen:
            models.append(row)
            seen.add(str(row.get("model")))
    catalog["models"] = models


def overlay_live_pricing(catalog: dict[str, Any]) -> None:
    """Best-effort price/availability overlay. Failures leave priors in place."""
    info = catalog["live_overlay"]
    info["attempted"] = True
    try:
        prices = _fetch_openrouter_models()
        source = "openrouter-models"
    except Exception as exc:  # noqa: BLE001 — catalog stays usable offline
        info["error"] = str(exc)
        return
    if not prices:
        info["error"] = "gateway returned no models"
        return
    updated = 0
    warnings = list(catalog.get("warnings") or [])
    for model in catalog.get("models") or []:
        ids = _model_ids(model)
        live = next((prices[i] for i in ids if i in prices), None)
        provider = model.get("provider") or ""
        # Direct-host models are checked against that host's list, not OpenRouter.
        if provider in {"groq", "anthropic", "openai-compatible", "openai", "gemini", "code"}:
            if live:
                model["available"] = True
            continue
        if not live:
            if model.get("class") != "code":
                model["available"] = False
                warnings.append(f"catalog model {model.get('model')} is not on the OpenRouter list")
            continue
        model["available"] = True
        if live.get("prompt") is not None:
            model["live_input_cost_per_mtok"] = live["prompt"] * 1_000_000
        if live.get("completion") is not None:
            model["live_output_cost_per_mtok"] = live["completion"] * 1_000_000
        model["price_source"] = "gateway"
        if live.get("context_length"):
            model["context_window"] = live["context_length"]
        updated += 1
    info["updated"] = updated
    info["source"] = source
    catalog["warnings"] = warnings


def refresh_from_providers(catalog: dict[str, Any]) -> None:
    """Mark catalog rows from each configured host's model list. Failures are warnings."""
    try:
        from model_selector.providers.registry import discover_models
    except Exception:
        return
    try:
        live_rows = discover_models()
    except Exception as exc:  # noqa: BLE001
        catalog.setdefault("warnings", []).append(f"provider model list failed: {exc}")
        return
    by_provider: dict[str, set[str]] = {}
    for row in live_rows:
        if row.get("error") or not row.get("id"):
            if row.get("error"):
                catalog.setdefault("warnings", []).append(
                    f"{row.get('provider')}: {row.get('error')}"
                )
            continue
        by_provider.setdefault(str(row.get("provider")), set()).add(str(row.get("id")))
    if not by_provider:
        return
    warnings = list(catalog.get("warnings") or [])
    for model in catalog.get("models") or []:
        provider = str(model.get("provider") or "")
        listed = by_provider.get(provider)
        if listed is None:
            continue
        ids = _model_ids(model)
        short = {i.split("/")[-1] for i in ids}
        listed_short = {i.split("/")[-1] for i in listed}
        if any(i in listed for i in ids) or (short & listed_short):
            model["available"] = True
        elif model.get("class") != "code":
            model["available"] = False
            warnings.append(
                f"catalog model {model.get('model')} was not listed by {provider}; treating as retired or unknown"
            )
    catalog["warnings"] = warnings
    catalog["live_overlay"]["providers_refreshed"] = sorted(by_provider)


def warn_unknown_models(catalog: dict[str, Any], model_ids: list[str]) -> list[str]:
    known = set()
    for model in catalog.get("models") or []:
        known.update(_model_ids(model))
        known.add(str(model.get("id") or ""))
    warnings = []
    for mid in model_ids:
        if not mid or mid in known or str(mid).startswith("mock-") or mid in {"code", "mock-code"}:
            continue
        warnings.append(f"unknown or retired model {mid} is not in the catalog")
    return warnings


def _model_ids(model: dict[str, Any]) -> list[str]:
    ids = [str(model.get("model") or "")]
    for alias in model.get("aliases") or []:
        ids.append(str(alias))
    return [i for i in ids if i]


_OPENROUTER_CACHE: dict[str, dict[str, Any]] | None = None


def public_openrouter_models() -> dict[str, dict[str, Any]]:
    """Read the public OpenRouter model list. No key is required."""
    global _OPENROUTER_CACHE
    if _OPENROUTER_CACHE is not None:
        return _OPENROUTER_CACHE
    url = "https://openrouter.ai/api/v1/models"
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "openrouter.ai":
        raise RuntimeError("The OpenRouter model list URL is not allowed.")
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=8.0) as response:  # nosec B310
        payload = json.loads(response.read().decode("utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for row in payload.get("data") or []:
        mid = row.get("id")
        if not mid:
            continue
        pricing = row.get("pricing") or {}
        architecture = row.get("architecture") or {}
        try:
            prompt = float(pricing.get("prompt")) if pricing.get("prompt") is not None else None
            completion = float(pricing.get("completion")) if pricing.get("completion") is not None else None
        except (TypeError, ValueError):
            prompt = completion = None
        context = row.get("context_length") or row.get("context_window")
        try:
            context_n = int(context) if context is not None else None
        except (TypeError, ValueError):
            context_n = None
        modality = str(architecture.get("modality") or architecture.get("output_modalities") or "text")
        out[str(mid)] = {
            "prompt": prompt,
            "completion": completion,
            "context_length": context_n,
            "modality": modality,
            "name": row.get("name") or mid,
        }
    _OPENROUTER_CACHE = out
    return out


def plain_model_id(model_id: str) -> bool:
    """True for a stable chat model id, not a variant or a moving alias."""
    text = str(model_id or "")
    lowered = text.lower()
    if text.startswith("~") or lowered.endswith("-latest"):
        return False
    if any(lowered.endswith(suffix) for suffix in (":batch", ":free", ":beta", ":extended", ":tee")):
        return False
    if ":" in text.split("/")[-1]:
        return False
    return True


def openrouter_chat_models() -> list[dict[str, Any]]:
    """Text chat models from the public list, with prices."""
    rows = []
    for model_id, row in public_openrouter_models().items():
        modality = str(row.get("modality") or "text").lower()
        if "text" not in modality and modality not in {"", "text"}:
            continue
        lowered = model_id.lower()
        if not plain_model_id(model_id) or any(token in lowered for token in ("embed", "whisper", "tts", "image", "dall-e", "lyria", "music", "audio")):
            continue
        if "text" not in modality and modality not in {"", "text"}:
            continue
        if row.get("context_length") and int(row["context_length"]) < 8000:
            continue
        rows.append({"id": model_id, **row})
    return rows


def openrouter_price(model: str) -> dict[str, Any] | None:
    listed = public_openrouter_models()
    if model in listed:
        return listed[model]
    short = model.split("/")[-1]
    for model_id, row in listed.items():
        if model_id.split("/")[-1] == short:
            return row
    return None


def _fetch_openrouter_models() -> dict[str, dict[str, float]]:
    # Public model list; a key is optional. Short timeout so suggest stays snappy.
    return public_openrouter_models()


def models_by_class(catalog: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for model in catalog.get("models") or []:
        if model.get("available") is False:
            continue
        grouped.setdefault(model.get("class") or "small", []).append(model)
    return grouped
