"""Human-readable model names from gateway listings and catalog."""

from __future__ import annotations

import re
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
            return finalize_display_name(hit)
    return None


_GATEWAY_VENDOR_PREFIXES = frozenset(
    {
        "openai",
        "anthropic",
        "google",
        "meta",
        "mistral",
        "deepseek",
        "qwen",
        "cloudflare",
        "microsoft",
        "cohere",
        "nvidia",
        "amazon",
        "xai",
        "perplexity",
    }
)


_RELEASE_DATE = re.compile(
    r"(?<![\w.])(?:"
    r"20\d{2}[- ](?:0[1-9]|1[0-2])[- ](?:0[1-9]|[12]\d|3[01])"  # 2024-07-18
    r"|20\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"  # 20250514
    r"|(?:0[1-9]|1[0-2])[- ]20\d{2}"  # 09-2025
    r"|(?:0[1-9]|1[0-2])[- ](?:0[1-9]|[12]\d|3[01])(?=$|\s*\))"  # 05-06 at the end
    r"|2[3-7](?:0[1-9]|1[0-2])"  # 2507
    r"|(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"  # 0528
    r")(?![\w.])"
)


def _strip_release_dates(text: str) -> str:
    text = _RELEASE_DATE.sub("", text)
    text = re.sub(r"\bPreview\s*(?=\)|$)", "Preview", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+\)", ")", text)
    return re.sub(r"\s{2,}", " ", text).strip(" -")


def finalize_display_name(name: str) -> str:
    """Plain name for UI: dedupe vendor prefixes, dates, and known token casing."""
    text = str(name or "").strip()
    if not text:
        return text
    if ":" in text and not text.startswith("http"):
        vendor, rest = text.split(":", 1)
        v = vendor.strip()
        r = rest.strip()
        if v and (
            r.lower().startswith(v.lower())
            or v.lower() in _GATEWAY_VENDOR_PREFIXES
        ):
            text = r
    text = _strip_release_dates(text)
    text = re.sub(r"\b[Aa](\d+)[Bb]\b", r"A\1B", text)
    text = re.sub(r"\bIt\b(?=$|\s*\()", "IT", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    text = re.sub(r"\bGpt\b", "GPT", text)
    text = re.sub(r"\bGpt-", "GPT-", text, flags=re.IGNORECASE)
    text = re.sub(r"\bgpt(\d)", r"GPT\1", text, flags=re.IGNORECASE)
    text = re.sub(r"\bGPT\s+(\d+(?:\.\d+)?)\b", r"GPT-\1", text)
    text = re.sub(r"\bGPT[- ](\d+(?:\.\d+)?)[- ](\d)\b", r"GPT-\1.\2", text)
    text = re.sub(r"\bGPT[- ](\d+o)\b", r"GPT-\1", text)
    text = re.sub(r"\b(GPT-\d+o) Mini\b", r"\1 mini", text)
    text = re.sub(r"\b(Claude(?: [A-Z][a-z]+)?) (\d) (\d)\b", r"\1 \2.\3", text)
    text = re.sub(r"\bAi\b", "AI", text)
    text = re.sub(r"\bLlm\b", "LLM", text)
    text = re.sub(r"\bO(\d[\w.-]*)", r"o\1", text)
    return text.strip(" -")


def plain_suggestion_reason(reason: str) -> str:
    raw = str(reason or "").strip()
    if not raw:
        return raw
    from model_selector.report.render import plain_model_name

    if ":" in raw:
        head, tail = raw.split(":", 1)
        return f"{plain_model_name(head.strip())}: {tail.strip()}"
    return plain_model_name(raw)


def prettify_model_slug(model: str) -> str:
    from model_selector.report.render import prettify_model_slug as _render_prettify

    return finalize_display_name(_render_prettify(model))