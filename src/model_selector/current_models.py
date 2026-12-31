"""The models the person's code uses now: which can be compared, and which are retired."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Only models that are surely gone, with the newer version to compare instead.
# Anthropic retired both on 15 June 2026.
_SONNET_4 = ("Claude Sonnet 4", "anthropic/claude-sonnet-4.6", "claude-sonnet-4-6")
_OPUS_4 = ("Claude Opus 4", "anthropic/claude-opus-4.6", "claude-opus-4-6")
RETIRED = {
    "claude-sonnet-4": _SONNET_4,
    "claude-sonnet-4-0": _SONNET_4,
    "claude-sonnet-4-20250514": _SONNET_4,
    "claude-opus-4": _OPUS_4,
    "claude-opus-4-0": _OPUS_4,
    "claude-opus-4-20250514": _OPUS_4,
}
KEYS = {
    "openai": ("OpenAI", "OPENAI_API_KEY"),
    "anthropic": ("Anthropic", "ANTHROPIC_API_KEY"),
    "groq": ("Groq", "GROQ_API_KEY"),
    "openrouter": ("OpenRouter", "OPENROUTER_API_KEY"),
}


_OTHER_CLOUDS = {"vertex_ai", "bedrock", "azure"}


def _bare(model: Any) -> str:
    """The name without the "openrouter/" that litellm puts in front."""
    text = str(model or "").strip()
    return text[len("openrouter/") :] if text.lower().startswith("openrouter/") and text.count("/") > 1 else text


def is_retired(model: Any) -> bool:
    return _retired(model) is not None


def newer_version(model: Any) -> str:
    found = _retired(model)
    return found[1] if found else ""


def _retired(model: Any) -> tuple[str, str, str] | None:
    head, _, name = _bare(model).lower().rpartition("/")
    return RETIRED.get(name) if head in {"", "anthropic"} else None


def same_model(left: Any, right: Any) -> bool:
    """One model under two names, such as "claude-sonnet-4-5-20250929" and "anthropic/claude-sonnet-4.5"."""

    def key(value: Any) -> str:
        name = str(value or "").split("/")[-1].strip().lower().replace(".", "-")
        return re.sub(r"-20\d{6}$", "", name) if name.startswith("claude-") else name

    return bool(left) and key(left) == key(right)


def vendor_of(model: Any) -> str:
    """The company that serves this model itself, or "" when it is not known."""
    head, _, name = _bare(model).lower().rpartition("/")
    if head and head not in _OTHER_CLOUDS:
        return head if head in {"openai", "anthropic", "groq"} else ""
    if name.startswith("claude-"):
        return "anthropic"
    return "openai" if name.startswith(("gpt-", "chatgpt-", "o1", "o3", "o4")) and not name.startswith("gpt-oss") else ""


@dataclass
class Route:
    """Where the current model, or the newer version of a retired one, can be tested."""

    model: str
    provider: str


def route_for(model: Any, reachable: set[str]) -> Route | None:
    """A connected service that offers this model, or None. A retired model is replaced by its newer version."""
    route, _sure = _find(model, reachable)
    return route


def _find(model: Any, reachable: set[str]) -> tuple[Route | None, bool]:
    """The route, and whether every list that was needed could be read."""
    from model_selector import modes

    retired = _retired(model)
    named = retired[1] if retired else _bare(model)
    vendor = vendor_of(named)
    full = f"{vendor}/{named.split('/')[-1]}" if vendor else named
    sure = True
    if "openrouter" in reachable and vendor != "groq":
        for name in dict.fromkeys((full, _openrouter_spelling(full))):
            if "/" in name and modes._model_on_openrouter(name):
                return Route(name, "openrouter"), True
        sure = _openrouter_list_read()
    if vendor and vendor in reachable:
        own = retired[2] if retired else named.split("/", 1)[-1]
        return Route(own, vendor), True
    if "litellm" in reachable:
        from model_selector.modelcheck import gateway_model_ids

        listed = gateway_model_ids("litellm")
        if listed is None:
            return None, False
        for name in (named, full, full.split("/", 1)[-1], *(retired[2:] if retired else ())):
            if name in listed:
                return Route(name, "litellm"), True
    return None, sure


def _openrouter_spelling(name: str) -> str:
    """OpenRouter writes "anthropic/claude-sonnet-4.5" for "claude-sonnet-4-5-20250929"."""
    if not name.startswith("anthropic/claude-"):
        return name
    return re.sub(r"(?<=\d)-(?=\d)", ".", re.sub(r"-(?:20\d{6}|latest)$", "", name))


def _listed_on_openrouter(model: str) -> bool:
    try:
        from model_selector.catalog.load import public_openrouter_models

        return model in public_openrouter_models()
    except Exception:  # noqa: BLE001
        return False


def _openrouter_list_read() -> bool:
    try:
        from model_selector.catalog.load import public_openrouter_models

        return bool(public_openrouter_models())
    except Exception:  # noqa: BLE001 — without the list the tool cannot say a model is missing from it
        return False


@dataclass
class Notice:
    text: str
    provider: str = ""  # The key to add. Empty when nothing is missing.


def notices(repos: list[Path], reachable: set[str]) -> list[Notice]:
    """What to say on the connections screen about the models the code uses. Reading the code is local."""
    from model_selector.report.render import plain_model_name
    from model_selector.scanners.scan import scan_repos

    try:
        sites = scan_repos([Path(repo) for repo in repos if repo and Path(repo).exists()])
    except Exception:  # noqa: BLE001 — a file that cannot be read is reported when the code is read in full
        return []
    places = {(site.repo, site.file, site.line): str(site.model) for site in sites if site.model}
    found: list[Notice] = []
    missing: dict[str, list[str]] = {}
    retired: dict[str, tuple[int, str]] = {}
    for model, count in Counter(places.values()).items():
        gone = _retired(model)
        if gone:
            retired[gone[0]] = (retired.get(gone[0], (0, ""))[0] + count, model)
            continue
        route, sure = _find(model, reachable)
        vendor = vendor_of(model) or ("openrouter" if _listed_on_openrouter(_bare(model)) else "")
        if route is None and sure and vendor and vendor not in reachable:
            name = plain_model_name(_bare(model))
            if name not in missing.setdefault(vendor, []):
                missing[vendor].append(name)
    for name, (count, model) in retired.items():
        newer = plain_model_name(_retired(model)[1])  # type: ignore[index]
        where = "1 place" if count == 1 else f"{count} places"
        calls = "that call is" if count == 1 else "those calls are"
        start = f"Your code uses {name} in {where}. It has been retired, so {calls} likely failing today."
        route, sure = _find(model, reachable)
        if route is not None:
            found.append(Notice(f"{start} I'll compare other models against its newer version, {newer}."))
        elif sure and "anthropic" not in reachable:
            found.append(
                Notice(f"{start} Please connect your Anthropic key so that I can compare its newer version, {newer}, with other models.", "anthropic")
            )
        else:
            found.append(Notice(start))
    for vendor, names in missing.items():
        label = KEYS[vendor][0]
        them = "it" if len(names) == 1 else "them"
        found.append(Notice(f"Your code uses {_listed(names)}. Please connect your {label} key so that I can compare {them} with other models.", vendor))
    return found


def _listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
