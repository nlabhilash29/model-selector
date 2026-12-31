"""Send the request the person's own code sends, in the shape each service takes.

Unlike the tool's own requests, a setting of the code is never dropped when a service refuses it.
The pull request would send it, so the model is reported as failed, with the name of the setting.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from model_selector.code_request import LIMITS, limit_of
from model_selector.models import Candidate

REFUSED = "setting refused: "
Clean = Callable[[Any], Any]
_ANTHROPIC = {"temperature", "top_p", "top_k", "thinking", "max_tokens", "stop_sequences"}
_GEMINI = {
    "temperature": "temperature",
    "top_p": "topP",
    "top_k": "topK",
    "seed": "seed",
    "presence_penalty": "presencePenalty",
    "frequency_penalty": "frequencyPenalty",
}
_BEDROCK = {"temperature": "temperature", "top_p": "topP"}


def refused(names: list[str]) -> RuntimeError:
    return RuntimeError(REFUSED + ", ".join(names))


def refused_settings(error: Any) -> str:
    """The settings named by a refusal, or "" for any other error."""
    text = str(error or "")
    return text[len(REFUSED) :] if text.startswith(REFUSED) else ""


def _settings(candidate: Candidate) -> tuple[dict[str, Any], set[str]]:
    """The code's settings, and the ones the tool adds itself, which may be dropped again."""
    sent = candidate.sent_as or {}
    settings = dict(sent["settings"])
    added = set()
    if "temperature" not in settings and sent.get("own_temperature") and candidate.temperature is not None:
        settings["temperature"] = candidate.temperature
        added.add("temperature")
    return settings, added


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def chat_body(candidate: Candidate, clean: Clean, *, host: str) -> tuple[dict[str, Any], set[str]]:
    """The body for services that take OpenAI's request, and which of its settings the tool added."""
    sent = candidate.sent_as or {}
    settings, added = _settings(candidate)
    if sent["api"] == "messages":  # Written for Anthropic's library, so some names differ.
        if "stop_sequences" in settings:
            settings["stop"] = settings.pop("stop_sequences")
        if host == "openai" and "max_tokens" in settings:
            settings["max_completion_tokens"] = settings.pop("max_tokens")
        thinking = settings.get("thinking")
        if host == "openrouter" and isinstance(thinking, dict):
            settings.pop("thinking")
            budget = thinking.get("budget_tokens")
            settings["reasoning"] = {"max_tokens": budget} if budget else {"enabled": thinking.get("type") != "disabled"}
    if limit_of(settings) is None and candidate.max_tokens is not None:
        settings["max_tokens"] = candidate.max_tokens  # Only a ceiling on cost. The code sets none.
        added.add("max_tokens")
    messages = [{"role": row["role"], "content": clean(row["content"])} for row in sent["messages"]]
    return {"model": candidate.model, "messages": messages, **settings}, added


def _split_system(candidate: Candidate, clean: Clean) -> tuple[str, list[dict[str, Any]]]:
    rows = (candidate.sent_as or {})["messages"]
    system = "\n\n".join(clean(row["content"]) for row in rows if row["role"] in {"system", "developer"})
    return system, [{"role": row["role"], "content": clean(row["content"])} for row in rows if row["role"] in {"user", "assistant"}]


def _only(settings: dict[str, Any], accepted: set[str], candidate: Candidate) -> dict[str, Any]:
    """Refuse settings the service has no place for.

    The model the code uses today is the exception: the code runs with it, so whatever the
    person's library does with such a setting already works.
    """
    plain_text = settings.get("response_format") == {"type": "text"}  # What every service sends anyway.
    extra = [name for name in settings if name not in accepted and not (plain_text and name == "response_format")]
    if extra and not (candidate.sent_as or {}).get("current"):
        raise refused(extra)
    return {name: value for name, value in settings.items() if name in accepted}


def messages_body(candidate: Candidate, clean: Clean, model: str) -> tuple[dict[str, Any], set[str]]:
    """The body for Anthropic's own service."""
    settings, added = _settings(candidate)
    limit = limit_of(settings)
    for name in LIMITS:
        settings.pop(name, None)
    if "stop" in settings:
        settings["stop_sequences"] = _as_list(settings.pop("stop"))
    settings = _only(settings, _ANTHROPIC, candidate)
    system, rows = _split_system(candidate, clean)
    body = {"model": model, "max_tokens": limit or candidate.max_tokens or 512, "messages": rows, **settings}
    if system:
        body["system"] = system
    return body, added


def gemini_body(candidate: Candidate, clean: Clean) -> dict[str, Any]:
    settings, _added = _settings(candidate)
    limit = limit_of(settings)
    form = settings.pop("response_format", None)
    stop = settings.pop("stop", None) or settings.pop("stop_sequences", None)
    for name in (*LIMITS, "stop_sequences"):
        settings.pop(name, None)
    kind = str((form or {}).get("type") or "") if isinstance(form, dict) else ""
    if kind == "json_schema":
        settings["response_format"] = form  # Gemini writes layouts differently, so this is not guessed at.
    config: dict[str, Any] = {_GEMINI[name]: value for name, value in _only(settings, set(_GEMINI), candidate).items()}
    if kind.startswith("json"):
        config["responseMimeType"] = "application/json"
    if limit:
        config["maxOutputTokens"] = limit
    if stop:
        config["stopSequences"] = _as_list(stop)
    system, rows = _split_system(candidate, clean)
    body: dict[str, Any] = {
        "contents": [{"role": "model" if row["role"] == "assistant" else "user", "parts": [{"text": row["content"]}]} for row in rows]
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if config:
        body["generationConfig"] = config
    return body


def bedrock_body(candidate: Candidate, clean: Clean) -> dict[str, Any]:
    settings, _added = _settings(candidate)
    limit = limit_of(settings)
    stop = settings.pop("stop", None) or settings.pop("stop_sequences", None)
    for name in (*LIMITS, "stop_sequences"):
        settings.pop(name, None)
    config: dict[str, Any] = {_BEDROCK[name]: value for name, value in _only(settings, set(_BEDROCK), candidate).items()}
    config["maxTokens"] = limit or candidate.max_tokens or 512
    if stop:
        config["stopSequences"] = _as_list(stop)
    system, rows = _split_system(candidate, clean)
    body: dict[str, Any] = {"messages": [{"role": row["role"], "content": [{"text": row["content"]}]} for row in rows], "inferenceConfig": config}
    if system:
        body["system"] = [{"text": system}]
    return body


def send(post: Callable[[dict[str, Any]], Any], body: dict[str, Any], added: set[str], candidate: Candidate) -> Any:
    """Send the body. Only what the tool added itself is dropped if the service refuses the request."""
    from model_selector.providers.http_util import name_settings

    code_settings = (candidate.sent_as or {})["settings"]
    mine = [name for name in body if name not in {"model", "messages", "system", "usage", "provider"} and name not in added]
    with name_settings([*mine, *added]):
        try:
            data = post(body)
        except Exception as exc:  # noqa: BLE001 — sorted into a refusal or a plain failure
            if not _is_refusal(exc):
                raise
            named = _named(exc, mine)
            extras = [name for name in added if name in body]
            if named or not extras:
                raise (refused(_code_names(named, code_settings)) if named else exc) from None
            try:
                data = post({name: value for name, value in body.items() if name not in added})
            except Exception as again:  # noqa: BLE001
                named = _named(again, mine) if _is_refusal(again) else []
                raise (refused(_code_names(named, code_settings)) if named else again) from None
    problem = data.get("error") if isinstance(data, dict) else None
    if problem and not data.get("choices"):
        code = problem.get("code") if isinstance(problem, dict) else None
        raise RuntimeError(f"provider returned HTTP {code}" if isinstance(code, int) else "provider returned an error")
    return data


def _is_refusal(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "took longer than" not in text and bool(re.search(r"\b(?:400|422)\b|unsupported|not support|badrequest", text))


def _named(exc: BaseException, names: list[str]) -> list[str]:
    from model_selector.providers.http_util import _named_in

    text = str(exc).lower()
    return [name for name in names if _named_in(text, name)]


def _code_names(names: list[str], code_settings: dict[str, Any]) -> list[str]:
    """The names as the person's code writes them."""
    other = {"stop": "stop_sequences", "stop_sequences": "stop", "max_tokens": "max_completion_tokens", "max_completion_tokens": "max_tokens", "reasoning": "thinking"}
    return [name if name in code_settings else other.get(name, name) for name in names]
