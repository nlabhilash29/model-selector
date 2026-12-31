"""Test a step with the request the person's own code sends.

The scanner reads each call without running it, and stores what it could read on the call site as
`request`: {"api", "settings", "unread", "messages"}. `messages` is None when the wording is not all
visible in the code; each row's `parts` are fixed text or {"value": name} for a run-time value.
This module turns that into the request for one test case. A call that could not be read has no
`request`, and the step is then tested exactly as it was before this module existed.
"""

from __future__ import annotations

import json
import re
from typing import Any

# Settings that change the answer. Everything else a call passes, such as a timeout, is not kept.
LIMITS = ("max_tokens", "max_completion_tokens")
SETTINGS = (
    "response_format",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "top_a",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
    "seed",
    "logit_bias",
    "reasoning_effort",
    "reasoning",
    "thinking",
    "verbosity",
    *LIMITS,
    "stop",
    "stop_sequences",
)
_SHORT_LIMIT = 50  # Tokens. An explanation does not fit in fewer.
ALL_UNREAD = "**"  # The call also passes settings under names the tool cannot see.
_EMPTY = ({}, [], "", None)


# Text handling that takes the JSON out of a Markdown block, such as `text.replace("```json", "")` or `re.search(r"\\{.*", text)`.
_READS_WRAPPED = re.compile(
    r"""\b(?:replace|replaceAll|startswith|startsWith|split|strip|lstrip|rstrip|removeprefix|removesuffix|sub|partition|search|match|compile)"""
    r"""\(\s*(?:/|r?["'])[\^\s\\(?:]*`"""
    r"""|\b(?:search|match|compile|findall|find|index|indexOf)\(\s*(?:/|r?["'])\(?\\?\{"""
    r"""|["']```(?:json)?["']\s+in\s"""
)


def reads_wrapped(source: str) -> bool:
    """True when the code around a call removes the ``` marks some models put around JSON."""
    return bool(_READS_WRAPPED.search(source))


def build_request(api: str, settings: dict[str, Any], unread: list[str], messages: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """What the scanner keeps for one call, or None when it read nothing that matters."""
    kept: dict[str, Any] = {}
    missed = set(unread)
    for name, value in settings.items():
        if name not in SETTINGS or value is None:
            continue
        try:
            kept[name] = json.loads(json.dumps(value))
        except (TypeError, ValueError):
            missed.add(name)
    if messages is not None and not _usable(messages):
        messages = None
    if not kept and messages is None:
        return None
    return {"api": api, "settings": kept, "unread": sorted(missed), "messages": messages}


def _usable(messages: list[dict[str, Any]]) -> bool:
    """True when the code shows both what it asks and where the run-time value goes."""
    parts = [part for row in messages for part in row["parts"]]
    fixed = " ".join(part for part in parts if isinstance(part, str))
    ends_with_user = bool(messages) and messages[-1]["role"] == "user"
    return ends_with_user and bool(re.search(r"[^\W\d_]{3}", fixed)) and any(isinstance(part, dict) for part in parts)


# --- which requests a step sends ------------------------------------------------------


def step_requests(task: Any) -> list[dict[str, Any]]:
    """The different requests the step's calls send. Empty when none could be read.

    When the calls differ, the test cases are shared out among them in turn, so a setting that
    breaks one of the calls lowers the score instead of being averaged away or ignored.
    """
    sites = [site for site in getattr(task, "call_sites", None) or [] if isinstance(site, dict)]
    known = _plain(" ".join(str(site.get("prompt") or "") for site in sites))
    asked = _plain(getattr(task, "prompt", "") or getattr(task, "question", "") or "")
    # Wording that came from somewhere else, such as a design file, is what the person wants tested.
    from_code = asked in known
    found: dict[str, dict[str, Any]] = {}
    for site in sites:
        request = site.get("request")
        if not isinstance(request, dict):
            continue
        settings = dict(request.get("settings") or {})
        messages = request.get("messages") if from_code else None
        if not settings and not messages:
            continue
        row = {
            "api": str(request.get("api") or "chat"),
            "settings": settings,
            "unread": list(request.get("unread") or []),
            "messages": messages,
            "model": str(site.get("model") or ""),
            **({"reads_wrapped": True} if request.get("reads_wrapped") else {}),
        }
        found.setdefault(json.dumps([row["api"], settings, row["unread"], messages, "reads_wrapped" in row], sort_keys=True), row)
    return list(found.values())


def without_request(sites: list[Any] | None) -> list[Any]:
    """Call sites as they are saved with the results, where the wording of the code is not needed."""
    return [{key: value for key, value in site.items() if key != "request"} if isinstance(site, dict) else site for site in sites or []]


def _plain(text: Any) -> str:
    return " ".join(str(text or "").split())


def limit_of(settings: dict[str, Any]) -> int | None:
    """The reply limit the code sets itself."""
    values = [settings[name] for name in LIMITS if isinstance(settings.get(name), int) and not isinstance(settings.get(name), bool)]
    return min(values) if values else None


def wants_json(settings: dict[str, Any]) -> bool:
    asked = settings.get("response_format")
    return isinstance(asked, dict) and str(asked.get("type") or "").startswith("json")


def fixed_tokens(request: dict[str, Any]) -> int:
    """About how many tokens the fixed wording and any answer layout add to each call."""
    text = "".join(part for row in request["messages"] or [] for part in row["parts"] if isinstance(part, str))
    return (len(text) + len(json.dumps(request["settings"]))) // 3


# --- one test request ---------------------------------------------------------------


def for_case(request: dict[str, Any], task: Any, case_input: Any, candidate: Any) -> dict[str, Any]:
    """The request for one test case, as providers receive it in Candidate.sent_as."""
    from model_selector.current_models import same_model
    from model_selector.providers.base import render_prompt

    settings = dict(request["settings"])
    messages = _filled(request["messages"], case_input) if request["messages"] else None
    if messages:
        hint = _answer_hint(task, request)
        if hint:
            messages[-1]["content"] += f"\n\n{hint}"
    else:
        messages = [{"role": "user", "content": render_prompt(task, case_input, candidate.prompt_variant)}]
        for name in ("stop", "stop_sequences"):
            if re.search(r"```|[{}]", str(settings.get(name) or "")):
                # Goes with a reply the code starts itself, such as "```json". Without that, it cuts off every reply.
                settings.pop(name)
        if wants_json(request["settings"]) and "json" not in messages[0]["content"].lower():
            # OpenAI refuses this setting unless the wording says JSON, so the wording that was not read does.
            messages[0]["content"] += "\n\nReply in JSON."
    unread = request["unread"]
    current = same_model(request["model"], candidate.model)
    return {
        "api": request["api"],
        "settings": settings,
        "messages": messages,
        # The code sets a temperature the tool could not read, so the usual test temperature is used.
        "own_temperature": "temperature" in unread or ALL_UNREAD in unread,
        "current": current,
        # These services have no JSON setting. The library that calls the current model there makes up for it.
        "reads_wrapped": bool(request.get("reads_wrapped")),
        "loose_json": current and candidate.provider in {"anthropic", "bedrock"},
    }


def _filled(rows: list[dict[str, Any]], case_input: Any) -> list[dict[str, str]] | None:
    """The code's messages with the test case where the code puts its run-time value.

    None when it is not clear what goes where; the step is then asked in the usual way.
    """
    names = list(dict.fromkeys(part["value"] for row in rows for part in row["parts"] if isinstance(part, dict)))
    if _is_message_list(case_input):
        return None  # A logged request, which already holds the code's own wording.
    if isinstance(case_input, dict) and set(case_input) == set(names):
        values = {name: _text(case_input[name]) for name in names}
    elif len(names) == 1:
        values = {names[0]: _text(case_input)}
    else:
        return None
    return [
        {"role": row["role"], "content": "".join(part if isinstance(part, str) else values[part["value"]] for part in row["parts"])}
        for row in rows
    ]


def _is_message_list(value: Any) -> bool:
    if isinstance(value, dict):
        value = value.get("messages")
    return isinstance(value, list) and bool(value) and all(isinstance(row, dict) and "role" in row for row in value)


def _text(value: Any) -> str:
    from model_selector.providers.base import _stringify

    return value if isinstance(value, str) else _stringify(value)


def _answer_hint(task: Any, request: dict[str, Any]) -> str:
    """How to answer, added only when the code's wording does not say and marking needs it.

    Apart from field names, never added when the code asks for JSON or allows only a very short reply: there the extra words could hide
    a failure that the code itself would meet.
    """
    from model_selector.providers.base import answer_hint

    settings = request["settings"]
    if getattr(task, "task_type", "") == "extraction":
        # Marking compares field names, so a model must be told the ones the code's wording leaves out.
        told = (json.dumps([row["parts"] for row in request["messages"]]) + json.dumps(settings.get("response_format"))).lower()
        if any(str(name).rsplit(".", 1)[-1].lower() not in told for name in getattr(task, "fields", None) or []):
            return answer_hint(task)
    if wants_json(settings) or 0 < (limit_of(settings) or 0) < _SHORT_LIMIT or settings.get("stop") or settings.get("stop_sequences"):
        return ""
    fixed = _plain(" ".join(part for row in request["messages"] for part in row["parts"] if isinstance(part, str))).lower()
    kind = str(getattr(task, "task_type", "") or "")
    if kind == "yes_no":
        clear = bool(re.search(r"\b(?:yes|true|false|json)\b", fixed))
    elif kind == "pick_one":
        # "Pick one: A, B or C" is often answered with an essay about all three, which cannot be marked.
        short = re.search(r"\b(?:only|exactly|just|nothing else|no explanation|(?:one|single) word)\b", fixed)
        clear = "json" in fixed or bool(short) and all(_plain(choice).lower() in fixed for choice in getattr(task, "choices", None) or [])
    elif kind == "extraction":
        clear = "json" in fixed
    elif kind == "rank":
        clear = "json" in fixed  # A ranking in prose cannot be marked reliably.
    else:
        clear = True
    return "" if clear else answer_hint(task)


def as_text(sent: dict[str, Any]) -> str:
    """The whole request as text, to price it before it is sent."""
    return "\n".join(row["content"] for row in sent["messages"]) + (json.dumps(sent["settings"]) if sent["settings"] else "")


# --- reading the reply ----------------------------------------------------------------


def unusable_json(text: Any, *, wrapped_ok: bool = False) -> str:
    """Why code that asked for a JSON reply cannot use this one: "wrapped", "invalid", "empty", or ""."""
    cleaned = str(text or "").strip()
    if wrapped_ok:
        cleaned = re.sub(r"^```\w*\s*|\s*```$", "", cleaned)
    if cleaned.startswith("```"):
        return "wrapped"
    try:
        value = json.loads(cleaned)
    except ValueError:
        return "invalid"
    nameless = isinstance(value, dict) and not any(str(name).strip() for name in value)  # {"": {}} says nothing either.
    return "empty" if nameless or value in _EMPTY else ""


def finish_reason(output: Any) -> str:
    """"length" when a limit cut the reply off, another word when it ended by itself, "" when not told."""
    raw = output.raw if isinstance(output.raw, dict) else {}
    reason = raw.get("finish_reason")
    if not reason:
        choices = raw.get("choices")
        first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        reason = first.get("finish_reason")
    reason = str(reason or "").lower()
    return "length" if reason in {"length", "max_tokens", "max_output_tokens"} else reason


def reply_problem(output: Any, sent: dict[str, Any]) -> str:
    """A reply the code would really get and could not use. It is a wrong answer, not a failed call.

    "retry" means only the tool's own reply limit got in the way, which the code does not set.
    """
    from model_selector.logquality import looks_truncated

    settings, text = sent["settings"], str(output.text or "")
    empty = not text.strip()
    strict = wants_json(settings) and not sent["loose_json"]
    unusable = unusable_json(text, wrapped_ok=bool(sent.get("reads_wrapped"))) if strict else ""
    broken = looks_truncated(text) or unusable == "invalid"
    if limit_of(settings) is None and (empty or broken) and finish_reason(output) in ({"length", ""} if empty else {"length"}):
        return "retry"
    if empty:
        return "returned empty answers"
    if strict:
        return {
            "wrapped": "wrapped the JSON in other text, which your code does not read",
            "invalid": "did not reply with valid JSON",
            "empty": "returned empty answers",
        }.get(unusable, "")
    return "did not reply with valid JSON" if broken else ""


# --- results and report ------------------------------------------------------------------


def tested_settings(requests: list[dict[str, Any]]) -> dict[str, Any]:
    """The settings to save with a pick: the ones the code sends, where all its calls agree."""

    def agreed(values: list[Any]) -> Any:
        return values[0] if all(value == values[0] for value in values) else None

    rows = [request["settings"] for request in requests]
    read = all("temperature" not in request["unread"] and ALL_UNREAD not in request["unread"] for request in requests)
    result = {
        "max_tokens": agreed([limit_of(row) for row in rows]),
        "reasoning_effort": agreed([row.get("reasoning_effort") for row in rows]),
        "output_mode": "json" if all(wants_json(row) for row in rows) else "text",
    }
    if read:
        result["temperature"] = agreed([row.get("temperature") for row in rows])
    return result


def settings_line(requests: list[dict[str, Any]]) -> str:
    """"Tested with your code's settings: JSON reply, temperature 0, up to 64 tokens." or ""."""
    told = list(dict.fromkeys(text for text in (_described(request["settings"]) for request in requests) if text))
    return f"Tested with your code's settings: {'; '.join(told)}." if told else ""


def _described(settings: dict[str, Any]) -> str:
    words = []
    for name in SETTINGS:
        value = settings.get(name)
        if value is None:
            continue
        if name == "response_format":
            words += ["JSON reply"] if wants_json(settings) else []
        elif name in LIMITS:
            words.append(f"up to {value} tokens")
        elif name in {"stop", "stop_sequences"}:
            words.append("stop text")
        elif isinstance(value, (dict, list)):
            words.append(name.replace("_", " "))
        else:
            words.append(f"{name.replace('_', ' ') if name != 'top_p' else name} {value}")
    return ", ".join(dict.fromkeys(words))
