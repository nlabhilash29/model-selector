"""Edit JavaScript and TypeScript model calls so the new model is asked for in the right place.

There is no parser here, so only plain, literal code is changed. Strings and comments are
blanked out before anything is matched, and anything unusual is left out with a reason.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from model_selector.safe_pr_targets import (
    CHAT_BASES,
    LABELS,
    MESSAGES_BASES,
    Edit,
    LeaveOut,
    NotACall,
    SiteChange,
    Target,
    chat_request,
    host_route,
    messages_request,
)

_NAME = r"[A-Za-z_$][\w$]*"
_PAIRS = {"(": ")", "[": "]", "{": "}"}
_UNSENT = {"stream", "stream_options", "user"}
_PACKAGES = {"openai": "openai", "anthropic": "@anthropic-ai/sdk"}


def plan_js(
    source: str,
    items: list[dict[str, Any]],
    *,
    other_lines: set[int],
    used_elsewhere: Callable[[str], bool],
) -> list[SiteChange | Exception]:
    """Plan every requested change in one file. Same items and results as plan_python."""
    code = _Code(source, used_elsewhere)
    found: list[Any] = []
    for item in items:
        try:
            if int(item["site"].get("line") or 0) in other_lines:
                raise LeaveOut("Another step uses this same call and is not changing.")
            found.append(_find_call(code, item))
        except (LeaveOut, NotACall) as exc:
            found.append(exc)
    for index, first in enumerate(found):
        for other in range(index):
            second = found[other]
            if isinstance(first, Exception) or isinstance(second, Exception) or first["open"] != second["open"]:
                continue
            if items[index]["target"] != items[other]["target"]:
                found[index] = found[other] = first = LeaveOut("Two steps share this call, and different models were best for them.")
    results: list[SiteChange | Exception] = []
    for item, call in zip(items, found):
        try:
            if isinstance(call, Exception):
                raise call
            results.append(_plan_fetch(code, item, call) if call["kind"] == "fetch" else _plan_client(code, item, call, items, found))
        except (LeaveOut, NotACall) as exc:
            results.append(exc)
        except Exception:  # noqa: BLE001 — unusual code is left alone
            results.append(LeaveOut("The tool could not work out how to change this call."))
    return results


def finish_js(source: str) -> str:
    _Code(source, lambda name: False).check()
    return source


class _Code:
    def __init__(self, source: str, used_elsewhere) -> None:
        self.source = source
        self.used_elsewhere = used_elsewhere
        self.mask = _mask(source)
        self.starts = [0] + [match.end() for match in re.finditer("\n", source)]

    def line_span(self, line: int) -> tuple[int, int]:
        if not 1 <= line <= len(self.starts):
            raise LeaveOut("The tool could not find this call in the file.")
        end = self.starts[line] if line < len(self.starts) else len(self.source)
        return self.starts[line - 1], end

    def close(self, start: int) -> int:
        """Index of the bracket that closes the one at `start`."""
        stack = []
        for index in range(start, len(self.mask)):
            char = self.mask[index]
            if char in _PAIRS:
                stack.append(_PAIRS[char])
            elif char in ")]}":
                if not stack or stack.pop() != char:
                    break
                if not stack:
                    return index
        raise LeaveOut("The tool could not read this file.")

    def check(self) -> None:
        index = 0
        while index < len(self.mask):
            if self.mask[index] in ")]}":
                raise LeaveOut("The tool could not read this file.")
            index = self.close(index) + 1 if self.mask[index] in _PAIRS else index + 1

    def split(self, start: int, end: int) -> list[tuple[int, int]]:
        """Trimmed spans of the comma-separated parts between two positions."""
        spans = []
        begin = index = start
        while index <= end:
            if index == end or self.mask[index] == ",":
                left, right = begin, index
                while left < right and self.mask[left].isspace():
                    left += 1
                while right > left and self.mask[right - 1].isspace():
                    right -= 1
                if right > left:
                    spans.append((left, right))
                begin = index + 1
            elif self.mask[index] in _PAIRS:
                index = self.close(index)
            index += 1
        return spans

    def props(self, start: int, end: int) -> dict[str, tuple[int, int]]:
        """Name to value span for the object literal at start..end. Refuses spreads and computed names."""
        if self.mask[start] != "{" or self.close(start) != end - 1:
            raise LeaveOut("This call passes settings the tool cannot read.")
        found = {}
        for left, right in self.split(start + 1, end - 1):
            text = self.source[left:right]
            match = re.match(rf"""(?:({_NAME})|(["'])([^"'\\]+)\2)\s*:\s*""", text)
            if match:
                found[match.group(1) or match.group(3)] = (left + match.end(), right)
            elif re.fullmatch(_NAME, text):
                found[text] = (left, right)
            else:
                raise LeaveOut("This call passes settings the tool cannot read.")
        return found

    def text(self, span: tuple[int, int]) -> str:
        return self.source[span[0] : span[1]]

    def string(self, span: tuple[int, int]) -> str | None:
        match = re.fullmatch(r"""(["'`])([^"'`\\$]*)\1""", self.text(span))
        return match.group(2) if match else None


def _mask(source: str) -> str:
    """The same length as the source, with the contents of strings and comments blanked."""
    out = list(source)
    index = 0
    while index < len(source):
        two = source[index : index + 2]
        if two == "//":
            end = source.find("\n", index)
            end = len(source) if end < 0 else end
            _blank(out, index, end)
        elif two == "/*":
            end = source.find("*/", index)
            end = len(source) if end < 0 else end + 2
            _blank(out, index, end)
        elif source[index] in "\"'`":
            end = _string_end(source, index)
            _blank(out, index + 1, end - 1)
        else:
            index += 1
            continue
        index = end
    return "".join(out)


def _blank(out: list[str], start: int, end: int) -> None:
    for index in range(start, end):
        if out[index] not in "\r\n":
            out[index] = "\x00"


def _string_end(source: str, start: int) -> int:
    quote = source[start]
    index = start + 1
    while index < len(source):
        char = source[index]
        if char == "\\":
            index += 2
            continue
        if char == quote:
            return index + 1
        if char == "\n" and quote != "`":
            break
        if quote == "`" and source.startswith("${", index):
            depth = 1
            index += 2
            while index < len(source) and depth:
                if source[index] in "\"'`":
                    index = _string_end(source, index)
                    continue
                depth += {"{": 1, "}": -1}.get(source[index], 0)
                index += 1
            continue
        index += 1
    raise LeaveOut("The tool could not read this file.")


def _find_call(code: _Code, item: dict[str, Any]) -> dict[str, Any]:
    site = item["site"]
    start, end = code.line_span(int(site.get("line") or 0))
    if re.search(r"""^\s*["']use client["']""", code.source, re.M) or "dangerouslyAllowBrowser" in code.mask:
        raise LeaveOut("This code runs in a web browser, where a private key must not be used.")
    return _locate(code, start, end)


def _locate(code: _Code, start: int, end: int) -> dict[str, Any]:
    line = code.mask[start:end]
    call = re.search(rf"((?:this\.)?{_NAME})\s*\.\s*(chat\s*\.\s*completions|messages)\s*\.\s*create\s*\(", line)
    if call and line[: call.start()].rstrip().endswith("."):
        raise LeaveOut("The tool cannot see how this connection is set up.")
    if call:
        kind = "openai" if call.group(2).startswith("chat") else "anthropic"
        return {"kind": kind, "receiver": (start + call.start(1), start + call.end(1)), "open": start + call.end() - 1}
    if "openrouter.ai" in code.source[start:end]:
        for match in re.finditer(r"\bfetch\s*\(", code.mask):
            close = code.close(match.end() - 1)
            if match.start() < end and close >= start:
                return {"kind": "fetch", "open": match.end() - 1}
        if re.search(r"baseURL", line) or re.search(r"\bnew\s", line):
            raise NotACall()
    if re.search(r"\bimport\b|\brequire\s*\(", line):
        raise NotACall()
    raise LeaveOut("The tool does not know how to change this kind of call.")


def _arguments(code: _Code, call: dict[str, Any]) -> list[tuple[int, int]]:
    return code.split(call["open"] + 1, code.close(call["open"]))


def _model_edit(code: _Code, span: tuple[int, int] | None, new: str) -> tuple[str, list[Edit]]:
    if span is None:
        raise LeaveOut("The tool cannot see which model this call uses.")
    old = code.string(span)
    if old is None:
        env = re.search(r"process\.env\.([A-Z0-9_]+)", code.text(span))
        if env:
            raise LeaveOut(f"The model name comes from your {env.group(1)} setting, not from the code. Change it there to {new}.")
        raise LeaveOut("The model name is chosen somewhere else in your code.")
    quote = code.source[span[0]]
    return old, [] if old == new else [Edit(span[0], span[1], f"{quote}{new}{quote}")]


def _body(code: _Code, props: dict[str, tuple[int, int]], item: dict[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for name, span in props.items():
        if name in {"model", "messages", "system"} or name in _UNSENT:
            continue
        body[name] = _value(code, span, name)
    if "messages" in props and re.search(r"image_url|\btype\b\s*:", code.text(props["messages"])):
        raise LeaveOut("This call sends images or files, which the tool cannot try out.")
    if "system" in props:
        body["system"] = code.string(props["system"]) or "Follow the instructions."
    prompt = str(item["site"].get("prompt") or "")
    body["messages"] = [{"role": "user", "content": f"{prompt} {item['sample']}".strip()}]
    return body


def _value(code: _Code, span: tuple[int, int], name: str) -> Any:
    text = code.text(span)
    if code.mask[span[0]] == "{":
        return {key: _value(code, inner, name) for key, inner in code.props(*span).items()}
    if code.mask[span[0]] == "[":
        return [_value(code, inner, name) for inner in code.split(span[0] + 1, code.close(span[0]))]
    string = code.string(span)
    if string is not None:
        return string
    try:
        return json.loads(text)
    except ValueError:
        raise LeaveOut(f"This call passes a setting the tool cannot read ({name}), so the change could not be tried out.") from None


def _plan_fetch(code: _Code, item: dict[str, Any], call: dict[str, Any]) -> SiteChange:
    target: Target = item["target"]
    args = _arguments(code, call)
    url = code.string(args[0]) if args else None
    if len(args) != 2 or not url or host_route(url) != target.provider or not url.rstrip("/").endswith("/chat/completions"):
        raise LeaveOut("The tool cannot tell how this web request should reach the new model.")
    options = code.props(*args[1])
    sent = re.match(r"JSON\.stringify\s*\(", code.mask[options["body"][0] : options["body"][1]]) if "body" in options else None
    if not sent:
        raise LeaveOut("The tool cannot see everything this web request sends.")
    opening = options["body"][0] + sent.end() - 1
    payload = code.split(opening + 1, code.close(opening))
    if len(payload) != 1:
        raise LeaveOut("The tool cannot see everything this web request sends.")
    props = code.props(*payload[0])
    old, edits = _model_edit(code, props.get("model"), target.model)
    bearer = f"Authorization: `Bearer ${{process.env.{target.key_env}}}`"
    if "headers" not in options:
        edits.append(Edit(args[1][0] + 1, args[1][0] + 1, f" headers: {{ {bearer} }},"))
    else:
        headers = code.props(*options["headers"])
        if "authorization" not in {name.lower() for name in headers}:
            position = options["headers"][0] + 1
            edits.append(Edit(position, position, f" {bearer}{',' if headers else ' '}"))
    request = chat_request(target, _body(code, props, item))
    return SiteChange(edits, old, target.model, target.label, target.label, [target.key_env], request)


def _plan_client(code: _Code, item, call, items, found) -> SiteChange:
    target: Target = item["target"]
    family = call["kind"]
    args = _arguments(code, call)
    if len(args) != 1:
        raise LeaveOut("This call passes settings the tool cannot read.")
    props = code.props(*args[0])
    old, edits = _model_edit(code, props.get("model"), target.model)
    body = _body(code, props, item)
    if family == "anthropic" and "max_tokens" not in body:
        raise LeaveOut("This call passes settings the tool cannot read.")
    request = chat_request(target, body) if family == "openai" else messages_request(target, body)

    name = code.source[call["receiver"][0] : call["receiver"][1]]
    made = _constructor(code, name, family)
    settings = code.props(*made["options"]) if made["options"] else {}
    route = family
    if "baseURL" in settings:
        url = code.string(settings["baseURL"])
        route = host_route(url or "") or ""
        if not route:
            raise LeaveOut("This code sends its requests to an address of your own, so the tool did not redirect it.")
    change = SiteChange(edits, old, target.model, LABELS[route], target.label, [target.key_env], request)
    if route == target.provider:
        return change
    extra = sorted(set(settings) - {"apiKey", "baseURL", "timeout", "maxRetries"})
    if extra:
        raise LeaveOut(f"The connection has a setting the tool does not know how to carry over ({extra[0]}).")
    wanted = _new_settings(family, target)
    moving = {
        other["receiver"]
        for other_item, other in zip(items, found)
        if isinstance(other, dict) and "receiver" in other and other_item["target"].provider == target.provider
    }
    bare = name.removeprefix("this.")
    uses = {(m.start(), m.end()) for m in re.finditer(rf"(?<![\w$]){re.escape(bare)}(?![\w$])", code.mask)}
    allowed = {(end - len(bare), end) for _, end in moving} | {made["name"]}
    if uses <= allowed and not made["exported"] and not (name.startswith("this.") and code.used_elsewhere(bare)):
        change.edits = [*edits, *_rewire(code, made, settings, wanted)]
        return change
    # Shared with other calls, so this one gets its own connection.
    new_name = f"{bare}{target.label.replace(' ', '')}"
    line_start = code.source.rfind("\n", 0, made["start"]) + 1
    line_end = code.source.find("\n", made["end"])
    line_end = len(code.source) if line_end < 0 else line_end + 1
    before = code.source[line_start : made["start"]]
    after = code.mask[made["end"] : line_end].replace("\x00", "").strip()
    if before.strip() not in {"", "export"} or after not in {"", ";"} or re.search(rf"(?<![\w$]){re.escape(new_name)}(?![\w$])", code.mask):
        raise LeaveOut("The connection is shared with other code, and the tool could not add a separate one.")
    kept = [f"{key}: {code.text(span)}" for key, span in settings.items() if key not in wanted]
    options = ", ".join([*kept, *(f"{key}: {value}" for key, value in wanted.items())])
    declared = "this." + new_name if name.startswith("this.") else "const " + new_name
    if name.startswith("this."):
        raise LeaveOut("The connection is shared with other code, and the tool could not add a separate one.")
    newline = "\r\n" if "\r\n" in code.source else "\n"
    indent = before[: len(before) - len(before.lstrip())]
    text = f"{indent}{declared} = new {made['class']}({{ {options} }});{newline}"
    if line_end == len(code.source) and not code.source.endswith("\n"):
        text = newline + text
    change.edits = [*edits, Edit(line_end, line_end, text), Edit(*call["receiver"], new_name)]
    return change


def _new_settings(family: str, target: Target) -> dict[str, str]:
    bases = CHAT_BASES if family == "openai" else MESSAGES_BASES
    if target.provider not in bases:
        raise LeaveOut(f"The library this code uses cannot call models at {target.label}.")
    # The fallback matters: with an undefined key the SDK would send the key of the old service.
    key = f'process.env.{target.key_env} ?? ""'
    bearer = family == "anthropic" and target.provider != "anthropic"
    # See safe_pr_python: a key in "x-api-key" would restrict OpenRouter to Anthropic's own models.
    settings = {"baseURL": f'"{bases[target.provider]}"', "apiKey": '""' if bearer else key}
    if bearer:
        settings["defaultHeaders"] = f"{{ Authorization: `Bearer ${{process.env.{target.key_env}}}` }}"
    return settings


def _constructor(code: _Code, name: str, family: str) -> dict[str, Any]:
    bare = name.removeprefix("this.")
    if name.startswith("this."):
        pattern = rf"this\.({re.escape(bare)})\s*=\s*new\s+({_NAME})\s*\("
        stores = re.findall(rf"(?<![\w$]){re.escape(bare)}\s*=(?![=>])", code.mask)
    else:
        pattern = rf"\b(?:const|let|var)\s+({re.escape(bare)})(?:\s*:\s*{_NAME})?\s*=\s*new\s+({_NAME})\s*\("
        stores = re.findall(rf"(?<![\w$.]){re.escape(bare)}(?:\s*:\s*{_NAME})?\s*=(?![=>])", code.mask)
    matches = list(re.finditer(pattern, code.mask))
    if len(matches) != 1 or len(stores) != 1:
        raise LeaveOut("The connection is set up in another place, so the tool cannot see where it goes.")
    if re.search(rf"\([^()]*(?<![\w$.]){re.escape(bare)}(?![\w$])[^()]*\)\s*(?::[^=;{{]*)?(?:=>|\{{)", code.mask):
        raise LeaveOut("The connection is passed in from other code, so the tool cannot see where it goes.")
    match = matches[0]
    package = re.escape(_PACKAGES[family])
    if not re.search(rf"""(?:from\s+|require\(\s*)["']{package}["']""", code.source):
        raise LeaveOut("This call uses a connection the tool does not know how to change.")
    opening = match.end() - 1
    closing = code.close(opening)
    args = code.split(opening + 1, closing)
    if len(args) > 1:
        raise LeaveOut("The connection is set up with settings the tool cannot read.")
    before = code.mask[: match.start()].rstrip()
    return {
        "name": (match.start(1), match.end(1)),
        "class": match.group(2),
        "start": match.start(),
        "end": closing + 1,
        "open": opening,
        "options": args[0] if args else None,
        "exported": before.endswith("export")
        or bool(re.search(rf"export\s+default\s+{re.escape(bare)}\b|export\s*\{{[^}}]*\b{re.escape(bare)}\b|module\.exports", code.mask)),
    }


def _rewire(code: _Code, made: dict[str, Any], settings: dict[str, tuple[int, int]], wanted: dict[str, str]) -> list[Edit]:
    if not made["options"]:
        position = made["open"] + 1
        return [Edit(position, position, "{ " + ", ".join(f"{key}: {value}" for key, value in wanted.items()) + " }")]
    edits = []
    added = []
    for key, value in wanted.items():
        if key not in settings:
            added.append(f"{key}: {value}")
        elif re.fullmatch(_NAME, code.text(settings[key])) and code.text(settings[key]) == key:
            edits.append(Edit(*settings[key], f"{key}: {value}"))
        else:
            edits.append(Edit(*settings[key], value))
    if added:
        position = made["options"][0] + 1
        edits.append(Edit(position, position, " " + ", ".join(added) + ("," if settings else " ")))
    return edits
