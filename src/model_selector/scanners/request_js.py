"""Read what a JavaScript or TypeScript model call sends. Nothing is run.

It uses the same careful reader as the pull request (safe_pr_js): plain, literal code only.
"""

from __future__ import annotations

import re
from typing import Any

from model_selector.code_request import ALL_UNREAD, SETTINGS, build_request, reads_wrapped
from model_selector.safe_pr_js import _NAME, _arguments, _Code, _locate, _string_end, _value
from model_selector.safe_pr_targets import LeaveOut, NotACall

_ROLES = {"system", "developer", "user", "assistant"}
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\n": ""}
_MAX_DEPTH = 20


class _Unclear(Exception):
    """The wording cannot be read from the code alone."""


class JsRequests:
    """Reads the calls of one file."""

    def __init__(self, source: str) -> None:
        self.source: str | None = source
        self.code: _Code | None = None

    def read(self, line: int) -> dict[str, Any] | None:
        if self.source is not None:  # Only files that hold a call are worth reading twice.
            source, self.source = self.source, None
            try:
                self.code = _Code(source, lambda name: False)
            except Exception:  # noqa: BLE001 - unusual code is not read
                return None
        if self.code is None:
            return None
        self.named: dict[str, str] = {}
        try:
            request = self._read(line)
            if request and reads_wrapped(self.code.source):
                request["reads_wrapped"] = True
            return request
        except (LeaveOut, NotACall, _Unclear, ValueError, IndexError, RecursionError):
            return None  # The step is tested the way it was before settings were read.

    def _read(self, line: int) -> dict[str, Any] | None:
        code = self.code
        assert code is not None  # nosec B101 - checked by read()
        call = _locate(code, *code.line_span(line))
        args = _arguments(code, call)
        if call["kind"] == "fetch":
            options = code.props(*args[1])
            sent = re.match(r"JSON\.stringify\s*\(", code.mask[options["body"][0] : options["body"][1]]) if "body" in options else None
            if not sent:
                return None
            opening = options["body"][0] + sent.end() - 1
            args = code.split(opening + 1, code.close(opening))
        fields, hidden = self._fields(args[0])
        settings: dict[str, Any] = {}
        unread = [ALL_UNREAD] if hidden else []
        for name, span in fields.items():
            if name not in SETTINGS:
                continue
            try:
                settings[name] = _value(code, self._uncast(span), name)
            except LeaveOut:
                unread.append(name)
        rows = None
        if not {"tools", "functions"} & set(fields) and "messages" in fields:
            try:
                rows = self._rows(fields["messages"], fields.get("system") if call["kind"] == "anthropic" else None)
            except (LeaveOut, _Unclear):
                rows = None
        return build_request("messages" if call["kind"] == "anthropic" else "chat", settings, unread, rows)

    def _fields(self, span: tuple[int, int]) -> tuple[dict[str, tuple[int, int]], bool]:
        """Like _Code.props, but `...options` is noted instead of refused."""
        code = self.code
        assert code is not None  # nosec B101
        start, end = self._uncast(span)
        if code.mask[start] != "{" or code.close(start) != end - 1:
            raise _Unclear
        found: dict[str, tuple[int, int]] = {}
        hidden = False
        for left, right in code.split(start + 1, end - 1):
            text = code.source[left:right]
            if text.startswith("..."):
                hidden = True
                continue
            match = re.match(rf"""(?:({_NAME})|(["'])([^"'\\]+)\2)\s*:\s*""", text)
            if match:
                found[match.group(1) or match.group(3)] = (left + match.end(), right)
            elif re.fullmatch(_NAME, text):
                found[text] = (left, right)
            else:
                hidden = True
        return found, hidden

    def _uncast(self, span: tuple[int, int]) -> tuple[int, int]:
        """Without a trailing `as const`, which only TypeScript sees."""
        code = self.code
        assert code is not None  # nosec B101
        match = re.search(r"\s+as\s+const$", code.mask[span[0] : span[1]])
        return (span[0], span[0] + match.start()) if match else span

    def _rows(self, messages: tuple[int, int], system: tuple[int, int] | None) -> list[dict[str, Any]]:
        code = self.code
        assert code is not None  # nosec B101
        rows = [{"role": "system", "parts": self._parts(code.text(system))}] if system else []
        start, end = self._uncast(messages)
        if code.mask[start] != "[" or code.close(start) != end - 1:
            raise _Unclear
        for span in code.split(start + 1, end - 1):
            fields, hidden = self._fields(span)
            if hidden or set(fields) != {"role", "content"}:
                raise _Unclear
            role = code.string(self._uncast(fields["role"]))
            if role not in _ROLES:
                raise _Unclear
            rows.append({"role": role, "parts": self._parts(code.text(fields["content"]))})
        return rows

    # --- text ---------------------------------------------------------------------

    def _parts(self, text: str, depth: int = 0) -> list[Any]:
        """`"a" + name + \\`b ${other}\\`` as fixed text and run-time values."""
        if depth > _MAX_DEPTH:
            raise _Unclear
        found: list[Any] = []
        index = 0
        text = text.strip()
        while index < len(text):
            if text[index] in "\"'`":
                end = _string_end(text, index)
                found += self._literal(text[index:end], depth)
            else:
                match = re.compile(r"[^\"'`+]+").match(text, index)
                if not match:
                    raise _Unclear
                end = match.end()
                found += self._expression(match.group().strip(), depth)
            plus = re.compile(r"\s*\+\s*(?=[^\s+=])|\s*$").match(text, end)
            if not plus:
                raise _Unclear  # `"a".trim()` or `"a" || b` is not simply that text.
            index = plus.end()
        parts: list[Any] = []
        for part in found:
            if isinstance(part, str) and parts and isinstance(parts[-1], str):
                parts[-1] += part
            elif part != "":
                parts.append(part)
        return parts

    def _literal(self, text: str, depth: int) -> list[Any]:
        quote, body = text[0], text[1:-1]
        found: list[Any] = []
        index = 0
        plain = ""
        while index < len(body):
            char = body[index]
            if char == "\\" and index + 1 < len(body):
                follow = body[index + 1]
                if follow in "ux0123456789":
                    raise _Unclear
                plain += _ESCAPES.get(follow, follow)
                index += 2
            elif quote == "`" and body.startswith("${", index):
                end = self._closing(body, index + 1)
                found += [plain, *self._parts(body[index + 2 : end], depth + 1)]
                plain = ""
                index = end + 1
            else:
                plain += char
                index += 1
        return [*found, plain]

    @staticmethod
    def _closing(text: str, start: int) -> int:
        depth = 0
        index = start
        while index < len(text):
            if text[index] in "\"'`":
                index = _string_end(text, index)
                continue
            depth += {"{": 1, "}": -1}.get(text[index], 0)
            if not depth:
                return index
            index += 1
        raise _Unclear

    def _expression(self, text: str, depth: int) -> list[Any]:
        wrapped = re.fullmatch(rf"(?:String|JSON\.stringify)\(\s*({_NAME}(?:\??\.{_NAME})*)\s*(?:,\s*null\s*,\s*\d+\s*)?\)", text)
        text = wrapped.group(1) if wrapped else re.sub(r"^await\s+", "", text)
        if re.fullmatch(_NAME, text):
            return self._named(text, depth)
        member = re.fullmatch(rf"{_NAME}(?:\??\.{_NAME})*?\??\.({_NAME})(\(\))?", text)
        if not member:
            raise _Unclear  # The person's own function may add wording.
        if member.group(2):  # `message.trim()` is still the message.
            return self._expression(re.sub(rf"\??\.{_NAME}\(\)$", "", text), depth)
        code = self.code
        assert code is not None  # nosec B101
        if re.search(rf"\bimport\b[^;]*(?<![\w$.]){re.escape(re.split(r'[?.]', text)[0])}(?![\w$])[^;]*\bfrom\b", code.mask):
            raise _Unclear  # Text from another file.
        return self._run_time(member.group(1), text)

    def _run_time(self, name: str, written: str) -> list[Any]:
        """A value known only when the code runs. `ticket.text` and `reply.text` are two values, not one."""
        return [{"value": name if self.named.setdefault(name, written) == written else written}]

    def _named(self, name: str, depth: int) -> list[Any]:
        code = self.code
        assert code is not None  # nosec B101
        word = rf"(?<![\w$.]){re.escape(name)}(?![\w$])"
        if re.search(rf"{word}\s*\+=", code.mask) or re.search(rf"\bimport\b[^;]*{word}[^;]*\bfrom\b", code.mask):
            raise _Unclear  # Built up in steps, or text from another file.
        made = list(re.finditer(rf"\b(?:const|let|var)\s+{re.escape(name)}(?:\s*:\s*\w+)?\s*=\s*(?!=)", code.mask))
        stores = re.findall(rf"{word}(?:\s*:\s*\w+)?\s*=(?![=>])", code.mask)
        passed_in = re.search(rf"\([^()]*{word}[^()]*\)\s*(?::[^=;{{]*)?(?:=>|\{{)|{word}\s*=>", code.mask)
        if not made and not stores:
            return self._run_time(name, name)
        if len(made) != 1 or len(stores) != 1 or passed_in:
            raise _Unclear
        start = made[0].end()
        end = start
        while end < len(code.mask) and code.mask[end] not in ";":
            if code.mask[end] in "([{":
                end = code.close(end)
            elif code.mask[end] == "\n" and not re.compile(r"\s*[+.?]").match(code.mask, end) and not re.search(r"[+=(,]\s*$", code.mask[start:end]):
                break
            end += 1
        return self._parts(code.source[start:end], depth + 1)
