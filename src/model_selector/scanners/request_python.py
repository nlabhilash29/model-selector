"""Read what a Python model call sends from its syntax tree. Nothing is run.

Only values written in the code are kept. A setting that comes from somewhere else is noted by
name, and messages that are built in a way this file does not follow are not used at all.
"""

from __future__ import annotations

import ast
import inspect
import string
import textwrap
from typing import Any

from model_selector.code_request import ALL_UNREAD, SETTINGS, build_request, reads_wrapped
from model_selector.safe_pr_python import (
    CHAT_ANTHROPIC,
    CHAT_OPENAI,
    _assigned_value,
    _classify,
    _client_for,
    _keyword,
    _Module,
    _parameters,
    _value,
)
from model_selector.safe_pr_targets import LeaveOut

Part = Any  # Fixed text, or {"value": name} for something only known when the code runs.
_ROLES = {"system", "developer", "user", "assistant"}
_LANGCHAIN_ROLES = {"system": "system", "human": "user", "user": "user", "ai": "assistant", "assistant": "assistant"}
_LANGCHAIN_MESSAGES = {"SystemMessage": "system", "HumanMessage": "user", "AIMessage": "assistant"}


class _Unclear(Exception):
    """The wording cannot be read from the code alone."""


class PythonRequests:
    """Reads the calls of one file."""

    def __init__(self, source: str, tree: ast.Module) -> None:
        self.module = _Module(source, tree, lambda name: False, False)
        self.fixed: dict[str, str] = {}
        self.wrapped = reads_wrapped(source)

    def read(self, node: ast.Call, fixed: dict[str, str]) -> dict[str, Any] | None:
        self.fixed = fixed
        self.named: dict[str, str] = {}
        try:
            request = self._read(node)
            if request and self.wrapped:
                request["reads_wrapped"] = True
            return request
        except (LeaveOut, _Unclear, ValueError, RecursionError):
            return None  # The step is tested the way it was before settings were read.

    def _read(self, node: ast.Call) -> dict[str, Any] | None:
        if self.module.dotted(node.func).endswith("responses.create"):
            return self._responses(node)
        call = _classify(self.module, node)
        if call is None:
            return None
        if call.kind == "langchain":
            return self._langchain(call)
        if call.kind == "http":
            body = _keyword(node, "json")
            body = _assigned_value(self.module, body) or body
            if not isinstance(body, ast.Dict):
                return None
            fields, hidden = self._dict_fields(body)
        else:
            fields, hidden = self._keywords(node)
        messages = fields.get("messages")
        if call.kind == "litellm" and messages is None and len(node.args) > 1:
            messages = node.args[1]
        api = "messages" if call.kind == "anthropic" else "chat"
        rows = None if self._uses_tools(fields) else self._rows(messages, fields.get("system") if api == "messages" else None)
        return build_request(api, *self._settings(fields, hidden), rows)

    def _responses(self, node: ast.Call) -> dict[str, Any] | None:
        """OpenAI's newer request, written as the chat request that asks the same thing."""
        fields, hidden = self._keywords(node)
        settings, unread = self._settings(fields, hidden)
        for name, wanted in (("max_output_tokens", "max_completion_tokens"), ("text", "response_format"), ("reasoning", "reasoning_effort")):
            settings.pop(name, None)
            if name not in fields:
                continue
            try:
                value = _value(self.module, fields[name], name)
            except LeaveOut:
                unread.append(wanted)
                continue
            if name == "text":
                value = dict((value or {}).get("format") or {})
                if value.get("type") == "json_schema":
                    value = {"type": "json_schema", "json_schema": {key: item for key, item in value.items() if key != "type"}}
            elif name == "reasoning":
                value = (value or {}).get("effort")
            settings[wanted] = value or None
        rows = None
        asked = fields.get("input")
        if asked is not None and not self._uses_tools(fields):
            try:
                rows = self._rows(asked, fields.get("instructions")) if self._is_list(asked) else [
                    *([{"role": "system", "parts": self._parts(fields["instructions"])}] if "instructions" in fields else []),
                    {"role": "user", "parts": self._parts(asked)},
                ]
            except _Unclear:
                rows = None
        return build_request("chat", settings, unread, rows)

    def _langchain(self, call: Any) -> dict[str, Any] | None:
        made = _client_for(self.module, call).node
        name = self.module.dotted(made.func)
        if name not in CHAT_OPENAI | CHAT_ANTHROPIC:
            return None
        fields, hidden = self._keywords(made)
        settings, unread = self._settings(fields, hidden)
        if "model_kwargs" in fields:
            try:
                settings.update(_value(self.module, fields["model_kwargs"], "model_kwargs") or {})
            except (LeaveOut, TypeError, ValueError):
                unread.append(ALL_UNREAD)
        if name in CHAT_OPENAI and "max_tokens" in settings:
            settings["max_completion_tokens"] = settings.pop("max_tokens")  # What this library sends.
        prompt = call.node.args[0] if call.node.args else _keyword(call.node, "input")
        rows = None
        try:
            rows = self._langchain_rows(prompt)
        except _Unclear:
            pass
        return build_request("messages" if name in CHAT_ANTHROPIC else "chat", settings, unread, rows)

    def _langchain_rows(self, node: Any) -> list[dict[str, Any]]:
        if not self._is_list(node):
            return [{"role": "user", "parts": self._parts(node)}]
        rows = []
        for item in self._list(node).elts:
            if isinstance(item, ast.Tuple) and len(item.elts) == 2 and isinstance(item.elts[0], ast.Constant):
                role, content = _LANGCHAIN_ROLES.get(str(item.elts[0].value)), item.elts[1]
            elif isinstance(item, ast.Call):
                role = _LANGCHAIN_MESSAGES.get(self.module.dotted(item.func).rsplit(".", 1)[-1])
                content = _keyword(item, "content") or (item.args[0] if item.args else None)
            else:
                raise _Unclear
            if role is None or content is None:
                raise _Unclear
            rows.append({"role": role, "parts": self._parts(content)})
        return rows

    # --- settings ---------------------------------------------------------------

    def _keywords(self, node: ast.Call) -> tuple[dict[str, ast.AST], bool]:
        """Each named setting, and whether some are passed under names that cannot be seen."""
        fields: dict[str, ast.AST] = {}
        hidden = False
        for keyword in node.keywords:
            if keyword.arg is not None:
                fields[keyword.arg] = keyword.value
                continue
            value = (_assigned_value(self.module, keyword.value) if self._never_changed(keyword.value) else None) or keyword.value
            if not isinstance(value, ast.Dict):
                hidden = True
                continue
            more, unseen = self._dict_fields(value)
            fields.update(more)
            hidden = hidden or unseen
        return fields, hidden

    def _dict_fields(self, node: ast.Dict) -> tuple[dict[str, ast.AST], bool]:
        fields = {key.value: value for key, value in zip(node.keys, node.values) if isinstance(key, ast.Constant) and isinstance(key.value, str)}
        return fields, len(fields) != len(node.keys)

    def _settings(self, fields: dict[str, ast.AST], hidden: bool) -> tuple[dict[str, Any], list[str]]:
        settings: dict[str, Any] = {}
        unread = [ALL_UNREAD] if hidden else []
        for name, node in fields.items():
            if name not in SETTINGS and name != "extra_body":
                continue
            try:
                value = _value(self.module, node, name)
            except LeaveOut:
                unread.append(name if name in SETTINGS else ALL_UNREAD)
                continue
            if name == "extra_body":
                settings.update({key: item for key, item in value.items() if key in SETTINGS} if isinstance(value, dict) else {})
            else:
                settings[name] = value
        return settings, unread

    @staticmethod
    def _uses_tools(fields: dict[str, ast.AST]) -> bool:
        """The answer may then be a tool call, which the usual wording avoids."""
        return bool({"tools", "functions"} & set(fields))

    # --- messages ------------------------------------------------------------------

    def _rows(self, messages: Any, system: Any) -> list[dict[str, Any]] | None:
        try:
            rows = [{"role": "system", "parts": self._content(system)}] if system is not None else []
            for item in self._list(messages).elts:
                fields, hidden = self._dict_fields(item) if isinstance(item, ast.Dict) else ({}, True)
                role = fields.get("role")
                if hidden or set(fields) != {"role", "content"} or not isinstance(role, ast.Constant) or role.value not in _ROLES:
                    raise _Unclear
                rows.append({"role": role.value, "parts": self._content(fields["content"])})
            return rows
        except _Unclear:
            return None

    def _is_list(self, node: Any) -> bool:
        value = _assigned_value(self.module, node) or node
        return isinstance(value, ast.List)

    def _list(self, node: Any) -> ast.List:
        if isinstance(node, ast.Name):
            if not self._never_changed(node):
                raise _Unclear
            node = _assigned_value(self.module, node)
        if not isinstance(node, ast.List):
            raise _Unclear
        return node

    def _never_changed(self, node: Any) -> bool:
        """True when a named list or dictionary is only ever passed as a setting, so nothing can add to it."""
        if not isinstance(node, ast.Name):
            return True
        for other in ast.walk(self.module.tree):
            if isinstance(other, ast.Name) and other.id == node.id and isinstance(other.ctx, ast.Load):
                if not isinstance(self.module.parents.get(other), ast.keyword):
                    return False
        return True

    def _content(self, node: Any) -> list[Part]:
        """The text of one message, also when it is written as a single block of text."""
        if self._is_list(node):
            blocks = self._list(node).elts
            fields, hidden = self._dict_fields(blocks[0]) if len(blocks) == 1 and isinstance(blocks[0], ast.Dict) else ({}, True)
            kind = fields.get("type")
            if hidden or not isinstance(kind, ast.Constant) or kind.value != "text" or not set(fields) <= {"type", "text", "cache_control"} or "text" not in fields:
                raise _Unclear
            node = fields["text"]
        return self._parts(node)

    def _parts(self, node: Any) -> list[Part]:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (bytes, bytearray)) or node.value is None:
                raise _Unclear
            return [str(node.value)]
        if isinstance(node, ast.JoinedStr):
            return self._join([self._parts(part.value if isinstance(part, ast.FormattedValue) else part) for part in node.values])
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self._join([self._parts(node.left), self._parts(node.right)])
        if isinstance(node, ast.Name):
            return self._name(node)
        if isinstance(node, ast.Call):
            return self._call(node)
        if isinstance(node, ast.Attribute):
            known = self.fixed.get(self._dotted(node))
            if not known and isinstance(node.value, ast.Name) and node.value.id in self.module.aliases:
                raise _Unclear  # Text from another file that could not be read.
            return [known] if known else self._run_time(node.attr, node)
        if isinstance(node, ast.Subscript):
            key = node.slice
            return self._run_time(key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else ast.unparse(node), node)
        if isinstance(node, ast.Await):
            return self._parts(node.value)
        raise _Unclear

    def _run_time(self, name: str, node: ast.AST) -> list[Part]:
        """A value known only when the code runs. `ticket.text` and `reply.text` are two values, not one."""
        written = ast.unparse(node)
        return [{"value": name if self.named.setdefault(name, written) == written else written}]

    def _name(self, node: ast.Name) -> list[Part]:
        module = self.module
        for scope in module.scopes(node):
            stores = [
                item
                for item in ast.walk(scope)
                if isinstance(item, ast.Name) and item.id == node.id and not isinstance(item.ctx, ast.Load) and module.scope(item) is scope
            ]
            if node.id in _parameters(scope):
                if any(self._holds_wording(item) for item in stores):
                    raise _Unclear
                return self._run_time(node.id, node)
            if not stores:
                continue
            value = _assigned_value(module, node)
            if value is not None:
                return self._parts(value)
            if any(self._holds_wording(item) for item in stores):
                raise _Unclear  # Built up in steps, such as `prompt += rules`.
            return self._run_time(node.id, node)
        if node.id in self.fixed:
            return [self.fixed[node.id]]
        if node.id in module.aliases:
            raise _Unclear  # Text from another file that could not be read.
        return self._run_time(node.id, node)

    def _holds_wording(self, store: ast.AST) -> bool:
        """True when a value given to this name may add wording: text of its own, or a function's result."""
        statement = self.module.parents.get(store)
        while statement is not None and not isinstance(statement, ast.stmt):
            statement = self.module.parents.get(statement)
        value = getattr(statement, "value", None)
        if isinstance(statement, (ast.For, ast.AsyncFor, ast.With, ast.AsyncWith)):
            return False
        if value is None or isinstance(statement, ast.AugAssign):
            return True
        try:
            return any(isinstance(part, str) and part.strip() for part in self._parts_without(store, value))
        except (_Unclear, RecursionError):
            return True

    def _parts_without(self, store: Any, value: ast.AST) -> list[Part]:
        """`message = message.strip()` names itself, which would otherwise be followed for ever."""
        if any(isinstance(item, ast.Name) and item.id == store.id for item in ast.walk(value)):
            if any(isinstance(item, ast.Constant) and isinstance(item.value, str) and item.value.strip() for item in ast.walk(value)):
                raise _Unclear
            if any(isinstance(item, ast.Call) and not isinstance(item.func, ast.Attribute) for item in ast.walk(value)):
                raise _Unclear
            return []
        return self._parts(value)

    def _call(self, node: ast.Call) -> list[Part]:
        name = self.module.dotted(node.func)
        if name in {"str", "json.dumps"} and node.args:
            return self._parts(node.args[0]) if not isinstance(node.args[0], (ast.Dict, ast.List)) else self._refuse()
        if name in {"textwrap.dedent", "inspect.cleandoc"} and len(node.args) == 1:
            parts = self._parts(node.args[0])
            if len(parts) != 1 or not isinstance(parts[0], str):
                raise _Unclear
            return [textwrap.dedent(parts[0]) if name.endswith("dedent") else inspect.cleandoc(parts[0])]
        if not isinstance(node.func, ast.Attribute):
            raise _Unclear  # The result of the person's own function, which may add wording.
        method = node.func.attr
        if method == "format":
            return self._format(node)
        if method == "join" and len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple)):
            gap = self._parts(node.func.value)
            joined: list[list[Part]] = []
            for item in node.args[0].elts:
                joined += [gap, self._parts(item)]
            return self._join(joined[1:])
        if node.args or node.keywords:
            raise _Unclear
        parts = self._parts(node.func.value)
        if method == "strip" and parts:
            first, last = parts[0], parts[-1]
            if isinstance(first, str):
                parts = [first.lstrip(), *parts[1:]]
            if isinstance(last, str):
                parts = [*parts[:-1], parts[-1].rstrip()]
            return [part for part in parts if part != ""]
        if any(isinstance(part, str) for part in parts):
            raise _Unclear  # `.upper()` and the like would change the fixed wording.
        return parts

    def _format(self, node: ast.Call) -> list[Part]:
        template = self._parts(node.func.value)  # type: ignore[attr-defined]
        if len(template) != 1 or not isinstance(template[0], str) or any(kw.arg is None for kw in node.keywords):
            raise _Unclear
        named = {str(kw.arg): kw.value for kw in node.keywords}
        found: list[list[Part]] = []
        position = 0
        for text, field, spec, conversion in string.Formatter().parse(template[0]):
            found.append([text])
            if field is None:
                continue
            if field == "":
                field, position = str(position), position + 1
            value = named.get(field) if not field.isdigit() else (node.args[int(field)] if int(field) < len(node.args) else None)
            if value is None or spec or conversion or isinstance(value, ast.Starred):
                raise _Unclear
            found.append(self._parts(value))
        return self._join(found)

    def _refuse(self) -> list[Part]:
        raise _Unclear

    def _dotted(self, node: ast.Attribute) -> str:
        return f"{node.value.id}.{node.attr}" if isinstance(node.value, ast.Name) else ""

    @staticmethod
    def _join(groups: list[list[Part]]) -> list[Part]:
        """One list, with neighbouring pieces of fixed text put together."""
        parts: list[Part] = []
        for part in (item for group in groups for item in group):
            if isinstance(part, str) and parts and isinstance(parts[-1], str):
                parts[-1] += part
            elif part != "":
                parts.append(part)
        return parts
