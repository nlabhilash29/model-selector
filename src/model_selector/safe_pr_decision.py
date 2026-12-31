"""Rewrite a Python chat call as a question to a decision model.

Decision models answer yes/no and pick-one questions through a different kind of request,
so the call is replaced by `ask_decision`, a small file the pull request adds to the project.
The fixed wording of the prompt becomes the question. The values it is filled with at run
time become the state. Anything the tool cannot be sure of is left out, with the reason.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping

from model_selector import safe_pr_python as py
from model_selector.ask_decision_template import URL, build_request
from model_selector.safe_pr_targets import LABELS, Edit, LeaveOut, SiteChange, Target

HELPER = "ask_decision"
KINDS = {"yes_no": "yes/no", "pick_one": "pick-one"}
NEW_FILE_REASON = "Your project already has something named ask_decision, so the tool could not add its own file with that name."

_OTHER_LIBRARY = "The recommended model needs a different kind of request, and the tool can only write it for code that uses OpenAI's or Anthropic's library."
_MORE_THAN_TEXT = "The code uses more of the reply than its text, and the recommended model returns only the answer."
_TAKEN_APART = "The code takes the reply apart, and the recommended model returns only the answer."
_NO_LIST = "The full list of allowed answers is not written in the fixed part of this prompt."
_NOT_CLEAR = "The tool cannot tell the fixed rules from the case in this prompt."
_WANTS_MORE = "The prompt asks for more than the answer itself, and the recommended model returns only the answer."
_ASYNC = "This call runs in the background (async), and the tool cannot write that form for the recommended model yet."

# Settings that only steer how a chat model writes. A decision model has no use for them.
_DROPPED = {"model", "messages", "system", "temperature", "top_p", "max_tokens", "max_completion_tokens", "seed", "timeout"}
_KEEPS_TEXT = {"strip", "lstrip", "rstrip", "lower", "upper", "casefold", "title", "capitalize", "removeprefix", "removesuffix"}
_READS_TEXT = {"startswith", "endswith"}
_PARSERS = {"loads", "literal_eval", "int", "float", "eval", "search", "match", "fullmatch", "findall", "split", "sub", "list", "tuple", "len"}
_YES_NO = re.compile(r"\b(yes)\b[\"'`]?\s*(?:/|\bor\b)\s*[\"'`]?\b(no)\b(?![\"'`]?,?\s*(?:/|\bor\b))", re.I)
_PICK_ONE = re.compile(r"\bPick one:[ \t]*", re.I)
_THIRD_ANSWER = re.compile(r"\b(?:or|say|answer|reply|respond|return|write|use)\b[^.?!\n]{0,15}\b(?:maybe|unsure|unknown|unclear|n/a)\b", re.I)
# "answer ESCALATE" or 'reply "needs review"': an answer that may be missing from the list.
_NAMED_ANSWER = re.compile(
    r"\b(?:answer|say|reply|respond|return|write|output)\s+(?:with\s+|only\s+|just\s+)*"
    r"(?:\"([^\"\n]{1,60})\"|'([^'\n]{1,60})'|`([^`\n]{1,60})`|(?!(?:only|just|with|exactly|strictly|either|one|the)\b)(?-i:([A-Z][A-Z_]{2,})))",
    re.I,
)
_EXTRA_OUTPUT = re.compile(
    r"\bjson\b|\bexplain|\bexplanation|\bjustif|\bconfidence|\breasoning\b|\bstep by step\b|\bfollowed by\b"
    r"|\b(?:give|state|include|add|provide|with)\b[^.?!\n]{0,20}\breasons?\b|\band (?:say )?why\b|\b(?:new|next|second|first) line\b",
    re.I,
)
_LONGEST_LABEL = 60
_GAP = "\x00"  # Stands for a run-time value when the fixed text is searched.


@dataclass
class _Text:
    value: str
    name: str = ""  # Set when the text is a named constant in the code.


@dataclass
class _Value:
    """Something the prompt is filled with at run time."""

    code: str  # As a Python expression.
    in_text: str  # As a field of an f-string, such as "{case}".
    name: str


def plan_decision(module: Any, item: dict[str, Any], call: Any) -> SiteChange:
    target: Target = item["target"]
    if call.kind not in {"openai", "anthropic"}:
        raise LeaveOut(_OTHER_LIBRARY)
    client = py._client_for(module, call)
    made_by = module.dotted(client.node.func)
    if made_by not in (py.OPENAI_CLIENTS if call.kind == "openai" else py.ANTHROPIC_CLIENTS):
        raise LeaveOut(_OTHER_LIBRARY)
    route = py._client_route(module, client.node, call.kind)
    if "Async" in made_by or isinstance(module.parents.get(call.node), ast.Await):
        raise LeaveOut(_ASYNC)
    timeout = _check_settings(module, call, client)
    _check_surroundings(module, call)
    old = _model_now(module, py._keyword(call.node, "model"))
    parts, unused = _prompt_parts(module, call)
    question, state_code, state_sample = _question_and_state(parts, item["sample"])
    searched = "".join(part.value if isinstance(part, _Text) else _GAP for part in parts)
    if _EXTRA_OUTPUT.search(searched):
        raise LeaveOut(_WANTS_MORE)
    answers = _answers(module, call, target.decision, searched, item["site"])
    _check_named_answers(searched, answers)
    options = answers if target.decision == "pick_one" else None

    settings = [f"model={_quoted(target.model)}", f"question={_question_code(question, wrap=False)}", f"state={state_code}"]
    if options:
        settings.append(f"options=[{', '.join(_quoted(option) for option in options)}]")
    elif answers != ["Yes", "No"]:
        settings.append(f"answers=({_quoted(answers[0])}, {_quoted(answers[1])})")
    if timeout is not None:
        settings.append(f"timeout={timeout}")

    replaced, renames = _reply_edits(module, call)
    edits = [Edit(module.start(replaced), module.end(replaced), _call_code(module, replaced, settings, question)), *renames]
    edits += _comment(module, call.node, target, answers)
    edits += _remove_unused(module, call.node, unused)
    request = {
        "shape": "decision",
        "provider": "openrouter",
        "url": URL,
        "key_env": target.key_env,
        "options": options,
        "body": build_request(target.model, "".join(part.value for part in question), state_sample, options),
    }
    return SiteChange(
        edits, old, target.model, LABELS[route], target.label, [target.key_env], request, decision=KINDS[target.decision],
        client=(client.name, getattr(client.owner, "name", "")), library=_root_name(client.node.func),
    )


# --- is this call simple enough? ---------------------------------------------------


def _check_settings(module: Any, call: Any, client: Any) -> Any:
    """Refuse settings that change what comes back. Returns the call's time limit, if it has one."""
    if call.node.args:
        raise LeaveOut("This call passes settings the tool cannot read.")
    for kw in call.node.keywords:
        if kw.arg is None:
            raise LeaveOut("This call passes settings the tool cannot read.")
        if kw.arg == "stream" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
            continue
        if kw.arg not in _DROPPED:
            raise LeaveOut(f"This call has a setting the recommended model does not take ({kw.arg}).")
    extra = sorted({str(kw.arg) for kw in client.node.keywords} - py.SAFE_CLIENT_SETTINGS - set(py.BASE_NAMES) - set(py.KEY_NAMES))
    if extra:  # Such as a company proxy, which the new request would not go through.
        raise LeaveOut(f"The connection has a setting the tool does not know how to carry over ({extra[0]}).")
    limit = py._keyword(call.node, "timeout") or py._keyword(client.node, "timeout")
    if limit is None:
        return None
    if isinstance(limit, ast.Constant) and type(limit.value) in {int, float}:
        return limit.value
    raise LeaveOut("This call passes a setting the tool cannot read (timeout).")


def _check_surroundings(module: Any, call: Any) -> None:
    if HELPER in module.names() | set(module.aliases) | _defined(module):
        if not _imports_helper(module.tree):
            raise LeaveOut(NEW_FILE_REASON)
    for node in ast.walk(module.tree):
        if isinstance(node, (ast.Name, ast.Attribute)):
            dotted = module.dotted(node)
            if dotted.startswith(("openai.", "anthropic.")) and dotted.endswith(("Error", "Exception")):
                raise LeaveOut("The code handles errors of the library it uses now, and those would no longer be raised.")
    node = module.parents.get(call.node)
    while node is not None and not isinstance(node, ast.stmt):
        if isinstance(node, (ast.FormattedValue, ast.Lambda)):
            raise LeaveOut("The tool could not work out how to change this call.")
        node = module.parents.get(node)


def _defined(module: Any) -> set[str]:
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    names = {node.name for node in ast.walk(module.tree) if isinstance(node, kinds)}
    return names | {node.arg for node in ast.walk(module.tree) if isinstance(node, ast.arg)}


def _imports_helper(tree: ast.Module) -> bool:
    return any(
        isinstance(node, ast.ImportFrom)
        and (node.module or "").rpartition(".")[2] == HELPER
        and any(alias.name == HELPER and not alias.asname for alias in node.names)
        for node in ast.walk(tree)
    )


def _model_now(module: Any, node: Any) -> str:
    text = py._literal_text(module, node)
    if not text:
        raise LeaveOut("The model name is not written in the code, so the tool cannot tell what this call uses now.")
    return text


# --- the prompt ------------------------------------------------------------------------


def _prompt_parts(module: Any, call: Any) -> tuple[list[Any], list[str]]:
    """The fixed and the run-time parts of the prompt, in order, and local names that are not needed any more."""
    contents: list[Any] = []
    inlined: list[ast.stmt] = []
    system = py._keyword(call.node, "system")
    if system is not None:
        contents.append(system)
    rows = py._keyword(call.node, "messages")
    if isinstance(rows, ast.Name):
        rows = _inline(module, call, rows, inlined)
    if not isinstance(rows, ast.List):
        raise LeaveOut(_NOT_CLEAR)
    roles = []
    for row in rows.elts:
        fields = {}
        if isinstance(row, ast.Dict):
            fields = {key.value: value for key, value in zip(row.keys, row.values) if isinstance(key, ast.Constant)}
        role = fields.get("role")
        if set(fields) != {"role", "content"} or len(row.keys) != 2 or not isinstance(role, ast.Constant):  # type: ignore[attr-defined]
            raise LeaveOut(_NOT_CLEAR)
        roles.append(role.value)
        contents.append(fields["content"])
    if roles.count("user") != 1 or roles[-1] != "user" or set(roles) - {"user", "system", "developer"}:
        raise LeaveOut("This call sends a conversation, and the recommended model answers a single question.")
    parts: list[Any] = []
    for content in contents:
        if parts:
            parts.append(_Text("\n\n"))
        parts += _parts(module, call, content, inlined, bool(inlined))
    if any("\x00" in part.value for part in parts if isinstance(part, _Text)):
        raise LeaveOut(_NOT_CLEAR)
    return parts, inlined  # type: ignore[return-value]


def _inline(module: Any, call: Any, node: ast.Name, inlined: list[ast.stmt]) -> Any:
    """The value of a local name that only holds this prompt, or None."""
    value = py._assigned_value(module, node)
    if value is None:
        return None
    statement = module.parents.get(value)
    if module.scope(statement) is not module.scope(call.node) or statement.lineno > call.node.lineno:
        raise LeaveOut(_NOT_CLEAR)
    loads = [n for n in ast.walk(module.tree) if isinstance(n, ast.Name) and n.id == node.id and isinstance(n.ctx, ast.Load)]
    if isinstance(value, ast.List) and len(loads) != 1:
        raise LeaveOut(_NOT_CLEAR)  # It may be added to before it is sent.
    if len(loads) == 1:
        inlined.append(statement)
    return value


def _parts(module: Any, call: Any, node: Any, inlined: list[ast.stmt], moved: bool) -> list[Any]:
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, str):
            raise LeaveOut(_NOT_CLEAR)
        return [_Text(node.value)]
    if isinstance(node, ast.JoinedStr):
        found: list[Any] = []
        for value in node.values:
            if not isinstance(value, ast.FormattedValue):
                found += _parts(module, call, value, inlined, moved)
                continue
            inner = value.value
            if value.conversion == -1 and value.format_spec is None and isinstance(inner, ast.Name):
                found += _parts(module, call, inner, inlined, moved)
                continue
            field = _value(module, call, inner, moved)
            if value.conversion != -1 or value.format_spec is not None:
                field.in_text = _field_code(value)
                field.code = f'f"{field.in_text}"'
            found.append(field)
        return found
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _parts(module, call, node.left, inlined, moved) + _parts(module, call, node.right, inlined, moved)
    if isinstance(node, ast.Name):
        if node.id in module.aliases:
            raise LeaveOut("Part of this prompt is set in another file, so the tool cannot see all of its rules.")
        value = py._assigned_value(module, node)
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return [_Text(value.value, name=node.id)]
        if isinstance(value, (ast.JoinedStr, ast.BinOp)):
            _inline(module, call, node, inlined)
            return _parts(module, call, value, inlined, True)
    return [_value(module, call, node, moved)]


def _value(module: Any, call: Any, node: Any, moved: bool) -> _Value:
    """A run-time value. When it is `moved` from an earlier line, it must still mean the same at the call."""
    names = [n for n in ast.walk(node) if isinstance(n, ast.Name)]
    refused = (ast.Await, ast.Yield, ast.YieldFrom, ast.NamedExpr, ast.Lambda, ast.Dict, ast.List, ast.Constant)
    if isinstance(node, refused) or any(isinstance(n, refused[:4]) for n in ast.walk(node)):
        raise LeaveOut(_NOT_CLEAR)
    if not any(_set_at_run_time(module, name) for name in names) or any(py._literal_text(module, name) for name in names):
        raise LeaveOut(_NOT_CLEAR)
    if any(_holds_wording(n) for n in ast.walk(node)):
        raise LeaveOut(_NOT_CLEAR)
    if moved:
        simple = (ast.Name, ast.Attribute, ast.Subscript, ast.Constant, ast.expr_context)
        if not all(isinstance(n, simple) for n in ast.walk(node)) or not all(_unchanged(module, call, name) for name in names):
            raise LeaveOut(_NOT_CLEAR)
    field = ast.FormattedValue(value=node, conversion=-1, format_spec=None)
    return _Value(ast.unparse(node), _field_code(field, strict=False), _plain_name(node))


def _holds_wording(node: ast.AST) -> bool:
    """True for fixed wording inside a larger expression, such as a template that is filled in."""
    if isinstance(node, ast.Attribute) and node.attr in {"format", "format_map", "substitute", "safe_substitute", "render"}:
        return True
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and bool(re.search(r"[A-Za-z]\s+[A-Za-z]", node.value))


def _field_code(field: ast.FormattedValue, strict: bool = True) -> str:
    """The field as f-string text that every Python version can read, or "" when there is none."""
    code = ast.unparse(field.value)
    spec = ""
    if field.format_spec is not None:
        values = getattr(field.format_spec, "values", [])
        if not all(isinstance(value, ast.Constant) for value in values):
            raise LeaveOut(_NOT_CLEAR)
        spec = "".join(str(value.value) for value in values)
    if any(mark in code + spec for mark in '"\\{}\n') or any(mark in code for mark in "!:"):
        if strict:
            raise LeaveOut(_NOT_CLEAR)
        return ""
    conversion = "" if field.conversion == -1 else "!" + chr(field.conversion)
    return "{" + code + conversion + (":" + spec if spec else "") + "}"


def _stores(module: Any, scope: ast.AST, name: str) -> list[ast.AST]:
    return [
        n
        for n in ast.walk(scope)
        if isinstance(n, ast.Name) and n.id == name and not isinstance(n.ctx, ast.Load) and module.scope(n) is scope
    ]


def _set_at_run_time(module: Any, name: ast.Name) -> bool:
    if name.id in module.aliases or py._literal_text(module, name) is not None:
        return False
    return any(name.id in py._parameters(scope) or _stores(module, scope, name.id) for scope in module.scopes(name))


def _unchanged(module: Any, call: Any, name: ast.Name) -> bool:
    """True when the name is set once, before it is used here, so it is the same at the call."""
    for scope in module.scopes(name):
        stores = _stores(module, scope, name.id)
        if name.id in py._parameters(scope):
            return not stores
        if stores:
            return len(stores) == 1 and stores[0].lineno < name.lineno  # type: ignore[attr-defined]
    return False


def _plain_name(node: ast.AST) -> str:
    word = ""
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
        word = str(node.slice.value)
    elif isinstance(node, ast.Attribute):
        word = node.attr
    else:
        word = next((n.id for n in ast.walk(node) if isinstance(n, ast.Name)), "")
    word = " ".join(re.findall(r"[A-Za-z0-9]+", word))
    return word if re.search(r"[A-Za-z]", word) else "value"


def _question_and_state(parts: list[Any], sample: str) -> tuple[list[_Text], str, str]:
    """The question, the state as code, and the state with an invented case filled in."""
    values = [part for part in parts if isinstance(part, _Value)]
    if not values:
        raise LeaveOut("The tool cannot see which part of this prompt is the case to decide on.")
    names: dict[int, str] = {}
    for value in values:
        name, number = value.name, 2
        while name in names.values():
            name, number = f"{value.name} {number}", number + 1
        names[id(value)] = name
    question: list[_Text] = []
    for index, part in enumerate(parts):
        if isinstance(part, _Text):
            question.append(_Text(part.value, part.name))
        elif len(values) > 1:
            question.append(_Text(f"({names[id(part)]})"))
        elif any(_visible(later) for later in parts[index + 1 :]) and any(_visible(earlier) for earlier in parts[:index]):
            question.append(_Text("(the case)"))
    question = _tidy(question)
    if not question:
        raise LeaveOut(_NOT_CLEAR)
    if len(values) == 1:
        return question, values[0].code, sample
    if not all(value.in_text for value in values):
        raise LeaveOut(_NOT_CLEAR)
    lines = "\\n".join(f"{names[id(value)]}: {value.in_text}" for value in values)
    return question, f'f"{lines}"', "\n".join(f"{names[id(value)]}: {sample}" for value in values)


def _visible(part: Any) -> bool:
    return isinstance(part, _Value) or bool(part.value.strip())


def _tidy(pieces: list[_Text]) -> list[_Text]:
    """Join neighbouring text, and drop blank space at both ends."""
    joined: list[_Text] = []
    for piece in pieces:
        if joined and not piece.name and not joined[-1].name:
            joined[-1] = _Text(joined[-1].value + piece.value)
        else:
            joined.append(piece)
    if joined and not joined[0].name:
        joined[0] = _Text(joined[0].value.lstrip())
    if joined and not joined[-1].name:
        joined[-1] = _Text(joined[-1].value.rstrip())
    return [piece for piece in joined if piece.value]


# --- the allowed answers -------------------------------------------------------------------


def _answers(module: Any, call: Any, kind: str, text: str, site: dict[str, Any]) -> list[str]:
    from model_selector.case_format import step_format

    if kind == "yes_no":
        found = _YES_NO.search(text)
        if not found or _THIRD_ANSWER.search(text):
            raise LeaveOut(_NO_LIST)
        written = [found.group(1), found.group(2)]
        if written[0].istitle() or written[1].istitle():
            written = ["Yes", "No"]  # Also for "Yes or no" at the start of a sentence.
        return _spelled_as_checked(module, call, [written, ["Yes", "No"], ["yes", "no"], ["YES", "NO"]])
    starts = list(_PICK_ONE.finditer(text))
    if len(starts) != 1:
        raise LeaveOut(_NO_LIST)
    listed = re.match(r"([^.\n\x00]+)(?:[.\n]|$)", text[starts[0].end() :])
    pieces = [piece.strip() for piece in listed.group(1).split(",")] if listed else []
    last = re.fullmatch(r"(?:(.+?) )?or (.+)", pieces[-1]) if pieces else None
    if last:
        pieces[-1:] = [piece.strip() for piece in last.groups() if piece]
    clear = all(re.fullmatch(r"[\w][\w /&+#-]*", piece) and len(piece) <= _LONGEST_LABEL and " or " not in piece for piece in pieces)
    if not clear or len(pieces) < 2 or len({piece.lower() for piece in pieces}) != len(pieces):
        raise LeaveOut(_NO_LIST)
    if site.get("prompt"):
        # The model was tested with the answers read from the scanned prompt, so both must agree.
        tested = step_format(SimpleNamespace(call_sites=[site], question="", task_type="pick_one"))["labels"]
        if [label.lower() for label in tested] != [piece.lower() for piece in pieces]:
            raise LeaveOut(_NO_LIST)
    return _spelled_as_checked(module, call, [pieces])


def _check_named_answers(text: str, answers: list[str]) -> None:
    """Refuse a prompt that names one more answer elsewhere, such as "if unsure, answer ESCALATE"."""
    allowed = {answer.lower() for answer in answers}
    for found in _NAMED_ANSWER.finditer(text):
        named = next(word for word in found.groups() if word)
        if named.strip(" .,").lower() not in allowed:
            raise LeaveOut(_NO_LIST)


def _spelled_as_checked(module: Any, call: Any, spellings: list[list[str]]) -> list[str]:
    """The answers, written the way the code compares them."""
    scope = module.scope(call.node)
    near = {id(node) for node in ast.walk(scope)}
    prompt = {id(node) for node in ast.walk(call.node)}
    words: set[str] = set()
    if not _changes_case(scope):
        words |= {word for node in ast.walk(scope) if id(node) not in prompt for word in _word(node)}
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Compare) and id(node) not in near and not _changes_case(node):
            words |= {word for part in ast.walk(node) for word in _word(part)}
    for answers in spellings:
        known = {answer.lower(): answer for answer in answers}
        if len(spellings) > 1:  # Yes/no answers are often checked by their first letter.
            known.update({answer[0].lower(): answer[0] for answer in answers})
        if all(word == known.get(word.lower(), word) for word in words):
            return answers
    raise LeaveOut("The code checks for answers that are written differently from the ones in the prompt.")


def _word(node: ast.AST) -> list[str]:
    return [node.value.strip()] if isinstance(node, ast.Constant) and isinstance(node.value, str) else []


def _changes_case(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Attribute) and n.attr in {"lower", "upper", "casefold", "title", "capitalize"} for n in ast.walk(node))


# --- the reply -----------------------------------------------------------------------------


def _reply_edits(module: Any, call: Any) -> tuple[ast.AST, list[Edit]]:
    """What `ask_decision(...)` replaces, and edits that make later lines read the answer directly."""
    direct = _text_of(module, call.kind, call.node)
    if direct is not None:
        _check_text_use(module, direct, set())
        return direct, []
    statement = module.parents.get(call.node)
    if not isinstance(statement, ast.Assign) or len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
        raise LeaveOut(_MORE_THAN_TEXT)
    name, scope = statement.targets[0].id, module.scope(statement)
    if len(_stores(module, scope, name)) != 1 or (isinstance(scope, ast.Module) and module.used_elsewhere(name)):
        raise LeaveOut(_MORE_THAN_TEXT)
    edits = []
    for load in _loads(scope, name):
        text = _text_of(module, call.kind, load)
        if text is None:
            raise LeaveOut(_MORE_THAN_TEXT)
        _check_text_use(module, text, set())
        edits.append(Edit(module.start(text), module.end(text), name))
    if not edits:
        raise LeaveOut(_MORE_THAN_TEXT)
    return call.node, edits


def _loads(scope: ast.AST, name: str) -> list[ast.Name]:
    return [n for n in ast.walk(scope) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)]


def _text_of(module: Any, kind: str, node: ast.AST) -> ast.AST | None:
    """The `.choices[0].message.content` or `.content[0].text` around a reply, or None."""
    for step in ("choices", 0, "message", "content") if kind == "openai" else ("content", 0, "text"):
        parent = module.parents.get(node)
        if step == 0:
            fits = isinstance(parent, ast.Subscript) and parent.value is node and isinstance(parent.slice, ast.Constant) and parent.slice.value == 0
        else:
            fits = isinstance(parent, ast.Attribute) and parent.attr == step
        if not fits:
            return None
        node = parent
    return node


def _check_text_use(module: Any, node: ast.AST, seen: set[str]) -> None:
    """Refuse code that expects more in the text than the answer, such as JSON."""
    while True:
        parent = module.parents.get(node)
        if isinstance(parent, ast.Attribute):
            if parent.attr in _READS_TEXT:
                return
            if parent.attr not in _KEEPS_TEXT:
                raise LeaveOut(_TAKEN_APART)
            node = module.parents.get(parent)
        elif isinstance(parent, (ast.BoolOp, ast.IfExp)):
            node = parent
        else:
            break
    if isinstance(parent, ast.Call) and node is not parent.func:
        called = parent.func.attr if isinstance(parent.func, ast.Attribute) else getattr(parent.func, "id", "")
        if called in _PARSERS:
            raise LeaveOut(_TAKEN_APART)
    if (isinstance(parent, ast.Subscript) and parent.value is node) or isinstance(parent, (ast.For, ast.comprehension, ast.Starred)):
        raise LeaveOut(_TAKEN_APART)
    if isinstance(parent, ast.Assign):
        for target in parent.targets:
            if isinstance(target, (ast.Tuple, ast.List)):
                raise LeaveOut(_TAKEN_APART)
            if isinstance(target, ast.Name) and target.id not in seen:
                seen.add(target.id)
                for load in _loads(module.scope(parent), target.id):
                    _check_text_use(module, load, seen)


# --- writing the new code ------------------------------------------------------------------


def _quoted(text: str) -> str:
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\x7f")


def _question_code(question: list[_Text], *, wrap: bool) -> str:
    if not wrap:
        return " + ".join(piece.name or _quoted(piece.value) for piece in question)
    rows = []
    for index, piece in enumerate(question):
        lines = [piece.name] if piece.name else [_quoted(line) for line in re.findall(r"[^\n]*\n+|[^\n]+", piece.value)]
        rows += [("+ " if index else "") + lines[0], *lines[1:]]
    return "\n".join(rows)


def _call_code(module: Any, node: ast.AST, settings: list[str], question: list[_Text]) -> str:
    line = module.ast_lines[node.lineno - 1]  # type: ignore[attr-defined]
    flat = f"{HELPER}({', '.join(settings)})"
    if len(line[: len(line) - len(line.lstrip())]) + len(flat) <= 90:
        return flat
    newline = "\r\n" if "\r\n" in module.source else "\n"
    indent = line[: len(line) - len(line.lstrip())]
    rows = []
    for setting in settings:
        wrapped = _question_code(question, wrap=True).split("\n") if setting.startswith("question=") else []
        if len(wrapped) > 1:
            rows += ["    question=(", *("        " + row for row in wrapped), "    ),"]
        else:
            rows.append(f"    {setting},")
    return newline.join([f"{HELPER}(", *(indent + row for row in rows), indent + ")"])


def _statement(module: Any, node: ast.AST) -> ast.stmt:
    while not isinstance(node, ast.stmt):
        node = module.parents[node]
    return node


def _comment(module: Any, node: ast.AST, target: Target, answers: list[str]) -> list[Edit]:
    from model_selector.report.render import plain_model_name

    statement = _statement(module, node)
    start = module.starts[statement.lineno - 1]
    indent = module.source[start : module.start(statement)]
    if indent.strip():
        return []
    newline = "\r\n" if "\r\n" in module.source else "\n"
    kind = KINDS[target.decision]
    text = f"# Sends your rules and the case as a {kind} question to {plain_model_name(target.model)} on {target.label}."
    lines = [text] if target.decision == "pick_one" else [text, f'# Returns "{answers[0]}" or "{answers[1]}".']
    return [Edit(start, start, "".join(f"{indent}{line}{newline}" for line in lines))]


def _remove_unused(module: Any, node: ast.AST, statements: list[ast.stmt]) -> list[Edit]:
    """Take out the lines that only built the old prompt."""
    edits = []
    for statement in statements:
        parent = module.parents.get(statement)
        body = next((rows for _, rows in ast.iter_fields(parent) if isinstance(rows, list) and statement in rows), [])
        start, end = module.starts[statement.lineno - 1], module.starts[statement.end_lineno]
        before = module.source[start : module.start(statement)]
        after = module.source[module.end(statement) : end]
        if len(body) - len([row for row in body if row in statements]) >= 1 and not before.strip() and not after.strip():
            edits.append(Edit(start, end, ""))
    return edits


# --- the new file --------------------------------------------------------------------------


def helper_source() -> str:
    from model_selector import ask_decision_template

    return Path(ask_decision_template.__file__).read_text(encoding="utf-8")


def helper_path(rel: str) -> str:
    """The new file goes next to the code that uses it."""
    return Path(rel).with_name(HELPER + ".py").as_posix()


def helper_state(repo: Path, rel: str) -> str:
    """"missing", "present" when it is the same file, or "taken"."""
    path = repo / helper_path(rel)
    if path.with_suffix("").exists():
        return "taken"
    if not path.exists() and not path.is_symlink():
        return "missing"
    try:
        same = path.read_bytes().decode("utf-8").replace("\r\n", "\n") == helper_source()
    except (OSError, UnicodeDecodeError):
        same = False
    return "present" if same and not path.is_symlink() else "taken"


def add_helper_import(source: str, repo: Path, rel: str) -> str:
    """Import the new file the way this project imports its own files."""
    tree = ast.parse(source)
    if _imports_helper(tree):
        return source
    folder = (repo / rel).parent
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
    relative = any(isinstance(node, ast.ImportFrom) and node.level for node in imports)
    if relative and "ImportError" not in source:
        lines = [f"from .{HELPER} import {HELPER}"]
    elif not relative and folder == repo and not (folder / "__init__.py").exists():
        lines = [f"from {HELPER} import {HELPER}"]
    else:  # It may run as a script or as part of a package, so allow both.
        lines = ["try:", f"    from .{HELPER} import {HELPER}", "except ImportError:", f"    from {HELPER} import {HELPER}"]
    newline = "\r\n" if "\r\n" in source else "\n"
    after = 0
    for node in tree.body:
        text = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        if not text and not isinstance(node, (ast.Import, ast.ImportFrom)):
            break
        after = node.end_lineno or after
    rows = py._lines(source)
    while after < len(rows) and after == sum(row.startswith("#") for row in rows[:after]) and rows[after].startswith("#"):
        after += 1  # Stay below a first line such as "#!/usr/bin/env python3".
    if len(lines) > 1:
        lines = ["", *lines]
    if after < len(rows) and rows[after].strip():
        lines.append("")
    rows.insert(after, "".join(line + newline for line in lines))
    return "".join(rows)



# --- the old connection --------------------------------------------------------------------


def _root_name(node: ast.AST) -> str:
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


def remove_old_connections(source: str, changes: Iterable[SiteChange], rel: str, files: Mapping[str, str]) -> tuple[str, bool]:
    """Take out connections that nothing uses any more, with their import, because making one without its key fails.

    `source` is the changed file. Also returns True when a connection had to stay."""
    changes = [change for change in changes if change.decision]
    kept = False
    for name, owner in dict.fromkeys(change.client for change in changes if change.client[0]):
        module = _module(source)
        found = _connection(module, name, owner)
        if found is None:
            continue
        settings = {node.id for node in ast.walk(found.value) if isinstance(node, ast.Name)}  # type: ignore[attr-defined]
        in_function = isinstance(module.scope(found), (ast.FunctionDef, ast.AsyncFunctionDef)) and not name.startswith("self.")
        removed = None
        if not _still_read(module, name, found) and (in_function or not _read_by_other_files(name, rel, files)):
            removed = _without(module, found)
        if removed is None:
            base = py._literal_text(module, py._keyword(found.value, *py.BASE_NAMES))  # type: ignore[attr-defined]
            kept = kept or not (base and "openrouter.ai" in base)  # On OpenRouter it uses the same key as the new request.
            continue
        source = removed
        for setting in sorted(settings):  # Such as KEY = os.environ["OPENAI_API_KEY"], which fails without the key too.
            module = _module(source)
            stores = [n for n in ast.walk(module.tree) if isinstance(n, ast.Name) and n.id == setting and isinstance(n.ctx, ast.Store)]
            line = module.parents.get(stores[0]) if len(stores) == 1 else None
            if isinstance(line, (ast.Assign, ast.AnnAssign)) and py._env_read(module, line.value):
                if not _still_read(module, setting, line) and not _read_by_other_files(setting, rel, files):
                    source = _without(module, line) or source
    for library in dict.fromkeys(change.library for change in changes if change.library):
        source = _without_import(source, library, rel, files)
    return source, kept


def _module(source: str) -> Any:
    return py._Module(source, ast.parse(source), lambda _name: False, False)


def _connection(module: Any, name: str, owner: str) -> ast.stmt | None:
    """The line that makes the connection."""
    for node in ast.walk(module.tree):
        if not py._is_plain_assign(node) or module.dotted(node.value.func) not in py.OPENAI_CLIENTS | py.ANTHROPIC_CLIENTS:
            continue
        if ast.unparse(py._targets(node)[0]) != name:
            continue
        scope = module.scope(node)
        while name.startswith("self.") and not isinstance(scope, (ast.ClassDef, ast.Module)):
            scope = module.scope(scope)
        if getattr(scope, "name", "") == owner:
            return node  # type: ignore[no-any-return]
    return None


def _still_read(module: Any, name: str, statement: ast.stmt) -> bool:
    bare = name.removeprefix("self.")
    scope = module.scope(statement)
    inside = scope if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)) and bare == name else module.tree
    for node in ast.walk(inside):
        if isinstance(node, ast.Name) and node.id == bare and not isinstance(node.ctx, ast.Store) and bare == name:
            return True
        if isinstance(node, ast.Attribute) and node.attr == bare and not isinstance(node.ctx, ast.Store):
            return True
        if isinstance(node, ast.Constant) and node.value == bare:
            return True  # Named in __all__ or read with getattr.
        if isinstance(node, (ast.Global, ast.Nonlocal)) and bare in node.names:
            return True
    return False


def _read_by_other_files(name: str, rel: str, files: Mapping[str, str]) -> bool:
    """True when another file, a test included, takes this name from the changed file."""
    bare = name.removeprefix("self.")
    stem = Path(rel).parent.name if Path(rel).stem == "__init__" else Path(rel).stem
    words = [re.compile(rf"\b{re.escape(word)}\b") for word in (stem, bare)]
    for other, text in files.items():
        if other == rel or not other.endswith(".py") or not all(word.search(text) for word in words):
            continue
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            return True
        nodes = list(ast.walk(tree))
        called = {stem}
        for node in nodes:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                called |= {alias.asname for alias in node.names if alias.asname and alias.name.split(".")[-1] == stem}
                if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] == stem:
                    if any(alias.name in {bare, "*"} for alias in node.names):
                        return True
        extends = any(isinstance(node, ast.ClassDef) and node.bases for node in nodes)
        for node in nodes:
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value == bare or re.search(rf"\b{re.escape(stem)}\.(?:\w+\.)?{re.escape(bare)}\b", node.value):
                    return True  # Replaced by a test, or read with getattr.
            if isinstance(node, ast.Attribute) and node.attr == bare:
                holder = node.value.attr if isinstance(node.value, ast.Attribute) else getattr(node.value, "id", "")
                if holder in called or (name != bare and (holder != "self" or extends)):
                    return True
    return False


def _without(module: Any, statement: ast.AST, instead: str = "") -> str | None:
    """The source without this statement, or None when it shares its line with other code."""
    source = module.source
    start, end = module.starts[statement.lineno - 1], module.starts[statement.end_lineno]  # type: ignore[attr-defined]
    before = source[start : module.start(statement)]
    after = source[module.end(statement) : end].strip()
    if before.strip() or (after and not after.startswith("#")):
        return None
    newline = "\r\n" if "\r\n" in source else "\n"
    parent = module.parents.get(statement)
    body = next((rows for _, rows in ast.iter_fields(parent) if isinstance(rows, list) and statement in rows), [])
    if not instead and len(body) == 1 and not isinstance(parent, ast.Module):
        instead = "pass"
    if instead:
        return source[:start] + before + instead + newline + source[end:]
    head, tail = source[:start], source[end:]
    if not before:  # Leave no double gap where the line was.
        above = len(re.search(r"(?:\r?\n)*$", head).group(0).split("\n")) - 2  # type: ignore[union-attr]
        below = len(re.match(r"(?:\r?\n)*", tail).group(0).split("\n")) - 1  # type: ignore[union-attr]
        if not head.strip():
            tail = tail.lstrip("\r\n")
        elif above > 0 and below > 0:
            head, tail = head.rstrip("\r\n") + newline * (max(above, below) + 1), tail.lstrip("\r\n")
    return head + tail  # type: ignore[no-any-return]


def _without_import(source: str, name: str, rel: str, files: Mapping[str, str]) -> str:
    module = _module(source)
    if any(isinstance(node, ast.Name) and node.id == name for node in ast.walk(module.tree)):
        return source
    for node in ast.walk(module.tree):  # Named in __all__ or in an annotation written as text.
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.fullmatch(r"[\w.\[\], |]+", node.value):
            if re.search(rf"\b{re.escape(name)}\b", node.value) and not isinstance(module.parents.get(node), ast.Expr):
                return source
    if _read_by_other_files(name, rel, files):
        return source
    for node in ast.walk(module.tree):
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        rest = [alias for alias in node.names if (alias.asname or alias.name) != name]
        if len(rest) == len(node.names):
            continue
        if not rest:
            return _without(module, node) or source
        if "#" in module.text(node):
            return source
        node.names = rest
        return _without(module, node, instead=ast.unparse(node)) or source
    return source
