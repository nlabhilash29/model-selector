"""Edit Python model calls so the new model is asked for in the right place.

Every edit is planned on the syntax tree. A call is left out, with a reason, when the
tool cannot see where the request goes or cannot prove that other calls stay as they are.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Callable

from model_selector.safe_pr_targets import (
    CHAT_BASES,
    LABELS,
    MESSAGES_BASES,
    Edit,
    LeaveOut,
    SiteChange,
    Target,
    chat_request,
    host_route,
    litellm_model,
    litellm_route,
    messages_request,
)

OPENAI_CLIENTS = {"openai.OpenAI", "openai.AsyncOpenAI"}
ANTHROPIC_CLIENTS = {"anthropic.Anthropic", "anthropic.AsyncAnthropic"}
CHAT_OPENAI = {"langchain_openai.ChatOpenAI", "langchain_openai.chat_models.ChatOpenAI"}
CHAT_ANTHROPIC = {"langchain_anthropic.ChatAnthropic", "langchain_anthropic.chat_models.ChatAnthropic"}
HTTP_POSTS = {"requests.post", "httpx.post"}
BASE_NAMES = ("base_url", "openai_api_base", "anthropic_api_url")
KEY_NAMES = ("api_key", "openai_api_key", "anthropic_api_key")
SAFE_CLIENT_SETTINGS = {"timeout", "max_retries", "request_timeout", "default_request_timeout", "verbose"}
# Settings that do not change what the service is asked to do.
UNSENT = {"timeout", "request_timeout", "stream", "stream_options", "user", "num_retries", "max_retries", "verbose", "streaming"}
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.Module)


def plan_python(
    source: str,
    items: list[dict[str, Any]],
    *,
    other_lines: set[int],
    used_elsewhere: Callable[[str], bool],
    litellm_settings: bool = False,
) -> list[SiteChange | Exception]:
    """Plan every requested change in one file. Each item has `site`, `target`, `step` and `sample`."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return [LeaveOut("The tool could not read this file.") for _ in items]
    module = _Module(source, tree, used_elsewhere, litellm_settings)
    calls: list[Any] = []
    for item in items:
        try:
            if int(item["site"].get("line") or 0) in other_lines:
                raise LeaveOut("Another step uses this same call and is not changing.")
            calls.append(_find_call(module, item))
        except Exception as exc:  # noqa: BLE001 — turned into a reason below
            calls.append(_as_reason(exc))
    _refuse_conflicts(items, calls)
    results: list[SiteChange | Exception] = []
    for item, call in zip(items, calls):
        if isinstance(call, Exception):
            results.append(call)
            continue
        try:
            results.append(_plan_call(module, item, call, items, calls))
        except Exception as exc:  # noqa: BLE001
            results.append(_as_reason(exc))
    return results


def finish_python(source: str) -> str:
    """Import os if the new code needs it, and refuse a result that does not compile."""
    tree = ast.parse(source)
    if "os.environ" in source and not _imports_os(tree):
        source = _add_import_os(source, tree)
    compile(source, "<changed>", "exec", dont_inherit=True)
    return source


def _as_reason(exc: Exception) -> Exception:
    return exc if isinstance(exc, LeaveOut) else LeaveOut("The tool could not work out how to change this call.")


def _lines(source: str) -> list[str]:
    """Split where the syntax tree counts a new line, which is not everywhere splitlines() does."""
    return re.split(r"(?<=\n)|(?<=\r)(?!\n)", source)


class _Module:
    def __init__(self, source: str, tree: ast.Module, used_elsewhere, litellm_settings: bool) -> None:
        self.source = source
        self.tree = tree
        self.used_elsewhere = used_elsewhere
        self.litellm_settings = litellm_settings
        self.starts = [0]
        self.ast_lines = _lines(source)
        for line in self.ast_lines:
            self.starts.append(self.starts[-1] + len(line))
        self.parents: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                self.parents[child] = node
        self.aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.aliases[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for alias in node.names:
                    self.aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"

    def offset(self, line: int, column: int) -> int:
        text = self.ast_lines[line - 1]
        return self.starts[line - 1] + len(text.encode("utf-8")[:column].decode("utf-8"))

    def start(self, node: ast.AST) -> int:
        return self.offset(node.lineno, node.col_offset)  # type: ignore[attr-defined]

    def end(self, node: ast.AST) -> int:
        return self.offset(node.end_lineno, node.end_col_offset)  # type: ignore[attr-defined]

    def text(self, node: ast.AST) -> str:
        return self.source[self.start(node) : self.end(node)]

    def dotted(self, node: ast.AST) -> str:
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return ""
        parts.append(self.aliases.get(node.id, node.id))
        return ".".join(reversed(parts))

    def scope(self, node: ast.AST) -> ast.AST:
        node = self.parents.get(node, self.tree)
        while not isinstance(node, SCOPES):
            node = self.parents.get(node, self.tree)
        return node

    def scopes(self, node: ast.AST) -> list[ast.AST]:
        """The function the node is in, then the ones around it, then the file. Class bodies are not seen from inside."""
        found = []
        current = self.scope(node)
        first = True
        while True:
            if first or not isinstance(current, ast.ClassDef):
                found.append(current)
            first = False
            if isinstance(current, ast.Module):
                return found
            current = self.scope(current)

    def names(self) -> set[str]:
        return {node.id for node in ast.walk(self.tree) if isinstance(node, ast.Name)} | {
            node.attr for node in ast.walk(self.tree) if isinstance(node, ast.Attribute)
        }


class _Call:
    """A model call, and the object it is made on."""

    def __init__(self, kind: str, node: ast.Call, receiver: ast.AST | None) -> None:
        self.kind = kind
        self.node = node
        self.receiver = receiver


class _Client:
    def __init__(self, node: ast.Call, statement: ast.stmt | None, name: str, owner: ast.AST | None) -> None:
        self.node = node
        self.statement = statement
        self.name = name  # "client" or "self.client"; empty when made on the spot
        self.owner = owner


def _find_call(module: _Module, item: dict[str, Any]) -> _Call:
    site = item["site"]
    if site.get("config_file") or site.get("sdk") in {"wrapper", "declared"}:
        raise LeaveOut("This call goes through your own helper code, so the tool cannot see where the request is sent.")
    line = int(site.get("line") or 0)
    found = []
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Call) and node.lineno == line:
            call = _classify(module, node)
            if call:
                found.append(call)
    if len(found) != 1:
        raise LeaveOut("The tool could not find a model call it knows how to change on this line.")
    return found[0]


def _classify(module: _Module, node: ast.Call) -> _Call | None:
    func = node.func
    dotted = module.dotted(func)
    if dotted in {"litellm.completion", "litellm.acompletion"}:
        return _Call("litellm", node, None)
    if dotted in HTTP_POSTS:
        return _Call("http", node, None)
    path = []
    while isinstance(func, ast.Attribute):
        path.append(func.attr)
        if path == ["create", "completions", "chat"]:
            return _Call("openai", node, func.value)
        if path == ["create", "messages"] and not (isinstance(func.value, ast.Attribute) and func.value.attr == "beta"):
            return _Call("anthropic", node, func.value)
        if path[0] in {"invoke", "ainvoke"} and len(path) == 1:
            return _Call("langchain", node, func.value)
        func = func.value
    return None


def _refuse_conflicts(items: list[dict[str, Any]], calls: list[Any]) -> None:
    for index, call in enumerate(calls):
        if isinstance(call, Exception):
            continue
        for other, second in enumerate(calls):
            if other == index or not isinstance(second, _Call) or second.node is not call.node:
                continue
            if (items[other]["target"].provider, items[other]["target"].model) != (items[index]["target"].provider, items[index]["target"].model):
                reason = LeaveOut("Two steps share this call, and different models were best for them.")
                calls[index] = calls[other] = reason
                break


def _plan_call(module: _Module, item: dict[str, Any], call: _Call, items: list[dict[str, Any]], calls: list[Any]) -> SiteChange:
    if item["target"].decision:
        from model_selector.safe_pr_decision import plan_decision

        return plan_decision(module, item, call)
    if call.kind == "litellm":
        return _plan_litellm(module, item, call)
    if call.kind == "http":
        return _plan_http(module, item, call)
    return _plan_client(module, item, call, items, calls)


# --- litellm -----------------------------------------------------------------


def _plan_litellm(module: _Module, item: dict[str, Any], call: _Call) -> SiteChange:
    target: Target = item["target"]
    blocked = {"api_base", "base_url", "api_key", "custom_llm_provider", "api_version", "fallbacks", "model_list"}
    names = {kw.arg for kw in call.node.keywords}
    if names & blocked or module.litellm_settings:
        raise LeaveOut("This code sets its own address or key for litellm, so the tool cannot tell where a new model would be sent.")
    model_node = _keyword(call.node, "model") or (call.node.args[0] if call.node.args else None)
    if len(call.node.args) > 2:
        raise LeaveOut("This call passes settings the tool cannot read.")
    messages = _keyword(call.node, "messages") or (call.node.args[1] if len(call.node.args) > 1 else None)
    new = litellm_model(target)
    old, edits = _model_edits(module, model_node, new)
    body = _body(module, call.node.keywords, skip={"model", "messages", "drop_params"})
    body["messages"] = _messages(module, messages, item["sample"])
    if target.provider == "anthropic":
        request = messages_request(target, {"max_tokens": 4096, **body})
        request["shape"] = "messages-any"
        body_messages = [row for row in body["messages"] if row["role"] != "system"]
        request["body"]["messages"] = body_messages or body["messages"]
    else:
        request = chat_request(target, body)
    route = litellm_route(old)
    return SiteChange(edits, old, new, LABELS.get(route, route), target.label, [target.key_env], request)


# --- plain HTTP --------------------------------------------------------------


def _plan_http(module: _Module, item: dict[str, Any], call: _Call) -> SiteChange:
    target: Target = item["target"]
    url_node = _keyword(call.node, "url") or (call.node.args[0] if call.node.args else None)
    url = _literal_text(module, url_node)
    if not url or host_route(url) != target.provider or not url.rstrip("/").endswith("/chat/completions"):
        raise LeaveOut("The tool cannot tell how this web request should reach the new model.")
    body_node = _keyword(call.node, "json")
    if not isinstance(body_node, ast.Dict) or any(key is None for key in body_node.keys):
        raise LeaveOut("The tool cannot see everything this web request sends.")
    fields = {key.value: value for key, value in zip(body_node.keys, body_node.values) if isinstance(key, ast.Constant)}
    if len(fields) != len(body_node.keys):
        raise LeaveOut("The tool cannot see everything this web request sends.")
    old, edits = _model_edits(module, fields.get("model"), target.model)
    body = {
        name: _value(module, node, name)
        for name, node in fields.items()
        if name not in {"model", "messages", "stream", "stream_options", "user"}
    }
    body["messages"] = _messages(module, fields.get("messages"), item["sample"])
    headers = _keyword(call.node, "headers")
    bearer = f'"Authorization": "Bearer " + os.environ.get("{target.key_env}", "")'
    if headers is None:
        edits.append(Edit(module.end(body_node), module.end(body_node), ", headers={" + bearer + "}"))
    else:
        shown = headers if isinstance(headers, ast.Dict) else _assigned_value(module, headers)
        if not isinstance(shown, ast.Dict) or any(key is None for key in shown.keys):
            raise LeaveOut("The tool cannot see which key this web request uses.")
        names = {str(key.value).lower() for key in shown.keys if isinstance(key, ast.Constant)}
        if "authorization" not in names:
            if shown is not headers:
                raise LeaveOut("The tool cannot see which key this web request uses.")
            joiner = ", " if shown.keys else ""
            edits.append(Edit(module.start(shown) + 1, module.start(shown) + 1, bearer + joiner))
    return SiteChange(edits, old, target.model, target.label, target.label, [target.key_env], chat_request(target, body))


# --- SDK clients and LangChain ------------------------------------------------


def _plan_client(module: _Module, item: dict[str, Any], call: _Call, items: list[dict[str, Any]], calls: list[Any]) -> SiteChange:
    target: Target = item["target"]
    client = _client_for(module, call)
    made_by = module.dotted(client.node.func)
    langchain = call.kind == "langchain"
    if made_by in (CHAT_OPENAI if langchain else OPENAI_CLIENTS) and call.kind in {"openai", "langchain"}:
        family = "openai"
    elif made_by in (CHAT_ANTHROPIC if langchain else ANTHROPIC_CLIENTS) and call.kind in {"anthropic", "langchain"}:
        family = "anthropic"
    else:
        raise LeaveOut("This call uses a connection the tool does not know how to change.")
    if client.node.args or any(kw.arg is None for kw in client.node.keywords):
        raise LeaveOut("The connection is set up with settings the tool cannot read.")
    route = _client_route(module, client.node, family)
    request = _client_request(module, item, call, client, family)
    if langchain:
        model_node = _keyword(client.node, "model") or _keyword(client.node, "model_name")
    else:
        model_node = _keyword(call.node, "model")
    old, model_edits = _model_edits(module, model_node, target.model)
    change = SiteChange(model_edits, old, target.model, LABELS[route], target.label, [target.key_env], request)
    rewire = route != target.provider
    if not rewire and not langchain:
        key = _keyword(client.node, *KEY_NAMES)
        name = _env_read(module, key) if key is not None else None
        change.env_vars = [name] if name else [target.key_env]
        return change
    if rewire:
        allowed = SAFE_CLIENT_SETTINGS | set(BASE_NAMES) | set(KEY_NAMES)
        if langchain:
            allowed |= {"model", "model_name", "temperature", "max_tokens", "streaming", "top_p", "stop", "seed"}
        extra = sorted({str(kw.arg) for kw in client.node.keywords} - allowed)
        if extra:
            raise LeaveOut(f"The connection has a setting the tool does not know how to carry over ({extra[0]}).")
    if _only_used_by(module, client, item, items, calls, same_model=langchain):
        change.edits = list(model_edits)
        if rewire:
            change.edits += _rewire_edits(module, client.node, family, target)
        return change
    change.edits = _separate_client(module, client, call, item, family, target, rewire, langchain, model_edits)
    return change


def _client_for(module: _Module, call: _Call) -> _Client:
    receiver = call.receiver
    if isinstance(receiver, ast.Call):
        return _Client(receiver, None, "", None)
    if isinstance(receiver, ast.Name):
        for scope in module.scopes(receiver):
            if receiver.id in _parameters(scope):
                raise LeaveOut("The connection is passed in from other code, so the tool cannot see where it goes.")
            stores = [
                node
                for node in ast.walk(scope)
                if isinstance(node, ast.Name) and node.id == receiver.id and not isinstance(node.ctx, ast.Load) and module.scope(node) is scope
            ]
            if not stores:
                continue
            statement = module.parents.get(stores[0])
            if len(stores) != 1 or not _is_plain_assign(statement):
                raise LeaveOut("The connection is set up in more than one way in this file.")
            return _Client(statement.value, statement, receiver.id, scope)  # type: ignore[union-attr]
        raise LeaveOut("The connection is set up in another file, so the tool cannot see where it goes.")
    if isinstance(receiver, ast.Attribute) and isinstance(receiver.value, ast.Name) and receiver.value.id == "self":
        owner = module.parents.get(receiver)
        while owner is not None and not isinstance(owner, ast.ClassDef):
            owner = module.parents.get(owner)
        stores = [
            node
            for node in ast.walk(owner or module.tree)
            if isinstance(node, ast.Attribute)
            and node.attr == receiver.attr
            and not isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        ]
        statement = module.parents.get(stores[0]) if stores else None
        if owner is None or len(stores) != 1 or not _is_plain_assign(statement):
            raise LeaveOut("The tool cannot see how this connection is set up.")
        return _Client(statement.value, statement, f"self.{receiver.attr}", owner)  # type: ignore[union-attr]
    raise LeaveOut("The tool cannot see how this connection is set up.")


def _is_plain_assign(statement: Any) -> bool:
    if isinstance(statement, ast.Assign):
        return len(statement.targets) == 1 and isinstance(statement.value, ast.Call)
    return isinstance(statement, ast.AnnAssign) and isinstance(statement.value, ast.Call)


def _parameters(scope: ast.AST) -> set[str]:
    if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        return set()
    args = scope.args
    every = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    return {arg.arg for arg in every if arg is not None}


def _client_route(module: _Module, node: ast.Call, family: str) -> str:
    base = _keyword(node, *BASE_NAMES)
    if base is None:
        return family
    url = _literal_text(module, base)
    route = host_route(url) if url else None
    if route is None:
        raise LeaveOut("This code sends its requests to an address of your own, so the tool did not redirect it.")
    return route


def _client_request(module: _Module, item: dict[str, Any], call: _Call, client: _Client, family: str) -> dict[str, Any]:
    target: Target = item["target"]
    sample = item["sample"]
    if call.kind == "langchain":
        body = _body(module, client.node.keywords, skip={"model", "model_name", *BASE_NAMES, *KEY_NAMES})
        if [kw for kw in call.node.keywords if kw.arg != "input"]:
            raise LeaveOut("This call passes settings the tool cannot read.")
        prompt = call.node.args[0] if call.node.args else _keyword(call.node, "input")
        body["messages"] = [{"role": "user", "content": _with_sample(_text_in(prompt), sample)}]
        if family == "openai" and "max_tokens" in body:
            body["max_completion_tokens"] = body.pop("max_tokens")
    else:
        if call.node.args:
            raise LeaveOut("This call passes settings the tool cannot read.")
        body = _body(module, call.node.keywords, skip={"model", "messages", "system"})
        body["messages"] = _messages(module, _keyword(call.node, "messages"), sample)
        system = _keyword(call.node, "system")
        if system is not None:
            body["system"] = _text_in(system) or "Follow the instructions."
    if family == "openai":
        return chat_request(target, body)
    if "max_tokens" not in body:
        if call.kind != "langchain":
            raise LeaveOut("This call passes settings the tool cannot read.")
        body["max_tokens"] = 4096  # What the library sends when nothing is set.
    return messages_request(target, body)


def _only_used_by(module: _Module, client: _Client, item, items, calls, *, same_model: bool) -> bool:
    """True when every use of this connection in the repository is a call that is moving to the same place."""
    if client.statement is None:
        return True
    target: Target = item["target"]
    moving = set()
    for other, call in zip(items, calls):
        if not isinstance(call, _Call) or call.receiver is None:
            continue
        theirs: Target = other["target"]
        if theirs.provider == target.provider and (not same_model or theirs.model == target.model):
            moving.add(call.receiver)
    bare = client.name.removeprefix("self.")
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Attribute) and node.attr == bare and client.name.startswith("self."):
            if isinstance(node.ctx, ast.Load) and node not in moving:
                return False
        if isinstance(node, ast.Name) and node.id == bare and not client.name.startswith("self."):
            if isinstance(node.ctx, ast.Load) and node not in moving:
                return False
        if isinstance(node, ast.Constant) and node.value == bare:
            return False  # Named in __all__ or read with getattr.
    if isinstance(client.owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return True
    return not module.used_elsewhere(bare)


def _new_settings(family: str, target: Target) -> list[tuple[tuple[str, ...], str, str]]:
    """Accepted names, the name to add, and its value."""
    bases = CHAT_BASES if family == "openai" else MESSAGES_BASES
    if target.provider not in bases:
        raise LeaveOut(f"The library this code uses cannot call models at {target.label}.")
    key = f'os.environ.get("{target.key_env}", "")'
    # OpenRouter sends a request carrying a key in "x-api-key" only to Anthropic, so other models fail.
    # The key goes as a bearer token instead. The empty string stops the SDK reading ANTHROPIC_API_KEY.
    bearer = family == "anthropic" and target.provider != "anthropic"
    settings = [(BASE_NAMES, "base_url", f'"{bases[target.provider]}"'), (KEY_NAMES, "api_key", '""' if bearer else key)]
    if bearer:
        settings.append((("default_headers",), "default_headers", '{"Authorization": "Bearer " + ' + key + "}"))
    return settings


def _rewire_edits(module: _Module, node: ast.Call, family: str, target: Target) -> list[Edit]:
    edits = []
    added = []
    for names, name, value in _new_settings(family, target):
        existing = _keyword(node, *names)
        if existing is None:
            added.append(f"{name}={value}")
        elif module.text(existing) != value:
            edits.append(Edit(module.start(existing), module.end(existing), value))
    if added:
        if node.keywords:
            position = module.end(node.keywords[-1].value)
            edits.append(Edit(position, position, ", " + ", ".join(added)))
        else:
            position = module.end(node) - 1
            line = module.ast_lines[node.lineno - 1]
            newline = "\r\n" if line.endswith("\r\n") else "\n"
            text = ", ".join(added)
            if len(line.rstrip()) + len(text) > 100:
                indent = newline + line[: len(line) - len(line.lstrip())]
                text = "".join(f"{indent}    {setting}," for setting in added) + indent
            edits.append(Edit(position, position, text))
    return edits


def _separate_client(module, client, call, item, family, target, rewire, langchain, model_edits) -> list[Edit]:
    """Give this step its own connection, and leave the shared one alone."""
    statement = client.statement
    start, end = module.start(statement), module.end(statement)
    line_start = module.starts[statement.lineno - 1]
    line_end = module.starts[statement.end_lineno]
    indent = module.source[line_start:start]
    tail = module.source[end:line_end].strip()
    if indent.strip() or (tail and not tail.startswith("#")):
        raise LeaveOut("The connection is shared with other code, and the tool could not add a separate one.")
    prefix, _, bare = client.name.rpartition(".")
    suffix = re.sub(r"\W+", "_", str(item["step"]).lower()).strip("_") if langchain else target.provider
    new_bare = f"{bare}_{suffix or 'new'}"
    if new_bare in module.names():
        raise LeaveOut("The connection is shared with other code, and the tool could not add a separate one.")
    replaced = {id(kw) for names, _, _ in (_new_settings(family, target) if rewire else []) for kw in client.node.keywords if kw.arg in names}
    settings = [
        module.text(kw)
        for kw in client.node.keywords
        if id(kw) not in replaced and not (langchain and kw.arg in {"model", "model_name"})
    ]
    if langchain:
        settings.insert(0, f'model="{target.model}"')
    if rewire:
        settings += [f"{name}={value}" for _, name, value in _new_settings(family, target)]
    dotted = f"{prefix}." if prefix else ""
    newline = "\r\n" if "\r\n" in module.source else "\n"
    text = f"{indent}{dotted}{new_bare} = {module.text(client.node.func)}({', '.join(settings)}){newline}"
    if line_end == len(module.source) and not module.source.endswith(("\n", "\r")):
        text = newline + text
    receiver = call.receiver
    edits = [Edit(line_end, line_end, text), Edit(module.start(receiver), module.end(receiver), dotted + new_bare)]
    return edits if langchain else [*edits, *model_edits]


# --- reading values ------------------------------------------------------------


def _keyword(node: ast.Call, *names: str) -> Any:
    return next((kw.value for kw in node.keywords if kw.arg in names), None)


def _model_edits(module: _Module, node: Any, new: str) -> tuple[str, list[Edit]]:
    if node is None:
        raise LeaveOut("The tool cannot see which model this call uses.")
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, _replace_text(module, node, new)
    env = _env_read(module, node)
    if env:
        raise LeaveOut(f"The model name comes from your {env} setting, not from the code. Change it there to {new}.")
    if isinstance(node, ast.Name):
        value = _assigned_value(module, node)
        env = _env_read(module, value) if value is not None else None
        if env:
            raise LeaveOut(f"The model name comes from your {env} setting, not from the code. Change it there to {new}.")
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            loads = [n for n in ast.walk(module.tree) if isinstance(n, ast.Name) and n.id == node.id and isinstance(n.ctx, ast.Load)]
            if len(loads) == 1 and not module.used_elsewhere(node.id):
                return value.value, _replace_text(module, value, new)
            # The name is shared, so only this call is changed.
            return value.value, [Edit(module.start(node), module.end(node), f'"{new}"')]
    raise LeaveOut("The model name is chosen somewhere else in your code.")


def _replace_text(module: _Module, node: ast.Constant, new: str) -> list[Edit]:
    raw = module.text(node)
    quote = "'" if raw.startswith("'") and not raw.startswith("'''") else '"'
    return [] if node.value == new else [Edit(module.start(node), module.end(node), f"{quote}{new}{quote}")]


def _assigned_value(module: _Module, node: Any) -> Any:
    """The value of a name that is set exactly once, or None."""
    if not isinstance(node, ast.Name):
        return None
    for scope in module.scopes(node):
        if node.id in _parameters(scope):
            return None
        stores = [
            n
            for n in ast.walk(scope)
            if isinstance(n, ast.Name) and n.id == node.id and not isinstance(n.ctx, ast.Load) and module.scope(n) is scope
        ]
        if not stores:
            continue
        statement = module.parents.get(stores[0])
        plain = isinstance(statement, ast.AnnAssign) or (isinstance(statement, ast.Assign) and len(statement.targets) == 1)
        return statement.value if len(stores) == 1 and plain and statement.value is not None and stores[0] in _targets(statement) else None  # type: ignore[union-attr]
    return None


def _targets(statement: Any) -> list[ast.AST]:
    return list(statement.targets) if isinstance(statement, ast.Assign) else [statement.target]


def _env_read(module: _Module, node: Any) -> str | None:
    key = None
    if isinstance(node, ast.Call) and module.dotted(node.func) in {"os.environ.get", "os.getenv"} and node.args:
        key = node.args[0]
    elif isinstance(node, ast.Subscript) and module.dotted(node.value) == "os.environ":
        key = node.slice
    return key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else None


def _literal_text(module: _Module, node: Any) -> str | None:
    if isinstance(node, ast.Name):
        node = _assigned_value(module, node)
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _value(module: _Module, node: ast.AST, name: str) -> Any:
    if isinstance(node, ast.Name):
        node = _assigned_value(module, node) or node
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        raise LeaveOut(f"This call passes a setting the tool cannot read ({name}), so the change could not be tried out.") from None


def _body(module: _Module, keywords: list[ast.keyword], *, skip: set[str]) -> dict[str, Any]:
    body = {}
    for kw in keywords:
        if kw.arg is None:
            raise LeaveOut("This call passes settings the tool cannot read.")
        if kw.arg in skip or kw.arg in UNSENT:
            continue
        if kw.arg.startswith("extra_") or kw.arg in {"model_kwargs", "default_headers", "http_client", "callbacks", "cache"}:
            raise LeaveOut(f"This call passes a setting the tool does not know how to carry over ({kw.arg}).")
        value = _value(module, kw.value, kw.arg)
        if value is not None:
            body[kw.arg] = value
    return body


def _text_in(node: Any) -> str:
    """The fixed wording in a prompt expression. The variable parts are filled by the sample."""
    if node is None:
        return ""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else ""
    if isinstance(node, ast.JoinedStr):
        return "".join(_text_in(part) for part in node.values)
    if isinstance(node, ast.BinOp):
        return _text_in(node.left) + _text_in(node.right)
    return ""


def _with_sample(text: str, sample: str) -> str:
    return f"{text} {sample}".strip()


def _messages(module: _Module, node: Any, sample: str) -> list[dict[str, str]]:
    if isinstance(node, ast.Name):
        node = _assigned_value(module, node) or node
    rows = []
    if isinstance(node, ast.List):
        for item in node.elts:
            fields = {}
            if isinstance(item, ast.Dict):
                fields = {key.value: value for key, value in zip(item.keys, item.values) if isinstance(key, ast.Constant)}
            role = fields.get("role")
            content = fields.get("content")
            if isinstance(content, (ast.List, ast.Dict)):
                raise LeaveOut("This call sends images or files, which the tool cannot try out.")
            if isinstance(role, ast.Constant) and role.value in {"system", "developer", "user", "assistant"}:
                rows.append({"role": role.value, "content": _text_in(content) or "Follow the instructions."})
    last = next((row for row in reversed(rows) if row["role"] == "user"), None)
    if last is None:
        rows.append({"role": "user", "content": sample})
    else:
        last["content"] = _with_sample(last["content"], sample)
    return rows


# --- import os -------------------------------------------------------------------


def _imports_os(tree: ast.Module) -> bool:
    return any(isinstance(node, ast.Import) and any(alias.name == "os" and not alias.asname for alias in node.names) for node in tree.body)


def _add_import_os(source: str, tree: ast.Module) -> str:
    newline = "\r\n" if "\r\n" in source else "\n"
    lines = _lines(source)
    after = 0
    for node in tree.body:
        is_doc = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        is_future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
        if isinstance(node, (ast.Import, ast.ImportFrom)) and not is_future:
            # Its own group when the first import is a third-party one.
            plain = isinstance(node, ast.Import) and "." not in node.names[0].name and node.names[0].name in _STDLIB_FIRST
            gap = "" if plain else newline
            lines.insert(node.lineno - 1, "import os" + newline + gap)
            return "".join(lines)
        if is_doc or is_future:
            after = node.end_lineno or after
    lines.insert(after, "import os" + newline)
    return "".join(lines)


_STDLIB_FIRST = {"asyncio", "base64", "csv", "json", "logging", "re", "sys", "time", "typing", "pathlib"}
