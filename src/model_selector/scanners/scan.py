"""Static call-site scanner for Python and JS/TS model calls."""

from __future__ import annotations

import ast
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "dist",
    "build",
    ".model-selector",
    ".tox",
}

PY_SUFFIXES = {".py"}
JS_SUFFIXES = {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}


@dataclass
class CallSite:
    file: str
    line: int
    language: str
    sdk: str
    model: str | None
    prompt: str | None
    function: str | None
    snippet: str = ""
    enclosing: str | None = None
    step: str | None = None
    prompt_file: str | None = None
    config_file: str | None = None
    config_key: str | None = None
    repo: str | None = None
    request: dict[str, Any] | None = None  # What the call sends, where the code shows it. See code_request.

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.request is None:
            data.pop("request")
        return data


def scan_repo(root: Path) -> list[CallSite]:
    root = root.resolve()
    sites: list[CallSite] = []
    modules = _fixed_text_by_module(root)
    for path in _iter_files(root):
        rel = path.relative_to(root).as_posix()
        try:
            from model_selector.limits import MAX_SOURCE_BYTES, read_text_limited

            source = read_text_limited(path, MAX_SOURCE_BYTES)
        except (OSError, UnicodeDecodeError, ValueError, RuntimeError):
            continue
        if path.suffix in PY_SUFFIXES:
            sites.extend(scan_python(source, rel, modules))
        elif path.suffix in JS_SUFFIXES:
            sites.extend(scan_js(source, rel))
    from model_selector.scanners.wrappers import scan_wrappers

    sites.extend(scan_wrappers(root))
    sites.sort(key=lambda s: (s.file, s.line, s.step or ""))
    label = str(root)
    for site in sites:
        site.repo = label
    return sites


def _fixed_text_by_module(root: Path) -> dict[str, dict[str, str]]:
    """Fixed module-level text of every Python file, keyed by import name."""
    from model_selector.limits import MAX_SOURCE_BYTES, read_text_limited

    modules: dict[str, dict[str, str]] = {}
    for path in _iter_files(root):
        if path.suffix not in PY_SUFFIXES:
            continue
        try:
            tree = ast.parse(read_text_limited(path, MAX_SOURCE_BYTES))
        except (OSError, UnicodeDecodeError, ValueError, RuntimeError, SyntaxError):
            continue
        found = _fixed_strings(tree)
        if found:
            parts = path.relative_to(root).with_suffix("").parts if root.is_dir() else (path.stem,)
            modules[".".join(part for part in parts if part != "__init__")] = found
    return modules


def scan_repos(roots: list[Path]) -> list[CallSite]:
    """Scan each repo and keep the repo path on every call site."""
    sites: list[CallSite] = []
    for root in roots:
        sites.extend(scan_repo(Path(root)))
    return sites


def _iter_files(root: Path) -> Iterable[Path]:
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not Path(dirpath, d).is_symlink()]
        for name in filenames:
            path = Path(dirpath) / name
            if path.is_symlink() or not path.is_file():
                continue
            try:
                path.resolve().relative_to(root.resolve() if root.is_dir() else root.resolve().parent)
            except ValueError:
                continue
            if path.suffix in PY_SUFFIXES | JS_SUFFIXES:
                yield path


_MAX_FIXED_TEXT = 4000


def _fixed_strings(tree: ast.Module) -> dict[str, str]:
    """Module-level text that is set once, such as the rules a prompt is built from."""
    found: dict[str, str] = {}
    assigned: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            assigned[node.id] = assigned.get(node.id, 0) + 1
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        text = _const_str(value, found)
        if not text or "{...}" in text or len(text) > _MAX_FIXED_TEXT:
            continue
        for target in targets:
            # Only names set once, anywhere in the file, are safe to treat as fixed.
            if isinstance(target, ast.Name) and assigned.get(target.id) == 1:
                found[target.id] = text
    return found


def _imported_strings(tree: ast.Module, filename: str, modules: dict[str, dict[str, str]]) -> dict[str, str]:
    """Fixed text this file imports from another file of the same repository."""
    found: dict[str, str] = {}
    package = filename.rsplit(".", 1)[0].split("/")[:-1]

    def lookup(name: str) -> dict[str, str]:
        if name in modules:
            return modules[name]
        matches = [key for key in modules if key.endswith("." + name)]
        return modules[matches[0]] if len(matches) == 1 else {}

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            source = ".".join([*base, *([node.module] if node.module else [])])
            for alias in node.names:
                local = alias.asname or alias.name
                value = lookup(source).get(alias.name)
                if value:
                    found[local] = value
                    continue
                for key, text in lookup(f"{source}.{alias.name}" if source else alias.name).items():
                    found[f"{local}.{key}"] = text
        elif isinstance(node, ast.Import):
            for alias in node.names:
                for key, text in lookup(alias.name).items():
                    found[f"{alias.asname or alias.name}.{key}"] = text
    return found


def scan_python(source: str, filename: str = "<stdin>", modules: dict[str, dict[str, str]] | None = None) -> list[CallSite]:
    from model_selector.limits import MAX_SOURCE_BYTES

    if source is None:
        return []
    if len(source) > MAX_SOURCE_BYTES:
        source = source[:MAX_SOURCE_BYTES]
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        # Python 3.10 raises ValueError for null bytes; later versions use SyntaxError.
        return _scan_python_regex(source, filename)
    visitor = _PyVisitor(source, filename)
    visitor.fixed = {**_imported_strings(tree, filename, modules or {}), **_fixed_strings(tree)}
    visitor.tree = tree
    visitor.visit(tree)
    return visitor.sites


class _PyVisitor(ast.NodeVisitor):
    def __init__(self, source: str, filename: str) -> None:
        self.source = source
        self.filename = filename
        self.lines = source.splitlines()
        self.sites: list[CallSite] = []
        self.aliases: dict[str, str] = {}
        self.imports: set[str] = set()
        self.strings: dict[str, str] = {}
        self.models: dict[str, str] = {}
        self._enclosing: list[str] = []
        self.fixed: dict[str, str] = {}
        self._local: list[set[str]] = []
        self.tree: ast.Module | None = None
        self._reader: Any = None

    def _request(self, node: ast.Call) -> dict[str, Any] | None:
        if self.tree is None:
            return None
        from model_selector.scanners.request_python import PythonRequests

        self._reader = self._reader or PythonRequests(self.source, self.tree)
        return self._reader.read(node, self._visible_text())

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._enter(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._enter(node)

    def _enter(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        # A parameter or local name hides the module's fixed text of the same name.
        names = {arg.arg for arg in ast.walk(node.args) if isinstance(arg, ast.arg)}
        names |= {item.id for item in ast.walk(node) if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)}
        self._enclosing.append(node.name)
        self._local.append(names)
        self.generic_visit(node)
        self._local.pop()
        self._enclosing.pop()

    def _visible_text(self) -> dict[str, str]:
        hidden = set().union(*self._local) if self._local else set()
        return {name: text for name, text in self.fixed.items() if name.split(".")[0] not in hidden}

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.aliases[alias.asname or alias.name] = alias.name
            self.imports.add(alias.name.split(".")[0])
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        if mod:
            self.imports.add(mod.split(".")[0])
        for alias in node.names:
            self.aliases[alias.asname or alias.name] = f"{mod}.{alias.name}" if mod else alias.name
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        origin = _expr_origin(node.value, self.aliases)
        assigned_model = self._model_from_value(node.value)
        assigned_str = self._string_from_value(node.value)
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            if origin:
                self.aliases[target.id] = origin
            if assigned_str:
                self.strings[target.id] = assigned_str
            if assigned_model:
                self.models[target.id] = assigned_model
        self.generic_visit(node)

    def _string_from_value(self, node: ast.AST) -> str | None:
        direct = _const_str(node)
        if direct:
            return direct
        if isinstance(node, ast.Name):
            return self.strings.get(node.id)
        if isinstance(node, ast.Subscript):
            return self._subscript_string(node)
        return None

    def _model_from_value(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Call):
            model = self._call_model(node)
            if model:
                return model
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "model":
                    return self._string_from_value(value)
        if isinstance(node, ast.Name):
            return self.models.get(node.id) or self.strings.get(node.id)
        return None

    def _subscript_string(self, node: ast.Subscript) -> str | None:
        if not isinstance(node.value, ast.Name):
            return None
        key = None
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            key = node.slice.value
        if key != "model":
            return None
        return self.models.get(node.value.id) or self.strings.get(f"{node.value.id}.model")

    def _call_model(self, node: ast.Call) -> str | None:
        for kw in node.keywords:
            if kw.arg == "model":
                return self._string_from_value(kw.value)
        return None

    def visit_Call(self, node: ast.Call) -> None:
        sdk, func = self._classify(node)
        if sdk:
            model = self._call_model(node) or self._receiver_model(node)
            prompt = _extract_prompt(node, self._visible_text())
            snippet = self.lines[node.lineno - 1].strip() if 0 < node.lineno <= len(self.lines) else ""
            self.sites.append(
                CallSite(
                    file=self.filename,
                    line=node.lineno,
                    language="python",
                    sdk=sdk,
                    model=model,
                    prompt=prompt,
                    function=func,
                    snippet=snippet,
                    enclosing=self._enclosing[-1] if self._enclosing else None,
                    request=self._request(node),
                )
            )
        self.generic_visit(node)

    def _receiver_model(self, node: ast.Call) -> str | None:
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            return self.models.get(func.value.id)
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Call):
            return self._call_model(func.value)
        return None

    def _classify(self, node: ast.Call) -> tuple[str | None, str | None]:
        name = _call_name(node.func)
        if not name:
            return None, None
        resolved = self._resolve(name)
        checks = [
            ("openai", ("chat.completions.create", "ChatCompletion.create", "completions.create", "responses.create")),
            ("anthropic", ("messages.create", "completions.create")),
            ("litellm", ("completion", "acompletion", "text_completion")),
            ("langchain", ("invoke", "ainvoke", "predict", "generate")),
            ("openrouter", ("post",)),
        ]
        lower = resolved.lower()
        tail = name.split(".")[-1]
        if ("litellm" in lower or "litellm" in self.imports) and tail in {
            "completion",
            "acompletion",
            "text_completion",
        }:
            return "litellm", resolved
        if tail in {"create", "acreate"} and (
            "anthropic" in lower or name.endswith("messages.create") or "anthropic" in self.imports
        ):
            # messages.create is the Anthropic SDK shape; chat.completions.create is OpenAI.
            if "completions" not in name:
                return "anthropic", resolved
        if tail in {"create", "acreate"} and (
            "openai" in lower
            or name.endswith("chat.completions.create")
            or "ChatCompletion" in name
            or ("openai" in self.imports and "completions" in name)
        ):
            return "openai", resolved
        if tail in {"invoke", "ainvoke", "predict"} and (
            "langchain" in lower
            or any(tok in lower for tok in ("chat", "llm", "openai", "anthropic", "model"))
            or any(imp.startswith("langchain") for imp in self.imports)
        ):
            return "langchain", resolved
        # OpenRouter HTTP
        if tail in {"post", "request"}:
            url = _first_str_arg(node) or _kw_or_arg(node, "url") or ""
            if "openrouter.ai" in url:
                return "openrouter", resolved
        origin = self.aliases.get(name.split(".")[0], "")
        if tail in {"completion", "acompletion"} and "litellm" in origin:
            return "litellm", resolved
        if tail == "create" and "anthropic" in origin and "completions" not in name:
            return "anthropic", resolved
        return None, None

    def _resolve(self, name: str) -> str:
        head, *rest = name.split(".")
        if head in self.aliases:
            return ".".join([self.aliases[head], *rest])
        return name


def _call_name(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        base = _call_name(func.value)
        if base:
            return f"{base}.{func.attr}"
        return func.attr
    if isinstance(func, ast.Call):
        return _call_name(func.func)
    return None


def _expr_origin(node: ast.AST, aliases: dict[str, str]) -> str | None:
    if isinstance(node, ast.Call):
        name = _call_name(node.func)
        if not name:
            return None
        head, *rest = name.split(".")
        resolved = ".".join([aliases.get(head, head), *rest])
        return resolved
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        return _call_name(node)
    return None


def _kw_or_arg(node: ast.Call, key: str, fixed: dict[str, str] | None = None) -> str | None:
    for kw in node.keywords:
        if kw.arg == key:
            return _const_str(kw.value, fixed)
    return None


def _first_str_arg(node: ast.Call) -> str | None:
    if node.args:
        return _const_str(node.args[0])
    return None


def _const_str(node: ast.AST, fixed: dict[str, str] | None = None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if fixed and isinstance(node, ast.Name):
        return fixed.get(node.id)
    if fixed and isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return fixed.get(f"{node.value.id}.{node.attr}")
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            elif isinstance(v, ast.FormattedValue):
                parts.append((_const_str(v.value, fixed) if fixed else None) or "{...}")
            else:
                parts.append("{...}")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _const_str(node.left, fixed) or ""
        right = _const_str(node.right, fixed) or ""
        text = (left + right).strip()
        return text or None
    return None


def _system_text(node: ast.Call, fixed: dict[str, str] | None = None) -> str | None:
    """Instructions given beside the messages, as Claude's `system` and OpenAI's `instructions` are."""
    for kw in node.keywords:
        if kw.arg not in {"system", "instructions"}:
            continue
        if not isinstance(kw.value, ast.List):
            return _const_str(kw.value, fixed)
        chunks = [
            _const_str(value, fixed)
            for block in kw.value.elts
            if isinstance(block, ast.Dict)
            for key, value in zip(block.keys, block.values)
            if isinstance(key, ast.Constant) and key.value == "text"
        ]
        return "\n".join(chunk for chunk in chunks if chunk) or None
    return None


def _extract_prompt(node: ast.Call, fixed: dict[str, str] | None = None) -> str | None:
    """What the model is told: any instructions given on their own, then the message text."""
    said = _system_text(node, fixed)
    rest = _message_prompt(node, fixed)
    return "\n".join(part for part in (said, rest) if part) or None


def _message_prompt(node: ast.Call, fixed: dict[str, str] | None = None) -> str | None:
    for key in ("prompt", "input", "content"):
        value = _kw_or_arg(node, key, fixed)
        if value:
            return value
    for kw in node.keywords:
        if kw.arg == "messages":
            text = _messages_text(kw.value, fixed)
            if text:
                return text
    if node.args:
        # langchain invoke("...") or completion(model, messages)
        first = _const_str(node.args[0], fixed)
        if first and len(node.args) == 1:
            return first
        if len(node.args) >= 2:
            text = _messages_text(node.args[1], fixed)
            if text:
                return text
    return None


def _messages_text(node: ast.AST, fixed: dict[str, str] | None = None) -> str | None:
    if isinstance(node, ast.List):
        chunks = []
        for elt in node.elts:
            if isinstance(elt, ast.Dict):
                for k, v in zip(elt.keys, elt.values):
                    if isinstance(k, ast.Constant) and k.value == "content":
                        s = _const_str(v, fixed)
                        if s:
                            chunks.append(s)
        return "\n".join(chunks) if chunks else None
    return _const_str(node, fixed)


_PY_REGEXES = [
    (re.compile(r"chat\.completions\.create\s*\("), "openai"),
    (re.compile(r"ChatCompletion\.create\s*\("), "openai"),
    (re.compile(r"messages\.create\s*\("), "anthropic"),
    (re.compile(r"litellm\.(?:a)?completion\s*\("), "litellm"),
    (re.compile(r"openrouter\.ai"), "openrouter"),
]


def _scan_python_regex(source: str, filename: str) -> list[CallSite]:
    sites = []
    from model_selector.limits import MAX_LINE_CHARS

    for i, line in enumerate(source.splitlines(), start=1):
        line = line[:MAX_LINE_CHARS]
        for pattern, sdk in _PY_REGEXES:
            if pattern.search(line):
                sites.append(
                    CallSite(
                        file=filename,
                        line=i,
                        language="python",
                        sdk=sdk,
                        model=_regex_model(line),
                        prompt=None,
                        function=None,
                        snippet=line.strip(),
                    )
                )
                break
    return sites


_JS_PATTERNS = [
    (re.compile(r"chat\.completions\.create\s*\("), "openai"),
    (re.compile(r"\.messages\.create\s*\("), "anthropic"),
    (re.compile(r"litellm\.(?:a)?completion\s*\("), "litellm"),
    (re.compile(r"openrouter\.ai/api"), "openrouter"),
    (re.compile(r"ChatOpenAI|ChatAnthropic|AzureChatOpenAI"), "langchain"),
    (re.compile(r"\.invoke\s*\("), "langchain"),
]


def scan_js(source: str, filename: str = "<stdin>") -> list[CallSite]:
    sites: list[CallSite] = []
    lines = source.splitlines()
    # Multi-line: look at a sliding window so model/prompt on following lines are captured.
    from model_selector.limits import MAX_LINE_CHARS, MAX_SOURCE_BYTES

    if len(source) > MAX_SOURCE_BYTES:
        source = source[:MAX_SOURCE_BYTES]
        lines = source.splitlines()
    reader = _JsReader(source)
    from model_selector.scanners.request_js import JsRequests

    requests = JsRequests(source)
    has_sdk_call = any(pattern.search(source) for pattern, name in _JS_PATTERNS if name in {"openai", "anthropic"})
    for i, line in enumerate(lines):
        line = line[:MAX_LINE_CHARS]
        sdk = None
        for pattern, name in _JS_PATTERNS:
            if pattern.search(line):
                # Avoid flagging every .invoke if the file has no langchain hint.
                if name == "langchain" and pattern.pattern.startswith(r"\.invoke"):
                    window = "\n".join(lines[max(0, i - 15) : i + 1])
                    if not re.search(r"langchain|ChatOpenAI|ChatAnthropic|llm|model", window, re.I):
                        continue
                sdk = name
                break
        if not sdk:
            continue
        if sdk == "openrouter" and has_sdk_call and re.search(r"\bbaseURL\b", line):
            continue  # The address of a client whose calls are listed on their own lines.
        window = "\n".join(lines[max(0, i - 20) : min(len(lines), i + 12)])
        call = reader.call_at(i, line, pattern)
        model, prompt = reader.read_call(call) if call else (None, _UNREAD)
        if prompt is _UNREAD:
            prompt = _regex_prompt(window, reader.constants)
        sites.append(
            CallSite(
                file=filename,
                line=i + 1,
                language="javascript",
                sdk=sdk,
                model=model or _regex_model(window) or _js_assigned_model(lines[: i + 1]),
                prompt=prompt,
                function=None,
                snippet=line.strip(),
                request=requests.read(i + 1),
            )
        )
    return sites


def _js_assigned_model(lines: list[str]) -> str | None:
    found = None
    for line in lines:
        match = re.search(
            r"""(?:const|let|var)?\s*([A-Za-z_][\w]*)\s*=\s*['"]([^'"]+)['"]""",
            line,
        )
        if match and "model" in match.group(1).lower():
            found = match.group(2)
        ctor = re.search(r"""model\s*:\s*([A-Za-z_][\w]*)""", line)
        if ctor and found:
            return found
    return found


def _regex_model(text: str) -> str | None:
    match = re.search(r"""model\s*[:=]\s*['"]([^'"]+)['"]""", text)
    return match.group(1) if match else None


_UNREAD: Any = object()
_JS_NAME = r"[A-Za-z_$][\w$]*"
_JS_TEXT_KEY = re.compile(r"""(?<![\w$.])(["']?)(?:content|prompt|system|instructions)\1\s*[:=]\s*(?=["'`\w$])""")
_JS_MODEL_KEY = re.compile(r"""(?<![\w$.])(["']?)model\1\s*:\s*(?=["'`\w$])""")
_JS_CONSTANT = re.compile(rf"^(?:export\s+)?const\s+({_JS_NAME})(?:\s*:\s*string)?\s*=\s*(?=[\"'`\w$])", re.M)
_JS_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\n": ""}


def _js_literal(text: str, start: int, constants: dict[str, str]) -> tuple[str, int] | None:
    """The string that starts here, and where it ends. In a template, ${NAME} is filled in when
    NAME is a known constant, and any other ${...} is shown as {...}."""
    quote = text[start]
    out: list[str] = []
    index = start + 1
    while index < len(text):
        char = text[index]
        if char == quote:
            return "".join(out), index + 1
        if char == "\\" and index + 1 < len(text):
            out.append(_JS_ESCAPES.get(text[index + 1], text[index + 1]))
            index += 2
        elif char == "\n" and quote != "`":
            return None
        elif quote == "`" and text.startswith("${", index):
            begin = index = index + 2
            depth = 1
            while index < len(text) and depth:
                if text[index] in "\"'`":
                    inner = _js_literal(text, index, constants)
                    if inner is None:
                        return None
                    index = inner[1]
                    continue
                depth += {"{": 1, "}": -1}.get(text[index], 0)
                index += 1
            if depth:
                return None
            out.append(constants.get(text[begin : index - 1].strip(), "{...}"))
        else:
            out.append(char)
            index += 1
    return None


def _js_text(text: str, start: int, constants: dict[str, str]) -> tuple[str | None, bool]:
    """The text of `"a" + NAME + ...`, and whether every part could be read. Unknown parts are dropped."""
    found: list[str] = []
    complete = True
    index = start
    while index < len(text):
        if text[index] in "\"'`":
            literal = _js_literal(text, index, constants)
            if literal is None:
                return ("".join(found) or None), False
            found.append(literal[0])
            index = literal[1]
        else:
            name = re.compile(_JS_NAME).match(text, index)
            if not name:
                return ("".join(found) or None), False
            index = name.end()
            if name.group() in constants and not re.compile(r"\s*[.(\[?]").match(text, index):
                found.append(constants[name.group()])
            else:
                return ("".join(found) or None), False
        plus = re.compile(r"\s*\+\s*").match(text, index)
        if not plus:
            # `"a".trim()` or `"a" || b` is not simply that text.
            complete = complete and not re.compile(r"\s*[.(\[?|&]").match(text, index)
            break
        index = plus.end()
    return ("".join(found) or None), complete


class _JsReader:
    """Finds the text and model written inside one call, so a neighbouring call is not read instead."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.starts = [0]
        for row in source.splitlines(keepends=True):
            self.starts.append(self.starts[-1] + len(row))
        self.mask: str | None = None
        self.constants: dict[str, str] = {}
        try:
            from model_selector.safe_pr_js import _mask

            self.mask = _mask(source)
        except Exception:  # noqa: BLE001 - unusual code falls back to the nearby lines
            return
        for match in _JS_CONSTANT.finditer(self.mask):
            value, complete = _js_text(source, match.end(), self.constants)
            if value is not None and complete:
                self.constants[match.group(1)] = value

    def call_at(self, row: int, line: str, pattern: re.Pattern[str]) -> tuple[int, int] | None:
        """Start and end of the brackets of the call on this line."""
        found = pattern.search(line)
        if self.mask is None or not found:
            return None
        at = self.starts[row] + found.end()
        opening = at - 1 if self.mask[at - 1] == "(" else self._enclosing(at - 1)
        if opening is None:
            return None
        depth = 0
        for index in range(opening, len(self.mask)):
            depth += {"(": 1, ")": -1}.get(self.mask[index], 0)
            if not depth:
                return opening, index
        return None

    def _enclosing(self, at: int) -> int | None:
        depth = 0
        for index in range(at, -1, -1):
            char = (self.mask or "")[index]
            if char == ")":
                depth += 1
            elif char == "(":
                if not depth:
                    return index
                depth -= 1
            elif char == ";" and not depth:
                return None
        return None

    def _values(self, key: re.Pattern[str], call: tuple[int, int]) -> list[str | None]:
        constants = {**self.constants, **self._nearby(call[0])}
        values = []
        for match in key.finditer(self.source, call[0], call[1]):
            if "\x00" not in (self.mask or "")[match.end() - 1 : match.end()] and self._is_code(match):
                values.append(_js_text(self.source, match.end(), constants)[0])
        return values

    def _is_code(self, match: re.Match[str]) -> bool:
        """False inside a string or a comment. A quoted key keeps its quotes in the mask."""
        return (self.mask or "")[match.start()] != "\x00"

    def _nearby(self, before: int) -> dict[str, str]:
        """Strings named shortly before the call, such as `const prompt = ...` in the same function."""
        row = self.source.count("\n", 0, before)
        found: dict[str, str] = {}
        pattern = re.compile(rf"\b(?:const|let|var)\s+({_JS_NAME})(?:\s*:\s*string)?\s*=\s*(?=[\"'`\w$])")
        for match in pattern.finditer(self.mask or "", self.starts[max(0, min(row, len(self.starts) - 1) - 20)], before):
            value, _complete = _js_text(self.source, match.end(), {**self.constants, **found})
            if value is not None:
                found[match.group(1)] = value
        return found

    def read_call(self, call: tuple[int, int]) -> tuple[str | None, Any]:
        """The model, and the prompt or _UNREAD when the call does not hold its own text."""
        models = [value for value in self._values(_JS_MODEL_KEY, call) if value]
        texts = self._values(_JS_TEXT_KEY, call)
        prompt = "\n".join(value for value in texts if value) or None
        return (models[0] if models else None), prompt if texts else _UNREAD


def _regex_prompt(text: str, constants: dict[str, str] | None = None) -> str | None:
    for match in _JS_TEXT_KEY.finditer(text):
        value = _js_text(text, match.end(), constants or {})[0]
        if value:
            return value
    return None
