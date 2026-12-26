"""Find model calls that go through project-local wrappers.

A wrapper is a function or method that eventually reaches an HTTP client or a
known SDK, or that is named complete, chat, or ask and calls another wrapper.
Call sites of those wrappers are reported with the step name, the model from
config, and the prompt file when those can be resolved.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from model_selector.scanners.scan import CallSite, _iter_files

WRAPPER_NAMES = {"complete", "chat", "ask", "completion", "generate"}
HTTP_MARKERS = ("urlopen", "urlretrieve", "request", "post", "get")
SDK_MARKERS = ("openai", "anthropic", "litellm", "completions", "messages")


def scan_wrappers(root: Path, declared: list[str] | None = None) -> list[CallSite]:
    root = Path(root)
    modules = _python_modules(root)
    wrappers = set(declared or [])
    wrappers.update(_discover_wrappers(modules))
    models = _load_step_models(root)
    sites: list[CallSite] = []
    for rel, source, tree in modules:
        sites.extend(_call_sites(rel, source, tree, wrappers, models, root))
    return sites


def declared_wrappers(config: dict[str, Any] | None) -> list[str]:
    raw = (config or {}).get("wrappers") or (config or {}).get("call_sites") or []
    names = []
    for item in raw:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict) and item.get("function"):
            names.append(str(item["function"]))
    return names


def manual_call_sites(config: dict[str, Any] | None) -> list[CallSite]:
    sites = []
    for item in (config or {}).get("call_sites") or []:
        if not isinstance(item, dict):
            continue
        sites.append(
            CallSite(
                file=str(item.get("file") or ""),
                line=int(item.get("line") or 0),
                language="python",
                sdk="declared",
                model=item.get("model"),
                prompt=item.get("prompt"),
                function=item.get("function"),
                step=item.get("step") or item.get("id"),
                prompt_file=item.get("prompt_file"),
            )
        )
    return sites


def _python_modules(root: Path) -> list[tuple[str, str, ast.AST]]:
    modules = []
    for path in _iter_files(root):
        if path.suffix != ".py":
            continue
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source)
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        modules.append((path.relative_to(root).as_posix(), source, tree))
    return modules


def _discover_wrappers(modules: list[tuple[str, str, ast.AST]]) -> set[str]:
    found: set[str] = set()
    changed = True
    while changed:
        changed = False
        for _rel, _source, tree in modules:
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if node.name in found:
                    continue
                if node.name in WRAPPER_NAMES and _reaches_model_call(node, found):
                    found.add(node.name)
                    changed = True
    return found


def _reaches_model_call(node: ast.AST, wrappers: set[str]) -> bool:
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        name = _call_name(child)
        if not name:
            continue
        tail = name.split(".")[-1]
        if tail in wrappers or tail in WRAPPER_NAMES and tail != getattr(node, "name", ""):
            return True
        if any(marker in name for marker in HTTP_MARKERS + SDK_MARKERS):
            return True
    return False


def _calls_anything(node: ast.AST) -> bool:
    return any(isinstance(child, ast.Call) for child in ast.walk(node))


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        base = func.value.id if isinstance(func.value, ast.Name) else ""
        return f"{base}.{func.attr}" if base else func.attr
    return ""


def _call_sites(rel, source, tree, wrappers, models, root: Path) -> list[CallSite]:
    lines = source.splitlines()
    sites = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        tail = name.split(".")[-1]
        if tail not in wrappers:
            continue
        # The wrapper definition itself is not a call site.
        if _inside_wrapper_def(tree, node, wrappers):
            continue
        step = _step_arg(node)
        prompt_name = _prompt_arg(node)
        prompt_file = _prompt_file(root, prompt_name or step)
        located = _model_for_step(models, step)
        snippet = lines[node.lineno - 1].strip() if 0 < node.lineno <= len(lines) else ""
        sites.append(
            CallSite(
                file=rel,
                line=node.lineno,
                language="python",
                sdk="wrapper",
                model=located.get("model"),
                prompt=prompt_name or step,
                function=tail,
                snippet=snippet,
                step=step,
                prompt_file=prompt_file,
                config_file=located.get("config_file"),
                config_key=located.get("config_key"),
            )
        )
    return sites


def _inside_wrapper_def(tree: ast.AST, call: ast.Call, wrappers: set[str]) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in wrappers:
            if node.lineno <= call.lineno <= (node.end_lineno or node.lineno):
                return True
    return False


def _step_arg(node: ast.Call) -> str | None:
    for kw in node.keywords:
        if kw.arg in {"step", "task", "name"} and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return kw.value.value
    strings = [arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
    return strings[0] if strings else None


def _prompt_arg(node: ast.Call) -> str | None:
    strings = [arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
    if len(strings) >= 2:
        return strings[1]
    return strings[0] if strings else None


def _prompt_file(root: Path, name: str | None) -> str | None:
    if not name:
        return None
    for folder in ("prompts", "prompt"):
        path = root / folder / f"{name}.txt"
        if path.exists():
            return path.relative_to(root).as_posix()
    return None


def _model_for_step(models: dict[str, dict[str, str]], step: str | None) -> dict[str, str]:
    if not step:
        return {}
    if step in models:
        return models[step]
    from model_selector.runstate import canonical_step_id as normalize_step_id

    wanted = normalize_step_id(step)
    for key, value in models.items():
        if normalize_step_id(key) == wanted:
            return value
    return {}


def _load_step_models(root: Path) -> dict[str, dict[str, str]]:
    models: dict[str, dict[str, str]] = {}
    for path in root.rglob("models.json"):
        if any(part in {".git", ".venv", "node_modules"} for part in path.parts):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        steps = data.get("steps") if isinstance(data, dict) else None
        if isinstance(steps, dict):
            rel = path.relative_to(root).as_posix()
            for step, spec in steps.items():
                model = None
                if isinstance(spec, dict) and spec.get("model"):
                    model = str(spec["model"])
                elif isinstance(spec, str):
                    model = spec
                if model:
                    models[str(step)] = {"model": model, "config_file": rel, "config_key": str(step)}
    return models
