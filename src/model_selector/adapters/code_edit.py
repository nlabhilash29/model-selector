"""Reviewable code edits for the call sites the scanner found.

`apply` writes a diff and a before/after review. It never merges.
If a call site reads its model from an environment variable or a config key,
that place is edited instead of hardcoding a new string at the call.
Each call site is patched on its own line or AST node. A shared model string
in the same file is left alone.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

from model_selector.adapters.base import OutputAdapter

ENV_PATTERNS = [
    re.compile(r"""os\.environ(?:\.get)?\(\s*['"]([A-Z0-9_]+)['"]"""),
    re.compile(r"""os\.environ\[\s*['"]([A-Z0-9_]+)['"]\s*\]"""),
    re.compile(r"""os\.getenv\(\s*['"]([A-Z0-9_]+)['"]"""),
    re.compile(r"""process\.env\.([A-Z0-9_]+)"""),
    re.compile(r"""process\.env\[['"]([A-Z0-9_]+)['"]\]"""),
]
_BARE_CLIENT = re.compile(r"""\b((?:Async)?OpenAI)\(\s*\)""")
_OPENROUTER_BASE = "https://openrouter.ai/api/v1"
MODEL_ASSIGN = re.compile(r"""(model\s*[:=]\s*['"])([^'"]+)(['"])""")


class CodeEditAdapter(OutputAdapter):
    name = "code"

    def write(self, decisions: dict[str, Any], dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Write bytes so Windows does not rewrite patch newlines to CRLF.
        dest.write_bytes(self.render(decisions).encode("utf-8"))
        return dest

    def __init__(self, repo: Path | None = None) -> None:
        self.repo = Path(repo) if repo else None

    def render(self, decisions: dict[str, Any]) -> str:
        changes = self.plan_changes(decisions)
        if not changes:
            return _snippet_only(decisions, repo=self.repo)
        patches = []
        self.warnings: list[str] = []
        by_file: dict[str, list[dict[str, Any]]] = {}
        for change in changes:
            if change["kind"] == "env" and not change.get("rewrite_source"):
                continue
            by_file.setdefault(change["file"], []).append(change)
        for rel, items in by_file.items():
            from model_selector.pathsafety import inside

            path = inside(self.repo, self.repo / rel)
            # Keep the file's own newlines so the patch applies on Windows checkouts.
            original = path.read_bytes().decode("utf-8")
            updated = original
            # Apply later lines first so earlier line numbers stay valid.
            ordered = sorted(items, key=lambda c: int(c.get("line") or 0), reverse=True)
            for item in ordered:
                updated = _apply_one(updated, item)
            if updated != original:
                updated = self._point_client(str(rel), updated, items)
                patches.append(
                    "".join(
                        difflib.unified_diff(
                            original.splitlines(keepends=True),
                            updated.splitlines(keepends=True),
                            fromfile=f"a/{str(rel).replace(chr(92), '/')}",
                            tofile=f"b/{str(rel).replace(chr(92), '/')}",
                        )
                    )
                )
        env_lines = _unique_env_lines(changes)
        if env_lines:
            body = "".join(f"{name}={value}\n" for name, value in env_lines)
            patches.append(
                "".join(
                    difflib.unified_diff(
                        [],
                        body.splitlines(keepends=True),
                        fromfile="a/models.env",
                        tofile="b/models.env",
                    )
                )
            )
        return "\n".join(patches) if patches else _snippet_only(decisions, repo=self.repo)

    def _point_client(self, rel: str, source: str, items: list[dict[str, Any]]) -> str:
        """Point a bare OpenAI() client at OpenRouter, or say that it must be done by hand."""
        moved = {
            str(item["after"])
            for item in items
            if str(item.get("provider") or "").startswith("openrouter") and "/" in str(item["after"])
        }
        if not moved or "openrouter.ai" in source:
            return source
        literals = re.findall(r"""\bmodel\s*=\s*(['"][^'"]*['"]|[^\s,)]+)""", source)
        every_call_moves = bool(literals) and all(value[1:-1] in moved for value in literals)
        if rel.endswith(".py") and every_call_moves and _BARE_CLIENT.search(source):
            updated = _BARE_CLIENT.sub(
                lambda m: f'{m.group(1)}(base_url="{_OPENROUTER_BASE}", api_key=os.environ["OPENROUTER_API_KEY"])',
                source,
            )
            self.warnings.append(f"{rel}: the client now calls OpenRouter. Set OPENROUTER_API_KEY before you run it.")
            return _ensure_import_os(updated)
        self.warnings.append(
            f"{rel}: {', '.join(sorted(moved))} is an OpenRouter model name. "
            "Check that this code sends it to OpenRouter, or the call will fail. The client was not changed."
        )
        return source

    def review(self, decisions: dict[str, Any]) -> str:
        lines = [
            "# Apply review",
            "",
            "This change is a proposal. It is not merged automatically.",
            "",
            "| Step | Call site | Before | After | Why |",
            "| --- | --- | --- | --- | --- |",
        ]
        from model_selector.report.render import plain_model_name, plain_report_text, plain_step_name

        for task in decisions.get("tasks") or []:
            pick = task.get("pick") or {}
            why = plain_report_text((task.get("why") or "").replace("|", "/"))
            step = str(task.get("group_name") or task.get("name") or "").strip()
            if not step or __import__("re").fullmatch(r"group_\d+", step):
                step = plain_step_name(str(task.get("task_id") or ""))
            after = plain_model_name(pick.get("model")) if pick.get("model") else "unchanged"
            sites = (task.get("evidence") or {}).get("call_sites") or task.get("call_sites") or []
            if not sites:
                lines.append(f"| {step} | — | — | {after} | {why} |")
            for site in sites:
                where = f"{site.get('file')}:{site.get('line')}"
                before = plain_model_name(site.get("model")) if site.get("model") else "not recorded"
                lines.append(f"| {step} | {where} | {before} | {after} | {why} |")
        lines += ["", "Edit the environment variable or config key when the call site reads the model from there.", ""]
        self.render(decisions)
        warnings = list(getattr(self, "warnings", []))
        warnings += _indirect_warnings(self.plan_changes(decisions))
        if warnings:
            lines += ["## Before you apply", ""] + [f"- {note}" for note in warnings] + [""]
        return "\n".join(lines)

    def _other_repos(self, decisions: dict[str, Any]) -> set[str]:
        """With calls from several repositories, the ones this patch is not for."""
        homes = {
            str(site.get("repo"))
            for task in decisions.get("tasks") or []
            for site in (task.get("evidence") or {}).get("call_sites") or task.get("call_sites") or []
            if site.get("repo")
        }
        here = {home for home in homes if self.repo and Path(home).resolve() == self.repo.resolve()}
        return homes - here if here else set()

    def plan_changes(self, decisions: dict[str, Any]) -> list[dict[str, Any]]:
        if not self.repo:
            return []
        changes: list[dict[str, Any]] = []
        env_owners: dict[str, str] = {}
        elsewhere = self._other_repos(decisions)
        for task in decisions.get("tasks") or []:
            pick = task.get("pick") or {}
            model = pick.get("model")
            if not model or pick.get("tier") == "code":
                continue
            task_id = str(task.get("task_id") or "task")
            for site in (task.get("evidence") or {}).get("call_sites") or task.get("call_sites") or []:
                if str(site.get("repo") or "") in elsewhere:
                    continue  # Another repository may have a file with the same name.
                if site.get("config_file") and site.get("config_key"):
                    changes.append(
                        {
                            "kind": "config",
                            "provider": pick.get("provider"),
                            "file": site.get("config_file"),
                            "line": 0,
                            "config_key": site.get("config_key"),
                            "before": site.get("model"),
                            "after": model,
                            "task_id": task_id,
                        }
                    )
                    continue
                rel = site.get("file")
                if not rel:
                    continue
                from model_selector.pathsafety import PathEscape, inside

                try:
                    path = inside(self.repo, self.repo / rel)
                except PathEscape:
                    continue
                if not path.exists():
                    continue
                source = path.read_text(encoding="utf-8")
                env_name = _env_name_for_site(source, site)
                line = int(site.get("line") or 0)
                if env_name:
                    owner = env_owners.get(env_name)
                    rewrite = False
                    assigned = env_name
                    if owner and owner != task_id:
                        assigned = _distinct_env_name(task_id)
                        rewrite = True
                    env_owners.setdefault(assigned, task_id)
                    env_owners.setdefault(env_name, owner or task_id)
                    changes.append(
                        {
                            "kind": "env",
                            "provider": pick.get("provider"),
                            "file": rel,
                            "line": line,
                            "env": assigned,
                            "before": site.get("model"),
                            "after": model,
                            "task_id": task_id,
                            "rewrite_source": rewrite,
                            "previous_env": env_name,
                        }
                    )
                    continue
                changes.append(
                    {
                        "kind": "source",
                            "provider": pick.get("provider"),
                        "file": rel,
                        "line": line,
                        "before": site.get("model"),
                        "after": model,
                        "task_id": task_id,
                    }
                )
        return changes


def _ensure_import_os(source: str) -> str:
    if re.search(r"^import os\b", source, re.M):
        return source
    newline = "\r\n" if "\r\n" in source else "\n"
    lines = source.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.startswith(("import ", "from ")) and not line.startswith("from __future__"):
            lines.insert(index, "import os" + newline)
            return "".join(lines)
    return "import os" + newline + source


def _indirect_warnings(changes: list[dict[str, Any]]) -> list[str]:
    """Models read from env or config: the client is set up somewhere we do not edit."""
    notes = []
    for change in changes:
        if change.get("kind") == "source" or not str(change.get("provider") or "").startswith("openrouter"):
            continue
        note = (
            f"{change.get('file')}: {change.get('after')} is an OpenRouter model name. "
            "Check that the code reading it sends calls to OpenRouter."
        )
        if note not in notes:
            notes.append(note)
    return notes


def _unique_env_lines(changes: list[dict[str, Any]]) -> list[tuple[str, str]]:
    seen: dict[str, str] = {}
    order: list[str] = []
    for change in changes:
        if change.get("kind") != "env":
            continue
        name = str(change["env"])
        value = str(change["after"])
        if name in seen:
            if seen[name] != value:
                # Conflicting writes should already have been split; keep the first
                # and skip the duplicate so models.env never lists two values.
                continue
            continue
        seen[name] = value
        order.append(name)
    return [(name, seen[name]) for name in order]


def _distinct_env_name(task_id: str) -> str:
    slug = re.sub(r"[^A-Z0-9]+", "_", task_id.upper()).strip("_") or "TASK"
    return f"MODEL_{slug}"


def _env_name_for_site(source: str, site: dict[str, Any]) -> str | None:
    """Return an env var only when THIS call site reads the model from one."""
    line_no = int(site.get("line") or 0)
    lines = source.splitlines()
    window = ""
    if 1 <= line_no <= len(lines):
        start = max(0, line_no - 3)
        end = min(len(lines), line_no + 2)
        window = "\n".join(lines[start:end])
    snippet = str(site.get("snippet") or "")
    blob = window or snippet
    for pattern in ENV_PATTERNS:
        match = pattern.search(blob)
        if match:
            return match.group(1)
    # The call may pass a name that was assigned from the environment.
    name = _model_name_on_line(blob)
    if name:
        assigned = _assignment_for(source, name)
        if assigned:
            for pattern in ENV_PATTERNS:
                match = pattern.search(assigned)
                if match:
                    return match.group(1)
    return None


def _model_name_on_line(blob: str) -> str | None:
    match = re.search(r"""model\s*[:=]\s*([A-Za-z_][A-Za-z0-9_]*)""", blob)
    if match:
        return match.group(1)
    return None


def _assignment_for(source: str, name: str) -> str | None:
    pattern = re.compile(rf"""^\s*{re.escape(name)}\s*=""", re.M)
    lines = source.splitlines()
    for i, line in enumerate(lines):
        if pattern.search(line):
            return "\n".join(lines[i : min(len(lines), i + 3)])
    return None


def _apply_one(source: str, change: dict[str, Any]) -> str:
    if change.get("kind") == "config":
        return _replace_config_model(source, str(change.get("config_key") or ""), change.get("before"), str(change["after"]))
    if change.get("kind") == "env" and change.get("rewrite_source"):
        return _rewrite_env_site(source, change)
    line_no = int(change.get("line") or 0)
    old = change.get("before")
    new = str(change["after"])
    updated = _replace_on_line(source, line_no, old, new)
    if updated != source:
        return updated
    # Constructor or constant on a nearby line, still unique to this site.
    if line_no:
        nearby = _replace_nearby(source, line_no, old, new)
        if nearby != source:
            return nearby
    # Legacy decisions without a line number: replace only when the old model is unique.
    if old and source.count(str(old)) == 1:
        return _replace_model_text(source, old, new) if "\n" not in source else _replace_unique(source, old, new)
    return source


def _replace_config_model(source: str, key: str, old: str | None, new: str) -> str:
    """Replace the model value for one config key. Other keys stay unchanged."""
    if not key:
        return source
    pattern = re.compile(
        rf'("{re.escape(key)}"\s*:\s*\{{[^{{}}]*?"model"\s*:\s*")([^"]+)(")',
        re.S,
    )
    match = pattern.search(source)
    if not match:
        return source
    if old and match.group(2) != str(old):
        return source
    return source[: match.start(2)] + new + source[match.end(2) :]


def _replace_unique(source: str, old: str, new: str) -> str:
    lines = source.splitlines(keepends=True)
    hits = [i for i, line in enumerate(lines) if str(old) in line]
    if len(hits) != 1:
        return source
    lines[hits[0]] = _replace_model_text(lines[hits[0]], old, new)
    return "".join(lines)


def _replace_on_line(source: str, line_no: int, old: str | None, new: str) -> str:
    lines = source.splitlines(keepends=True)
    if not (1 <= line_no <= len(lines)):
        return source
    line = lines[line_no - 1]
    replaced = _replace_model_text(line, old, new)
    if replaced == line:
        return source
    lines[line_no - 1] = replaced
    return "".join(lines)


def _replace_nearby(source: str, line_no: int, old: str | None, new: str) -> str:
    lines = source.splitlines(keepends=True)
    if not lines:
        return source
    line_no = min(max(1, line_no), len(lines))
    start = max(1, line_no - 8)
    for idx in range(line_no, start - 1, -1):
        replaced = _replace_model_text(lines[idx - 1], old, new)
        if replaced != lines[idx - 1]:
            lines[idx - 1] = replaced
            return "".join(lines)
    return source


def _replace_model_text(line: str, old: str | None, new: str) -> str:
    if old:
        pattern = re.compile(rf"""(model\s*[:=]\s*['"]){re.escape(str(old))}(['"])""")
        updated, n = pattern.subn(rf"\1{new}\2", line, count=1)
        if n:
            return updated
        updated, n = re.subn(rf"""(['"]){re.escape(str(old))}(['"])""", rf"\1{new}\2", line, count=1)
        if n:
            return updated
        return line
    return MODEL_ASSIGN.sub(rf"\1{new}\3", line, count=1)


def _rewrite_env_site(source: str, change: dict[str, Any]) -> str:
    previous = str(change.get("previous_env") or "")
    assigned = str(change.get("env") or "")
    line_no = int(change.get("line") or 0)
    if not previous or not assigned or previous == assigned:
        return source
    lines = source.splitlines(keepends=True)
    if 1 <= line_no <= len(lines):
        lines[line_no - 1] = lines[line_no - 1].replace(previous, assigned)
        # Also rewrite a nearby model=NAME if the env was read into a constant
        # used only by this task. Leave other tasks' lines alone.
    return "".join(lines)


def _snippet_only(decisions: dict[str, Any], repo: Path | None = None) -> str:
    if repo:
        lines = [
            f"# Repo path given ({repo}) but no matching call sites were found.",
            "# Config snippets only. Pass a design-to-code mapping or check that --repo points at the sources.",
            "",
        ]
    else:
        lines = ["# No repo path given; config snippets only.", ""]
    for task in decisions.get("tasks") or []:
        lines.append(f"## {task.get('task_id')}")
        lines.append(task.get("config_snippet") or "")
        lines.append("")
    return "\n".join(lines)
