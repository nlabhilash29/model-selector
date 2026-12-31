"""Resolve one repo or several repos for a run."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def normalize_repos(
    repo: Path | str | list[Path | str] | None = None,
    extra: list[Path | str] | None = None,
    cfg: dict[str, Any] | None = None,
) -> list[Path]:
    """Return resolved repo paths. A single path stays a one-item list."""
    found: list[Path] = []
    for item in _flatten(repo) + _flatten(extra) + _flatten((cfg or {}).get("repos")):
        path = Path(item).expanduser().resolve()
        if path not in found:
            found.append(path)
    return found


def primary_repo(repos: list[Path]) -> Path | None:
    return repos[0] if repos else None


def _flatten(value: Any) -> list[Any]:
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        out: list[Any] = []
        for item in value:
            out.extend(_flatten(item))
        return out
    return [value]


def repo_labels(repos: list[Path]) -> dict[Path, str]:
    """A short name for each repo. Repos with the same folder name also show the folders above it."""
    paths = [Path(repo) for repo in repos]
    labels = {path: path.name or str(path) for path in paths}
    depth = 1
    while True:
        shared = [path for path in paths if sum(labels[path].casefold() == name.casefold() for name in labels.values()) > 1]
        deeper = [path for path in shared if len(path.parts) > depth]
        if not deeper:
            return labels
        depth += 1
        for path in deeper:
            labels[path] = "/".join(path.parts[-depth:]) if len(path.parts) > depth else str(path)


def repo_folders(repos: list[Path]) -> dict[Path, str]:
    """A folder name for each repo's output. It is the repo's own name unless two repos share it."""
    folders: dict[Path, str] = {}
    taken: set[str] = set()
    for path, label in repo_labels(repos).items():
        base = re.sub(r"[\\/:]+", "-", label).strip("-") or "repo"
        name, number = base, 2
        while name.casefold() in taken:
            name, number = f"{base}-{number}", number + 1
        taken.add(name.casefold())
        folders[path] = name
    return folders


def match_repo(stored: Any, repos: list[Path]) -> Path | None:
    """The repo a stored path names. Digits in a path may have been replaced as if they were a phone number."""
    text = str(stored or "")
    if not text:
        return None
    from model_selector.pii import scrub

    found = [repo for repo in repos if str(repo) == text]
    found = found or [repo for repo in repos if Path(text).expanduser().resolve() == Path(repo).resolve()]
    found = found or [repo for repo in repos if scrub(str(repo)) == text]
    return found[0] if len(found) == 1 else None
