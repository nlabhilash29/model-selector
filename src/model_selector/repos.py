"""Resolve one repo or several repos for a run."""

from __future__ import annotations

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
