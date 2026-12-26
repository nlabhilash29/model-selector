"""Resolve repo-relative paths from the installed package or a source checkout."""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parent.parent, Path.cwd()):
        if (candidate / "config" / "settings.json").exists():
            return candidate
    return Path.cwd()
