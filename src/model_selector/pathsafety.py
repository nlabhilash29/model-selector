"""Keep file access inside the target repository."""

from __future__ import annotations

from pathlib import Path


class PathEscape(RuntimeError):
    pass


def inside(root: Path, candidate: Path) -> Path:
    root_r = Path(root).resolve()
    cand = Path(candidate)
    if cand.is_symlink():
        raise PathEscape(f"refusing to follow a symlink: {candidate}")
    target = cand.resolve()
    if target != root_r and root_r not in target.parents:
        raise PathEscape(f"path escapes the target repo: {candidate}")
    return target


def safe_join(root: Path, *parts: str) -> Path:
    candidate = Path(root)
    for part in parts:
        if part.startswith("/") or part.startswith("\\") or ".." in Path(part).parts:
            raise PathEscape(f"path escapes the target repo: {part}")
        candidate = candidate / part
    return inside(root, candidate)
