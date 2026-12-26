#!/usr/bin/env python3
"""Scan the repository for credential-shaped strings. Synthetic test values are ignored."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".model-selector", "node_modules"}
ALLOW_FILES = {
    "tests/test_security.py",
    "tests/test_privacy.py",
}
PATTERNS = (
    re.compile(r"\b(?:sk-|rk-|sk-ant-|sk-or-)[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
)
ALLOW_VALUES = {
    "AKIAIOSFODNN7EXAMPLE",
    "sk-abcdefghijklmnopqrstuvwxyz",
    "sk-live-secret-value",
    "sk-secret-value",
}


def main() -> int:
    hits = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel in ALLOW_FILES or rel.startswith("tests/"):
            continue
        if path.suffix.lower() not in {".py", ".md", ".yml", ".yaml", ".json", ".toml", ".txt", ".env", ".lock"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for pattern in PATTERNS:
            for match in pattern.finditer(text):
                value = match.group(0)
                if value in ALLOW_VALUES:
                    continue
                hits.append(f"{rel}: {value[:6]}…")
    if hits:
        print("secret scan found credential-shaped strings:")
        print("\n".join(hits[:50]))
        return 1
    print("secret scan clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
