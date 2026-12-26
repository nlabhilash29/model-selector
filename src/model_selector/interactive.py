"""Read interactive answers without crashing when stdin ends."""

from __future__ import annotations

import sys


class NoInteractiveInput(RuntimeError):
    """Raised when a required prompt cannot be answered."""


def stdin_is_interactive() -> bool:
    """True only when a person can answer a prompt on this stdin."""
    stream = sys.stdin
    try:
        return bool(stream is not None and stream.isatty())
    except Exception:
        return False


def ask(prompt: str, *, optional: bool = False) -> str:
    """Read one line. Optional prompts treat end-of-input as an empty answer."""
    try:
        return input(prompt)
    except EOFError:
        if optional:
            return ""
        detail = prompt.strip() or "A required value"
        raise NoInteractiveInput(
            f"{detail} No interactive input is available. Pass the required flags or set the values in the config."
        ) from None
