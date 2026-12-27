"""Shared wording for interactive screens."""

from __future__ import annotations

import sys


def console_supports_unicode() -> bool:
    """False when the console encoding cannot print the bullet character."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        "•".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def bullet() -> str:
    return "•" if console_supports_unicode() else "-"


def next_step_lines(actions: list[tuple[str, str]]) -> list[str]:
    """Return the closing lines every interactive screen must show."""
    mark = bullet()
    lines = ["Pick one of these as your next step:"]
    for key, text in actions:
        if key == "number" and "budget" in text:
            lines.append(f"  {mark} Type a number in US dollars, like '1' or '0.50', to {text}")
        elif key == "number":
            lines.append(f"  {mark} Type a number, like '2', to {text}")
        elif key == "enter":
            lines.append(f"  {mark} Press Enter to {text}")
        elif key == "paste":
            lines.append(f"  {mark} Paste {text}")
        else:
            lines.append(f"  {mark} Type '{key}' to {text}")
    return lines


def print_next_steps(actions: list[tuple[str, str]]) -> None:
    for line in next_step_lines(actions):
        print(line, flush=True)


CHOICE_PROMPT = "Your choice: "
