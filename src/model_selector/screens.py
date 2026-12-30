"""Shared wording for interactive screens."""

from __future__ import annotations

import sys


_SYMBOLS = "•─✓✗→◐█░"


def console_supports_unicode() -> bool:
    """False when the console encoding cannot print every symbol the screens use.

    A Windows console in cp1252 has the bullet but not the divider line.
    """
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        _SYMBOLS.encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def bullet() -> str:
    return "•" if console_supports_unicode() else "-"


def rule() -> str:
    return ("─" if console_supports_unicode() else "-") * 60


def section_lines(title: str = "") -> list[str]:
    """A blank gap, a line and a heading, so each part of the screen stands apart."""
    return ["", "", rule(), *([title] if title else [])]


def print_section(title: str = "", *, file=None) -> None:
    for line in section_lines(title):
        print(line, file=file or sys.stdout, flush=True)


def tick() -> str:
    return "✓" if console_supports_unicode() else "*"


def chosen(text: str, *, file=None) -> None:
    """Echo what was decided, so scrolling back shows the answers."""
    print(f"{tick()} {text}", file=file or sys.stdout, flush=True)


def next_step_lines(actions: list[tuple[str, str]]) -> list[str]:
    """Return the closing lines every interactive screen must show."""
    mark = bullet()
    lines = [""]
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
