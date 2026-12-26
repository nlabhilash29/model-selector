"""Read interactive answers without crashing when stdin ends."""

from __future__ import annotations

import os
import sys


class NoInteractiveInput(RuntimeError):
    """Raised when a required prompt cannot be answered."""


def stdin_is_interactive() -> bool:
    """True only when a person can answer a prompt on this stdin.

    On Windows, ``NUL`` is a character device and ``isatty()`` is true, including
    when a command is started with stdin redirected from NUL. A real console
    answers GetConsoleMode; NUL does not.
    """
    stream = sys.stdin
    try:
        if stream is None or not stream.isatty():
            return False
    except Exception:
        return False
    if os.name == "nt":
        return _windows_console(stream)
    return True


def _windows_console(stream) -> bool:
    try:
        import ctypes
        import msvcrt

        handle = msvcrt.get_osfhandle(stream.fileno())
        mode = ctypes.c_uint()
        return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))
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
