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


def progress(message: str) -> None:
    """Say what the tool is doing. No silent waits."""
    from model_selector.screens import console_supports_unicode

    stream = sys.stdout
    tty = False
    try:
        tty = bool(stream is not None and stream.isatty())
    except Exception:
        tty = False
    if not tty:
        print(message, flush=True)
        return
    frames = "|/-\\" if not console_supports_unicode() else "◐◓◑◒"
    try:
        for frame in frames:
            stream.write("\r" + frame + " " + message)
            stream.flush()
        stream.write("\r" + message + " " * 4 + "\n")
        stream.flush()
    except UnicodeEncodeError:
        print(message, flush=True)


def ask_secret(prompt: str) -> str:
    """Read a key without showing it. The value stays in memory."""
    import getpass

    try:
        if sys.stdin is not None and sys.stdin.isatty():
            return getpass.getpass(prompt)
        return ask(prompt)
    except EOFError:
        raise NoInteractiveInput(
            "A key is required. No interactive input is available. Set the key in the environment."
        ) from None


def ask_yes_no(prompt: str) -> str:
    """Ask until the person types y or n. A bare Enter asks again."""
    while True:
        answer = ask(prompt, optional=True).strip().lower()
        if answer in {"y", "yes", "n", "no", "f", "e", "v", "o", "c", "b", "d", "r", "a", "s", "w"}:
            return answer
        print("Please type y or n.", flush=True)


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
