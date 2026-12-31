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
    """One line about something already done. For a wait, use progress_work so it keeps moving."""
    with progress_work(message):
        return


_METER: dict = {}
_QUIET_AFTER_S = 60


def pause_progress() -> None:
    """Stop redrawing the running line, because a question is about to be asked."""
    if _METER:
        _METER["paused"] = True
        print("", flush=True)


def report_progress(done: int, total: int, unit: str = "") -> None:
    """Called as each answer arrives, so the running line can show how far it is."""
    import time

    if not _METER:
        return
    now = time.monotonic()
    _METER.update(done=done, total=total, last=now)
    if unit:
        _METER["unit"] = unit
    started = _METER.get("started", now)
    if not done:
        _METER["started"] = now
        _METER.pop("eta", None)
    elif done < total:
        # Estimated once per answer and then counted down, so it never climbs while waiting.
        _METER["eta"] = now + (now - started) / done * (total - done)
    else:
        _METER.pop("eta", None)


def _bar(done: int, total: int, width: int = 10) -> str:
    from model_selector.screens import console_supports_unicode

    filled = int(width * done / total) if total else 0
    full, empty = ("█", "░") if console_supports_unicode() else ("#", ".")
    return full * filled + empty * (width - filled)


def meter_text(message: str, elapsed: int, meter: dict, now: float) -> str:
    done, total = int(meter.get("done") or 0), int(meter.get("total") or 0)
    if not total:
        return f"{message} ({elapsed}s)"
    text = f"{message} {_bar(done, total)} {done} of {total}{meter.get('unit') or ''} · {elapsed}s"
    if done >= total:
        return text
    if now - float(meter.get("last", now)) >= _QUIET_AFTER_S:
        return text + " · waiting for the model"
    eta = meter.get("eta")
    if eta is None or elapsed < 5:
        return text
    left = float(eta) - now
    return text + (f" · ~{int(left) + 1}s left" if left > 0 else " · waiting for the model")


def progress_work(message: str, *, done_text: str | None = None, hint: str = ""):
    """Keep a spinner alive with elapsed seconds until the block finishes."""
    from contextlib import contextmanager
    import shutil
    import threading
    import time

    from model_selector.screens import console_supports_unicode

    @contextmanager
    def _ctx():
        stream = sys.stdout
        tty = False
        try:
            tty = bool(stream is not None and stream.isatty())
        except Exception:
            tty = False
        if _METER:
            _METER.pop("paused", None)  # A warning or question paused the outer line; carry on with it.
            yield  # Already inside a running line; a second one would fight it.
            return
        if hint:
            print(f"  {hint}", flush=True)
        if not tty:
            print(message, flush=True)
            yield
            return
        frames = "|/-\\" if not console_supports_unicode() else "◐◓◑◒"
        stop = threading.Event()
        started = time.monotonic()
        _METER.clear()
        _METER.update(done=0, total=0, last=started)
        # A line wider than the window cannot be redrawn in place.
        width = max(20, shutil.get_terminal_size((100, 24)).columns - 1)

        def spin() -> None:
            idx = 0
            while not stop.wait(0.2):
                if _METER.get("paused"):
                    continue
                now = time.monotonic()
                line = f"{frames[idx % len(frames)]} {meter_text(message, int(now - started), _METER, now)}"
                idx += 1
                try:
                    stream.write("\r" + line[:width].ljust(width))
                    stream.flush()
                except Exception:
                    break

        worker = threading.Thread(target=spin, daemon=True)
        worker.start()
        failed = True
        try:
            yield
            failed = False
        finally:
            stop.set()
            worker.join(timeout=1.0)
            _METER.clear()
            elapsed = int(time.monotonic() - started)
            final = f"{(not failed and done_text) or message} ({elapsed}s)"
            try:
                stream.write("\r" + final.ljust(width) + "\n")
                stream.flush()
            except UnicodeEncodeError:
                print(final, flush=True)

    return _ctx()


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
