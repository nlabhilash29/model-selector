"""All of a step's models on screen at once: finished, running with a countdown, or waiting."""

from __future__ import annotations

import os
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator

from model_selector.interactive import _METER, meter_text, progress_work
from model_selector.screens import console_supports_unicode


def can_redraw(rows: int) -> bool:
    """True when earlier lines on this screen can be rewritten in place."""
    try:
        if not sys.stdout.isatty() or os.environ.get("TERM") == "dumb":
            return False
    except Exception:
        return False
    if os.name == "nt" and not (os.environ.get("WT_SESSION") or os.environ.get("TERM_PROGRAM")):
        return False  # The old Windows console may print cursor codes as text.
    return shutil.get_terminal_size((100, 24)).lines > rows + 2


class _Passthrough:
    """Anything else printed meanwhile goes above the list, which is then drawn again below it."""

    def __init__(self, board: "StepBoard", stream: Any) -> None:
        self.board, self.stream, self.pending = board, stream, ""

    def write(self, text: str) -> int:
        self.pending += text
        if "\n" in self.pending:
            done, _, self.pending = self.pending.rpartition("\n")
            with self.board.lock:
                self.board._erase()
                self.stream.write(done + "\n")
                self.stream.flush()
                self.board._draw()
        return len(text)

    def flush(self) -> None:
        self.stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


class StepBoard:
    def __init__(self, labels: list[str]) -> None:
        self.labels = labels
        self.notes = ["waiting"] * len(labels)
        self.finished = [False] * len(labels)
        self.running: int | None = None
        self.started = 0.0
        self.live = False
        self.lock = threading.RLock()
        self.drawn = 0
        self.frame = 0
        self.out: Any = None

    def _lines(self) -> list[str]:
        unicode = console_supports_unicode()
        frames = "◐◓◑◒" if unicode else "|/-\\"
        done, idle = ("✓", "·") if unicode else ("*", "-")
        width = max(20, shutil.get_terminal_size((100, 24)).columns - 1)
        lines = []
        for index, label in enumerate(self.labels):
            if index == self.running:
                now = time.monotonic()
                meter = meter_text("", int(now - self.started), _METER, now).strip()
                line = f"  {frames[self.frame % 4]} {label:<24} {meter}"
                if len(line) > width and _METER.get("unit"):  # A narrow window keeps the time left.
                    short = meter_text("", int(now - self.started), {**_METER, "unit": ""}, now).strip()
                    line = f"  {frames[self.frame % 4]} {label:<24} {short}"
            else:
                line = f"  {done if self.finished[index] else idle} {label:<24} {self.notes[index]}"
            lines.append(line[:width])
        return lines

    def _erase(self) -> None:
        if self.drawn:
            self.out.write(f"\x1b[{self.drawn}F\x1b[0J")
            self.drawn = 0

    def _draw(self) -> None:
        lines = self._lines()
        self.out.write("".join(line + "\n" for line in lines))
        self.out.flush()
        self.drawn = len(lines)

    def redraw(self) -> None:
        with self.lock:
            self._erase()
            self._draw()

    def __enter__(self) -> "StepBoard":
        self.live = bool(self.labels) and not _METER and can_redraw(len(self.labels))
        if not self.live:
            if len(self.labels) > 1:
                print("  Models: " + ", ".join(self.labels), flush=True)
            return self
        self.out, self._err = sys.stdout, sys.stderr
        sys.stdout = _Passthrough(self, self.out)  # type: ignore[assignment]
        sys.stderr = _Passthrough(self, self._err)  # type: ignore[assignment]
        self.stop = threading.Event()
        self._draw()

        def spin() -> None:
            while not self.stop.wait(0.25):
                self.frame += 1
                try:
                    self.redraw()
                except Exception:  # noqa: BLE001 — a display problem must not stop the test
                    return

        self.worker = threading.Thread(target=spin, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        if not self.live:
            return
        try:
            self.stop.set()
            self.worker.join(timeout=1.0)
            self.running = None
            self.notes = ["not tested" if note == "waiting" else note for note in self.notes]
            self.redraw()
            for stream in (sys.stdout, sys.stderr):
                if isinstance(stream, _Passthrough) and stream.pending:
                    stream.stream.write(stream.pending)
        finally:  # A second Ctrl-C or a closed screen must not leave the output wrapped.
            sys.stdout, sys.stderr = self.out, self._err

    def skip(self, index: int, note: str) -> None:
        self.notes[index], self.finished[index] = note, True
        if self.live:
            self.redraw()
        else:
            print(f"  {self.labels[index]:<24} {note}", flush=True)

    @contextmanager
    def run(self, index: int) -> Iterator[None]:
        if not self.live:
            status = f"  {self.labels[index]:<24}"
            with progress_work(status, done_text=f"{status} done"):
                yield
            return
        self.started = time.monotonic()
        _METER.clear()
        _METER.update(done=0, total=0, last=self.started)
        self.running = index
        try:
            yield
        finally:
            elapsed = int(time.monotonic() - self.started)
            self.running = None
            _METER.clear()
            self.notes[index], self.finished[index] = f"done ({elapsed}s)", True
            self.redraw()
