"""The four screen fixes from the last Mac run."""

from __future__ import annotations

import sys

import pytest

from model_selector import secrets
from model_selector.interactive import meter_text, progress_work, report_progress


def test_keychain_is_asked_once_per_name(monkeypatch):
    asked = []
    monkeypatch.setattr(secrets, "_look_up_keychain", lambda name: asked.append(name))
    for name in secrets.SECRET_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    secrets.redact_mapping({"groups": [{"name": f"Step {n}"} for n in range(50)]})
    assert sorted(asked) == sorted(secrets.SECRET_ENV_NAMES)


def test_keychain_value_is_still_redacted(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(secrets, "_look_up_keychain", lambda name: "stored-value-123" if name == "OPENAI_API_KEY" else None)
    assert "stored-value-123" not in secrets.redact_text("got stored-value-123")
    assert "stored-value-123" not in secrets.redact_text("again stored-value-123")


class _Tty:
    def __init__(self):
        self.text = ""

    def write(self, text):
        self.text += text
        return len(text)

    def flush(self):
        pass

    def isatty(self):
        return True


def test_nested_lines_stay_quiet_and_done_text_ends_the_line(monkeypatch):
    screen = _Tty()
    monkeypatch.setattr(sys, "stdout", screen)
    with progress_work("Writing…", done_text="Written"):
        with progress_work("Checking step 1…"):
            pass
    assert "Checking" not in screen.text
    assert screen.text.rstrip().endswith("Written (0s)")


def test_failed_work_is_not_reported_as_done(monkeypatch):
    screen = _Tty()
    monkeypatch.setattr(sys, "stdout", screen)
    with pytest.raises(RuntimeError):
        with progress_work("Writing…", done_text="Written"):
            raise RuntimeError("no")
    assert "Written" not in screen.text


def test_count_says_what_it_is_made_of(monkeypatch):
    from model_selector import interactive

    screen = _Tty()
    monkeypatch.setattr(sys, "stdout", screen)
    with progress_work("Model"):
        report_progress(0, 15, " answers (5 cases × 3)")
        report_progress(6, 15)
        assert "6 of 15 answers (5 cases × 3) · " in meter_text("", 3, interactive._METER, 0.0)
