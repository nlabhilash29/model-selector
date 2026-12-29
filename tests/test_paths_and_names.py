"""Readable paths in messages, and one spelling per model."""

from __future__ import annotations

import pytest

from model_selector.display_names import finalize_display_name
from model_selector.privacy import safe_error


def test_an_existing_path_is_not_read_as_a_phone_number(tmp_path):
    folder = tmp_path / "102173940572"
    folder.mkdir()
    message = safe_error(RuntimeError(f"No cases in {folder}. Call 9876543210."))
    assert str(folder) in message
    assert "9876543210" not in message


def test_digits_in_a_path_that_does_not_exist_are_still_scrubbed():
    assert "9876543210" not in safe_error(RuntimeError("see /users/9876543210/profile"))


@pytest.mark.parametrize("raw", ["GPT 4o Mini", "Gpt 4o Mini", "GPT-4o mini"])
def test_gpt_4o_mini_has_one_spelling(raw):
    assert finalize_display_name(raw) == "GPT-4o mini"
