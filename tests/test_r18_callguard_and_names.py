"""Batch r18: catalog HTTP allowlist, display names, empty-answer notes."""

from __future__ import annotations

import pytest

from model_selector.callguard import authorize_call, call_purpose, reset_calls
from model_selector.callguard_catalog import authorize_catalog_http
from model_selector.display_names import finalize_display_name
from model_selector.engine import _error_reason
from model_selector.providers.http_util import post_json
from model_selector.report.render import _empty_answers_note, plain_model_name


@pytest.fixture(autouse=True)
def _fresh_guard():
    reset_calls()
    yield
    reset_calls()


def test_catalog_lookup_model_call_blocked_without_http():
    with call_purpose("catalog lookup"):
        with pytest.raises(RuntimeError, match="allowlisted"):
            authorize_call(model="openai/gpt-4o", provider="openrouter", purpose="catalog lookup")


def test_catalog_get_openrouter_models_allowed():
    authorize_catalog_http(
        method="GET",
        url="https://openrouter.ai/api/v1/models",
    )
    authorize_catalog_http(
        method="GET",
        url="https://openrouter.ai/api/v1/models?output_modalities=decisions",
    )


def test_catalog_post_chat_blocked():
    with pytest.raises(RuntimeError, match="catalog lookup"):
        authorize_catalog_http(
            method="POST",
            url="https://openrouter.ai/api/v1/chat/completions",
        )


def test_catalog_get_non_allowlisted_blocked():
    with pytest.raises(RuntimeError, match="catalog lookup"):
        authorize_catalog_http(method="GET", url="https://openrouter.ai/api/v1/chat/completions")


def test_catalog_get_with_body_blocked():
    with pytest.raises(RuntimeError, match="catalog lookup"):
        authorize_catalog_http(method="GET", url="https://openrouter.ai/api/v1/models", json_body={})


def test_catalog_http_blocks_post_under_purpose(monkeypatch: pytest.MonkeyPatch):
    from model_selector import providers

    def boom(*_a, **_k):
        raise AssertionError("network should not run")

    monkeypatch.setattr(providers.http_util, "_send", boom)
    with call_purpose("catalog lookup"):
        with pytest.raises(RuntimeError, match="catalog lookup"):
            post_json(
                "https://openrouter.ai/api/v1/chat/completions",
                {},
                {"model": "x", "messages": []},
            )


def test_finalize_display_name_dedupes_vendor_and_casing():
    assert finalize_display_name("DeepSeek: DeepSeek V4.1 Flash 1214") == "DeepSeek V4.1 Flash"
    assert finalize_display_name("Gpt 5.6 Luna") == "GPT-5.6 Luna"


def test_plain_model_name_uses_finalize_on_slug():
    assert plain_model_name("openai/gpt-5.6-luna") == "GPT-5.6 Luna"


def test_error_reason_plain_phrases():
    assert _error_reason("provider returned HTTP 429") == "rate limited"
    assert _error_reason("provider returned HTTP 404") == "not found"
    assert _error_reason("took longer than 60 seconds") == "timed out"
    assert _error_reason("something broke") == "provider error"


def test_empty_answers_note():
    row = {
        "model": "deepseek/deepseek-v4-flash",
        "metrics": {"empty_answers": 15, "n_attempts": 30},
    }
    note = _empty_answers_note(row)
    assert note is not None
    assert "15" in note and "30" in note
    assert "empty answers" in note.lower()