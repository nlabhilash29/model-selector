"""With only Anthropic's or OpenAI's own key, their models are found and offered."""

from __future__ import annotations

import pytest

from model_selector import firstrun
from model_selector.config import load_config
from model_selector.providers.model_ids import own_host

_KEYS = ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "LITELLM_API_KEY", "LITELLM_BASE_URL", "AWS_ACCESS_KEY_ID")


@pytest.mark.parametrize("env,provider", [("ANTHROPIC_API_KEY", "anthropic"), ("OPENAI_API_KEY", "openai")])
def test_a_model_to_read_the_code_is_offered(monkeypatch, env, provider):
    for name in _KEYS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(env, "not-a-real-key")
    options = firstrun.reasoning_options(load_config(), offline=False)
    assert options and {row["provider"] for row in options} == {provider}
    assert all(row["model"].startswith(provider + "/") for row in options)


def test_only_what_the_makers_own_service_has():
    assert own_host("openai/gpt-4o", {"openai"}) == "openai"
    assert own_host("openai/gpt-oss-20b", {"openai"}) == ""
    assert own_host("anthropic/claude-haiku-4.5", {"openai"}) == ""
    assert own_host("google/gemini-2.0-flash", {"anthropic", "openai"}) == ""
