"""First-run summary, prompt counts, and visible defaults."""

from __future__ import annotations

from pathlib import Path

from model_selector.firstrun import (
    confirm_setup,
    hardcoded_key_warnings,
    summary_lines,
)
from model_selector.ranking import eligible, normalize_ranking
from model_selector.suggest import _keep_configured_providers


def test_summary_lists_defaults_and_sources():
    cfg = {
        "budget_usd": 2.0,
        "reasoning_model": "mock-frontier",
        "reasoning_provider": "mock",
        "targets": {"default": {"accuracy": 0.8, "latency_ms": 2000}},
        "ranking": {"priority": "accuracy", "limits": {"accuracy": "must_meet", "cost": "must_meet", "latency": "must_meet"}},
        "_reasoning_options": [
            {"role": "strongest", "model": "mock-frontier", "provider": "mock", "planning_cost_usd": 0.0}
        ],
    }
    text = "\n".join(summary_lines(cfg, repos=[], offline=True, design=None))
    assert "Gateways found in your environment" in text
    assert "Reasoning model: mock-frontier via mock" in text
    assert "Design doc: none" in text
    assert "Production cost limit per agent run: none" in text
    assert "Must meet" in text
    assert "Preferred: a model that misses this can still be picked" in text


def test_experimental_gateways_are_labelled(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "azure-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    cfg = {
        "budget_usd": 2.0,
        "reasoning_model": "mock-frontier",
        "reasoning_provider": "mock",
        "targets": {"default": {"accuracy": 0.8, "latency_ms": 2000}},
        "ranking": {"priority": "accuracy", "limits": {"accuracy": "must_meet", "cost": "must_meet", "latency": "must_meet"}},
        "_reasoning_options": [
            {"role": "strongest", "model": "mock-frontier", "provider": "mock", "planning_cost_usd": 0.0}
        ],
    }
    text = "\n".join(summary_lines(cfg, repos=[], offline=True, design=None))
    assert "Azure OpenAI (Experimental, not yet tested with a live account)" in text
    assert "Gemini (Experimental, not yet tested with a live account)" in text
    assert "azure-secret" not in text
    assert "gemini-secret" not in text


def test_edit_asks_only_the_chosen_field(monkeypatch):
    answers = iter(["2.0", "y", "y", "y"])
    prompts = []

    def fake_ask(prompt, optional=False):
        prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr("model_selector.interactive.ask", fake_ask)
    cfg = {}
    confirm_setup(cfg, offline=True, interactive=True)
    assert "US dollars" in prompts[0]
    assert prompts[1:] == ["Your choice: ", "Your choice: ", "Your choice: "]
    assert not any(item.startswith("Accuracy target") for item in prompts)
    assert cfg["budget_usd"] == 2.0
    assert cfg["ranking"]["priority"] == "accuracy"


def test_noninteractive_missing_values_stop():
    try:
        confirm_setup({}, offline=False, interactive=False)
        raised = False
    except RuntimeError as exc:
        raised = "missing" in str(exc) and "Suggested values are not used" in str(exc)
    assert raised


def test_hard_and_soft_aliases_still_load():
    policy = normalize_ranking({"priority": "accuracy", "limits": {"accuracy": "hard", "cost": "soft", "latency": "soft"}})
    assert policy["limits"]["accuracy"] == "must_meet"
    assert policy["limits"]["cost"] == "preferred"
    assert eligible({"quality": 0.9}, policy, ["cost"])


def test_litellm_model_is_not_rerouted_to_openrouter(monkeypatch):
    monkeypatch.delenv("LITELLM_BASE_URL", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    catalog = {"models": [{"model": "openai/gpt-4o-mini", "provider": "litellm"}]}
    kept = _keep_configured_providers(catalog)
    assert kept["models"] == []


def test_hardcoded_key_warning_hides_the_value(tmp_path: Path):
    repo = tmp_path / "app"
    repo.mkdir()
    secret = "sk-abcdefghijklmnopqrstuvwxyz"
    (repo / "config.py").write_text(f'API_KEY = "{secret}"\n', encoding="utf-8")
    warnings = hardcoded_key_warnings([repo])
    assert warnings
    assert "config.py line 1" in warnings[0]
    assert secret not in warnings[0]
    assert "will not be used" in warnings[0]


def test_missing_gateway_key_warning(tmp_path: Path, monkeypatch):
    from model_selector.firstrun import gateway_warnings

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    repo = tmp_path / "app"
    repo.mkdir()
    (repo / "agent.py").write_text("client = Groq()\n", encoding="utf-8")
    warnings = gateway_warnings([repo])
    assert any("GROQ_API_KEY is not set" in item for item in warnings)
