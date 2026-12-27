"""Replay saved gateway replies through a full audit with no network."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from model_selector.gates import configure
from model_selector.modes import audit

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "acme-itsm" / "sample-repo"
RECORDED = Path(__file__).resolve().parent / "fixtures" / "recorded"


def _chat(prompt: str) -> dict:
    if prompt.startswith("Draft the agent flow"):
        content = {
            "steps": [
                {"id": "gateway-classify", "purpose": "Classify the request.", "task_type": "pick_one", "from_steps": ["gateway-classify"], "feeds": []},
                {"id": "handover-summary", "purpose": "Summarize the handover.", "task_type": "summarization", "from_steps": ["handover-summary"], "feeds": []},
            ],
            "links": [],
            "mismatches": [],
        }
    elif prompt.startswith("You help an engineer choose"):
        content = {
            "steps": [
                {"id": "gateway-classify", "candidates": [{"model": "openai/gpt-4o-mini", "provider": "openrouter", "why": "A small model is enough to try first."}], "cases": [{"input": "Classify this ticket", "expected": "billing"}]},
                {"id": "handover-summary", "candidates": [{"model": "openai/gpt-4o-mini", "provider": "openrouter", "why": "A small model is enough to try first."}], "cases": [{"input": "Summarize this handover", "expected": "The request was handed over."}]},
            ]
        }
    else:
        content = {"answer": "yes"}
    payload = json.loads((RECORDED / "chat.json").read_text(encoding="utf-8"))
    payload["choices"][0]["message"]["content"] = json.dumps(content)
    return payload


def test_recorded_audit_replay(tmp_path: Path, monkeypatch):
    repo = tmp_path / "sample-repo"
    shutil.copytree(SAMPLE, repo)
    config = tmp_path / "model-selector.yaml"
    config.write_text(
        "budget_usd: 1.0\n"
        "reasoning_model: anthropic/claude-sonnet-5.6\n"
        "reasoning_provider: openrouter\n"
        "provider: openrouter\n"
        "judge_model: openai/gpt-4o-mini\n"
        "generator_model: openai/gpt-4o-mini\n"
        "synthetic_per_example: 0\n"
        "targets:\n  default:\n    accuracy: 0.8\n    latency_ms: 2000\n"
        "ranking:\n  priority: accuracy\n  limits: {accuracy: must_meet, cost: must_meet, latency: must_meet}\n",
        encoding="utf-8",
    )
    models = json.loads((RECORDED / "models.json").read_text(encoding="utf-8"))

    def fake_post(url, headers, payload, timeout=60.0):
        prompt = payload["messages"][0]["content"]
        if isinstance(prompt, list):
            prompt = " ".join(str(part.get("text") or "") for part in prompt if isinstance(part, dict))
        return _chat(str(prompt))

    def fake_get(url, headers, timeout=8.0):
        return models

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("MODEL_SELECTOR_REASONING_MODEL", "anthropic/claude-sonnet-5.6")
    monkeypatch.setenv("MODEL_SELECTOR_REASONING_PROVIDER", "openrouter")
    monkeypatch.setattr("model_selector.providers.http_util.post_json", fake_post)
    monkeypatch.setattr("model_selector.providers.http_util.get_json", fake_get)
    monkeypatch.setattr("model_selector.providers.openrouter.post_json", fake_post)
    monkeypatch.setattr("model_selector.providers.hosts.get_json", fake_get)
    monkeypatch.setattr("model_selector.catalog.load.public_openrouter_models", lambda: {
        row["id"]: {
            "prompt": float(row["pricing"]["prompt"]),
            "completion": float(row["pricing"]["completion"]),
            "context_length": row["context_length"],
            "modality": "text",
        }
        for row in models["data"]
    })
    configure(
        flags={"flow-send", "flow", "plan", "send", "spend", "judge"},
        approver="replay",
        audit_path=tmp_path / "approvals.jsonl",
    )
    result = audit(
        repo,
        out_dir=tmp_path / "audit",
        config_path=config,
        offline=False,
        budget=1.0,
    )
    assert (tmp_path / "audit" / "report.md").exists()
    assert result
    saved = (tmp_path / "audit" / "run-settings.yaml").read_text(encoding="utf-8")
    assert "reasoning_model" in saved


def test_replay_asks_for_the_reasoning_model_once(tmp_path: Path, monkeypatch):
    repo = tmp_path / "sample-repo"
    shutil.copytree(SAMPLE, repo)
    config = tmp_path / "model-selector.yaml"
    config.write_text(
        "budget_usd: 0.20\n"
        "provider: openrouter\n"
        "targets:\n  default:\n    accuracy: 0.8\n    latency_ms: 2000\n"
        "ranking:\n  priority: accuracy\n  limits: {accuracy: must_meet, cost: must_meet, latency: must_meet}\n",
        encoding="utf-8",
    )
    models = json.loads((RECORDED / "models.json").read_text(encoding="utf-8"))
    prompts = []

    def fake_post(url, headers, payload, timeout=60.0):
        prompt = payload["messages"][0]["content"]
        if isinstance(prompt, list):
            prompt = " ".join(str(part.get("text") or "") for part in prompt if isinstance(part, dict))
        return _chat(str(prompt))

    def fake_ask(prompt, optional=False):
        prompts.append(prompt)
        if "budget" in prompt.lower():
            return "0.20"
        if prompt.startswith("Type y"):
            return "y"
        return ""

    monkeypatch.delenv("MODEL_SELECTOR_REASONING_MODEL", raising=False)
    monkeypatch.delenv("MODEL_SELECTOR_REASONING_PROVIDER", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("model_selector.providers.http_util.post_json", fake_post)
    monkeypatch.setattr("model_selector.providers.openrouter.post_json", fake_post)
    monkeypatch.setattr("model_selector.providers.hosts.get_json", lambda *a, **k: models)
    monkeypatch.setattr("model_selector.catalog.load.public_openrouter_models", lambda: {
        row["id"]: {
            "prompt": float(row["pricing"]["prompt"]),
            "completion": float(row["pricing"]["completion"]),
            "context_length": row["context_length"],
            "modality": "text",
        }
        for row in models["data"]
    })
    monkeypatch.setattr("model_selector.interactive.stdin_is_interactive", lambda: True)
    monkeypatch.setattr("model_selector.interactive.ask", fake_ask)
    monkeypatch.setattr("model_selector.gates.stdin_is_interactive", lambda: True, raising=False)
    configure(flags=set(), audit_path=tmp_path / "approvals.jsonl")
    audit(repo, out_dir=tmp_path / "audit", config_path=config, offline=False, budget=0.20)
    asked = [item for item in prompts if "model should read" in item.lower() or item.startswith("Reasoning model")]
    assert len(asked) <= 1
    assert not any(item.startswith("Reasoning model") for item in prompts)
    assert (tmp_path / "audit" / "test-plan.yaml").exists()
