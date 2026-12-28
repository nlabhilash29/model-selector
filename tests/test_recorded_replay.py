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


def _cases_for(prompt: str, step_id: str) -> list[dict]:
    marker = "Steps: "
    at = prompt.find(marker)
    row = {}
    if at >= 0:
        raw = prompt[at + len(marker) :]
        end = raw.find("\nCatalog:")
        try:
            row = next(item for item in json.loads(raw[:end] if end >= 0 else raw) if str(item.get("id")) == step_id)
        except (json.JSONDecodeError, StopIteration):
            row = {}
    labels = row.get("labels") or []
    keys = row.get("json_keys") or []
    cases = []
    for index in range(1, 5):
        if labels:
            expected = labels[index % len(labels)]
        elif keys:
            expected = {key: f"{key}-{index}" for key in keys}
        elif row.get("output") == "text" or "summar" in str(row.get("name") or "").lower() or "diagnos" in str(row.get("name") or "").lower():
            expected = f"A short free-text answer for case {index}."
        else:
            expected = f"answer-{index}"
        cases.append({"input": f"Example {index} for {step_id}", "expected": expected})
    return cases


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
        ids = []
        marker = "Steps: "
        at = prompt.find(marker)
        if at >= 0:
            raw = prompt[at + len(marker) :]
            end = raw.find("\nCatalog:")
            try:
                ids = [str(row.get("id")) for row in json.loads(raw[:end] if end >= 0 else raw)]
            except json.JSONDecodeError:
                ids = []
        if not ids:
            ids = ["gateway-classify", "handover-summary"]
        content = {
            "steps": [
                {
                    "id": step_id,
                    "candidates": [
                        {"model": "openai/gpt-4o-mini", "provider": "openrouter", "why": "A small model is enough to try first."},
                        {"model": "anthropic/claude-sonnet-5.6", "provider": "openrouter", "why": "A stronger model can check the harder cases."},
                    ],
                    "cases": _cases_for(prompt, step_id),
                }
                for step_id in ids
            ]
        }
    else:
        from test_replay_ci import _answer_for

        payload = json.loads((RECORDED / "chat.json").read_text(encoding="utf-8"))
        if "Score 0-1" in prompt:
            payload["choices"][0]["message"]["content"] = json.dumps({"score": 1.0, "pass": True, "reason": "The answer matches."})
        else:
            payload["choices"][0]["message"]["content"] = _answer_for(prompt)
        return payload
    payload = json.loads((RECORDED / "chat.json").read_text(encoding="utf-8"))
    payload["choices"][0]["message"]["content"] = json.dumps(content)
    return payload


def test_recorded_audit_replay(tmp_path: Path, monkeypatch):
    repo = tmp_path / "sample-repo"
    shutil.copytree(SAMPLE, repo)
    config = tmp_path / "model-selector.yaml"
    config.write_text(
        "budget_usd: 5.0\n"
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
        budget=5.0,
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
        "budget_usd: 5.0\n"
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
        if prompt.startswith("Test cases"):
            return "w"
        if prompt.startswith("Next choice"):
            return "n"
        if prompt.startswith("Type y") or prompt.startswith("Your choice"):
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
    audit(repo, out_dir=tmp_path / "audit", config_path=config, offline=False, budget=5.0)
    asked = [item for item in prompts if "model should read" in item.lower() or item.startswith("Reasoning model")]
    assert len(asked) <= 1
    assert not any(item.startswith("Reasoning model") for item in prompts)
    assert (tmp_path / "audit" / "test-plan.yaml").exists()


def test_multi_agent_replay_groups_shared_calls(tmp_path: Path, monkeypatch):
    root = ROOT / "examples" / "three-agents"
    repos = [root / "triage", root / "access", root / "incident"]
    config = tmp_path / "model-selector.yaml"
    config.write_text(
        "budget_usd: 5.0\n"
        "reasoning_model: anthropic/claude-sonnet-5.6\n"
        "reasoning_provider: openrouter\n"
        "provider: openrouter\n"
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

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("MODEL_SELECTOR_REASONING_MODEL", "anthropic/claude-sonnet-5.6")
    monkeypatch.setenv("MODEL_SELECTOR_REASONING_PROVIDER", "openrouter")
    monkeypatch.setattr("model_selector.providers.http_util.post_json", fake_post)
    monkeypatch.setattr("model_selector.providers.openrouter.post_json", fake_post)
    monkeypatch.setattr("model_selector.providers.hosts.get_json", lambda *a, **k: models)
    monkeypatch.setattr(
        "model_selector.catalog.load.public_openrouter_models",
        lambda: {
            row["id"]: {
                "prompt": float(row["pricing"]["prompt"]),
                "completion": float(row["pricing"]["completion"]),
                "context_length": row["context_length"],
                "modality": "text",
            }
            for row in models["data"]
        },
    )
    configure(flags={"flow-send", "flow", "plan", "send", "spend", "judge"}, approver="replay", audit_path=tmp_path / "approvals.jsonl")
    audit(repos, out_dir=tmp_path / "audit", config_path=config, offline=False, budget=5.0)
    flow = (tmp_path / "audit" / "flow.yaml").read_text(encoding="utf-8")
    assert "Classify request" in flow or "classify" in flow.lower()
    assert "Triage" in flow and "Access" in flow and "Incident" in flow
    report = (tmp_path / "audit" / "report.md").read_text(encoding="utf-8")
    assert "+ " not in report or "more" not in report
