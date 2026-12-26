import json
from pathlib import Path

from model_selector.adapters.portkey import PortkeyAdapter
from model_selector.datasources.helicone import HeliconeSource
from model_selector.datasources.langsmith import LangSmithSource
from model_selector.datasources.openrouter_logs import OpenRouterLogsSource
from model_selector.importers.base import import_evals


def test_portkey_config_routes_and_falls_back():
    doc = {
        "tasks": [
            {
                "task_id": "gateway-classify",
                "pick": {"model": "openai/gpt-4o-mini", "tier": "small", "temperature": 0},
                "fallback": {"model": "anthropic/claude-sonnet-4", "tier": "frontier"},
            },
            {"task_id": "facts", "pick": {"tier": "code", "model": "code"}, "fallback": {}},
        ]
    }
    data = json.loads(PortkeyAdapter().render(doc))
    config = data["portkey_config"]
    assert config["strategy"]["mode"] == "conditional"
    route = config["targets"][0]
    assert route["strategy"]["mode"] == "fallback"
    assert route["targets"][0]["override_params"]["model"] == "@openai/gpt-4o-mini"
    assert "facts" in data["model_selector"]["code_tasks"]


def test_braintrust_and_deepeval_import(tmp_path: Path):
    bt = tmp_path / "export.braintrust.json"
    bt.write_text(
        json.dumps([{"id": "r1", "input": "slow laptop", "expected": "Incident", "metadata": {"scorer": "ExactMatch"}, "scores": {"ExactMatch": 1}}]),
        encoding="utf-8",
    )
    cases = import_evals(bt, task_id="gateway")
    assert cases[0].expected == "Incident"
    assert cases[0].metadata["grader"] == "exact"

    de = tmp_path / "goldens.deepeval.json"
    de.write_text(
        json.dumps([{"name": "g1", "input": "hello", "expected_output": "world", "metrics": ["GEval"]}]),
        encoding="utf-8",
    )
    cases = import_evals(de, task_id="write")
    assert cases[0].expected == "world"
    assert cases[0].metadata["grader"] == "llm_judge"


def test_langsmith_helicone_openrouter_logs(monkeypatch, tmp_path: Path):
    def fake_post(url, headers, payload, timeout=60):
        if "smith" in url or url.endswith("/runs/query"):
            return {
                "items": [
                    {
                        "name": "gateway",
                        "inputs": {"text": "email me at a@example.com"},
                        "outputs": {"text": "Incident"},
                        "start_time": "2026-01-01T00:00:00Z",
                        "end_time": "2026-01-01T00:00:01Z",
                        "total_cost": 0.002,
                        "extra": {"invocation_params": {"model": "gpt-4o-mini"}},
                    }
                ]
            }
        return {
            "data": [
                {
                    "model": "gpt-4o-mini",
                    "latency": 120,
                    "cost": 0.001,
                    "request_body": {"messages": [{"role": "user", "content": "hi"}]},
                    "response_body": {"choices": [{"message": {"content": "hello"}}]},
                }
            ]
        }

    def fake_get(url, headers, params=None, timeout=60):
        if url.endswith("/sessions"):
            return [{"id": "proj-1"}]
        if url.endswith("/generation"):
            return {"data": {"id": params["id"], "model": "openai/gpt-4o-mini", "latency": 90, "total_cost": 0.0003, "created_at": "2026-01-02T00:00:00Z"}}
        return {"data": {"input": {"messages": [{"role": "user", "content": "need access"}]}, "output": {"completion": "Service Request"}}}

    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-secret")
    monkeypatch.setenv("LANGSMITH_PROJECT", "default")
    monkeypatch.setenv("HELICONE_API_KEY", "hc-secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")
    monkeypatch.setattr("model_selector.datasources.langsmith.post_json", fake_post)
    monkeypatch.setattr("model_selector.datasources.langsmith.get_json", fake_get)
    monkeypatch.setattr("model_selector.datasources.helicone.post_json", fake_post)
    monkeypatch.setattr("model_selector.datasources.openrouter_logs.get_json", fake_get)

    ls = LangSmithSource().fetch(start="2026-01-01T00:00:00Z")
    assert ls[0]["model"] == "gpt-4o-mini"
    assert ls[0]["latency_ms"] == 1000
    hc = HeliconeSource().fetch(start="2026-01-01T00:00:00Z", end="2026-01-03T00:00:00Z")
    assert hc[0]["cost_usd"] == 0.001
    assert hc[0]["expected"] == "hello"
    logs = OpenRouterLogsSource().fetch(generation_ids=["gen-123"])
    assert logs[0]["input"][0]["content"] == "need access"
    assert logs[0]["cost_usd"] == 0.0003
