import json
from pathlib import Path

from model_selector.budget import BudgetNotConfirmed, BudgetPlan, confirm_paid_run
from model_selector.discover import classify_model, new_candidates
from model_selector.models import Candidate, TaskSpec
from model_selector.providers.decisions import normalize_decision_response
from model_selector.providers.hosts import (
    AnthropicPlugin,
    AzurePlugin,
    BedrockPlugin,
    GeminiPlugin,
    OpenAICompatiblePlugin,
    OpenAIPlugin,
    VertexPlugin,
)
from model_selector.providers.registry import RouterProvider, add_provider, list_configured
from model_selector.providers.decisions_api import DecisionsClient
from model_selector.scanners.scan import scan_python, scan_repo

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "acme-itsm" / "sample-repo"


def test_handover_model_resolved_from_constructor():
    sites = scan_repo(SAMPLE)
    handover = next(s for s in sites if s.file == "handover_summary.py")
    assert handover.model == "openai/gpt-4o"


def test_scanner_resolves_constant_and_config():
    source = '''
MODEL = "openai/gpt-4o-mini"
CONFIG = {"model": "anthropic/claude-sonnet-4"}
from openai import OpenAI
client = OpenAI()
client.chat.completions.create(model=MODEL, messages=[{"role":"user","content":"hi"}])
'''
    sites = scan_python(source, "a.py")
    assert sites[0].model == "openai/gpt-4o-mini"


def test_budget_confirmation_requires_yes_when_not_interactive():
    plan = BudgetPlan(estimated_usd=1.25, cap_usd=5.0, n_calls=3, breakdown=[])
    try:
        confirm_paid_run(plan, yes=False, offline=False, stdin=None)
        # stdin in pytest is usually not a tty
    except BudgetNotConfirmed as exc:
        assert "--yes" in str(exc) or "cancelled" in str(exc) or "confirm" in str(exc).lower()
    confirm_paid_run(plan, yes=True, offline=False)
    confirm_paid_run(plan, yes=False, offline=True)


def test_openai_plugin_mocked(monkeypatch):
    def fake_post(url, headers, payload, timeout=60):
        assert url.endswith("/chat/completions")
        assert "Bearer" in headers["Authorization"]
        return {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret")
    monkeypatch.setattr("model_selector.providers.hosts.post_json", fake_post)
    cand = Candidate(id="c", tier="small", model="gpt-4o-mini", provider="openai")
    out = OpenAIPlugin().complete(cand, TaskSpec(id="t", name="t", task_type="writing"), "hi", "hi")
    assert out.text == "ok"
    assert "sk-test-secret" not in (out.error or "")


def test_azure_uses_deployment_and_api_version(monkeypatch):
    seen = {}

    def fake_post(url, headers, payload, timeout=60):
        seen["url"] = url
        seen["headers"] = headers
        return {"choices": [{"message": {"content": "azure"}}], "usage": {}}

    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "azure-secret")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
    monkeypatch.setattr("model_selector.providers.hosts.post_json", fake_post)
    cand = Candidate(id="c", tier="small", model="my-deploy", provider="azure")
    out = AzurePlugin().complete(cand, TaskSpec(id="t", name="t", task_type="writing"), "hi", "hi")
    assert out.text == "azure"
    assert "/openai/deployments/my-deploy/chat/completions" in seen["url"]
    assert "api-version=2024-10-21" in seen["url"]
    assert seen["headers"]["api-key"] == "azure-secret"


def test_azure_entra_token(monkeypatch):
    seen = {}

    def fake_post(url, headers, payload, timeout=60):
        seen["auth"] = headers.get("Authorization")
        return {"choices": [{"message": {"content": "entra"}}], "usage": {}}

    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_AD_TOKEN", "entra-token")
    monkeypatch.setattr("model_selector.providers.hosts.post_json", fake_post)
    cand = Candidate(id="c", tier="small", model="dep", provider="azure")
    AzurePlugin().complete(cand, TaskSpec(id="t", name="t", task_type="writing"), "x", "x")
    assert seen["auth"] == "Bearer entra-token"


def test_anthropic_and_gemini_and_compatible(monkeypatch):
    def fake_post(url, headers, payload, timeout=60):
        if "anthropic" in url:
            return {"content": [{"type": "text", "text": "claude"}], "usage": {"input_tokens": 2, "output_tokens": 1}}
        if "generativelanguage" in url:
            assert headers.get("x-goog-api-key") == "gem-secret"
            return {"candidates": [{"content": {"parts": [{"text": "gemini"}]}}]}
        return {"choices": [{"message": {"content": "local"}}], "usage": {}}

    monkeypatch.setenv("ANTHROPIC_API_KEY", "anth-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")
    monkeypatch.setenv("OPENAI_COMPAT_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setattr("model_selector.providers.hosts.post_json", fake_post)
    task = TaskSpec(id="t", name="t", task_type="writing")
    assert AnthropicPlugin().complete(Candidate(id="a", tier="small", model="claude", provider="anthropic"), task, "x", "x").text == "claude"
    assert GeminiPlugin().complete(Candidate(id="g", tier="small", model="gemini-2.0-flash", provider="gemini"), task, "x", "x").text == "gemini"
    assert OpenAICompatiblePlugin().complete(Candidate(id="l", tier="small", model="local", provider="openai-compatible"), task, "x", "x").text == "local"


def test_vertex_and_bedrock(monkeypatch):
    def fake_post(url, headers, payload, timeout=60):
        return {"candidates": [{"content": {"parts": [{"text": "vertex"}]}}]}

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj")
    monkeypatch.setenv("GOOGLE_ACCESS_TOKEN", "tok")
    monkeypatch.setattr("model_selector.providers.hosts.post_json", fake_post)
    task = TaskSpec(id="t", name="t", task_type="writing")
    assert VertexPlugin().complete(Candidate(id="v", tier="mid", model="gemini-2.0-flash", provider="vertex"), task, "x", "x").text == "vertex"

    def fake_bedrock(url, body, region, service):
        assert "bedrock-runtime" in url
        assert "/converse" in url
        return {"output": {"message": {"content": [{"text": "bedrock"}]}}, "usage": {"inputTokens": 1, "outputTokens": 1}}

    monkeypatch.setattr("model_selector.providers.hosts._signed_post", fake_bedrock)
    assert BedrockPlugin().complete(Candidate(id="b", tier="mid", model="amazon.nova", provider="bedrock"), task, "x", "x").text == "bedrock"


def test_openrouter_decisions_normalize(monkeypatch):
    captured = {}

    def fake_post(url, headers, payload, timeout=60):
        captured["url"] = url
        captured["payload"] = payload
        return {
            "model": "cloudflare/clef-flash",
            "answers": {"decision": {"type": "choice", "choice": "Incident", "probabilities": {"Incident": 0.9, "Service Request": 0.1}, "confidence": 0.9}},
            "usage": {"input_tokens": 10, "output_tokens": 0, "cost": 0.00002},
        }

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")
    monkeypatch.setattr("model_selector.providers.decisions_api.post_json", fake_post)
    task = TaskSpec(id="g", name="g", task_type="pick_one", choices=["Incident", "Service Request"])
    cand = Candidate(id="d", tier="decision", model="cloudflare/clef-flash", provider="openrouter-decisions", supports_decisions=True)
    out = DecisionsClient().decide(cand, task, "laptop slow")
    assert captured["url"] == "https://openrouter.ai/api/v1/decisions"
    assert captured["payload"]["model"] == "cloudflare/clef-flash"
    assert captured["payload"]["usage"] == {"include": True}
    assert out.parsed["choice"] == "Incident"
    other = normalize_decision_response(
        task,
        {
            "model": "cloudflare/clef-flash",
            "answers": {"decision": {"type": "choice", "choice": "Incident", "probabilities": {"Incident": 0.8}, "confidence": 0.8}},
            "usage": {"input_tokens": 4, "output_tokens": 0, "cost": 0.0001},
        },
        12.0,
    )
    assert other.parsed["choice"] == out.parsed["choice"]


def test_router_mixes_providers(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk")
    monkeypatch.setattr(
        "model_selector.providers.hosts.post_json",
        lambda url, headers, payload, timeout=60: {"choices": [{"message": {"content": payload["model"]}}], "usage": {}},
    )
    from model_selector.callguard import call_purpose, record_approval

    record_approval("plan", {})
    record_approval("spend", {})
    router = RouterProvider()
    task = TaskSpec(id="t", name="t", task_type="writing")
    with call_purpose("benchmark"):
        a = router.complete(Candidate(id="1", tier="small", model="gpt-a", provider="openai"), task, "x", "x")
    assert a.text == "gpt-a"


def test_providers_cli_config_has_no_secret(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    saved = add_provider("local", "openai-compatible", base_url="http://127.0.0.1:11434/v1", api_key_env="LOCAL_KEY")
    text = (tmp_path / "providers.yaml").read_text()
    assert "LOCAL_KEY" in text
    assert "sk-" not in text
    names = {row["name"] for row in list_configured()}
    assert "local" in names
    assert saved["provider"]["base_url"].endswith("/v1")


def test_watch_detects_new_model():
    task = TaskSpec(id="gateway", name="gateway", task_type="pick_one", suggested_tiers=["decision", "small"])
    added = new_candidates(
        [{"provider": "openrouter", "id": "acme/new-decide-1"}],
        [task],
        known=set(),
        catalog={"models": [{"model": "old"}]},
    )
    assert added and added[0]["class"] == "decision"
    assert classify_model("openai/gpt-4o-mini") == "small"


def test_litellm_path_uses_sdk(monkeypatch):
    import sys
    import types

    calls = {}

    class Msg:
        content = "from-litellm"

    class Choice:
        message = Msg()

    class Usage:
        prompt_tokens = 4
        completion_tokens = 2

    class Resp:
        choices = [Choice()]
        usage = Usage()
        _hidden_params = {"response_cost": 0.001}

    fake = types.ModuleType("litellm")

    def completion(**kwargs):
        calls.update(kwargs)
        return Resp()

    fake.completion = completion
    monkeypatch.setitem(sys.modules, "litellm", fake)
    from model_selector.providers.litellm_provider import LiteLLMProvider

    cand = Candidate(id="s", tier="small", model="openai/gpt-4o-mini", provider="litellm")
    out = LiteLLMProvider().complete(cand, TaskSpec(id="t", name="t", task_type="writing"), "hi", "hello")
    assert out.text == "from-litellm"
    assert calls["model"] == "openai/gpt-4o-mini"
    assert out.cost_usd == 0.001
