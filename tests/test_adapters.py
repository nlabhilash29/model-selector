import json
from pathlib import Path

from model_selector.adapters.base import apply_adapters
from model_selector.adapters.portkey import PortkeyAdapter
from model_selector.adapters.code_edit import CodeEditAdapter
from model_selector.adapters.litellm import LiteLLMAdapter
from model_selector.adapters.openrouter import OpenRouterAdapter
from model_selector.decisions import write_decisions
from model_selector.models import TaskDecision


def _doc():
    return {
        "version": 1,
        "kind": "model-decisions",
        "tasks": [
            {
                "task_id": "gateway-classify",
                "pick": {"model": "mock-decision", "tier": "decision", "temperature": 0},
                "fallback": {"model": "mock-llm", "tier": "llm", "when": {"confidence_below": 0.6}},
                "evidence": {
                    "call_sites": [
                        {"file": "gateway_classify.py", "model": "anthropic/claude-sonnet-4"}
                    ]
                },
                "config_snippet": "model: mock-decision\n",
            }
        ],
    }


def test_litellm_adapter_writes_model_list():
    text = LiteLLMAdapter().render(_doc())
    assert "model_list" in text
    assert "task-gateway-classify" in text
    assert "mock-decision" in text
    assert "fallbacks" in text


def test_openrouter_adapter_allow_list():
    data = json.loads(OpenRouterAdapter().render(_doc()))
    assert "mock-decision" in data["allowed_models"]
    assert data["routes"]["gateway-classify"]["model"] == "mock-decision"


def test_portkey_writes_config():
    text = PortkeyAdapter().render(_doc())
    assert "portkey_config" in text
    assert "fallback" in text


def test_code_edit_patch_applies_to_crlf_source(tmp_path: Path):
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    source = repo / "gateway_classify.py"
    source.write_bytes(b'client.chat.completions.create(model="anthropic/claude-sonnet-4")\r\n')
    patch_path = CodeEditAdapter(repo=repo).write(_doc(), tmp_path / "model-selector.patch")
    patch = patch_path.read_bytes()
    assert b"\r\n" in patch
    applied = subprocess.run(["git", "apply", "--", str(patch_path)], cwd=repo, capture_output=True, text=True)
    assert applied.returncode == 0, applied.stderr
    assert b"mock-decision" in source.read_bytes()


def test_code_edit_patch(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "gateway_classify.py").write_text(
        'client.chat.completions.create(model="anthropic/claude-sonnet-4")\n',
        encoding="utf-8",
    )
    patch = CodeEditAdapter(repo=repo).render(_doc())
    assert "mock-decision" in patch
    assert "gateway_classify.py" in patch


def test_apply_adapters(tmp_path: Path):
    written = apply_adapters(_doc(), tmp_path / "out")
    assert Path(written["litellm"]).exists()
    assert Path(written["openrouter"]).exists()
    assert Path(written["code"]).exists()
