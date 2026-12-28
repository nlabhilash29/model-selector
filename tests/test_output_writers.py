import json
from pathlib import Path

from model_selector.adapters.base import apply_adapters
from model_selector.adapters.code_edit import CodeEditAdapter
from model_selector.adapters.writers import (
    AzureWriter,
    BedrockWriter,
    EnvWriter,
    OpenAICompatibleWriter,
    VertexWriter,
)


def _doc():
    return {
        "version": 1,
        "kind": "model-decisions",
        "tasks": [
            {
                "task_id": "handover-summary",
                "pick": {"model": "openai/gpt-4o-mini", "tier": "small"},
                "fallback": {"model": "anthropic/claude-sonnet-4", "tier": "frontier"},
                "why": "small model cleared the bar",
                "evidence": {
                    "call_sites": [
                        {"file": "handover_summary.py", "line": 5, "model": "openai/gpt-4o"}
                    ]
                },
            }
        ],
    }


def test_platform_writers():
    doc = _doc()
    azure = json.loads(AzureWriter().render(doc))
    assert azure["deployments"]["handover-summary"]["deployment"] == "openai/gpt-4o-mini"
    assert "api_version" in azure
    bedrock = json.loads(BedrockWriter().render(doc))
    assert bedrock["models"]["handover-summary"]["model_id"] == "openai/gpt-4o-mini"
    vertex = json.loads(VertexWriter().render(doc))
    assert vertex["models"]["handover-summary"]["model_id"] == "openai/gpt-4o-mini"
    compat = json.loads(OpenAICompatibleWriter().render(doc))
    assert compat["routes"]["handover-summary"]["model"] == "openai/gpt-4o-mini"
    env = EnvWriter().render(doc)
    assert "MODEL_HANDOVER_SUMMARY=openai/gpt-4o-mini" in env
    assert "MODEL_HANDOVER_SUMMARY_FALLBACK=anthropic/claude-sonnet-4" in env


def test_apply_writes_every_target(tmp_path: Path):
    written = apply_adapters(_doc(), tmp_path / "out")
    for name in ("azure", "bedrock", "vertex", "openai-compatible", "env", "json", "yaml", "portkey"):
        assert Path(written[name]).exists()


def test_code_edit_updates_constructor_model(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "handover_summary.py").write_text(
        'from langchain_openai import ChatOpenAI\nllm = ChatOpenAI(model="openai/gpt-4o")\nllm.invoke("hi")\n',
        encoding="utf-8",
    )
    adapter = CodeEditAdapter(repo=repo)
    patch = adapter.render(_doc())
    assert "openai/gpt-4o-mini" in patch
    review = adapter.review(_doc())
    from model_selector.report.render import plain_model_name

    assert plain_model_name("openai/gpt-4o") in review
    assert plain_model_name("openai/gpt-4o-mini") in review
    assert "small model cleared the bar" in review
    assert "not merged" in review


def test_code_edit_prefers_env_var(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "handover_summary.py").write_text(
        'import os\n'
        'from openai import OpenAI\n'
        'client = OpenAI()\n'
        'def write_handover(notes):\n'
        '    return client.chat.completions.create(model=os.environ["MODEL_HANDOVER_SUMMARY"], messages=[])\n',
        encoding="utf-8",
    )
    changes = CodeEditAdapter(repo=repo).plan_changes(_doc())
    assert changes[0]["kind"] == "env"
    assert changes[0]["env"] == "MODEL_HANDOVER_SUMMARY"
    patch = CodeEditAdapter(repo=repo).render(_doc())
    assert "MODEL_HANDOVER_SUMMARY=openai/gpt-4o-mini" in patch
    source = (repo / "handover_summary.py").read_text()
    assert "os.environ" in source
