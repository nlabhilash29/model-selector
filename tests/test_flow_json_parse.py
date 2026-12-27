"""Flow drafts must read reasoning replies that are not bare JSON."""

from __future__ import annotations

import os

import json
from pathlib import Path

import pytest

from model_selector.reasoned_flow import _live_design_draft, _live_draft
from model_selector.reasoner import parse_reasoning_json

FLOW = {"steps": [{"id": "choose", "task_type": "pick_one"}], "links": [], "mismatches": []}
PLAIN = json.dumps(FLOW)
FENCED = "```json\n" + PLAIN + "\n```"
PROSE = "Here is the flow.\n" + PLAIN + "\nThanks."
TRUNCATED = '{"steps": [{"id": "choose", "task_type": "pick_one"'


class _Out:
    def __init__(self, text: str) -> None:
        self.text = text
        self.parsed = None
        self.error = None
        self.cost_usd = 0.0


def _cfg(tmp_path: Path) -> dict:
    return {
        "reasoning_model": "mock-reasoner",
        "reasoning_provider": "mock",
        "_out_dir": str(tmp_path),
    }


def _stub(monkeypatch, text: str, seen: dict | None = None):
    class _Router:
        def complete(self, candidate, task, case_input, prompt):
            if seen is not None:
                seen["max_tokens"] = candidate.max_tokens
            return _Out(text)

    monkeypatch.setattr("model_selector.providers.registry.RouterProvider", _Router)


@pytest.mark.parametrize("draft", ["code", "design"])
@pytest.mark.parametrize(
    "reply",
    [PLAIN, FENCED, PROSE],
    ids=["plain", "fenced", "prose"],
)
def test_flow_draft_reads_wrapped_replies(tmp_path: Path, monkeypatch, draft: str, reply: str):
    seen = {}
    _stub(monkeypatch, reply, seen)
    if draft == "code":
        parsed = _live_draft([], _cfg(tmp_path), None, out_dir=tmp_path)
    else:
        parsed = _live_design_draft("Design text", _cfg(tmp_path), [], out_dir=tmp_path)
    assert parsed["steps"][0]["id"] == "choose"
    assert seen["max_tokens"] == 4000


@pytest.mark.parametrize("draft", ["code", "design"])
def test_truncated_flow_reply_is_saved_and_named(tmp_path: Path, monkeypatch, draft: str):
    secret = "sk-abcdefghijklmnopqrstuvwxyz"
    monkeypatch.setenv("OPENROUTER_API_KEY", secret)
    _stub(monkeypatch, TRUNCATED + " " + secret)
    with pytest.raises(RuntimeError) as caught:
        if draft == "code":
            _live_draft([], _cfg(tmp_path), None, out_dir=tmp_path)
        else:
            _live_design_draft("Design text", _cfg(tmp_path), [], out_dir=tmp_path)
    message = str(caught.value)
    saved = tmp_path / "flow-reply.txt"
    assert saved.exists()
    assert str(saved) in message
    assert "could not read" in message
    assert "Nothing was charged beyond that model call" in message
    assert "Try again, or pick a different reasoning model" in message
    assert message.count("\n") == 2
    assert secret not in message
    body = saved.read_text(encoding="utf-8")
    assert secret not in body
    assert "[redacted]" in body
    if os.name != "nt":
        assert saved.stat().st_mode & 0o777 == 0o600


def test_shared_parser_reads_fence_and_prose():
    assert parse_reasoning_json(FENCED)["steps"]
    assert parse_reasoning_json(PROSE)["steps"]
    assert parse_reasoning_json(PLAIN)["steps"]
    assert parse_reasoning_json(TRUNCATED) is None
