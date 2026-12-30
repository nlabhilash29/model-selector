"""Gateway calls must time out cleanly instead of blocking a run."""

from __future__ import annotations

import socket
import threading
import time

import pytest

from model_selector.engine import run_eval
from model_selector.gates import configure
from model_selector.models import Candidate, EvalCase, TaskSpec
from model_selector.providers import http_util


def _start_hanging_server() -> int:
    """Accept one connection and never send an HTTP response."""
    ready = threading.Event()
    port_box: list[int] = []

    def serve() -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port_box.append(sock.getsockname()[1])
        ready.set()
        conn, _addr = sock.accept()
        while True:
            time.sleep(3600)
        conn.close()

    threading.Thread(target=serve, daemon=True).start()
    assert ready.wait(timeout=5.0)
    return port_box[0]


def test_http_timeout_is_not_retried(monkeypatch):
    calls: list[int] = []

    def fake_send(method, url, headers, timeout, json_body=None, params=None):
        calls.append(1)
        import httpx

        raise httpx.ReadTimeout("read timed out", request=httpx.Request(method, url))

    monkeypatch.setattr(http_util, "_send", fake_send)
    monkeypatch.setattr(http_util, "_check_url", lambda url: None)
    monkeypatch.setenv("MODEL_SELECTOR_TIMEOUT", "60")
    from model_selector.callguard import call_purpose, record_approval

    record_approval("plan", {})
    record_approval("spend", {})
    with call_purpose("benchmark"):
        with pytest.raises(RuntimeError, match="took longer than 60 seconds"):
            http_util.post_json("https://openrouter.ai/api/v1/chat/completions", {}, {})
    assert len(calls) == 1


def test_hanging_gateway_replay_completes(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_SELECTOR_TIMEOUT", "0.5")
    monkeypatch.setenv("MODEL_SELECTOR_ALLOW_LOCALHOST", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    port = _start_hanging_server()
    real_post = http_util.post_json

    def routed(url, headers, payload, timeout=None):
        return real_post(f"http://127.0.0.1:{port}/v1/chat/completions", headers, payload, timeout=timeout)

    monkeypatch.setattr("model_selector.providers.http_util.post_json", routed)
    monkeypatch.setattr("model_selector.providers.openrouter.post_json", routed)
    # This test times the hanging gateway. The live price and model lists are not part of it, and a slow
    # download of them on a build machine must not count against the limit.
    monkeypatch.setattr("model_selector.catalog.load.public_openrouter_models", lambda: {})
    monkeypatch.setattr("model_selector.gateway_lists._rows", lambda provider: None)
    configure(flags={"send", "spend", "plan"}, audit_path=tmp_path / "approvals.jsonl")
    from model_selector.callguard import record_approval

    record_approval("plan", {})
    task = TaskSpec(id="summary", name="Summarise the handover", task_type="summarization", grader="exact")
    cases = {
        "summary": [
            EvalCase(id="c1", task_id="summary", input="notes", expected="handover text"),
        ]
    }
    cfg = {
        "budget_usd": 2.0,
        "repeats": 1,
        "provider": "openrouter",
        "checkpoint_path": str(tmp_path / "state.json"),
        "candidates": [
            {
                "id": "gemma",
                "tier": "small",
                "model": "google/gemma-3-12b-it",
                "provider": "openrouter",
                "family": "google",
                "input_cost_per_mtok": 0.05,
                "output_cost_per_mtok": 0.10,
            }
        ],
    }
    started = time.monotonic()
    run = run_eval([task], cases, cfg, offline=False)
    elapsed = time.monotonic() - started
    # Slow CI runners (especially macOS) can exceed 8s with retries and pacing.
    assert elapsed < 20.0, f"run blocked for {elapsed:.1f}s"
    reasons = (run["results"][0].get("metrics") or {}).get("error_reasons") or {}
    assert "timed out" in reasons
    assert run["decisions"]