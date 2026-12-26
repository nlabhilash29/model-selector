"""Security controls added or confirmed for production use. Fixtures are synthetic."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest

from model_selector.budget import BudgetExceeded, SpendTracker
from model_selector.cli import main
from model_selector.modes import audit
from model_selector.netguard import UnsafeURL, check_url, forbid_network
from model_selector.pii import scrub_text
from model_selector.privacy import safe_error
from model_selector.providers.http_util import post_json
from model_selector.runtime.plugin import load_plugin
from model_selector.secrets import redact_text

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "acme-helpdesk-agent"


def test_plugin_py_requires_opt_in(tmp_path: Path):
    (tmp_path / "plugin.py").write_text("def create_plugin(root):\n    raise RuntimeError('executed')\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="--allow-plugin"):
        load_plugin(tmp_path)
    with pytest.raises(RuntimeError, match="executed"):
        load_plugin(tmp_path, allow_plugin=True)


def test_unknown_provider_host_is_refused():
    with pytest.raises(UnsafeURL, match="allowlist"):
        check_url("https://evil.example/v1")


def test_offline_mode_blocks_http():
    forbid_network()
    with pytest.raises((UnsafeURL, RuntimeError), match="offline"):
        post_json("https://api.openai.com/v1/chat/completions", {}, {"model": "x"})


def test_offline_audit_makes_no_network_calls(tmp_path: Path, monkeypatch):
    def blocked(*_args, **_kwargs):
        raise AssertionError("offline mode opened a network connection")

    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    from model_selector.gates import configure

    configure(flags={"logs"}, approver="test", audit_path=tmp_path / "a.jsonl")
    result = audit(
        FIXTURE,
        out_dir=tmp_path / "audit",
        config_path=FIXTURE / "model-selector.yaml",
        offline=True,
        logs=[FIXTURE / "logs" / "production.jsonl"],
    )
    assert result["status"] == "ok"


def test_spend_reserve_happens_before_the_call():
    tracker = SpendTracker(0.01)
    tracker.reserve(0.005)
    with pytest.raises(BudgetExceeded, match="No call was made"):
        tracker.reserve(0.02)


def test_fixture_logs_are_scrubbed_by_default():
    raw = (FIXTURE / "logs" / "production.jsonl").read_text(encoding="utf-8")
    assert "maya.chen@acme.example" in raw
    cleaned = scrub_text(raw)
    assert "maya.chen@acme.example" not in cleaned
    assert "+1-415-555-0142" not in cleaned


def test_helpdesk_path_is_not_treated_as_a_secret():
    message = safe_error(RuntimeError("scan failed in /tmp/acme-helpdesk-agent"))
    assert "helpdesk" in message
    assert "sk-abcdefghijklmnopqrstuvwxyz" not in redact_text("token sk-abcdefghijklmnopqrstuvwxyz")


def test_unscrubbed_opt_out_prints_a_warning(tmp_path: Path, capsys):
    code = main(
        [
            "audit",
            str(FIXTURE),
            "--offline",
            "--config",
            str(FIXTURE / "model-selector.yaml"),
            "--out",
            str(tmp_path / "out"),
            "--allow-unscrubbed-pii",
        ]
    )
    assert code == 0
    assert "WARNING" in capsys.readouterr().err


def test_output_files_are_private(tmp_path: Path):
    from model_selector.gates import configure

    configure(flags={"logs"}, approver="test", audit_path=tmp_path / "a.jsonl")
    out = tmp_path / "audit"
    audit(
        FIXTURE,
        out_dir=out,
        config_path=FIXTURE / "model-selector.yaml",
        offline=True,
    )
    report = out / "report.md"
    assert report.exists()
    if os.name != "nt":
        assert oct(report.stat().st_mode & 0o777) == "0o600"


def test_secret_scan_script_passes():
    import subprocess
    import sys

    result = subprocess.run([sys.executable, str(ROOT / "scripts" / "secret_scan.py")], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_approvals_and_reports_do_not_store_env_keys(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-secret-value-zzzz")
    from model_selector.gates import configure, require

    configure(flags={"spend"}, approver="alex", audit_path=tmp_path / "approvals.jsonl")
    require("spend", {"estimated_usd": 0.1, "note": "sk-live-secret-value-zzzz"})
    blob = (tmp_path / "approvals.jsonl").read_text(encoding="utf-8")
    yaml_blob = (tmp_path / "approvals.yaml").read_text(encoding="utf-8")
    assert "sk-live-secret-value-zzzz" not in blob
    assert "sk-live-secret-value-zzzz" not in yaml_blob
