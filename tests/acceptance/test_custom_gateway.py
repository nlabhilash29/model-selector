"""A user-configured OpenAI-compatible gateway can be planned and audited."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "parcel-router"


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path.endswith("/models"):
            self._send({"data": [{"id": "my-org/my-model"}]})
            return
        self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        model = body.get("model")
        self._send(
            {
                "choices": [{"message": {"content": json.dumps({"choice": "ground"})}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4, "cost": 0.00002},
                "model": model,
            }
        )

    def _send(self, payload):
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def test_custom_gateway_plan_and_audit_reach_the_report(tmp_path: Path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        repo = tmp_path / "app"
        shutil.copytree(FIXTURE, repo, ignore=shutil.ignore_patterns("calibration.yaml", "approvals.yaml"))
        port = server.server_address[1]
        cfg = yaml.safe_load((repo / "model-selector.yaml").read_text(encoding="utf-8"))
        cfg["providers"] = [
            {
                "name": "my-gateway",
                "type": "openai-compatible",
                "base_url": f"http://127.0.0.1:{port}/v1",
                "api_key_env": "MY_GATEWAY_API_KEY",
            }
        ]
        cfg["models"] = [
            {
                "id": "my-gateway-small",
                "model": "my-org/my-model",
                "provider": "my-gateway",
                "class": "small",
                "input_cost_per_mtok": 0.10,
                "output_cost_per_mtok": 0.40,
            }
        ]
        cfg["judge_model"] = "my-org/my-model"
        cfg["generator_model"] = "my-org/my-model"
        (repo / "model-selector.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src")
        env["MY_GATEWAY_API_KEY"] = "test-key"
        env.pop("OPENROUTER_API_KEY", None)
        plan = subprocess.run(
            [
                sys.executable,
                "-m",
                "model_selector.cli",
                "plan",
                str(repo / "design.md"),
                "--config",
                str(repo / "model-selector.yaml"),
                "--out",
                str(tmp_path / "plan"),
                "--approve-plan",
                "--approve-spend",
                "--approve-send",
                "--approve-design-send",
                "--approve-flow",
                "--approver",
                "accept",
            ],
            cwd=repo,
            env=env,
            text=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            check=False,
        )
        assert plan.returncode == 0, plan.stderr
        report = (tmp_path / "plan" / "report.md").read_text(encoding="utf-8")
        assert "Spent:" in report
        assert "provider usage cost" in report or "price table" in report
        cal = subprocess.run(
            [
                sys.executable,
                "-m",
                "model_selector.cli",
                "calibrate",
                "--example",
                str(repo),
                "--approve-calibration",
                "--approver",
                "accept",
            ],
            cwd=repo,
            env=env,
            text=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            check=False,
        )
        assert cal.returncode == 0, cal.stderr
        audit = subprocess.run(
            [
                sys.executable,
                "-m",
                "model_selector.cli",
                "audit",
                str(repo),
                "--config",
                str(repo / "model-selector.yaml"),
                "--logs",
                str(repo / "logs" / "runs.csv"),
                "--out",
                str(tmp_path / "audit"),
                "--approve-logs",
                "--approve-plan",
                "--approve-spend",
                "--approve-send",
                "--approve-flow-send",
                "--approve-flow",
                "--approver",
                "accept",
            ],
            cwd=repo,
            env=env,
            text=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            check=False,
        )
        assert audit.returncode == 0, audit.stderr
        audit_report = (tmp_path / "audit" / "report.md").read_text(encoding="utf-8")
        assert "Spent:" in audit_report
        run = json.loads((tmp_path / "audit" / "run.json").read_text(encoding="utf-8"))
        assert run["budget"]["spent_usd"] >= 0
    finally:
        server.shutdown()
