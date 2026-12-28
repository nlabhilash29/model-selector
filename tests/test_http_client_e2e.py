"""Exercise the real guarded HTTP client (not mocks on _send)."""

from __future__ import annotations

import gzip
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from model_selector.providers import http_util

_CHAT_BODY = json.dumps(
    {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
).encode()
_GZIP_BODY = gzip.compress(_CHAT_BODY)


class _MockGateway(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path.endswith("/hang"):
            time.sleep(3600)
            return
        if self.path.endswith("/chunked"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            chunk = _CHAT_BODY
            self.wfile.write(f"{len(chunk):x}\r\n".encode())
            self.wfile.write(chunk + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            return
        if self.path.endswith("/chunked-gzip"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            chunk = _GZIP_BODY
            self.wfile.write(f"{len(chunk):x}\r\n".encode())
            self.wfile.write(chunk + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            return
        if self.path.endswith("/gzip"):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(_GZIP_BODY)))
            self.end_headers()
            self.wfile.write(_GZIP_BODY)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(_CHAT_BODY)))
        self.end_headers()
        self.wfile.write(_CHAT_BODY)

    def log_message(self, *_args) -> None:
        return


def _serve() -> tuple[HTTPServer, int]:
    server = HTTPServer(("127.0.0.1", 0), _MockGateway)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, server.server_address[1]


def _call(url: str, timeout: float | None = None) -> dict:
    from model_selector.callguard import call_purpose, record_approval

    record_approval("plan", {})
    record_approval("spend", {})
    with call_purpose("benchmark"):
        return http_util.post_json(url, {"Content-Type": "application/json"}, {"model": "m", "messages": []}, timeout=timeout)


def test_real_client_parses_normal_json_body(monkeypatch):
    monkeypatch.setenv("MODEL_SELECTOR_ALLOW_LOCALHOST", "1")
    server, port = _serve()
    try:
        data = _call(f"http://127.0.0.1:{port}/v1/chat/completions")
        assert data["choices"][0]["message"]["content"] == "ok"
    finally:
        server.shutdown()


def test_real_client_parses_gzip_body(monkeypatch):
    monkeypatch.setenv("MODEL_SELECTOR_ALLOW_LOCALHOST", "1")
    server, port = _serve()
    try:
        data = _call(f"http://127.0.0.1:{port}/v1/chat/completions/gzip")
        assert data["choices"][0]["message"]["content"] == "ok"
    finally:
        server.shutdown()


def test_real_client_parses_chunked_gzip_stream(monkeypatch):
    monkeypatch.setenv("MODEL_SELECTOR_ALLOW_LOCALHOST", "1")
    server, port = _serve()
    try:
        data = _call(f"http://127.0.0.1:{port}/v1/chat/completions/chunked-gzip")
        assert data["choices"][0]["message"]["content"] == "ok"
    finally:
        server.shutdown()


def test_real_client_parses_chunked_stream(monkeypatch):
    monkeypatch.setenv("MODEL_SELECTOR_ALLOW_LOCALHOST", "1")
    server, port = _serve()
    try:
        data = _call(f"http://127.0.0.1:{port}/v1/chat/completions/chunked")
        assert data["choices"][0]["message"]["content"] == "ok"
    finally:
        server.shutdown()


def test_real_client_times_out_on_hanging_gateway(monkeypatch):
    monkeypatch.setenv("MODEL_SELECTOR_ALLOW_LOCALHOST", "1")
    monkeypatch.setenv("MODEL_SELECTOR_TIMEOUT", "0.4")

    def _hang_server() -> int:
        ready = threading.Event()
        port_box: list[int] = []

        def serve() -> None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port_box.append(sock.getsockname()[1])
            ready.set()
            conn, _ = sock.accept()
            while True:
                time.sleep(3600)
            conn.close()

        threading.Thread(target=serve, daemon=True).start()
        ready.wait(timeout=5.0)
        return port_box[0]

    port = _hang_server()
    with pytest.raises(RuntimeError, match="took longer than"):
        _call(f"http://127.0.0.1:{port}/v1/chat/completions/hang", timeout=0.4)