"""HTTP allowlist for read-only gateway model-catalog requests."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

_CATALOG_BLOCK = (
    "A catalog lookup was blocked because only read-only model-list GET requests are allowed. "
    "Nothing was sent."
)


def authorize_catalog_http(
    *,
    method: str,
    url: str,
    json_body: object | None = None,
    params: dict | None = None,
) -> None:
    """Raise unless this is an allowlisted model-list GET with no body."""
    verb = str(method or "").upper()
    if verb != "GET":
        raise RuntimeError(_CATALOG_BLOCK)
    if json_body is not None:
        raise RuntimeError(_CATALOG_BLOCK)
    parsed = urlparse(str(url or "").strip())
    path = parsed.path.rstrip("/") or "/"
    host = (parsed.hostname or "").lower()
    if not host:
        raise RuntimeError(_CATALOG_BLOCK)
    if not _catalog_path_allowed(host, path, parsed.query):
        raise RuntimeError(_CATALOG_BLOCK)


def _catalog_path_allowed(host: str, path: str, query: str) -> bool:
    if host == "openrouter.ai" and path == "/api/v1/models":
        return True
    if host == "api.openai.com" and path == "/v1/models":
        return True
    if host == "api.anthropic.com" and path == "/v1/models":
        return True
    if host == "api.groq.com" and path == "/openai/v1/models":
        return True
    if host == "generativelanguage.googleapis.com" and path == "/v1beta/models":
        return True
    if re.fullmatch(r"bedrock\.[a-z0-9-]+\.amazonaws\.com", host) and path == "/foundation-models":
        return True
    if re.fullmatch(r"[a-z0-9-]+-aiplatform\.googleapis\.com", host) and path.endswith("/publishers/google/models"):
        return True
    if path.endswith("/openai/models") and "api-version=" in (query or ""):
        return True
    if path.endswith("/models") and not re.search(r"/models/[^/]+", path):
        q = parse_qs(query or "", keep_blank_values=True)
        blocked = {":generateContent", ":chat", ":completions", ":embed"}
        if any(marker in path for marker in blocked):
            return False
        if path.endswith("/chat/completions") or path.endswith("/completions"):
            return False
        return True
    return False