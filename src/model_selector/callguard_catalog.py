"""HTTP allowlist for read-only gateway model-catalog requests."""

from __future__ import annotations

import os
import re
from urllib.parse import urlparse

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
    if not (_catalog_path_allowed(host, path, parsed.query) or _is_configured_gateway(url, path, parsed.query)):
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
    if re.fullmatch(r"[a-z0-9-]+\.(?:openai\.azure\.com|services\.ai\.azure\.com|cognitiveservices\.azure\.com)", host):
        return path.endswith("/openai/models") and "api-version=" in (query or "")
    return False


_GATEWAY_ENV = (
    "OPENAI_BASE_URL",
    "OPENAI_COMPAT_BASE_URL",
    "LITELLM_BASE_URL",
    "GROQ_BASE_URL",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_AI_FOUNDRY_ENDPOINT",
)
_CONFIGURED: set[str] = set()


def register_gateway(base_url: str | None) -> None:
    """Allow model-list reads from a gateway named in the user's config."""
    if base_url:
        _CONFIGURED.add(str(base_url))


def _origin_and_path(url: str) -> tuple[tuple[str, str, int], str]:
    parsed = urlparse(str(url).strip())
    scheme = parsed.scheme.lower()
    port = parsed.port or (80 if scheme == "http" else 443)
    return (scheme, (parsed.hostname or "").lower(), port), parsed.path.rstrip("/")


def _is_configured_gateway(url: str, path: str, query: str) -> bool:
    origin, _ = _origin_and_path(url)
    bases = list(_CONFIGURED) + [os.environ[name] for name in _GATEWAY_ENV if os.environ.get(name)]
    for base in bases:
        base_origin, base_path = _origin_and_path(base)
        if origin != base_origin:
            continue
        if path == f"{base_path}/models":
            return True
        if path == f"{base_path}/openai/models" and "api-version=" in (query or ""):
            return True
    return False
