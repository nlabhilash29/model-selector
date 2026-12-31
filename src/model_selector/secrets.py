"""Redact credentials from strings, headers, and mappings. Never log raw secrets."""

from __future__ import annotations

import os
import re
from typing import Any, Iterable

SECRET_ENV_NAMES = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_ACCESS_TOKEN",
    "VERTEX_ACCESS_TOKEN",
    "OPENROUTER_API_KEY",
    "GROQ_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_AD_TOKEN",
    "AZURE_OPENAI_ENTRA_TOKEN",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "LITELLM_API_KEY",
    "OPENAI_COMPAT_API_KEY",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGSMITH_API_KEY",
    "HELICONE_API_KEY",
    "BRAINTRUST_API_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
)

_HEADER_NAMES = {
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
    "x-amz-security-token",
    "cookie",
    "set-cookie",
}

_KEYISH = re.compile(
    r"(?i)(bearer\s+)[A-Za-z0-9._\-+/=]{8,}|"
    r"\b(?:sk-|rk-|sk-ant-|sk-or-|xai-|ghp_|github_pat_|xox[baprs]-|AKIA)[A-Za-z0-9_\-]{8,}\b"
)


_KEYCHAIN: dict[str, str | None] = {}


def forget_keychain_lookups() -> None:
    _KEYCHAIN.clear()


def keychain_secret(name: str) -> str | None:
    """Read a secret from the OS keychain, once per run. Never logs the value.

    Every redaction asks for every key name, and each lookup starts a program,
    so without this a long step list sits on a blank screen.
    """
    if name not in _KEYCHAIN:
        _KEYCHAIN[name] = _look_up_keychain(name)
    return _KEYCHAIN[name]


def _look_up_keychain(name: str) -> str | None:
    import shutil
    import subprocess  # nosec B404

    if not name or not re.fullmatch(r"[A-Z][A-Z0-9_]{1,80}", name):
        return None
    commands = []
    if shutil.which("secret-tool"):
        commands.append(["secret-tool", "lookup", "service", "model-selector", "account", name])
    if shutil.which("security"):
        commands.append(["security", "find-generic-password", "-s", "model-selector", "-a", name, "-w"])
    for cmd in commands:
        try:
            result = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=5)  # nosec B603
        except (OSError, subprocess.TimeoutExpired):
            continue
        value = (result.stdout or "").strip()
        if result.returncode == 0 and value:
            return value
    return None


def secret_values() -> list[str]:
    values = []
    for name in SECRET_ENV_NAMES:
        value = os.environ.get(name) or keychain_secret(name)
        if value and len(value) >= 4:
            values.append(value)
    return values


def redact_text(text: str, extra: Iterable[str | None] | None = None) -> str:
    if not text:
        return text
    cleaned = str(text)
    for secret in list(secret_values()) + [s for s in (extra or []) if s]:
        if secret and secret in cleaned:
            cleaned = cleaned.replace(secret, "[redacted]")
    cleaned = _KEYISH.sub(lambda m: (m.group(1) or "") + "[redacted]", cleaned)
    return cleaned


def redact_headers(headers: dict[str, Any] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in (headers or {}).items():
        if str(key).lower() in _HEADER_NAMES or "auth" in str(key).lower() or "token" in str(key).lower() or "key" in str(key).lower():
            out[str(key)] = "[redacted]"
        else:
            out[str(key)] = redact_text(str(value))
    return out


def redact_mapping(value: Any) -> Any:
    if isinstance(value, dict):
        clean = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if any(tok in lowered for tok in ("secret", "token", "password", "authorization", "api_key", "apikey")):
                clean[key] = "[redacted]"
            else:
                clean[key] = redact_mapping(item)
        return clean
    if isinstance(value, list):
        return [redact_mapping(v) for v in value]
    if isinstance(value, str):
        return redact_text(value)
    return value
