"""Map catalog / OpenRouter-style model ids onto each host's native id.

Direct Anthropic 404s on OpenRouter slugs such as ``anthropic/claude-haiku-4.5``.
The catalog keeps the gateway slug; each plugin rewrites it before the call.
"""

from __future__ import annotations

# OpenRouter-style slug -> native Anthropic Messages API id.
ANTHROPIC_IDS = {
    "anthropic/claude-haiku-4.5": "claude-haiku-4-5",
    "anthropic/claude-haiku-4-5": "claude-haiku-4-5",
    "claude-haiku-4.5": "claude-haiku-4-5",
    "claude-haiku-4-5": "claude-haiku-4-5",
    "claude-haiku-4-5-20251001": "claude-haiku-4-5-20251001",
    "anthropic/claude-sonnet-4.6": "claude-sonnet-4-6",
    "anthropic/claude-sonnet-4-6": "claude-sonnet-4-6",
    "claude-sonnet-4.6": "claude-sonnet-4-6",
    "claude-sonnet-4-6": "claude-sonnet-4-6",
    "anthropic/claude-sonnet-4": "claude-sonnet-4-0",
    "claude-sonnet-4": "claude-sonnet-4-0",
    "anthropic/claude-3-5-haiku": "claude-3-5-haiku-latest",
    "anthropic/claude-3.5-haiku": "claude-3-5-haiku-latest",
}

OPENAI_PREFIXES = ("openai/",)

# Display names and retired slugs mapped onto the id the gateway expects.
# OpenRouter dropped inception/mercury-decide from the live list; the slug is
# still the Decisions id when a provider serves it again. liquid/d1 was renamed.
OPENROUTER_IDS = {
    "decision-mercury": "inception/mercury-decide",
    "decision-clef": "cloudflare/clef-flash",
    "decision-liquid": "liquid/d1.3",
    "mercury decide": "inception/mercury-decide",
    "mercury-decide": "inception/mercury-decide",
    "inception/mercury": "inception/mercury-decide",
    "inception/mercury-decide": "inception/mercury-decide",
    "liquid/d1": "liquid/d1.3",
    "liquid d1": "liquid/d1.3",
}


def native_model_id(model: str, provider: str) -> str:
    """Return the id the named host expects. Unknown ids pass through unchanged."""
    raw = str(model or "").strip()
    host = str(provider or "").strip().lower()
    if not raw:
        return raw
    if host in {"openrouter", "openrouter-decisions", "litellm", "router", "auto", "decisions", ""}:
        mapped = OPENROUTER_IDS.get(raw) or OPENROUTER_IDS.get(raw.lower())
        if mapped:
            return mapped
    if host in {"anthropic"}:
        if raw in ANTHROPIC_IDS:
            return ANTHROPIC_IDS[raw]
        if raw.startswith("anthropic/"):
            rest = raw.split("/", 1)[1]
            return ANTHROPIC_IDS.get(rest, rest.replace(".", "-"))
        return raw
    if host in {"openai"}:
        if raw.startswith("openai/"):
            return raw.split("/", 1)[1]
        return raw
    if host in {"gemini", "vertex"}:
        return raw.split("/")[-1]
    if host in {"groq"}:
        return raw
    if host in {"openrouter", "openrouter-decisions", "litellm", "router", "auto", ""}:
        return raw
    return raw


def judge_host_and_model(model: str, *, anthropic_key: bool, openai_key: bool, openrouter_key: bool) -> tuple[str, str]:
    """Pick the judge host from available keys and rewrite the model id for that host."""
    raw = str(model or "")
    if not raw:
        raise RuntimeError("judge_model is required. There is no default.")
    if raw.startswith("anthropic/") or "claude" in raw:
        if anthropic_key:
            return "anthropic", native_model_id(raw, "anthropic")
        if openrouter_key:
            return "openrouter", raw if "/" in raw else f"anthropic/{raw}"
        raise RuntimeError("No judge gateway key is set for this Anthropic judge model.")
    if raw.startswith("openai/") or raw.startswith("gpt-"):
        if openai_key:
            return "openai", native_model_id(raw, "openai")
        if openrouter_key:
            return "openrouter", raw if raw.startswith("openai/") else f"openai/{raw}"
        raise RuntimeError("No judge gateway key is set for this OpenAI judge model.")
    if openrouter_key:
        return "openrouter", raw
    raise RuntimeError(
        "No judge gateway is configured for this judge model. Set provider, or a key for that model's host."
    )


def own_host(model: str, reachable: set[str]) -> str:
    """The maker's own service, when its key is set and it serves this model. Empty otherwise.

    A catalog row names the gateway it was written for, such as a proxy. With only the maker's key,
    its models are still there to be used. Open-weight `gpt-oss` models are not on OpenAI's service.
    """
    for maker in ("anthropic", "openai"):
        if maker in reachable and model.startswith(maker + "/") and "gpt-oss" not in model:
            return maker
    return ""
