"""Load configured provider plugins and dispatch each candidate to its host."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from model_selector.models import Candidate, ModelOutput, TaskSpec
from model_selector.providers.base import Provider
from model_selector.providers.plugin import redact

CONFIG_NAMES = ("providers.yaml", "providers.yml")


def config_path() -> Path | None:
    env = os.environ.get("MODEL_SELECTOR_PROVIDERS")
    if env:
        return Path(env)
    for name in CONFIG_NAMES:
        path = Path.cwd() / name
        if path.exists():
            return path
    return None


def load_provider_config() -> dict[str, Any]:
    path = config_path()
    providers: list[dict[str, Any]] = []
    if path and path.exists():
        providers.extend(_read_providers_file(path))
    # model-selector.yaml can declare the same provider block.
    try:
        from model_selector.config import find_config, load_yaml

        cfg_path = find_config()
        if cfg_path and cfg_path.exists():
            overlay = load_yaml(cfg_path)
            for item in overlay.get("providers") or []:
                if isinstance(item, dict):
                    providers.append(item)
    except Exception:
        # A missing or unreadable project config should not hide providers.yaml.
        providers = list(providers)
    return {"providers": providers}


def _read_providers_file(path: Path) -> list[dict[str, Any]]:
    if not path or not path.exists():
        return []
    try:
        mode = path.stat().st_mode
        # Windows does not expose Unix permission bits, so the mode check is POSIX-only.
        if os.name != "nt" and mode & 0o077:
            raise ValueError(f"{path} must not be group- or world-readable; chmod 600")
    except OSError:
        pass
    from model_selector.limits import MAX_YAML_BYTES, read_text_limited

    data = yaml.safe_load(read_text_limited(path, MAX_YAML_BYTES)) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a mapping")
    return [item for item in data.get("providers") or [] if isinstance(item, dict)]


def save_provider_config(data: dict[str, Any], path: Path | None = None) -> Path:
    dest = path or config_path() or (Path.cwd() / "providers.yaml")
    # Never write raw secrets. Entries store env var names and endpoints only.
    safe = {"providers": []}
    for item in data.get("providers") or []:
        safe["providers"].append({k: v for k, v in item.items() if "key" not in k.lower() or k.endswith("_env")})
    dest.write_text(yaml.safe_dump(safe, sort_keys=False), encoding="utf-8")
    try:
        os.chmod(dest, 0o600)
    except OSError:
        pass
    return dest


def builtin_plugins() -> dict[str, Any]:
    from model_selector.providers.hosts import HOSTS

    return dict(HOSTS)


def configured_plugins() -> dict[str, Any]:
    plugins = builtin_plugins()
    for item in load_provider_config().get("providers") or []:
        kind = item.get("type") or item.get("name")
        name = item.get("name") or kind
        factory = plugins.get(kind) or plugins.get(name)
        if factory is None:
            continue
        plugins[name] = lambda item=item, factory=factory: factory(item)
    return plugins


def get_plugin(name: str):
    plugins = configured_plugins()
    factory = plugins.get(name)
    if factory is None:
        raise KeyError(f"Unknown provider plugin {name!r}")
    return factory() if callable(factory) else factory


class RouterProvider(Provider):
    """Dispatch each candidate to the plugin named by candidate.provider."""

    name = "router"

    def __init__(self) -> None:
        from model_selector.providers.code import CodeProvider
        from model_selector.providers.mock import MockProvider

        self._mock = MockProvider()
        self._code = CodeProvider()

    def complete(self, candidate: Candidate, task: TaskSpec, case_input: Any, prompt: str) -> ModelOutput:
        if candidate.provider == "mock" or str(candidate.model).startswith("mock-"):
            return self._mock.complete(candidate, task, case_input, prompt)
        if candidate.tier == "code" or candidate.provider == "code":
            return self._code.complete(candidate, task, case_input, prompt)
        if candidate.supports_decisions or candidate.tier == "decision" or candidate.provider in {
            "openrouter-decisions",
            "decisions",
        }:
            return self.decide(candidate, task, case_input)
        from model_selector.callguard import current_purpose, guard_model_call, log_call

        approval_id = guard_model_call(candidate)
        plugin = _plugin_for(candidate)
        output = plugin.complete(candidate, task, case_input, prompt)
        log_call(
            model=candidate.model,
            provider=candidate.provider,
            purpose=current_purpose() or "benchmark",
            approval_id=approval_id,
            cost_usd=float(output.cost_usd or 0.0),
        )
        return output

    def complete_vision(self, candidate: Candidate, task: TaskSpec, prompt: str, data_url: str) -> ModelOutput:
        from model_selector.callguard import call_purpose, guard_model_call, log_call

        with call_purpose("vision"):
            approval_id = guard_model_call(candidate, purpose="vision")
            plugin = _plugin_for(candidate)
            if not hasattr(plugin, "complete_vision"):
                return ModelOutput(error=f"{plugin.name} cannot send images")
            output = plugin.complete_vision(candidate, task, prompt, data_url)
            log_call(
                model=candidate.model,
                provider=candidate.provider,
                purpose="vision",
                approval_id=approval_id,
                cost_usd=float(output.cost_usd or 0.0),
            )
            return output

    def decide(self, candidate: Candidate, task: TaskSpec, case_input: Any) -> ModelOutput:
        if candidate.provider == "mock" or str(candidate.model).startswith("mock-"):
            return self._mock.decide(candidate, task, case_input)
        from model_selector.callguard import current_purpose, guard_model_call, log_call
        from model_selector.providers.decisions import decide_with_adapter

        approval_id = guard_model_call(candidate)
        output = decide_with_adapter(candidate, task, case_input)
        log_call(
            model=candidate.model,
            provider=candidate.provider,
            purpose=current_purpose() or "benchmark",
            approval_id=approval_id,
            cost_usd=float(output.cost_usd or 0.0),
        )
        return output


def _plugin_for(candidate: Candidate):
    name = candidate.provider or ""
    if not name:
        raise RuntimeError("A candidate has no provider. Set provider on that candidate. Nothing is chosen for you.")
    if name in {"router", "auto"}:
        raise RuntimeError(
            f"{candidate.model} is named on gateway {name}, which is not a concrete gateway. "
            "Set the gateway on the run plan. Nothing was rerouted."
        )
    try:
        return get_plugin(name)
    except KeyError as exc:
        raise RuntimeError(f"No gateway plugin is registered for {name}. Nothing was rerouted.") from exc


def _fallback_chat_host(model: str) -> str:
    """Pick a host for candidates tagged litellm/router.

    Direct vendor keys win for that vendor's models. OpenRouter is used only
    when it is the remaining configured chat host. A LiteLLM proxy is used
    when LITELLM_BASE_URL is set and no direct vendor key applies.
    """
    prefix = (model or "").split("/", 1)[0].lower()
    mapping = {
        "openai": "openai",
        "anthropic": "anthropic",
        "google": "gemini",
        "gemini": "gemini",
        "groq": "groq",
    }
    preferred = mapping.get(prefix)
    key_for = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "groq": "GROQ_API_KEY",
    }
    if preferred and os.environ.get(key_for.get(preferred, "")):
        return preferred
    if preferred == "gemini" and os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get("LITELLM_BASE_URL"):
        return "litellm"
    if os.environ.get("OPENROUTER_API_KEY"):
        return "openrouter"
    if preferred:
        return preferred
    raise RuntimeError(
        "The candidate provider is a router name, and no host key is set for that model. "
        "Set the candidate provider to the gateway that should receive the call."
    )


def list_configured() -> list[dict[str, Any]]:
    rows = []
    seen = set()
    for item in load_provider_config().get("providers") or []:
        name = item.get("name")
        seen.add(name)
        rows.append(_public_entry(item))
    for name in builtin_plugins():
        if name not in seen:
            rows.append({"name": name, "type": name, "configured": _looks_configured(name)})
    return rows


def add_provider(name: str, kind: str, **fields: Any) -> dict[str, Any]:
    data = load_provider_config()
    providers = [p for p in data.get("providers") or [] if p.get("name") != name]
    entry = {"name": name, "type": kind}
    for key, value in fields.items():
        if value:
            entry[key] = value
    providers.append(entry)
    data["providers"] = providers
    path = save_provider_config(data)
    return {"saved": str(path), "provider": _public_entry(entry)}


def test_provider(name: str) -> dict[str, Any]:
    from model_selector.callguard import authorize_call, call_purpose

    with call_purpose("health check"):
        authorize_call(model="gateway model list", provider=name, purpose="health check")
        return _test_provider(name)


def _test_provider(name: str) -> dict[str, Any]:
    plugin = get_plugin(name)
    try:
        result = plugin.test_connection()
    except Exception as exc:  # noqa: BLE001
        secrets = _secret_values()
        return {"ok": False, "provider": name, "error": redact(str(exc), secrets)}
    result["provider"] = name
    return result


def discover_models() -> list[dict[str, Any]]:
    """List models from every configured provider. Failures are recorded, not raised."""
    from model_selector.callguard import authorize_call, call_purpose, current_purpose

    purpose = current_purpose() or "catalog lookup"
    with call_purpose(purpose):
        authorize_call(model="gateway model list", provider="gateway", purpose=purpose)
        return _discover_models()


def _discover_models() -> list[dict[str, Any]]:
    found = []
    names = [row["name"] for row in list_configured() if row.get("configured")]
    if not names:
        names = list(builtin_plugins())
    for name in names:
        try:
            plugin = get_plugin(name)
            if not _looks_configured(name) and name not in {p.get("name") for p in load_provider_config().get("providers") or []}:
                continue
            for model in plugin.list_models():
                found.append({"provider": name, **model})
        except Exception as exc:  # noqa: BLE001
            found.append({"provider": name, "error": redact(str(exc), _secret_values())})
    return found


def _public_entry(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": item.get("name"),
        "type": item.get("type") or item.get("name"),
        "base_url": item.get("base_url"),
        "configured": _looks_configured(item.get("type") or item.get("name"), item),
    }


def _looks_configured(kind: str | None, item: dict[str, Any] | None = None) -> bool:
    item = item or {}
    env_name = item.get("api_key_env")
    if env_name and os.environ.get(env_name):
        return True
    defaults = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "openrouter-decisions": "OPENROUTER_API_KEY",
        "groq": "GROQ_API_KEY",
        "azure": "AZURE_OPENAI_API_KEY",
        "bedrock": "AWS_ACCESS_KEY_ID",
        "litellm": "LITELLM_BASE_URL",
        "openai-compatible": "OPENAI_COMPAT_BASE_URL",
    }
    key = defaults.get(kind or "")
    return bool(key and os.environ.get(key))


def _secret_values() -> list[str | None]:
    names = [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "GROQ_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_AD_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "LITELLM_API_KEY",
    ]
    return [os.environ.get(name) for name in names]
