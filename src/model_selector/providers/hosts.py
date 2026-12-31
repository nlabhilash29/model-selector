"""Built-in host plugins. HTTP shapes follow each vendor's public API."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

from model_selector.models import Candidate, ModelOutput, TaskSpec
from model_selector.pii import scrub_for_sending as scrub
from model_selector.providers.http_util import env_key, get_json, post_json
from model_selector.providers.model_ids import native_model_id
from model_selector.providers.openrouter import _from_chat
from model_selector.providers.plugin import redact


class HostPlugin:
    name = "host"

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        from model_selector.callguard_catalog import register_gateway

        register_gateway(self.config.get("base_url"))

    def complete(self, candidate: Candidate, task: TaskSpec, case_input: Any, prompt: str) -> ModelOutput:
        raise NotImplementedError

    def list_models(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    def test_connection(self) -> dict[str, Any]:
        models = self.list_models()
        return {"ok": True, "models": [m.get("id") for m in models[:50]], "count": len(models)}

    def _prompt(self, prompt: str) -> str:
        return scrub(prompt)


class OpenAIPlugin(HostPlugin):
    name = "openai"

    def _base(self) -> str:
        return (self.config.get("base_url") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")

    def _key(self) -> str | None:
        return env_key(self.config.get("api_key_env") or "OPENAI_API_KEY")

    def complete(self, candidate, task, case_input, prompt) -> ModelOutput:
        key = self._key()
        if not key:
            return ModelOutput(error="missing OPENAI_API_KEY")
        pinned = Candidate.from_dict({**candidate.to_dict(), "model": native_model_id(candidate.model, "openai")})
        return _chat(self._base() + "/chat/completions", key, pinned, self._prompt(prompt), auth="bearer")

    def complete_vision(self, candidate, task, prompt, data_url) -> ModelOutput:
        key = self._key()
        if not key:
            return ModelOutput(error="missing API key for vision")
        pinned = Candidate.from_dict({**candidate.to_dict(), "model": native_model_id(candidate.model, "openai")})
        return _chat_vision(self._base() + "/chat/completions", key, pinned, self._prompt(prompt), data_url)

    def list_models(self) -> list[dict[str, Any]]:
        key = self._key()
        if not key:
            raise RuntimeError("missing OPENAI_API_KEY")
        data = get_json(self._base() + "/models", {"Authorization": f"Bearer {key}"})
        return [{"id": row.get("id")} for row in data.get("data") or []]


class OpenAICompatiblePlugin(OpenAIPlugin):
    name = "openai-compatible"

    def _base(self) -> str:
        base = self.config.get("base_url") or os.environ.get("OPENAI_COMPAT_BASE_URL")
        if not base:
            raise RuntimeError("Set base_url or OPENAI_COMPAT_BASE_URL for an OpenAI-compatible host")
        return base.rstrip("/")

    def _key(self) -> str | None:
        return env_key(self.config.get("api_key_env") or "OPENAI_COMPAT_API_KEY", "OPENAI_API_KEY") or "unused"

    def complete(self, candidate, task, case_input, prompt) -> ModelOutput:
        key = self._key()
        return _chat(self._base() + "/chat/completions", key, candidate, self._prompt(prompt), auth="bearer")

    def list_models(self) -> list[dict[str, Any]]:
        key = self._key()
        headers = {"Authorization": f"Bearer {key}"} if key and key != "unused" else {}
        data = get_json(self._base() + "/models", headers)
        rows = data.get("data") if isinstance(data, dict) else data
        return [{"id": row.get("id") or row.get("name")} for row in rows or []]


class LiteLLMProxyPlugin(OpenAICompatiblePlugin):
    name = "litellm"

    def _base(self) -> str:
        base = self.config.get("base_url") or os.environ.get("LITELLM_BASE_URL")
        if not base:
            raise RuntimeError("Set LITELLM_BASE_URL for the LiteLLM proxy")
        return base.rstrip("/")

    def _key(self) -> str | None:
        return env_key(self.config.get("api_key_env") or "LITELLM_API_KEY", "OPENAI_API_KEY") or "unused"


class AzurePlugin(HostPlugin):
    name = "azure"

    def _endpoint(self) -> str:
        endpoint = self.config.get("base_url") or os.environ.get("AZURE_OPENAI_ENDPOINT") or os.environ.get("AZURE_AI_FOUNDRY_ENDPOINT")
        if not endpoint:
            raise RuntimeError("Set AZURE_OPENAI_ENDPOINT")
        return endpoint.rstrip("/")

    def _version(self) -> str:
        return self.config.get("api_version") or os.environ.get("AZURE_OPENAI_API_VERSION") or "2024-10-21"

    def _headers(self) -> dict[str, str]:
        token = env_key("AZURE_OPENAI_AD_TOKEN", "AZURE_OPENAI_ENTRA_TOKEN")
        key = env_key(self.config.get("api_key_env") or "AZURE_OPENAI_API_KEY")
        if token:
            return {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        if key:
            return {"api-key": key, "Content-Type": "application/json"}
        raise RuntimeError("Set AZURE_OPENAI_API_KEY or AZURE_OPENAI_AD_TOKEN")

    def complete(self, candidate, task, case_input, prompt) -> ModelOutput:
        deployment = candidate.model
        url = f"{self._endpoint()}/openai/deployments/{quote(deployment)}/chat/completions?api-version={self._version()}"
        from model_selector.providers.code_call import chat_body, send

        added: set[str] = set()
        if candidate.sent_as:
            body, added = chat_body(candidate, scrub, host="openai")
        else:
            body = _chat_body(candidate, self._prompt(prompt))
        body.pop("model", None)
        started = time.perf_counter()
        try:
            if candidate.sent_as:
                data = send(lambda payload: post_json(url, self._headers(), payload), body, added, candidate)
            else:
                data = post_json(url, self._headers(), body)
        except Exception as exc:  # noqa: BLE001
            return ModelOutput(error=redact(str(exc), [env_key("AZURE_OPENAI_API_KEY"), env_key("AZURE_OPENAI_AD_TOKEN")]), latency_ms=(time.perf_counter() - started) * 1000)
        return _from_chat(data, (time.perf_counter() - started) * 1000)

    def list_models(self) -> list[dict[str, Any]]:
        url = f"{self._endpoint()}/openai/models?api-version={self._version()}"
        data = get_json(url, self._headers())
        return [{"id": row.get("id")} for row in data.get("data") or []]


class AnthropicPlugin(HostPlugin):
    name = "anthropic"

    def _key(self) -> str:
        key = env_key(self.config.get("api_key_env") or "ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError("missing ANTHROPIC_API_KEY")
        return key

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._key(),
            "anthropic-version": os.environ.get("ANTHROPIC_VERSION") or "2023-06-01",
            "Content-Type": "application/json",
        }

    def complete(self, candidate, task, case_input, prompt) -> ModelOutput:
        body = {
            "model": native_model_id(candidate.model, "anthropic"),
            "max_tokens": candidate.max_tokens or 512,
            "messages": [{"role": "user", "content": self._prompt(prompt)}],
        }
        if candidate.temperature is not None:
            body["temperature"] = candidate.temperature
        if candidate.sent_as:
            return self._complete_as_code(candidate)
        started = time.perf_counter()
        try:
            from model_selector.providers.params import call_with_param_fallback

            # Newer Claude models reject "temperature"; retry without what was rejected.
            data = call_with_param_fallback(
                lambda payload: post_json("https://api.anthropic.com/v1/messages", self._headers(), payload), body
            )
        except Exception as exc:  # noqa: BLE001
            return ModelOutput(error=redact(str(exc), [env_key("ANTHROPIC_API_KEY")]), latency_ms=(time.perf_counter() - started) * 1000)
        return self._read(data, started, {"provider": "anthropic"})

    def _complete_as_code(self, candidate: Candidate) -> ModelOutput:
        """The request the person's own code sends. See code_call."""
        from model_selector.providers.code_call import messages_body, send

        started = time.perf_counter()
        try:
            body, added = messages_body(candidate, scrub, native_model_id(candidate.model, "anthropic"))
            data = send(lambda payload: post_json("https://api.anthropic.com/v1/messages", self._headers(), payload), body, added, candidate)
        except Exception as exc:  # noqa: BLE001
            return ModelOutput(error=redact(str(exc), [env_key("ANTHROPIC_API_KEY")]), latency_ms=(time.perf_counter() - started) * 1000)
        return self._read(data, started, {"provider": "anthropic", "finish_reason": data.get("stop_reason")})

    @staticmethod
    def _read(data: dict[str, Any], started: float, raw: dict[str, Any]) -> ModelOutput:
        text = ""
        for block in data.get("content") or []:
            if block.get("type") == "text":
                text += block.get("text") or ""
        usage = data.get("usage") or {}
        return ModelOutput(
            text=text,
            latency_ms=(time.perf_counter() - started) * 1000,
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            raw=raw,
        )

    def list_models(self) -> list[dict[str, Any]]:
        data = get_json("https://api.anthropic.com/v1/models", self._headers())
        return [{"id": row.get("id")} for row in data.get("data") or []]


class GeminiPlugin(HostPlugin):
    name = "gemini"

    def _key(self) -> str:
        key = env_key(self.config.get("api_key_env") or "GEMINI_API_KEY", "GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("missing GEMINI_API_KEY")
        return key

    def complete(self, candidate, task, case_input, prompt) -> ModelOutput:
        model = candidate.model.split("/")[-1]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{quote(model)}:generateContent"
        body = {"contents": [{"role": "user", "parts": [{"text": self._prompt(prompt)}]}]}
        started = time.perf_counter()
        try:
            if candidate.sent_as:
                from model_selector.providers.code_call import gemini_body

                body = gemini_body(candidate, scrub)
            data = post_json(url, {"x-goog-api-key": self._key(), "Content-Type": "application/json"}, body)
        except Exception as exc:  # noqa: BLE001
            return ModelOutput(error=redact(str(exc), [self._key()]), latency_ms=(time.perf_counter() - started) * 1000)
        text = _gemini_text(data)
        usage = data.get("usageMetadata") or {}
        return ModelOutput(
            text=text,
            latency_ms=(time.perf_counter() - started) * 1000,
            input_tokens=int(usage.get("promptTokenCount") or 0),
            output_tokens=int(usage.get("candidatesTokenCount") or 0),
            raw={"provider": "gemini", **_gemini_finish(candidate, data)},
        )

    def list_models(self) -> list[dict[str, Any]]:
        data = get_json(
            "https://generativelanguage.googleapis.com/v1beta/models",
            {"x-goog-api-key": self._key()},
        )
        return [{"id": (row.get("name") or "").split("/")[-1]} for row in data.get("models") or []]


class VertexPlugin(HostPlugin):
    name = "vertex"

    def _token(self) -> str:
        token = env_key("GOOGLE_ACCESS_TOKEN", "VERTEX_ACCESS_TOKEN")
        if not token:
            raise RuntimeError("Set GOOGLE_ACCESS_TOKEN for Vertex")
        return token

    def complete(self, candidate, task, case_input, prompt) -> ModelOutput:
        project = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("VERTEX_PROJECT")
        location = _vertex_location()
        if not project:
            return ModelOutput(error="missing GOOGLE_CLOUD_PROJECT")
        model = candidate.model.split("/")[-1]
        url = (
            f"https://{location}-aiplatform.googleapis.com/v1/projects/{project}"
            f"/locations/{location}/publishers/google/models/{quote(model)}:generateContent"
        )
        body = {"contents": [{"role": "user", "parts": [{"text": self._prompt(prompt)}]}]}
        started = time.perf_counter()
        try:
            if candidate.sent_as:
                from model_selector.providers.code_call import gemini_body

                body = gemini_body(candidate, scrub)
            data = post_json(url, {"Authorization": f"Bearer {self._token()}", "Content-Type": "application/json"}, body)
        except Exception as exc:  # noqa: BLE001
            return ModelOutput(error=redact(str(exc), [self._token()]), latency_ms=(time.perf_counter() - started) * 1000)
        return ModelOutput(text=_gemini_text(data), latency_ms=(time.perf_counter() - started) * 1000, raw={"provider": "vertex", **_gemini_finish(candidate, data)})

    def list_models(self) -> list[dict[str, Any]]:
        project = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("VERTEX_PROJECT")
        location = _vertex_location()
        if not project:
            raise RuntimeError("missing GOOGLE_CLOUD_PROJECT")
        url = (
            f"https://{location}-aiplatform.googleapis.com/v1/projects/{project}"
            f"/locations/{location}/publishers/google/models"
        )
        data = get_json(url, {"Authorization": f"Bearer {self._token()}"})
        rows = data.get("publisherModels") or data.get("models") or []
        return [{"id": (row.get("name") or "").split("/")[-1]} for row in rows]


class BedrockPlugin(HostPlugin):
    name = "bedrock"

    def complete(self, candidate, task, case_input, prompt) -> ModelOutput:
        region = _aws_region()
        model = candidate.model
        url = f"https://bedrock-runtime.{region}.amazonaws.com/model/{quote(model, safe='')}/converse"
        body = {
            "messages": [{"role": "user", "content": [{"text": self._prompt(prompt)}]}],
            "inferenceConfig": {"maxTokens": candidate.max_tokens or 512},
        }
        started = time.perf_counter()
        try:
            if candidate.sent_as:
                from model_selector.providers.code_call import bedrock_body

                body = bedrock_body(candidate, scrub)
            data = _signed_post(url, body, region, "bedrock")
        except Exception as exc:  # noqa: BLE001
            return ModelOutput(error=redact(str(exc), [env_key("AWS_SECRET_ACCESS_KEY")]), latency_ms=(time.perf_counter() - started) * 1000)
        text = ""
        for block in ((data.get("output") or {}).get("message") or {}).get("content") or []:
            text += block.get("text") or ""
        usage = data.get("usage") or {}
        return ModelOutput(
            text=text,
            latency_ms=(time.perf_counter() - started) * 1000,
            input_tokens=int(usage.get("inputTokens") or 0),
            output_tokens=int(usage.get("outputTokens") or 0),
            raw={"provider": "bedrock", **({"finish_reason": data.get("stopReason")} if candidate.sent_as else {})},
        )

    def list_models(self) -> list[dict[str, Any]]:
        region = _aws_region()
        url = f"https://bedrock.{region}.amazonaws.com/foundation-models"
        data = _signed_get(url, region, "bedrock")
        return [{"id": row.get("modelId")} for row in data.get("modelSummaries") or []]


class GroqPlugin(OpenAICompatiblePlugin):
    name = "groq"

    def _base(self) -> str:
        return (self.config.get("base_url") or os.environ.get("GROQ_BASE_URL") or "https://api.groq.com/openai/v1").rstrip("/")

    def _key(self) -> str | None:
        return env_key(self.config.get("api_key_env") or "GROQ_API_KEY")


class OpenRouterDecisionsPlugin(HostPlugin):
    name = "openrouter-decisions"

    def complete(self, candidate, task, case_input, prompt) -> ModelOutput:
        from model_selector.providers.decisions import decide_with_adapter

        return decide_with_adapter(candidate, task, case_input)

    def list_models(self) -> list[dict[str, Any]]:
        """Decision models the gateway lists. Catalog rows are not added."""
        from model_selector.discover import classify_model

        listed: list[dict[str, Any]] = []
        seen: set[str] = set()
        try:
            from model_selector.providers.http_util import env_key, get_json

            headers = {}
            key = env_key("OPENROUTER_API_KEY")
            if key:
                headers["Authorization"] = f"Bearer {key}"
            data = get_json("https://openrouter.ai/api/v1/models?output_modalities=decisions", headers)
            for row in data.get("data") or []:
                mid = str(row.get("id") or "")
                if mid and mid not in seen:
                    listed.append({"id": mid})
                    seen.add(mid)
        except Exception:
            listed = []
        if listed:
            return listed
        try:
            for row in OpenRouterPlugin(self.config).list_models():
                mid = str(row.get("id") or "")
                if mid and classify_model(mid) == "decision" and mid not in seen:
                    listed.append({"id": mid})
                    seen.add(mid)
        except Exception:
            return []
        return listed

    def test_connection(self) -> dict[str, Any]:
        if not env_key("OPENROUTER_API_KEY"):
            raise RuntimeError("missing OPENROUTER_API_KEY")
        models = self.list_models()
        return {"ok": True, "models": [m.get("id") for m in models[:20]], "count": len(models)}


class OpenRouterPlugin(HostPlugin):
    name = "openrouter"

    def complete(self, candidate, task, case_input, prompt) -> ModelOutput:
        from model_selector.providers.openrouter import OpenRouterProvider

        return OpenRouterProvider().complete(candidate, task, case_input, self._prompt(prompt))

    def list_models(self) -> list[dict[str, Any]]:
        from model_selector.gateway_lists import openrouter_chat_rows

        rows = openrouter_chat_rows() or []
        return [{"id": row.get("id"), "name": row.get("name")} for row in rows]


HOSTS = {
    "openai": OpenAIPlugin,
    "azure": AzurePlugin,
    "anthropic": AnthropicPlugin,
    "gemini": GeminiPlugin,
    "vertex": VertexPlugin,
    "bedrock": BedrockPlugin,
    "openrouter": OpenRouterPlugin,
    "openrouter-decisions": OpenRouterDecisionsPlugin,
    "groq": GroqPlugin,
    "litellm": LiteLLMProxyPlugin,
    "openai-compatible": OpenAICompatiblePlugin,
}


def _aws_region() -> str:
    import re

    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
    if not re.fullmatch(r"[a-z0-9-]{2,32}", region):
        raise RuntimeError("AWS region is not a valid region name")
    return region


def _vertex_location() -> str:
    import re

    location = os.environ.get("VERTEX_LOCATION") or "us-central1"
    if not re.fullmatch(r"[a-z0-9-]{2,32}", location):
        raise RuntimeError("Vertex location is not a valid location name")
    return location


def _chat_body(candidate: Candidate, prompt: str) -> dict[str, Any]:
    body: dict[str, Any] = {"model": candidate.model, "messages": [{"role": "user", "content": prompt}]}
    if candidate.temperature is not None:
        body["temperature"] = candidate.temperature
    if candidate.max_tokens is not None:
        body["max_tokens"] = candidate.max_tokens
    if candidate.output_mode in {"json", "strict_schema"}:
        body["response_format"] = {"type": "json_object"}
    return body


def _chat_vision(url: str, key: str | None, candidate: Candidate, prompt: str, data_url: str) -> ModelOutput:
    headers = {"Content-Type": "application/json"}
    if key and key != "unused":
        headers["Authorization"] = f"Bearer {key}"
    body = {
        "model": candidate.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "max_tokens": candidate.max_tokens or 1024,
    }
    started = time.perf_counter()
    try:
        data = post_json(url, headers, body)
    except Exception as exc:  # noqa: BLE001
        return ModelOutput(error=redact(str(exc), [key]), latency_ms=(time.perf_counter() - started) * 1000)
    return _from_chat(data, (time.perf_counter() - started) * 1000)


def _chat_as_code(url: str, key: str | None, candidate: Candidate) -> ModelOutput:
    """The request the person's own code sends. See code_call."""
    from model_selector.providers.code_call import chat_body, send

    headers = {"Content-Type": "application/json"}
    if key and key != "unused":
        headers["Authorization"] = f"Bearer {key}"
    body, added = chat_body(candidate, scrub, host="openai" if url.startswith("https://api.openai.com/") else "")
    started = time.perf_counter()
    try:
        data = send(lambda payload: post_json(url, headers, payload), body, added, candidate)
    except Exception as exc:  # noqa: BLE001
        return ModelOutput(error=redact(str(exc), [key]), latency_ms=(time.perf_counter() - started) * 1000)
    return _from_chat(data, (time.perf_counter() - started) * 1000)


def _chat(url: str, key: str | None, candidate: Candidate, prompt: str, auth: str) -> ModelOutput:
    if candidate.sent_as:
        return _chat_as_code(url, key, candidate)
    from model_selector.providers.json_mode import looks_like_json_mode_failure, wants_json_mode, without_json_mode

    headers = {"Content-Type": "application/json"}
    if key and key != "unused":
        headers["Authorization"] = f"Bearer {key}"
    started = time.perf_counter()
    body = _chat_body(candidate, prompt)
    try:
        from model_selector.providers.params import call_with_param_fallback

        data = call_with_param_fallback(lambda payload: post_json(url, headers, payload), body)
    except Exception as exc:  # noqa: BLE001
        return ModelOutput(error=redact(str(exc), [key]), latency_ms=(time.perf_counter() - started) * 1000)
    return _from_chat(data, (time.perf_counter() - started) * 1000)


def _gemini_finish(candidate: Candidate, data: dict[str, Any]) -> dict[str, Any]:
    if not candidate.sent_as:
        return {}
    return {"finish_reason": next((cand.get("finishReason") for cand in data.get("candidates") or []), None)}


def _gemini_text(data: dict[str, Any]) -> str:
    chunks = []
    for cand in data.get("candidates") or []:
        for part in ((cand.get("content") or {}).get("parts") or []):
            if part.get("text"):
                chunks.append(part["text"])
    return "".join(chunks)


def _signed_post(url: str, body: dict[str, Any], region: str, service: str) -> dict[str, Any]:
    payload = json.dumps(body).encode()
    headers = _sigv4("POST", url, payload, region, service)
    from model_selector.providers.http_util import _check_url

    _check_url(url)
    from model_selector.callguard import authorize_call, current_purpose
    from model_selector.netguard import guarded_client

    purpose = current_purpose()
    if not purpose:
        raise RuntimeError("A gateway call was blocked because this run has not named its purpose or approval. Nothing was sent.")
    authorize_call(model="gateway", provider="bedrock", purpose=purpose)
    from model_selector.providers.http_util import request_timeout

    with guarded_client(timeout=request_timeout()) as client:
        response = client.post(url, headers=headers, content=payload)
        if response.status_code >= 400:
            raise RuntimeError(f"provider returned HTTP {response.status_code}")
        return response.json()


def _signed_get(url: str, region: str, service: str) -> dict[str, Any]:
    headers = _sigv4("GET", url, b"", region, service)
    return get_json(url, headers)


def _sigv4(method: str, url: str, payload: bytes, region: str, service: str) -> dict[str, str]:
    from urllib.parse import urlparse

    access = env_key("AWS_ACCESS_KEY_ID")
    secret = env_key("AWS_SECRET_ACCESS_KEY")
    token = env_key("AWS_SESSION_TOKEN")
    if not access or not secret:
        raise RuntimeError("Set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY")
    parsed = urlparse(url)
    now = datetime.now(timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")
    payload_hash = hashlib.sha256(payload).hexdigest()
    canonical_headers = f"host:{parsed.netloc}\nx-amz-date:{amz_date}\n"
    signed_headers = "host;x-amz-date"
    if token:
        canonical_headers += f"x-amz-security-token:{token}\n"
        signed_headers += ";x-amz-security-token"
    canonical = "\n".join([method, parsed.path or "/", parsed.query, canonical_headers, signed_headers, payload_hash])
    scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    key = _aws_sign(secret, date_stamp, region, service)
    signature = hmac.new(key, string_to_sign.encode(), hashlib.sha256).hexdigest()
    headers = {
        "Authorization": f"AWS4-HMAC-SHA256 Credential={access}/{scope}, SignedHeaders={signed_headers}, Signature={signature}",
        "x-amz-date": amz_date,
        "Content-Type": "application/json",
        "host": parsed.netloc,
    }
    if token:
        headers["x-amz-security-token"] = token
    return headers


def _aws_sign(secret: str, date_stamp: str, region: str, service: str) -> bytes:
    def _hmac(key: bytes, msg: str) -> bytes:
        return hmac.new(key, msg.encode(), hashlib.sha256).digest()

    k_date = _hmac(("AWS4" + secret).encode(), date_stamp)
    k_region = _hmac(k_date, region)
    k_service = _hmac(k_region, service)
    return _hmac(k_service, "aws4_request")
