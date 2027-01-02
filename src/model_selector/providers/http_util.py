"""Small HTTP helpers. Keys come from the environment and are never logged."""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterable, Iterator

from model_selector.limits import MAX_HTTP_BYTES
from model_selector.netguard import UnsafeURL, check_url, guarded_client, redirect_target
from model_selector.secrets import redact_headers

MAX_REDIRECTS = 3


def env_key(*names: str) -> str | None:
    from model_selector.secrets import keychain_secret

    for name in names:
        value = os.environ.get(name) or keychain_secret(name)
        if value:
            return value
    return None


_LAST_CALL = 0.0
MIN_INTERVAL_S = float(os.environ.get("MODEL_SELECTOR_MIN_INTERVAL_S") or 0.05)

# Per-host pacing. Groq's free tier allows 100 requests per day per model, and a
# burst of calls plus retries can use that up, so Groq calls are spaced out.
_LAST_HOST_CALL: dict[str, float] = {}
HOST_MIN_INTERVAL_S = {"api.groq.com": 2.0}
MAX_RETRY_WAIT_S = 30.0
MAX_RETRIES = 2  # initial attempt plus two backoff retries on transient HTTP errors


def request_timeout() -> float:
    raw = os.environ.get("MODEL_SELECTOR_TIMEOUT")
    if raw is not None and str(raw).strip() != "":
        return max(0.1, float(raw))
    return 60.0


class _TooSlow(Exception):
    pass


def _send_within(limit: float, *args, **kwargs):
    """Give up on a call after `limit` seconds in all.

    The read timeout only counts silence, so a gateway that trickles keep-alive
    bytes can hold a call for many minutes.
    """
    import contextvars
    import threading

    box: dict[str, Any] = {}
    context = contextvars.copy_context()

    def run() -> None:
        try:
            box["response"] = context.run(_send, *args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 — handed back to the caller
            box["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(limit)
    if worker.is_alive():
        raise _TooSlow()
    if "error" in box:
        raise box["error"]
    return box["response"]


def timeout_failure_message(timeout: float | None = None) -> str:
    limit = request_timeout() if timeout is None else timeout
    if limit == int(limit):
        return f"took longer than {int(limit)} seconds"
    return f"took longer than {limit:g} seconds"


def post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
    if timeout is None:
        timeout = request_timeout()
    data = _request("POST", url, headers, timeout, json_body=payload)
    if not isinstance(data, dict):
        raise RuntimeError("Expected JSON object from provider")
    return data


def get_json(url: str, headers: dict[str, str], params: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
    if timeout is None:
        timeout = request_timeout()
    return _request("GET", url, headers, timeout, params=params)


class _NoRetry(RuntimeError):
    """A provider error that retrying cannot fix."""


def _host(url: str) -> str:
    from urllib.parse import urlparse

    return (urlparse(url).hostname or "").lower()


def _pace(url: str) -> None:
    import time

    global _LAST_CALL
    host = _host(url)
    wait = MIN_INTERVAL_S - (time.monotonic() - _LAST_CALL)
    host_gap = float(os.environ.get("MODEL_SELECTOR_GROQ_MIN_INTERVAL_S") or HOST_MIN_INTERVAL_S.get(host, 0.0))
    if host in _LAST_HOST_CALL and host_gap > 0:
        wait = max(wait, host_gap - (time.monotonic() - _LAST_HOST_CALL[host]))
    if wait > 0:
        time.sleep(wait)


def _mark(url: str) -> None:
    import time

    global _LAST_CALL
    _LAST_CALL = time.monotonic()
    _LAST_HOST_CALL[_host(url)] = _LAST_CALL


def _daily_quota_exhausted(response: Any) -> bool:
    """True when a 429 says a per-day limit is used up. Retrying cannot help then."""
    try:
        text = response.text.lower()
    except Exception:
        return False
    return "per day" in text or "(rpd)" in text or "requests per day" in text


def _retry_wait(response: Any, delay: float) -> float:
    """Honour Retry-After when present, capped so a run does not stall."""
    raw = response.headers.get("retry-after") if response is not None else None
    try:
        if raw is not None:
            return min(MAX_RETRY_WAIT_S, max(delay, float(raw)))
    except ValueError:
        pass
    return delay


def _request(method: str, url: str, headers: dict[str, str], timeout: float, json_body=None, params=None) -> Any:
    import time

    from model_selector.netguard import network_forbidden

    if network_forbidden():
        raise RuntimeError("offline mode forbids network calls")
    from model_selector.callguard import authorize_call, current_purpose
    from model_selector.callguard_catalog import authorize_catalog_http

    purpose = current_purpose()
    if not purpose:
        raise RuntimeError(
            "A gateway call was blocked because this run has not named its purpose or approval. Nothing was sent."
        )
    if purpose == "catalog lookup":
        authorize_catalog_http(method=method, url=url, json_body=json_body, params=params)
        approval_id = "catalog"
    else:
        approval_id = authorize_call(model="gateway", provider="gateway", purpose=purpose)
    _ = approval_id
    _check_url(url)
    delay = 1.0
    last_error = "request failed"
    attempts = MAX_RETRIES + 1
    for attempt in range(attempts):
        _pace(url)
        try:
            response = _send_within(timeout * 2, method, url, headers, timeout, json_body=json_body, params=params)
            _mark(url)
            if response.status_code == 429 and _daily_quota_exhausted(response):
                raise _NoRetry("provider returned HTTP 429 (daily quota exhausted)")
            if response.status_code in {429, 500, 502, 503, 504} and attempt < attempts - 1:
                time.sleep(_retry_wait(response, delay))
                delay *= 2
                continue
            if response.status_code >= 400:
                hint = _refusal_hint(response) or _unsupported_param_hint(response)
                raise _NoRetry(f"provider returned HTTP {response.status_code}{hint}")
            if len(response.content) > MAX_HTTP_BYTES:
                raise RuntimeError("provider response exceeded the size limit")
            return response.json()
        except _NoRetry as exc:
            raise RuntimeError(str(exc))
        except _TooSlow:
            raise RuntimeError(timeout_failure_message(timeout * 2))
        except UnsafeURL:
            raise RuntimeError("provider URL was refused by the network guard")
        except Exception as exc:
            # Never include headers or body text; they can carry credentials.
            _ = redact_headers(headers)
            if _is_timeout(exc):
                raise RuntimeError(timeout_failure_message(timeout))
            read_failure = _plain_read_failure(exc)
            if read_failure:
                raise RuntimeError(read_failure)
            if isinstance(exc, RuntimeError) and str(exc).startswith("provider "):
                last_error = str(exc)
            else:
                last_error = "provider request failed"
        if attempt < attempts - 1:
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(last_error)


def _plain_read_failure(exc: BaseException) -> str | None:
    """Plain message when the response body cannot be decoded or parsed."""
    import json

    try:
        import httpx
    except Exception:
        httpx = None  # type: ignore[assignment]
    if isinstance(exc, json.JSONDecodeError):
        return "provider response was not valid JSON"
    if httpx is not None and isinstance(exc, (httpx.DecodingError, httpx.StreamConsumed)):
        return "provider response could not be read"
    name = type(exc).__name__
    if name in {"DecodingError", "StreamConsumed"}:
        return "provider response could not be read"
    lowered = str(exc).lower()
    if "decompressing" in lowered or "stream consumed" in lowered:
        return "provider response could not be read"
    return None


def _is_timeout(exc: BaseException) -> bool:
    name = type(exc).__name__
    if "Timeout" in name or "timed out" in str(exc).lower():
        return True
    try:
        import httpx

        return isinstance(exc, httpx.TimeoutException)
    except Exception:
        return False


def _send(method: str, url: str, headers: dict[str, str], timeout: float, json_body=None, params=None):
    current = url
    current_method = method
    body = json_body
    query = params
    with guarded_client(timeout=timeout) as client:
        for _ in range(MAX_REDIRECTS + 1):
            _check_url(current)
            response = client.request(current_method, current, headers=headers, json=body, params=query)
            if response.status_code not in {301, 302, 303, 307, 308}:
                return response
            location = response.headers.get("location")
            if not location:
                raise RuntimeError("provider returned HTTP 302")
            current = redirect_target(current, location)
            _check_url(current)
            if response.status_code in {301, 302, 303} and current_method != "GET":
                current_method = "GET"
                body = None
            query = None
        raise RuntimeError("provider redirected too many times")


_NAMED_SETTINGS: ContextVar[tuple[str, ...]] = ContextVar("model_selector_named_settings", default=())
_ALSO_CALLED = {
    "response_format": ("json_object", "json_schema", "json mode", "structured output", "output_config"),
    "stop_sequences": ("stop",),
    "stop": ("stop_sequences",),
}


@contextmanager
def name_settings(names: Iterable[str]) -> Iterator[None]:
    """Name these settings too when a service refuses one, not only the ones the tool itself sends."""
    token = _NAMED_SETTINGS.set(tuple(names))
    try:
        yield
    finally:
        _NAMED_SETTINGS.reset(token)


def _named_in(text: str, name: str) -> bool:
    words = (name, name.replace("_", " "), *_ALSO_CALLED.get(name, ()))
    return any(re.search(rf"(?<![a-z0-9_]){re.escape(word)}(?![a-z0-9_])", text) for word in words)


_REFUSALS = {401: " (the API key was not accepted)", 402: " (the account is out of credit)"}


def _refusal_hint(response) -> str:
    """A fixed phrase for why a key or account was turned down. None of the response is copied."""
    code = response.status_code
    if code in {402, 403}:
        try:
            text = (response.text or "")[:800].lower()
        except Exception:
            text = ""
        if "key limit exceeded" in text or "spending limit" in text:
            return " (the API key's spending limit is reached)"
        if "insufficient credit" in text or "insufficient_quota" in text:
            return " (the account is out of credit)"
        if code == 403:
            return ""  # Other refusals have many causes, so none is guessed.
    return _REFUSALS.get(code, "")


def _unsupported_param_hint(response) -> str:
    """Name rejected optional parameters without copying the response body."""
    try:
        text = (response.text or "")[:800].lower()
    except Exception:
        return ""
    names = []
    for name in (
        "response_format",
        "temperature",
        "max_tokens",
        "reasoning",
        "reasoning_effort",
        "provider",
        "usage",
    ):
        if name in text or name.replace("_", " ") in text:
            names.append(name)
    names += [name for name in _NAMED_SETTINGS.get() if name not in names and _named_in(text, name)]
    if not names:
        return ""
    return " unsupported " + ",".join(names)


def _check_url(url: str) -> None:
    check_url(url)
