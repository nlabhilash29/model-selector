"""SSRF and TLS guards for every outbound HTTP call.

User-controlled base URLs are resolved and checked before connect and again
against the peer address after connect, which closes the usual DNS-rebinding
window. HTTPS is required except for an explicit localhost opt-in.
"""

from __future__ import annotations

import ipaddress
import os
import socket
import urllib.request
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

from model_selector.limits import MAX_HTTP_BYTES

_BLOCKED_HOSTS = {
    "metadata.google.internal",
    "metadata.google.com",
    "metadata",
    "instance-data",
    "kubernetes",
    "kubernetes.default",
    "kubernetes.default.svc",
}

_METADATA_IPS = {
    ipaddress.ip_address("169.254.169.254"),
    ipaddress.ip_address("169.254.170.2"),
    ipaddress.ip_address("fd00:ec2::254"),
}

# RFC 2544 / RFC 5735 benchmarking range. Some proxies and sandboxes resolve
# public provider names into this block. It is not RFC1918 and not metadata.
_BENCHMARK_NET = ipaddress.ip_network("198.18.0.0/15")


class UnsafeURL(RuntimeError):
    pass


def allow_localhost() -> bool:
    return os.environ.get("MODEL_SELECTOR_ALLOW_LOCALHOST", "").strip() in {"1", "true", "yes"}


def allow_private() -> bool:
    return os.environ.get("MODEL_SELECTOR_ALLOW_PRIVATE_URLS", "").strip() in {"1", "true", "yes"}


def allow_benchmark_dns() -> bool:
    """Narrow opt-in for 198.18.0.0/15 only. Does not unlock RFC1918 or metadata."""
    return os.environ.get("MODEL_SELECTOR_ALLOW_BENCHMARK_DNS", "").strip() in {"1", "true", "yes"}


_NETWORK_FORBIDDEN = False

_BUILTIN_HOSTS = {
    "api.openai.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "openrouter.ai",
    "api.groq.com",
}
_BUILTIN_SUFFIXES = (
    ".openai.azure.com",
    ".azure.com",
    ".amazonaws.com",
    ".aiplatform.googleapis.com",
)


def forbid_network() -> None:
    """Offline mode: any later HTTP attempt is refused."""
    global _NETWORK_FORBIDDEN
    _NETWORK_FORBIDDEN = True


def allow_network() -> None:
    global _NETWORK_FORBIDDEN
    _NETWORK_FORBIDDEN = False


def network_forbidden() -> bool:
    return _NETWORK_FORBIDDEN


def _allowed_hosts() -> set[str]:
    hosts = set(_BUILTIN_HOSTS)
    extra = os.environ.get("MODEL_SELECTOR_ALLOWED_HOSTS") or ""
    hosts.update(part.strip().lower() for part in extra.split(",") if part.strip())
    hosts.update(_configured_provider_hosts())
    for key in (
        "OPENAI_BASE_URL",
        "OPENAI_COMPAT_BASE_URL",
        "LITELLM_BASE_URL",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_AI_FOUNDRY_ENDPOINT",
        "GROQ_BASE_URL",
        "OPENROUTER_BASE_URL",
    ):
        raw = os.environ.get(key) or ""
        host = (urlparse(raw).hostname or "").lower()
        if host:
            hosts.add(host)
    return hosts


def _configured_provider_hosts() -> set[str]:
    """Hosts named by provider config. A configured base URL is an explicit allow."""
    found: set[str] = set()
    try:
        from model_selector.providers.registry import load_provider_config
    except Exception:
        return found
    try:
        providers = load_provider_config().get("providers") or []
    except Exception:
        return found
    for item in providers:
        raw = str(item.get("base_url") or "")
        host = (urlparse(raw).hostname or "").lower()
        if host:
            found.add(host)
        for extra in item.get("allowed_hosts") or []:
            text = str(extra).strip().lower()
            if text:
                found.add(text)
    return found


def _host_allowed(host: str) -> bool:
    if host in _allowed_hosts():
        return True
    return any(host.endswith(suffix) for suffix in _BUILTIN_SUFFIXES)


def proxy_for(url: str) -> str | None:
    """The proxy the environment sets for this URL, if any. Local hosts never use one."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip(".").lower()
    if not host or host in {"localhost", "localhost.localdomain", "127.0.0.1", "::1"}:
        return None
    proxies = urllib.request.getproxies_environment()
    if urllib.request.proxy_bypass_environment(parsed.netloc, proxies):
        return None
    proxy = proxies.get(parsed.scheme) or proxies.get("all") or None
    # "host:port" with no scheme is common, and curl reads it as an HTTP proxy.
    if proxy and "://" not in proxy:
        proxy = f"http://{proxy}"
    return proxy


def check_url(url: str) -> str:
    """Validate scheme, host, and every resolved address. Returns the URL."""
    if _NETWORK_FORBIDDEN:
        raise UnsafeURL("offline mode forbids network calls")
    if not url or not isinstance(url, str):
        raise UnsafeURL("provider URL is missing")
    parsed = urlparse(url)
    if parsed.username or parsed.password:
        raise UnsafeURL("provider URL must not contain credentials")
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeURL("provider URL must be http or https")
    host = (parsed.hostname or "").strip(".").lower()
    if not host:
        raise UnsafeURL("provider URL is missing a host")
    localhost = host in {"localhost", "localhost.localdomain", "127.0.0.1", "::1"}
    configured = host in _configured_provider_hosts()
    if not localhost and not _host_allowed(host):
        raise UnsafeURL(
            f"provider host {host} is not on the allowlist. "
            "Add it to MODEL_SELECTOR_ALLOWED_HOSTS or the matching base-URL setting."
        )
    if host in _BLOCKED_HOSTS or host.endswith(".internal") or host.endswith(".localhost"):
        if not ((allow_localhost() or configured) and host in {"localhost", "localhost.localdomain"}):
            raise UnsafeURL("refusing to call a metadata or internal hostname")
    localhost = host in {"localhost", "localhost.localdomain", "127.0.0.1", "::1"}
    local_ok = localhost and (allow_localhost() or configured)
    if parsed.scheme == "http":
        if not local_ok:
            raise UnsafeURL("provider URL must use https unless localhost is explicitly allowed")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        addresses = _resolve(host, port)
    except UnsafeURL:
        # Behind a proxy this machine may have no DNS; the proxy looks the name up.
        # The host has already passed the allowlist above.
        if proxy_for(url):
            return url
        raise
    for addr in addresses:
        _assert_ip_allowed(addr, localhost_ok=local_ok)
    return url


def _resolve(host: str, port: int) -> list[ipaddress._BaseAddress]:
    # Literal IPs, including decimal/hex forms that getaddrinfo accepts.
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeURL("provider host could not be resolved") from exc
    addrs = []
    for info in infos:
        raw = info[4][0]
        try:
            addrs.append(ipaddress.ip_address(raw))
        except ValueError:
            continue
    if not addrs:
        raise UnsafeURL("provider host could not be resolved")
    return addrs


def _assert_ip_allowed(addr: ipaddress._BaseAddress, *, localhost_ok: bool) -> None:
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    if addr in _METADATA_IPS:
        raise UnsafeURL("refusing to call a cloud metadata address")
    if addr.is_loopback:
        if localhost_ok or allow_localhost():
            return
        raise UnsafeURL("refusing to call a loopback address without MODEL_SELECTOR_ALLOW_LOCALHOST")
    if isinstance(addr, ipaddress.IPv4Address) and addr in _BENCHMARK_NET:
        if allow_benchmark_dns() or allow_private():
            return
        raise UnsafeURL(
            "refusing to call a benchmark-range address (198.18.0.0/15). "
            "If this host resolves public names into that range, set "
            "MODEL_SELECTOR_ALLOW_BENCHMARK_DNS=1. RFC1918 and metadata stay blocked."
        )
    if (
        addr.is_private
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
        or (isinstance(addr, ipaddress.IPv4Address) and addr in ipaddress.ip_network("100.64.0.0/10"))
        or (isinstance(addr, ipaddress.IPv4Address) and addr in ipaddress.ip_network("192.0.0.0/24"))
        or (isinstance(addr, ipaddress.IPv6Address) and addr in ipaddress.ip_network("fc00::/7"))
    ):
        if allow_private():
            return
        raise UnsafeURL("refusing to call a private, link-local, or reserved address")


def guarded_client(timeout: float = 60.0) -> httpx.Client:
    connect = min(10.0, timeout)
    limits = httpx.Timeout(timeout, connect=connect, read=timeout, write=timeout, pool=timeout)
    return httpx.Client(
        timeout=limits,
        follow_redirects=False,
        verify=True,
        trust_env=True,
        transport=_ValidatingTransport(read_timeout=timeout),
    )


class _ValidatingTransport(httpx.BaseTransport):
    def __init__(self, *, read_timeout: float = 60.0) -> None:
        self._read_timeout = read_timeout
        self._inner = httpx.HTTPTransport(verify=True, retries=0)
        self._proxied: dict[str, httpx.HTTPTransport] = {}

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        check_url(str(request.url))
        proxy = proxy_for(str(request.url))
        if proxy:
            if urlparse(proxy).scheme not in {"http", "https"}:
                # The address is left out of the message; it can hold a password.
                raise RuntimeError("provider proxy must be an http:// or https:// address. Check HTTPS_PROXY.")
            if proxy not in self._proxied:
                self._proxied[proxy] = httpx.HTTPTransport(verify=True, retries=0, proxy=proxy)
            response = self._proxied[proxy].handle_request(request)
            # The connected address is the proxy itself, so there is no peer to check.
            peer = None
        else:
            response = self._inner.handle_request(request)
            peer = _peer_ip(response)
        if peer is not None:
            host = (request.url.host or "").lower()
            localhost = host in {"localhost", "localhost.localdomain", "127.0.0.1", "::1"}
            _assert_ip_allowed(peer, localhost_ok=localhost and allow_localhost())
        # Read once with a wall-clock deadline so a trickle stream cannot block forever.
        # Re-wrap the bytes so callers can still use response.content and response.json().
        content = _read_response_body(response, self._read_timeout)
        response.close()
        if len(content) > MAX_HTTP_BYTES:
            raise UnsafeURL("provider response exceeded the size limit")
        # iter_bytes() already decoded gzip/br, so drop encoding and length headers.
        headers = [
            (k, v)
            for k, v in response.headers.multi_items()
            if k.lower() not in {"content-encoding", "content-length", "transfer-encoding"}
        ]
        return httpx.Response(
            status_code=response.status_code,
            headers=headers,
            content=content,
            request=request,
        )

    def close(self) -> None:
        self._inner.close()
        for transport in self._proxied.values():
            transport.close()


def _read_response_body(response: httpx.Response, timeout: float) -> bytes:
    import time

    deadline = time.monotonic() + timeout
    parts: list[bytes] = []
    try:
        for chunk in response.iter_bytes():
            if time.monotonic() > deadline:
                response.close()
                raise httpx.ReadTimeout("read timed out", request=response.request)
            parts.append(chunk)
            if sum(len(p) for p in parts) > MAX_HTTP_BYTES:
                response.close()
                raise UnsafeURL("provider response exceeded the size limit")
    except httpx.StreamClosed:
        pass
    return b"".join(parts)


def _peer_ip(response: httpx.Response) -> ipaddress._BaseAddress | None:
    stream = response.extensions.get("network_stream")
    if stream is None:
        return None
    getter = getattr(stream, "get_extra_info", None)
    if not getter:
        return None
    sock = getter("socket") or getter("peername")
    peer: Any = None
    if sock is not None and hasattr(sock, "getpeername"):
        try:
            peer = sock.getpeername()[0]
        except OSError:
            peer = None
    elif isinstance(sock, tuple) and sock:
        peer = sock[0]
    if not peer:
        try:
            server = getter("server_addr")
        except OSError:
            # The server already closed the connection, so there is no address to read.
            server = None
        if isinstance(server, tuple) and server:
            peer = server[0]
    if not peer:
        return None
    try:
        return ipaddress.ip_address(peer)
    except ValueError:
        return None


def redirect_target(current: str, location: str) -> str:
    parsed = urlparse(current)
    if location.startswith("http://") or location.startswith("https://"):
        return location
    if location.startswith("/"):
        return urlunparse((parsed.scheme, parsed.netloc, location, "", "", ""))
    base = current.rsplit("/", 1)[0]
    return base + "/" + location
