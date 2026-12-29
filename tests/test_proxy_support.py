"""Live calls through an environment proxy keep the host rules."""

from __future__ import annotations

import socket

import pytest

from model_selector import netguard


@pytest.fixture
def no_dns(monkeypatch):
    def fail(*_args, **_kwargs):
        raise socket.gaierror("no dns here")

    monkeypatch.setattr(netguard.socket, "getaddrinfo", fail)
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_unresolvable_host_is_refused_without_a_proxy(no_dns):
    with pytest.raises(netguard.UnsafeURL, match="resolved"):
        netguard.check_url("https://openrouter.ai/api/v1/models")


def test_allowed_host_passes_through_a_proxy(no_dns):
    no_dns.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    url = "https://openrouter.ai/api/v1/models"
    assert netguard.check_url(url) == url
    assert netguard.proxy_for(url) == "http://proxy.example:3128"


@pytest.mark.parametrize(
    "url",
    [
        "https://attacker.example/v1",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.5/v1",
    ],
)
def test_a_proxy_does_not_open_blocked_targets(no_dns, url):
    no_dns.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    with pytest.raises(netguard.UnsafeURL):
        netguard.check_url(url)


def test_local_and_excluded_hosts_skip_the_proxy(no_dns):
    no_dns.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    no_dns.setenv("NO_PROXY", "openrouter.ai")
    assert netguard.proxy_for("https://openrouter.ai/api/v1/models") is None
    assert netguard.proxy_for("http://127.0.0.1:4000/v1") is None


def test_a_proxy_without_a_scheme_is_read_as_http(no_dns):
    no_dns.setenv("HTTPS_PROXY", "proxy.example:3128")
    assert netguard.proxy_for("https://openrouter.ai/api/v1/models") == "http://proxy.example:3128"


def test_an_unsupported_proxy_says_why_without_leaking_it(no_dns):
    import httpx

    no_dns.setenv("HTTPS_PROXY", "socks5://user:s3cret@proxy.example:1080")
    transport = netguard._ValidatingTransport()
    with pytest.raises(RuntimeError, match="http:// or https://") as error:
        transport.handle_request(httpx.Request("GET", "https://openrouter.ai/api/v1/models"))
    assert "s3cret" not in str(error.value)
