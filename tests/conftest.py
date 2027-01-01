"""Keep process-wide scrub allowlists from leaking between tests."""

from __future__ import annotations

import sys

import pytest

from model_selector.netguard import allow_network
from model_selector.pii import reset_catalog_terms
from model_selector.runtime.plugin import set_allow_plugin


@pytest.fixture(autouse=True)
def _forget_keychain_lookups():
    from model_selector.secrets import forget_keychain_lookups

    forget_keychain_lookups()
    yield


@pytest.fixture(autouse=True)
def _forget_flow_settings():
    from model_selector.flow_check import use_settings

    use_settings({})
    yield
    use_settings({})


@pytest.fixture(autouse=True)
def _reset_gates():
    """A dry-run or approval from an earlier test must not leak into the next one."""
    from model_selector.gates import configure

    configure()


@pytest.fixture(autouse=True)
def _git_identity(monkeypatch):
    """Commits in tests must not depend on the machine's global git identity."""
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Model Selector Test")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "model-selector-test@example.com")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Model Selector Test")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "model-selector-test@example.com")


@pytest.fixture(autouse=True)
def _approve_reasoned_flow_gates(monkeypatch, request):
    """Existing offline runs approve the new flow gates unless the test checks a decline."""
    if "declined" in request.node.name or "required_before_testing" in request.node.name:
        return
    from model_selector import gates

    original = gates.require

    def wrapped(gate, summary):
        if gate in {"flow", "flow-send", "design-send", "plan"} and gate not in gates.current().flags:
            gates.current().flags.add(gate)
        return original(gate, summary)

    monkeypatch.setattr(gates, "require", wrapped)


@pytest.fixture(autouse=True)
def _noninteractive_stdin(monkeypatch):
    """A console or an open pipe must not turn the suite into a prompt wait."""
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)


@pytest.fixture(autouse=True)
def _reset_allowlist():
    reset_catalog_terms()
    set_allow_plugin(False)
    allow_network()
    yield
    reset_catalog_terms()
    set_allow_plugin(False)
    allow_network()
