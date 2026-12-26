"""Keep process-wide scrub allowlists from leaking between tests."""

from __future__ import annotations

import sys

import pytest

from model_selector.netguard import allow_network
from model_selector.pii import reset_catalog_terms
from model_selector.runtime.plugin import set_allow_plugin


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
