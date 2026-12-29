"""A server that closes early must not fail the request."""

from __future__ import annotations

import errno

from model_selector.netguard import _peer_ip


class _ClosedStream:
    def get_extra_info(self, info: str):
        if info == "server_addr":
            raise OSError(errno.ENOTCONN, "Transport endpoint is not connected")
        return None


class _Response:
    extensions = {"network_stream": _ClosedStream()}


def test_peer_of_a_closed_connection_is_unknown():
    assert _peer_ip(_Response()) is None
