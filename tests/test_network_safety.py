from __future__ import annotations

import socket

import pytest


def test_suite_network_blocker_rejects_socket_connections() -> None:
    with pytest.raises(RuntimeError, match="Network access is disabled in tests"):
        socket.create_connection(("127.0.0.1", 9))

    connection = socket.socket()
    try:
        with pytest.raises(RuntimeError, match="Network access is disabled in tests"):
            connection.connect(("127.0.0.1", 9))
    finally:
        connection.close()
