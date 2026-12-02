"""Shared test safety fixtures."""

from __future__ import annotations

import socket
from collections.abc import Iterator
from typing import NoReturn

import pytest


def _deny_network(*_args: object, **_kwargs: object) -> NoReturn:
    raise RuntimeError("Network access is disabled in tests")


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Prevent tests from opening network connections; mocked transports remain available."""
    monkeypatch.setattr(socket, "create_connection", _deny_network)
    monkeypatch.setattr(socket.socket, "connect", _deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _deny_network)
    monkeypatch.setattr(socket.socket, "sendto", _deny_network)
    yield
