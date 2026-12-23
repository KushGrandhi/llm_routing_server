"""Pytest configuration and shared fixtures."""

import os
import sys
import pytest

# LiteLLM's bundled price map, never a fetch from GitHub at import (hermetic tests)
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Set up test environment variables."""
    os.environ["GATEWAY_API_KEYS"] = ""
    os.environ["CACHE_ENABLED"] = "false"
    os.environ["RATE_LIMIT_ENABLED"] = "false"
    os.environ["REQUEST_LOGGING_ENABLED"] = "false"
    os.environ["METRICS_ENABLED"] = "false"
    os.environ["LOG_LEVEL"] = "WARNING"
    os.environ["OPENROUTER_API_KEY"] = ""  # feature off unless a test turns it on
    yield



@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Hermetic: connections other than to this machine fail."""
    import socket
    connect, create_connection = socket.socket.connect, socket.create_connection

    def is_local(address):
        return isinstance(address, tuple) and address[0] in ("127.0.0.1", "localhost", "::1")

    def guarded_connect(sock, address):
        if not is_local(address):
            raise ConnectionRefusedError(f"tests must not use the network ({address})")
        return connect(sock, address)

    def guarded_create_connection(address, *args, **kwargs):
        if not is_local(address):
            raise ConnectionRefusedError(f"tests must not use the network ({address})")
        return create_connection(address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)
