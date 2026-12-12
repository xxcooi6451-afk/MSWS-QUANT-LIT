"""SEC-05 contract: dashboard WebSocket and HTTP endpoints require auth token."""
from __future__ import annotations

import asyncio
import subprocess
import sys

from quant.backtest.report_dashboard import DashboardServer, RandomTickProvider


class _FakeHeaders:
    def __init__(self, value=None):
        self.value = value

    def get(self, name, default=None):
        return self.value if name.lower() == "authorization" else default


class _FakeWebSocket:
    def __init__(self, path="/ws", authorization=None):
        self.path = path
        self.request_headers = _FakeHeaders(authorization)
        self.remote_address = ("127.0.0.1", 12345)
        self.closed = None
        self.opened = asyncio.Event()
        self.disconnect = asyncio.Event()

    async def close(self, code=1000, reason=""):
        self.closed = (code, reason)

    async def wait_closed(self):
        self.opened.set()
        await self.disconnect.wait()


def _server():
    return DashboardServer(
        RandomTickProvider(seed=1),
        host="127.0.0.1",
        port=8765,
        auth_token="test-token-123456",
    )


def test_dashboard_rejects_websocket_without_token():
    server = _server()
    ws = _FakeWebSocket("/ws")

    asyncio.run(server._ws_handler(ws))

    assert ws.closed == (1008, "unauthorized")
    assert server.broadcaster.client_count() == 0


def test_dashboard_accepts_websocket_with_valid_token():
    server = _server()
    ws = _FakeWebSocket("/ws?token=test-token-123456")

    async def connect_and_assert():
        task = asyncio.create_task(server._ws_handler(ws))
        await ws.opened.wait()
        assert server.broadcaster.client_count() == 1
        ws.disconnect.set()
        await task

    asyncio.run(connect_and_assert())
    assert ws.closed is None
    assert server.broadcaster.client_count() == 0


def test_dashboard_requires_token_for_non_loopback_host():
    try:
        DashboardServer(RandomTickProvider(seed=1), host="0.0.0.0")
    except ValueError as exc:
        assert "auth_token" in str(exc)
    else:
        raise AssertionError("non-loopback dashboard must require auth_token")


def test_dashboard_requires_token_even_on_loopback_host():
    try:
        DashboardServer(RandomTickProvider(seed=1), host="127.0.0.1")
    except ValueError as exc:
        assert "auth_token" in str(exc)
    else:
        raise AssertionError("dashboard must require auth_token")


def test_dashboard_websocket_import_does_not_use_deprecated_server_module():
    result = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c",
         "from quant.backtest.report_dashboard import DashboardServer"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
