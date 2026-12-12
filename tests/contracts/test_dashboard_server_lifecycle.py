"""Dashboard server lifecycle contracts."""
from __future__ import annotations

import socket
import time

from quant.backtest.report_dashboard import DashboardServer, RandomTickProvider


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_server(server: DashboardServer, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if server._http_server is not None and server._ws_server is not None:
            return
        time.sleep(0.01)
    raise AssertionError("dashboard server did not start within timeout")


def test_stop_terminates_async_server_thread() -> None:
    server = DashboardServer(
        RandomTickProvider(seed=1),
        host="127.0.0.1",
        port=_free_port(),
        auth_token="test-token-123456",
    )

    server.start_async()
    try:
        _wait_for_server(server)
        assert server._thread is not None
        assert server._thread.is_alive()
    finally:
        server.stop()

    assert server._thread is not None
    server._thread.join(timeout=5)
    assert not server._thread.is_alive()
