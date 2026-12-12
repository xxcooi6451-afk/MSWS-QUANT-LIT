"""The server entrypoint must actually print its startup banner.

``deploy/app_server.py`` calls ``logging.info(...)`` at import time.  When the
root logger has no handlers yet that call makes stdlib install its default
handler at WARNING level, which silently turned the later
``logging.basicConfig(level=INFO)`` into a no-op - every INFO line of the
startup banner (Python / Bind / Runtime / Audit / Auth / Data dir) disappeared.

This test boots the real entrypoint as a subprocess and reads its output.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
STARTUP_TIMEOUT = 90.0


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _normalize(text: str) -> str:
    return " ".join(text.split())


@pytest.fixture
def _server_process():
    """Boot the real server on a free port and collect its output."""
    port = _free_port()
    env = dict(os.environ)
    env.update({
        "VIBE_AUTH_DISABLED": "1",
        "PORT": str(port),
    })
    env.pop("BIND_ADDR", None)
    env.pop("VIBE_MAX_CONCURRENT_MINING", None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "deploy.app_server"],
        cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    lines: list[str] = []

    def _drain() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)

    reader = threading.Thread(target=_drain, daemon=True)
    reader.start()
    try:
        yield proc, lines, port
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:  # pragma: no cover - stubborn child
            proc.kill()
            proc.wait(timeout=15)


def _wait_until_serving(proc, lines, port) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        if any("listening on" in line for line in lines):
            return
        if proc.poll() is not None:
            break
        with socket.socket() as sock:
            sock.settimeout(0.25)
            try:
                sock.connect(("127.0.0.1", port))
                return
            except OSError:
                pass
        time.sleep(0.1)
    raise AssertionError(
        "server did not start within timeout; output was:\n"
        + "".join(lines)
    )


def test_startup_banner_is_emitted(_server_process):
    proc, lines, port = _server_process
    _wait_until_serving(proc, lines, port)

    output = "".join(lines)
    assert "Vibe-Trading server starting" in output, output
    for field in ("Python", "Bind", "Runtime", "Audit", "Auth", "Data dir"):
        assert field in output, f"startup banner is missing {field!r}:\n{output}"
    assert "Bind : 127.0.0.1" in _normalize(output), output


def test_startup_banner_reports_the_machine_profile(_server_process):
    proc, lines, port = _server_process
    _wait_until_serving(proc, lines, port)

    runtime_lines = [line for line in lines if "Runtime" in line]
    assert runtime_lines, "no Runtime line in the startup banner"
    reported = _normalize(runtime_lines[0])
    for key in ("cores=", "workers=", "blas_threads=", "budget="):
        assert key in reported, f"{key!r} missing from {reported!r}"
