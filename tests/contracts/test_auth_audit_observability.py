"""认证事件审计失败的可观测性契约。"""
from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_app_server():
    spec = importlib.util.spec_from_file_location(
        "app_server_auth_audit", str(ROOT / "deploy" / "app_server.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_auth_audit_failure_is_logged_and_does_not_raise(monkeypatch, caplog):
    app = _load_app_server()

    class FailingAudit:
        def log(self, **fields):
            raise RuntimeError("disk unavailable")

    monkeypatch.setattr(app, "_AUDIT", FailingAudit())
    with caplog.at_level(logging.WARNING):
        app._log_auth_event_safe(
            event="auth_login", ip="127.0.0.1", method="POST", path="/api/auth/cookie"
        )

    warnings = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert warnings, "认证审计写失败必须进入服务日志"
    assert "auth audit write failed" in warnings[-1].getMessage()
    assert "disk unavailable" in warnings[-1].getMessage()


def test_auth_audit_success_does_not_warn(monkeypatch, caplog):
    app = _load_app_server()
    logged = []

    class WorkingAudit:
        def log(self, **fields):
            logged.append(fields)

    monkeypatch.setattr(app, "_AUDIT", WorkingAudit())
    with caplog.at_level(logging.WARNING):
        app._log_auth_event_safe(event="auth_logout", method="POST", path="/api/auth/logout")

    assert logged and logged[0]["event"] == "auth_logout"
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]
