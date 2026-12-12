"""SEC-11 contract: every HTTP response must carry browser security headers.

Meta CSP/XFO tags are ignored by some browsers, so the active HTTP server must
emit the headers on the response itself.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_app():
    spec = importlib.util.spec_from_file_location(
        "app_server_security_headers", str(ROOT / "deploy" / "app_server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_http_response_emits_browser_security_headers():
    app = _load_app()
    sent = []

    handler = object.__new__(app.H)
    handler.request_version = "HTTP/1.1"
    handler.send_header = lambda key, value: sent.append((key, value))
    handler.log_request = lambda *args, **kwargs: None

    handler.send_response(200)
    headers = dict(sent)

    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["X-Frame-Options"] == "DENY"
    assert "default-src 'self'" in headers["Content-Security-Policy"]
    assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
    assert headers["Referrer-Policy"] == "no-referrer"
    assert "max-age=" in headers["Strict-Transport-Security"]
