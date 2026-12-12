"""SEC-12 contract: unexpected server errors must not leak internal details."""
from __future__ import annotations

import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]


def _load_app_server():
    spec = importlib.util.spec_from_file_location(
        "app_server_error_sanitization", str(ROOT / "deploy" / "app_server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_unexpected_get_error_returns_stable_internal_error(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_AUTH_DISABLED", "1")
    monkeypatch.setenv("VIBE_AUTH_TOKEN_FILE", str(tmp_path / "auth_token.txt"))
    app = _load_app_server()
    secret_detail = "C:/secret-internal-path/settings.json"

    def fail_settings():
        raise RuntimeError(secret_detail)

    monkeypatch.setattr(app, "get_settings", fail_settings)
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.H)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        request = Request(f"http://127.0.0.1:{server.server_address[1]}/api/settings")
        try:
            with urlopen(request, timeout=10) as response:
                code = response.status
                body = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            code = exc.code
            body = json.loads(exc.read().decode("utf-8"))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert code == 500
    assert body == {"error": "internal_error"}
    assert secret_detail not in json.dumps(body, ensure_ascii=False)
