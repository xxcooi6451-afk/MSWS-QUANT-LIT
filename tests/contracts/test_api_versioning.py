"""SEC-16 contract: public APIs must expose an explicit v1 version prefix."""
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
        "app_server_api_version", str(ROOT / "deploy" / "app_server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v1_prefix_routes_to_existing_api_and_rejects_unknown_version(tmp_path, monkeypatch):
    monkeypatch.setenv("VIBE_AUTH_DISABLED", "1")
    monkeypatch.setenv("VIBE_AUTH_TOKEN_FILE", str(tmp_path / "auth_token.txt"))
    app = _load_app_server()
    server = ThreadingHTTPServer(("127.0.0.1", 0), app.H)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        request = Request(base + "/api/v1/health")
        with urlopen(request, timeout=10) as response:
            v1_code = response.status
            v1_body = json.loads(response.read().decode("utf-8"))

        request = Request(base + "/api/health")
        with urlopen(request, timeout=10) as response:
            legacy_code = response.status

        try:
            urlopen(Request(base + "/api/v2/health"), timeout=10)
            raise AssertionError("unknown API version must be rejected")
        except HTTPError as exc:
            unsupported_code = exc.code
            unsupported_body = json.loads(exc.read().decode("utf-8"))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    assert v1_code == 200
    assert v1_body["ok"] is True
    assert legacy_code == 200
    assert unsupported_code == 400
    assert unsupported_body == {"error": "unsupported_api_version"}
