"""P3-2 契约：settings 双模型字段（fast/deep/providers）。

fixture 模式对齐 tests/contracts/test_report_export_api.py。
"""
import importlib.util
import json
import os
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_app_server():
    spec = importlib.util.spec_from_file_location(
        "app_server_dual", str(ROOT / "deploy" / "app_server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _disable_auth():
    os.environ["VIBE_AUTH_DISABLED"] = "1"
    yield
    os.environ.pop("VIBE_AUTH_DISABLED", None)


@pytest.fixture
def app(tmp_path, monkeypatch):
    mod = _load_app_server()
    monkeypatch.setattr(mod, "SETTINGS_P", str(tmp_path / "settings.json"))
    return mod


@pytest.fixture
def server(app):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _get(base, path):
    with urlopen(base + path) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post(base, path, body):
    import urllib.request
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_defaults_empty_for_backward_compat(server):
    s = _get(server, "/api/settings")
    assert s.get("fast_model") == ""
    assert s.get("deep_model") == ""
    assert s.get("providers") == []
    # 旧字段行为不受影响
    assert s["model"] and "api_key_set" in s


def test_fast_deep_roundtrip(server, app):
    r = _post(server, "/api/settings",
              {"fast_model": "m-fast", "deep_model": "m-deep"})
    assert r["ok"] is True
    s = _get(server, "/api/settings")
    assert s["fast_model"] == "m-fast"
    assert s["deep_model"] == "m-deep"
    disk = json.loads(Path(app.SETTINGS_P).read_text(encoding="utf-8"))
    assert disk["fast_model"] == "m-fast" and disk["deep_model"] == "m-deep"


def test_empty_value_does_not_clobber(server):
    _post(server, "/api/settings", {"fast_model": "m-fast"})
    _post(server, "/api/settings", {"fast_model": ""})
    s = _get(server, "/api/settings")
    assert s["fast_model"] == "m-fast"


def test_providers_sanitized_roundtrip(server):
    good = {"name": "p1", "base_url": "https://x/v1",
            "api_key_env": "P1_KEY", "models": ["a", "b"]}
    r = _post(server, "/api/settings", {"providers": [
        good,
        {"name": "no-models"},       # 缺 models → 丢弃
        "not-a-dict",                # 非法项 → 丢弃
    ]})
    s = r["settings"]
    assert s["providers"] == [good]
    assert _get(server, "/api/settings")["providers"] == [good]


class _FakeResp:
    """支持 chat SSE 逐字节 read(n) 与 parse 的一次性 read()。"""

    def __init__(self, body: bytes):
        self._b, self._i = body, 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, n=-1):
        if self._i >= len(self._b):
            return b""
        n = len(self._b) - self._i if n is None or n < 0 else n
        chunk = self._b[self._i:self._i + n]
        self._i += len(chunk)
        return chunk


def _make_urlopen(captured, body: bytes):
    def fake(req, timeout=None):
        captured.append({
            "url": req.full_url,
            "payload": json.loads(req.data.decode("utf-8")),
        })
        return _FakeResp(body)
    return fake


def _write_settings(app, **kw):
    base = {"model": "m0", "base_url": "https://llm.test/v1",
            "api_key": "sk-test"}
    base.update(kw)
    Path(app.SETTINGS_P).write_text(
        json.dumps(base, ensure_ascii=False), encoding="utf-8")


def test_parse_uses_model_when_no_fast(app, server, monkeypatch):
    captured = []
    monkeypatch.setattr(app, "urlopen", _make_urlopen(
        captured, json.dumps({"choices": [{"message": {"content":
            '{"name":"x","type":"ma_cross","params":{"short":5,"long":20},"desc":"d"}'}}]}).encode()))
    _write_settings(app)
    r = _post(server, "/api/strategies",
              {"action": "parse", "text": "<script>sdfsdf</script>"})
    assert r["ok"] is True
    assert captured and captured[0]["payload"]["model"] == "m0"


def test_parse_uses_fast_model(app, server, monkeypatch):
    captured = []
    monkeypatch.setattr(app, "urlopen", _make_urlopen(
        captured, json.dumps({"choices": [{"message": {"content":
            '{"name":"x","type":"ma_cross","params":{"short":5,"long":20},"desc":"d"}'}}]}).encode()))
    _write_settings(app, fast_model="m-fast")
    r = _post(server, "/api/strategies",
              {"action": "parse", "text": "<script>sdfsdf</script>"})
    assert r["ok"] is True
    assert captured[0]["payload"]["model"] == "m-fast"


def _post_chat(url, msg):
    """chat 是 SSE 长连接：读到 [DONE] 即停，不等连接关闭。"""
    import urllib.request
    req = urllib.request.Request(url + "/api/chat",
        data=json.dumps({"message": msg}).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    resp = urlopen(req)
    buf = b""
    try:
        while b"[DONE]" not in buf:
            chunk = resp.read1(4096)
            if not chunk:
                break
            buf += chunk
    finally:
        resp.close()
    return buf.decode("utf-8")


def test_chat_uses_model_when_no_fast(app, server, monkeypatch):
    captured = []
    sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
    monkeypatch.setattr(app, "urlopen", _make_urlopen(captured, sse))
    _write_settings(app)
    body = _post_chat(server, "你好啊")
    assert "hi" in body
    assert captured[0]["payload"]["model"] == "m0"
    assert captured[0]["url"] == "https://llm.test/v1/chat/completions"


def test_chat_uses_fast_model(app, server, monkeypatch):
    captured = []
    sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
    monkeypatch.setattr(app, "urlopen", _make_urlopen(captured, sse))
    _write_settings(app, fast_model="m-fast")
    _post_chat(server, "你好啊")
    assert captured[0]["payload"]["model"] == "m-fast"
