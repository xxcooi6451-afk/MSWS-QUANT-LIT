"""P3-3 契约：单股多角色分析（模块 + API）。

fixture 模式对齐 tests/contracts/test_dual_model_settings.py。
LLM 侧 monkeypatch quant.analysis.multi_role.chat_completion，零网络。
"""
import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen as real_urlopen

import pytest

from quant.analysis import multi_role

ROOT = Path(__file__).resolve().parents[2]


def _load_app_server():
    spec = importlib.util.spec_from_file_location(
        "app_server_mr", str(ROOT / "deploy" / "app_server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _disable_auth():
    import os
    os.environ["VIBE_AUTH_DISABLED"] = "1"
    yield
    os.environ.pop("VIBE_AUTH_DISABLED", None)


@pytest.fixture
def app(tmp_path, monkeypatch):
    mod = _load_app_server()
    monkeypatch.setattr(mod, "SETTINGS_P", str(tmp_path / "settings.json"))
    monkeypatch.setattr(mod, "RUNS_D", str(tmp_path / "runs"))
    return mod


@pytest.fixture
def server(app):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _make_llm(captured, contents):
    """按 system prompt 关键词返回不同角色内容，捕获 (model, messages)。"""
    def fake(base_url, api_key, model, messages, temperature=0.3, timeout=60):
        captured.append({"model": model, "messages": messages})
        sys_p = messages[0]["content"]
        for kw, text in contents.items():
            if kw in sys_p:
                return text
        raise AssertionError("未识别的角色 prompt")
    return fake


CONTENTS = {"基本面": "基本面结论A", "技术面": "技术面结论B", "风险": "风险结论C"}


def _write_settings(app, **kw):
    base = {"model": "m0", "base_url": "https://llm.test/v1",
            "api_key": "sk-test"}
    base.update(kw)
    Path(app.SETTINGS_P).write_text(
        json.dumps(base, ensure_ascii=False), encoding="utf-8")


# ── 模块级契约 ──────────────────────────────────────────────

def test_analyze_three_roles_and_summary(tmp_path, monkeypatch):
    captured = []
    monkeypatch.setattr(multi_role, "chat_completion", _make_llm(captured, CONTENTS))
    r = multi_role.analyze("600519", model="m-deep",
                           base_url="https://llm.test/v1",
                           api_key="sk-test", runs_dir=str(tmp_path))
    assert [x["role"] for x in r["roles"]] == ["fundamental", "technical", "risk"]
    assert len(captured) == 3
    assert all(p["model"] == "m-deep" for p in captured)
    assert r["summary"]["role_count"] == 3
    for kw in ("基本面", "技术面", "风险"):
        assert kw in r["summary"]["text"]


def test_analyze_prompt_contains_role_keyword(tmp_path, monkeypatch):
    captured = []
    monkeypatch.setattr(multi_role, "chat_completion", _make_llm(captured, CONTENTS))
    multi_role.analyze("600519", horizon="短期", model="m0",
                       base_url="https://llm.test/v1",
                       api_key="sk-test", runs_dir=str(tmp_path))
    sys_ps = [p["messages"][0]["content"] for p in captured]
    assert any("基本面" in s for s in sys_ps)
    assert any("技术面" in s for s in sys_ps)
    assert any("风险" in s for s in sys_ps)
    # 用户 prompt 带股票代码与周期 → 可复现
    assert all("600519" in p["messages"][1]["content"] for p in captured)
    assert all("短期" in p["messages"][1]["content"] for p in captured)


def test_analyze_persists_reproducible_file(tmp_path, monkeypatch):
    captured = []
    monkeypatch.setattr(multi_role, "chat_completion", _make_llm(captured, CONTENTS))
    r = multi_role.analyze("600519", model="m-deep",
                           base_url="https://llm.test/v1",
                           api_key="sk-test", runs_dir=str(tmp_path))
    fp = tmp_path / ("analysis_{}.json".format(r["id"]))
    assert fp.is_file()
    disk = json.loads(fp.read_text(encoding="utf-8"))
    for k in ("id", "code", "horizon", "model", "created", "roles", "summary"):
        assert k in disk
    assert disk["model"] == "m-deep" and disk["code"] == "600519"
    for role in disk["roles"]:
        assert role["prompt"]["system"] and role["prompt"]["user"]
        assert role["content"]


def _post(url, path, body):
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    try:
        with real_urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


# ── API 级契约 ──────────────────────────────────────────────

def test_api_uses_deep_model(app, server, monkeypatch):
    captured = []
    monkeypatch.setattr(multi_role, "chat_completion", _make_llm(captured, CONTENTS))
    _write_settings(app, deep_model="m-deep")
    code, r = _post(server, "/api/analysis/multi_role", {"code": "600519"})
    assert code == 200 and r["ok"] is True
    assert len(captured) == 3
    assert all(p["model"] == "m-deep" for p in captured)


def test_api_falls_back_to_default_model(app, server, monkeypatch):
    captured = []
    monkeypatch.setattr(multi_role, "chat_completion", _make_llm(captured, CONTENTS))
    _write_settings(app)
    code, r = _post(server, "/api/analysis/multi_role", {"code": "600519"})
    assert code == 200 and r["ok"] is True
    assert all(p["model"] == "m0" for p in captured)


def test_api_response_and_persist(app, server, monkeypatch):
    captured = []
    monkeypatch.setattr(multi_role, "chat_completion", _make_llm(captured, CONTENTS))
    _write_settings(app, deep_model="m-deep")
    code, r = _post(server, "/api/analysis/multi_role",
                    {"code": "600519", "horizon": "长期"})
    a = r["analysis"]
    assert len(a["roles"]) == 3 and a["summary"]["role_count"] == 3
    assert a["horizon"] == "长期"
    fp = Path(app.RUNS_D) / ("analysis_{}.json".format(a["id"]))
    assert fp.is_file()
    disk = json.loads(fp.read_text(encoding="utf-8"))
    assert disk["id"] == a["id"] and len(disk["roles"]) == 3


def test_api_missing_code_400(app, server):
    _write_settings(app)
    code, r = _post(server, "/api/analysis/multi_role", {})
    assert code == 400


def test_api_llm_failure_502(app, server, monkeypatch):
    def boom(base_url, api_key, model, messages, temperature=0.3, timeout=60):
        raise RuntimeError("net down")
    monkeypatch.setattr(multi_role, "chat_completion", boom)
    _write_settings(app)
    code, r = _post(server, "/api/analysis/multi_role", {"code": "600519"})
    assert code == 502
