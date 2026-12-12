"""F21/§17 契约测试：deploy/app_server.py 8 类 API 端到端。

health / strategies×3(list/parse/create) / settings×2(GET/POST) /
backtest(POST, 含旧格式兼容与错误不吞) / backtest history / backtest result /
portfolio×2(GET/POST) —— 断言状态码、JSON 结构、run_id、错误语义。
"""
import importlib.util
import json
import os
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

ROOT = Path(__file__).resolve().parents[2]

import quant.services.backtest_service as bs_mod  # noqa: E402


def _load_app_server():
    spec = importlib.util.spec_from_file_location(
        "app_server_contract", str(ROOT / "deploy" / "app_server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_bars(code, start, end):
    bars = []
    for i in range(60):
        day = i % 28 + 1
        month = i // 28 % 12 + 1
        px = 100.0 + (i % 10)
        bars.append({"date": "2018-%02d-%02d" % (month, day),
                     "open": px - 0.5, "close": px,
                     "high": px + 1.0, "low": px - 1.0,
                     "volume": 1000000})
    return bars


@pytest.fixture(autouse=True)
def _disable_auth_for_contracts():
    """W3.1 鉴权后：契约测试期间禁用鉴权（保持原始契约零差异）。

    生产环境由 ENV / token 文件控制；测试基线不强制 Token。
    """
    os.environ["VIBE_AUTH_DISABLED"] = "1"
    yield
    os.environ.pop("VIBE_AUTH_DISABLED", None)


@pytest.fixture
def server(tmp_path, monkeypatch):
    app = _load_app_server()
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(app, "SETTINGS_P", str(tmp_path / "settings.json"))
    monkeypatch.setattr(app, "STRAT_P", str(tmp_path / "strategies.json"))
    monkeypatch.setattr(app, "PORTF_P", str(tmp_path / "portfolio.json"))
    monkeypatch.setattr(app, "HIST_P", str(tmp_path / "portfolio_history.json"))
    monkeypatch.setattr(app, "RUNS_D", str(runs))
    monkeypatch.setattr(bs_mod, "RUNS_D", runs)
    monkeypatch.setattr(
        "quant.data.snapshot.DEFAULT_SNAPSHOT_ROOT", tmp_path / "snapshots"
    )
    monkeypatch.setattr(bs_mod._core, "tencent_klines", _fake_bars)

    # e2e/test_full_pipeline 会把 offline core 写进 sys.modules["core"]，
    # 其中只含 signals_ma/signals_macd；为 rsi/kdj/boll 提供确定性空信号桩
    import quant.backtest.strategy as _strat_mod

    def _zeros(series_like, *a, **k):
        return [0] * len(series_like)

    for fn in ("signals_rsi", "signals_kdj", "signals_boll", "signals_macd"):
        if not hasattr(_strat_mod._core, fn):
            monkeypatch.setattr(_strat_mod._core, fn, _zeros, raising=False)
    monkeypatch.setattr(app.core, "tencent_quotes",
                        lambda codes: {c: {"name": c, "price": 10.0, "pct": 0.0}
                                       for c in codes})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield "http://127.0.0.1:%d" % srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def _req(method, url, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = Request(url, data=data,
                  headers={"Content-Type": "application/json"} if data else {})
    try:
        with urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


class TestHealth:
    def test_health_ok(self, server):
        code, body = _req("GET", server + "/api/health")
        assert code == 200
        assert body["ok"] is True
        assert isinstance(body["ts"], int)

    def test_unknown_route_404(self, server):
        code, body = _req("GET", server + "/api/nonexistent")
        assert code == 404
        assert "error" in body


class TestStrategies:
    def test_list(self, server):
        code, body = _req("GET", server + "/api/strategies")
        assert code == 200
        assert isinstance(body["items"], list)

    def test_parse_rule_hit(self, server):
        code, body = _req("POST", server + "/api/strategies",
                          {"action": "parse", "text": "MA(CLOSE,5) 上穿 MA(CLOSE,20)"})
        assert code == 200
        assert body["ok"] is True and body["via"] == "rule"
        st = body["strategy"]
        assert st["type"] == "ma_cross"
        assert st["params"]["short"] == 5 and st["params"]["long"] == 20

    def test_parse_empty_text_400(self, server):
        code, body = _req("POST", server + "/api/strategies",
                          {"action": "parse", "text": "  "})
        assert code == 400 and "error" in body

    def test_create_update_delete(self, server):
        code, body = _req("POST", server + "/api/strategies",
                          {"action": "create", "name": "T", "type": "rsi",
                           "params": {"n": 14, "low": 30, "high": 70}})
        assert code == 200
        sid = body["strategy"]["id"]
        code, _ = _req("POST", server + "/api/strategies",
                       {"action": "update", "id": sid, "name": "T2"})
        assert code == 200
        code, body = _req("POST", server + "/api/strategies",
                          {"action": "delete", "id": sid})
        assert code == 200 and body["ok"] is True


class TestSettings:
    def test_get_no_api_key_echo(self, server):
        code, body = _req("GET", server + "/api/settings")
        assert code == 200
        assert "api_key" not in body
        assert isinstance(body["api_key_set"], bool)

    def test_post_api_key_only_flag_echo(self, server):
        code, body = _req("POST", server + "/api/settings",
                          {"api_key": "sk-secret-should-not-echo"})
        assert code == 200
        s = body["settings"]
        assert "api_key" not in s
        assert s["api_key_set"] is True


class TestBacktest:
    def _payload(self, **kw):
        d = {"code": "sh600519", "start": "2018-01-01", "end": "2018-12-31",
             "cash": 100000, "type": "ma_cross",
             "params": {"short": 5, "long": 20}, "data_source": "tencent"}
        d.update(kw)
        return d

    def test_ok_structure_with_run_id(self, server):
        code, body = _req("POST", server + "/api/backtest", self._payload())
        assert code == 200
        assert isinstance(body["id"], str) and body["id"]
        assert body["symbol"] == "sh600519"
        assert body["engine_version"] == "next_open"
        assert isinstance(body["metrics"], dict)
        assert isinstance(body["nav"], list) and body["nav"]
        assert isinstance(body["trades"], list)

    def test_legacy_format_strategy_id_compat(self, server):
        code, body = _req("POST", server + "/api/backtest",
                          self._payload(strategy_id="kdj",
                                        params={"n": 9, "m1": 3, "m2": 3}))
        assert code == 200
        assert body["strategy_type"] == "kdj"

    def test_missing_code_400_error_not_swallowed(self, server):
        code, body = _req("POST", server + "/api/backtest", {"type": "ma_cross"})
        assert code == 400
        assert "error" in body

    def test_execution_timing_rejected_400(self, server):
        code, body = _req("POST", server + "/api/backtest",
                          self._payload(execution_timing="same_bar_close"))
        assert code == 400
        assert "error" in body


class TestBacktestHistory:
    def test_history_then_result_roundtrip(self, server):
        code, body = _req("POST", server + "/api/backtest",
                          {"code": "sh600519", "type": "ma_cross",
                           "data_source": "tencent"})
        assert code == 200
        rid = body["id"]
        code, body = _req("GET", server + "/api/backtest/history")
        assert code == 200
        ids = [r["id"] for r in body["items"]]
        assert rid in ids
        code, body = _req("GET", server + "/api/backtest/result?id=" + rid)
        assert code == 200
        assert body["id"] == rid
        code, body = _req("GET", server + "/api/backtest/result?id=nope")
        assert code == 404
        assert "error" in body


class TestPortfolio:
    def test_view_empty(self, server):
        code, body = _req("GET", server + "/api/portfolio")
        assert code == 200
        assert body["holdings"] == []
        assert "summary" in body and "history" in body

    def test_add_and_set_cash(self, server):
        code, body = _req("POST", server + "/api/portfolio",
                          {"action": "add", "code": "600519",
                           "shares": 100, "cost": 1500.0})
        assert code == 200
        assert len(body["holdings"]) == 1
        code, body = _req("POST", server + "/api/portfolio",
                          {"action": "set_cash", "cash": 50000})
        assert code == 200
        assert body["cash"] == 50000

    def test_add_missing_code_400(self, server):
        code, body = _req("POST", server + "/api/portfolio", {"action": "add"})
        assert code == 400
        assert "error" in body
