"""P0 集成冒烟测试（G4 收口核心用例）。

集中守护启动门禁的关键入口：POST /api/backtest → 200。
做法：进程内起真实 ThreadingHTTPServer（临时端口），外网行情全部
monkeypatch 为离线 mock，保证 CI 无网络依赖。
"""
import importlib.util
import json
import os
import sys
import threading
import urllib.error
import urllib.request

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEPLOY = os.path.join(ROOT, "deploy")


# ── 离线 mock（与 tests/contracts/test_backtest_service.py 同源语义）────────────

_MOCK_BARS = [
    {"date": f"2018-01-{d:02d}" if d <= 31 else f"2018-02-{d-31:02d}",
     "open": 100.0 + i, "close": 101.0 + i, "high": 102.0 + i,
     "low": 99.0 + i, "volume": 1000000 + i * 10000}
    for i, d in enumerate([2,3,4,5,8,9,10,11,12,15,16,17,18,19,22,23,24,25,26,29,30,31,
                           32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51])
]


class _MockCore:
    @staticmethod
    def norm_code(code):
        return code

    @staticmethod
    def tencent_klines(code, start, end):
        return _MOCK_BARS if code == "sh600519" else []

    @staticmethod
    def signals_ma(closes, short, long_):
        return [0] * len(closes)

    @staticmethod
    def signals_macd(closes, fast, slow, signal):
        return [0] * len(closes)

    @staticmethod
    def signals_rsi(closes, n, low, high):
        return [0] * len(closes)

    @staticmethod
    def signals_kdj(bars, n, m1, m2):
        return [0] * len(bars)

    @staticmethod
    def signals_boll(closes, n, k):
        return [0] * len(closes)

    @staticmethod
    def run_engine(bars, signals, cash0, fee, slip):
        return [{"date": b["date"], "value": cash0} for b in bars], []


def _load_app_server():
    """以模块方式加载 deploy/app_server.py（不执行 __main__ 块）。"""
    spec = importlib.util.spec_from_file_location(
        "app_server_under_test", os.path.join(DEPLOY, "app_server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _disable_auth_for_integration():
    """W3.1 鉴权后：集成测试期间禁用鉴权（保持原契约零差异）。"""
    os.environ["VIBE_AUTH_DISABLED"] = "1"
    yield
    os.environ.pop("VIBE_AUTH_DISABLED", None)


@pytest.fixture()
def server(tmp_path, monkeypatch):
    """启动内嵌 HTTP 服务器（端口 0 = 随机空闲端口），离线运行。"""
    mock_core = _MockCore()
    monkeypatch.setitem(sys.modules, "core", mock_core)
    import quant.backtest.strategy as st
    import quant.services.backtest_service as bs
    monkeypatch.setattr(bs, "_core", mock_core)
    monkeypatch.setattr(st, "_core", mock_core)
    # P1-2：tencent 分支经 provider._core 取数（server 线程同样经此对象）——
    # 同步 patch core 模块属性，保证集成测试零网络
    import quant.data.provider as _prov
    monkeypatch.setattr(
        _prov._core, "tencent_klines", _MockCore.tencent_klines)
    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "gate.db"))
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    bs._instance = None

    app = _load_app_server()
    from http.server import ThreadingHTTPServer
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.H)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}"
    srv.shutdown()
    srv.server_close()


def _post(url, path, payload, timeout=30):
    req = urllib.request.Request(
        url + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST")
    return urllib.request.urlopen(req, timeout=timeout)


def test_post_api_backtest_returns_200(server):
    """核心门禁：POST /api/backtest 返回 HTTP 200 且含回测核心字段。"""
    resp = _post(server, "/api/backtest", {
        "code": "sh600519", "start": "2018-01-01", "end": "2018-03-01",
        "type": "ma_cross", "params": {"short": 5, "long": 20},
        "cash": 100000.0, "fee": 0.0003, "slippage": 0.001,
        "engine_version": "next_open",
    })
    assert resp.status == 200, f"期望 200，实际 {resp.status}"
    body = json.loads(resp.read().decode("utf-8"))
    for field in ("engine_version", "execution_timing", "metrics", "nav", "trades"):
        assert field in body, f"响应缺字段: {field}"


def test_post_api_backtest_missing_code_returns_400(server):
    """缺 code 参数时必须 400（前端契约：错误可识别，不是 500 裸崩）。"""
    with pytest.raises(urllib.error.HTTPError) as exc:
        _post(server, "/api/backtest", {"type": "ma_cross"})
    assert exc.value.code == 400


def test_get_index_returns_200(server):
    """GET / 首页能 200（静态文件服务正常）。"""
    resp = urllib.request.urlopen(server + "/", timeout=10)
    assert resp.status == 200



