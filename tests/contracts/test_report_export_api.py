"""P3-4 契约：GET /api/backtest/report 返回 Markdown 附件。

fixture 模式对齐 tests/contracts/test_app_api_contract.py：
importlib 加载 app_server + monkeypatch RUNS_D + 真起 HTTP 服务。
"""
import importlib.util
import json
import os
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_app_server():
    spec = importlib.util.spec_from_file_location(
        "app_server_report", str(ROOT / "deploy" / "app_server.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _disable_auth():
    os.environ["VIBE_AUTH_DISABLED"] = "1"
    yield
    os.environ.pop("VIBE_AUTH_DISABLED", None)


@pytest.fixture
def server(tmp_path, monkeypatch):
    app = _load_app_server()
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setattr(app, "RUNS_D", str(runs))
    (runs / "r1.json").write_text(json.dumps({
        "id": "r1", "symbol": "sh600519", "strategy": "双均线",
        "start": "2018-01-01", "end": "2018-12-31",
        "metrics": {"total_return": -31.07},
        "nav": [
            {"date": "2018-01-02", "value": 100000.0},
            {"date": "2018-01-03", "value": 101000.0},
        ],
        "trades": [{"date": "2018-05-28", "side": "buy",
                    "price": 433.6, "shares": 200, "fee": 26.02}],
    }), encoding="utf-8")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_report_markdown_attachment(server):
    with urlopen(server + "/api/backtest/report?id=r1") as resp:
        assert resp.status == 200
        ctype = resp.headers.get("Content-Type", "")
        assert "text/markdown" in ctype
        disp = resp.headers.get("Content-Disposition", "")
        assert "attachment" in disp and "r1" in disp
        body = resp.read().decode("utf-8")
    assert "回测报告" in body and "sh600519" in body
    assert "## 净值" in body and "## 交易" in body


def test_report_unknown_run_404(server):
    with pytest.raises(HTTPError) as ei:
        urlopen(server + "/api/backtest/report?id=nope")
    assert ei.value.code == 404


def test_report_rejects_path_traversal(server):
    with pytest.raises(HTTPError) as ei:
        urlopen(server + "/api/backtest/report?id=..%2Fsecret")
    assert ei.value.code in (400, 404)


def _write_attr_run(tmp_runs):
    tmp_runs.joinpath("ra.json").write_text(json.dumps({
        "id": "ra",
        "sector_weights": {
            "portfolio": {"2026-01-05": {"BK1": 0.6, "BK2": 0.4}},
            "benchmark": {"2026-01-05": {"BK1": 0.5, "BK2": 0.5}},
            "sector_returns_portfolio": {"2026-01-05": {"BK1": 0.02, "BK2": -0.01}},
            "sector_returns_benchmark": {"2026-01-05": {"BK1": 0.01, "BK2": 0.0}},
        },
    }), encoding="utf-8")


def test_attribution_falls_back_without_sector_weights(server):
    with urlopen(server + "/api/backtest/attribution?id=r1") as resp:
        assert resp.status == 200
        body = json.loads(resp.read().decode("utf-8"))
    attribution = body.get("attribution", {})
    assert set(attribution.get("cumulative", {})) >= {
        "allocation", "selection", "interaction", "active"
    }


def test_attribution_computed(server, tmp_path):
    _write_attr_run(tmp_path / "runs")
    with urlopen(server + "/api/backtest/attribution?id=ra") as resp:
        assert resp.status == 200
        body = json.loads(resp.read().decode("utf-8"))
    cum = body.get("attribution", {}).get("cumulative", {})
    assert set(cum) >= {"allocation", "selection", "interaction", "active"}
