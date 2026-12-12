"""报告导出 HTML 接线契约（spec: 2026-09-18-report-html-export-design.md）。

分两层：库级 generate_backtest_html（纯函数）+ API fmt=html 接线。
零网络：库级用内存 run dict；API 级沿用 test_app_api_contract 的起服模式。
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


def _run(**kw):
    base = {
        "id": "r1", "symbol": "sh600519", "strategy": "双均线",
        "start": "2018-01-01", "end": "2018-12-31",
        "engine_version": "v1", "created": "2026-09-18 10:00:00",
        "metrics": {"total_return": -31.07, "benchmark_return": 2.0,
                    "max_drawdown": -35.5, "sharpe": 0.42},
        "nav": [{"date": "2018-01-02", "value": 100000.0},
                {"date": "2018-12-28", "value": 68930.0}],
        "trades": [{"date": "2018-05-28", "side": "buy",
                    "price": 433.6, "shares": 200, "fee": 26.02}],
    }
    base.update(kw)
    return base


# ── 库级：generate_backtest_html 纯函数 ─────────────────────

def test_generate_backtest_html_skeleton():
    from quant.backtest.report import generate_backtest_html
    html = generate_backtest_html(_run())
    assert "<html" in html and "</html>" in html
    assert "sh600519" in html        # 标的进入元信息
    assert "-31" in html             # 总收益进入汇总卡（-31.07% 格式化）


def test_generate_backtest_html_escapes_user_input():
    from quant.backtest.report import generate_backtest_html
    html = generate_backtest_html(_run(symbol="<script>alert(1)</script>"))
    assert "<script>alert" not in html  # XSS 必须被转义


def test_generate_backtest_html_tolerates_empty_run():
    from quant.backtest.report import generate_backtest_html
    html = generate_backtest_html({})
    assert "<html" in html            # 缺字段容错，不抛异常


def test_generate_backtest_html_includes_referee_section():
    from quant.backtest.report import generate_backtest_html

    html = generate_backtest_html(_run(
        ump_enabled=True,
        ump_rejected=[{"date": "2018-05-29", "security_id": "sh600519",
                       "plugin": "ump_main", "reason": "edge:vol_20"}],
        ump_impact={"with": {"total_return": 12.0, "sharpe": 1.1,
                             "max_drawdown": 8.0},
                    "without": {"total_return": 4.0, "sharpe": 0.6,
                                "max_drawdown": 12.0},
                    "blocked": 1},
        ump_model={"registered": True, "path": "data/ump/demo-ump.json",
                   "name": "demo-ump", "kind": "main", "mode": "any",
                   "proven": True, "train_size": 280, "test_size": 120,
                   "pnl_delta": 9000.0, "block_precision": 1.0,
                   "digest": "5eb74889d15fd27c9d6254c8bcda81"},
    ))

    assert "裁判（UMP）" in html
    assert "已启用，拦截 1 笔买入信号" in html
    assert "4.00" in html and "12.00" in html and "+8.00" in html
    assert "edge:vol_20" in html
    assert "模型：demo-ump（main·any） · 已认证" in html
    assert "训练 280 / 测试 120" in html


def test_generate_backtest_html_escapes_referee_reason():
    from quant.backtest.report import generate_backtest_html

    html = generate_backtest_html(_run(
        ump_enabled=True,
        ump_rejected=[{"date": "2018-05-29", "security_id": "sh600519",
                       "reason": "<script>alert(2)</script>"}],
    ))

    assert "<script>alert" not in html


# ── API 级：GET /api/backtest/report?fmt= ──────────────────

def _load_app_server():
    spec = importlib.util.spec_from_file_location(
        "app_server_report_html", str(ROOT / "deploy" / "app_server.py"))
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
    (runs / "r1.json").write_text(json.dumps(_run()), encoding="utf-8")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_api_default_fmt_stays_markdown(server):
    with urlopen(server + "/api/backtest/report?id=r1") as resp:
        assert resp.status == 200
        assert "text/markdown" in resp.headers.get("Content-Type", "")
        body = resp.read().decode("utf-8")
    assert "# 回测报告" in body          # 现有行为零变化


def test_api_fmt_html_attachment(server):
    with urlopen(server + "/api/backtest/report?id=r1&fmt=html") as resp:
        assert resp.status == 200
        assert "text/html" in resp.headers.get("Content-Type", "")
        disp = resp.headers.get("Content-Disposition", "")
        assert "attachment" in disp and "r1.html" in disp
        body = resp.read().decode("utf-8")
    assert "<html" in body and "sh600519" in body


def test_api_rejects_unknown_fmt(server):
    with pytest.raises(HTTPError) as ei:
        urlopen(server + "/api/backtest/report?id=r1&fmt=pdf")
    assert ei.value.code == 400


def test_api_fmt_html_unknown_run_404(server):
    with pytest.raises(HTTPError) as ei:
        urlopen(server + "/api/backtest/report?id=nope&fmt=html")
    assert ei.value.code == 404

