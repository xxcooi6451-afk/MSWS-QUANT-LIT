"""个股行为分析独立模块契约。"""
from __future__ import annotations

from quant.services.stock_analysis import VERSION, build_stock_analysis


def _bar(i: int, o: float, h: float, low: float, c: float, vol: float) -> dict:
    return {
        "date": f"2026-01-{(i % 28) + 1:02d}",
        "datetime": f"2026-01-{(i % 28) + 1:02d} 10:00",
        "open": o,
        "high": h,
        "low": low,
        "close": c,
        "volume": vol,
        "amount": vol * c,
        "turnover": 2.0,
    }


def _trend_up(n: int = 24) -> list[dict]:
    bars = []
    price = 10.0
    for i in range(n):
        if i % 3 == 2:
            o, c = price, price - 0.05
            vol = 800.0
        else:
            o, c = price, price + 0.12
            vol = 2000.0
        bars.append(_bar(i, o, max(o, c) + 0.02, min(o, c) - 0.02, c, vol))
        price = c
    return bars


def test_build_stock_analysis_invalid_code():
    out = build_stock_analysis("12")
    assert out["ok"] is False
    assert "code" in (out.get("error") or "")


def test_build_stock_analysis_injected_bars(monkeypatch):
    monkeypatch.setattr(
        "quant.services.stock_dossier._load_theme_base",
        lambda code: {
            "ok": True,
            "code": code,
            "name": "测试股",
            "market": "sh",
            "tdx_concepts": [{"kind": "GN", "name": "测试题材"}],
            "zt_history": [{"date": "2026-01-10", "lbts": 1}],
            "on_ladder": None,
        },
    )
    monkeypatch.setattr(
        "quant.services.stock_dossier.load_main_force_theme_context",
        lambda code, app=None: {
            "code": code,
            "theme_heat": 55,
            "theme_summary": "测试题材",
            "theme_fund_flow": None,
            "board_rank_pct": 0.42,
            "zt_history": [{"date": "2026-01-10", "lbts": 1}],
            "on_ladder": None,
            "board_rank_meta": {"source": "test"},
        },
    )

    day = _trend_up(30)
    for b in day:
        b.pop("datetime", None)
    bars = {
        "1d": day,
        "60m": _trend_up(24),
        "30m": _trend_up(32),
        "15m": _trend_up(40),
        "5m": _trend_up(48),
    }
    out = build_stock_analysis(
        "600519",
        bars_by_tf=bars,
        fund_rows=[],
        include_micro=False,
    )
    assert out["version"] == VERSION
    assert out["intent_flag"] == "NOT_REAL_INTENT"
    assert out["profile"]["code"] == "600519"
    assert out["profile"]["name"] == "测试股"
    assert out["primary_behavior"] in (
        "加仓", "洗盘", "抢筹", "拉升", "出货", "观望",
    )
    assert "layers" in out
    assert "trajectory" in out
    assert out["layers"].get("microstructure", {}).get("status") == "skipped"
    assert out["layers"].get("context", {}).get("board_rank_pct") == 0.42
    assert out.get("rule_version")
    assert out.get("disclaimer")


def test_board_rank_pct_from_hy_peers(monkeypatch):
    from quant.services import stock_dossier as sd

    members = [
        {"code": "600001"},
        {"code": "600002"},
        {"code": "600003"},
        {"code": "600519"},
    ]
    pct_map = {"600001": -1.0, "600002": 0.5, "600003": 2.0, "600519": 1.0}

    class _Store:
        def members_of(self, _cid):
            return members

        def close(self):
            return None

    monkeypatch.setattr("deploy.theme_radar._open_store", lambda: _Store())
    monkeypatch.setattr(
        "quant.data.providers.stockdb_local.preflight",
        lambda **kwargs: {"ok": True},
    )
    monkeypatch.setattr(
        "quant.data.providers.stockdb_local.connect_rd",
        lambda **kwargs: object(),
    )

    def _fake_native(code, **kwargs):
        p = pct_map.get(code)
        if p is None:
            return []
        return [{"date": "2026-12-04", "pct_chg": p, "close": 10.0, "pre_close": 10.0}]

    monkeypatch.setattr(
        "quant.data.providers.stockdb_local.read_day_bars_native",
        _fake_native,
    )

    rank, meta = sd._board_rank_pct_from_hy(
        "600519",
        [{"kind": "HY", "concept_id": "HY:T1", "name": "测试行业", "member_count": 4}],
    )
    # 涨跌 -1 / 0.5 / 1.0 / 2.0 → 600519 第 3 弱（0-index 2）→ 2/3
    assert rank == round(2 / 3, 4)
    assert meta["source"] == "hy_peers_pct_chg"
    assert meta["peer_n"] == 4


def test_http_path_accepts_analysis():
    from deploy.http_stock_routes import _parse_stock_path

    assert _parse_stock_path("/api/stocks/600519/analysis") == ("600519", "analysis")
    assert _parse_stock_path("/api/stocks/600519/research") == ("600519", "research")
    assert _parse_stock_path("/api/stocks/600519/unknown") is None


def test_ui_copy_has_no_trade_advice():
    """验收门禁：个股分析 UI 无买入/加仓建议文案，且展示 NOT_REAL_INTENT。"""
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    js = (root / "deploy" / "frontend" / "js" / "stock_analysis.js").read_text(
        encoding="utf-8"
    )
    html = (root / "deploy" / "frontend" / "views" / "app.html").read_text(
        encoding="utf-8"
    )
    banned = ("建议买入", "建议加仓", "买入建议", "加仓建议", "立即买入")
    for phrase in banned:
        assert phrase not in js
        assert phrase not in html
    assert "NOT_REAL_INTENT" in js
    assert "NOT_REAL_INTENT" in html
    assert "推断≠买卖建议" in js or "不等于买入" in html
