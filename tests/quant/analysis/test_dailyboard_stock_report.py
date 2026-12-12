"""批研深报：200日资金 / 筹码峰 / 题材共振（合成数据，不依赖 StockDB）。"""
from __future__ import annotations

from quant.analysis.dailyboard_stock_report import (
    INTENT_FLAG,
    attach_deep_reports,
    build_dailyboard_stock_report,
    digest_deep_report,
)


def _bars(n: int = 80) -> list[dict]:
    bars = []
    price = 10.0
    for i in range(n):
        d = f"2025-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}"
        o, c = price, price + (0.05 if i % 3 else -0.02)
        vol = 2500 + i * 10
        bars.append({
            "date": d,
            "open": o,
            "high": max(o, c) + 0.03,
            "low": min(o, c) - 0.03,
            "close": c,
            "volume": vol,
            "amount": vol * c,
            "turnover": 2.0 + (i % 7) * 0.3,
            "float_mv": 2e10,
        })
        price = c
    return bars


def _funds(bars: list[dict]) -> list[dict]:
    rows = []
    for i, b in enumerate(bars):
        main = 2e7 if i % 4 else -1.5e7
        rows.append({
            "trade_date": b["date"],
            "super_inflow": main * 0.6,
            "big_inflow": main * 0.4,
            "mid_inflow": -main * 0.25,
            "small_inflow": -main * 0.15,
            "change_pct": 0.8 if main > 0 else -0.6,
            "amount": b["amount"],
        })
    return rows


def test_build_report_three_blocks():
    bars = _bars(90)
    out = build_dailyboard_stock_report(
        "600519",
        theme_ctx={
            "theme_name": "测试题材",
            "theme_fund_flow": 1.2,
        },
        day_bars=bars,
        fund_rows=_funds(bars),
    )
    assert out["ok"] is True
    assert out["intent_flag"] == INTENT_FLAG
    assert out["capital_200d"]["status"] == "ok"
    assert out["chip_peaks"]["status"] == "ok"
    assert out["chip_peaks"]["source"] == "cyq_v1"
    assert out["theme_resonance"]["resonance"] in (
        "aligned_in", "aligned_out",
        "conflict_stock_out_theme_in", "conflict_stock_in_theme_out",
        "neutral", "theme_only", "stock_only", "unknown",
    )
    assert out["summary"]
    dig = digest_deep_report(out)
    assert dig["ok"] is True
    assert dig["intent_flag"] == INTENT_FLAG


def test_theme_conflict_resonance():
    bars = _bars(60)
    funds = _funds(bars)
    # 末日个股流出
    funds[-1]["super_inflow"] = -5e7
    funds[-1]["big_inflow"] = -2e7
    funds[-1]["change_pct"] = 1.0
    out = build_dailyboard_stock_report(
        "300750",
        theme_ctx={"theme_name": "热题材", "theme_fund_flow": 2.0},
        day_bars=bars,
        fund_rows=funds,
    )
    assert out["theme_resonance"]["resonance"] == "conflict_stock_out_theme_in"


def test_attach_deep_reports_on_board():
    bars = _bars(70)
    board = {
        "ok": True,
        "items": [
            {
                "symbol": "600519",
                "theme_ctx": {"theme_name": "白酒", "theme_fund_flow": 0.5},
            }
        ],
    }
    # inject via monkeypatch-free path: prebuild then attach with empty load
    # attach calls StockDB; instead set deep_report manually and ensure skip
    board["items"][0]["deep_report"] = build_dailyboard_stock_report(
        "600519",
        theme_ctx=board["items"][0]["theme_ctx"],
        day_bars=bars,
        fund_rows=_funds(bars),
    )
    out = attach_deep_reports(board)
    assert out["deep_report_attached"] is True
    assert out["items"][0]["deep_report"]["ok"] is True
    assert out["items"][0]["deep_digest"]["ok"] is True
    assert out["items"][0]["deep_digest"]["intent_flag"] == INTENT_FLAG
