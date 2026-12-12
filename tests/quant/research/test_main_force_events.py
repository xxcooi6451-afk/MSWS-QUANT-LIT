"""全年事件研究：合成日K，不依赖 StockDB。"""
from __future__ import annotations

from quant.analysis.main_force_behavior import INTENT_FLAG
from quant.research.main_force_events import (
    analyze_day_snapshot,
    build_weekly_report,
    detect_events,
    forward_returns,
    walk_symbol_events,
)


def _bars(n: int = 80, *, start_price: float = 10.0) -> list[dict]:
    bars = []
    price = start_price
    for i in range(n):
        # 跳过周末感：用连续日期字符串即可
        d = f"2025-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}"
        o = price
        c = price + (0.08 if i % 4 else -0.03)
        vol = 2000 + (i % 7) * 300
        bars.append({
            "date": d,
            "open": o,
            "high": max(o, c) + 0.05,
            "low": min(o, c) - 0.05,
            "close": c,
            "volume": vol,
            "amount": vol * c,
            "turnover": 2.5 + (i % 5) * 0.4,
            "float_mv": 2.5e10,
        })
        price = c
    return bars


def _funds(bars: list[dict]) -> list[dict]:
    rows = []
    for i, b in enumerate(bars[-20:]):
        main = 3e7 if i % 3 else -2e7
        rows.append({
            "trade_date": b["date"],
            "super_inflow": main * 0.6,
            "big_inflow": main * 0.4,
            "mid_inflow": -main * 0.3,
            "small_inflow": -main * 0.2,
            "change_pct": 0.5,
            "amount": b["amount"],
        })
    return rows


def test_forward_returns_basic():
    closes = [10.0, 10.5, 11.0, 10.0, 12.0]
    r = forward_returns(closes, 0, horizons=(1, 2))
    assert r["r_1"] == 0.05
    assert abs((r["r_2"] or 0) - 0.1) < 1e-9


def test_analyze_day_snapshot_three_tracks():
    bars = _bars(50)
    out = analyze_day_snapshot(bars, fund_rows=_funds(bars))
    assert out["status"] == "ok"
    assert out["intent_flag"] == INTENT_FLAG
    assert set(out["tracks"]) == {"track_pv", "track_fund", "track_full"}
    assert out["chip_model"]["source"] == "cyq_v1" or out["chip_model"]["status"] in (
        "ok", "empty",
    )


def test_walk_symbol_events_emits_events_and_coverage():
    bars = _bars(90)
    # 人为制造价涨资出日
    funds = _funds(bars)
    for fr in funds[-3:]:
        fr["super_inflow"] = -8e7
        fr["big_inflow"] = -4e7
        fr["mid_inflow"] = 2e7
        fr["small_inflow"] = 1e7
        fr["change_pct"] = 2.0
    res = walk_symbol_events(
        "600519", bars, funds, lookback_trading_days=40, min_history=40,
    )
    assert res["ok"] is True
    assert res["intent_flag"] == INTENT_FLAG
    assert res["coverage"]["n_eval_days"] > 0
    assert isinstance(res["events"], list)
    # detect_events 至少能在某日打出标签（不强制特定事件）
    snap = res["snapshots"][-1]
    tags = detect_events(snap)
    assert isinstance(tags, list)


def test_weekly_report_fingerprint():
    bars = _bars(90)
    res = walk_symbol_events(
        "600519", bars, _funds(bars), lookback_trading_days=40, min_history=40,
    )
    report = build_weekly_report([res])
    assert report["fingerprint"]["intent_flag"] == INTENT_FLAG
    assert report["fingerprint"]["rule_version"]
    assert "coverage" in report
    assert "event_table" in report
    assert "track_contrast" in report
    assert (report["track_contrast"] or {}).get("agree_all_tracks") is not None


def test_track_contrast_buckets():
    from quant.research.main_force_events import build_track_contrast

    snaps = [
        {"tracks": {"track_pv": "加仓", "track_fund": "加仓", "track_full": "加仓"}, "r_5": 0.01, "r_20": 0.02},
        {"tracks": {"track_pv": "拉升", "track_fund": "出货", "track_full": "出货"}, "r_5": -0.02, "r_20": -0.03},
        {"tracks": {"track_pv": "拉升", "track_fund": "拉升", "track_full": "出货"}, "r_5": -0.01, "r_20": -0.02},
    ]
    tc = build_track_contrast(snaps)
    assert tc["agree_all_tracks"]["n"] == 1
    assert tc["fund_rewrote_pv"]["n"] == 1
    assert tc["chip_rewrote_fund"]["n"] == 1
    assert "加仓" in tc["by_track_full_label"]
