"""资金字段挂载到持续度（不依赖外网）。"""

from __future__ import annotations

import deploy.theme_radar as tr


def test_extract_fund_fields_large_force():
    snap = {
        "net_inflow": 1e8,
        "super_inflow": 6e7,
        "big_inflow": 3e7,
        "mid_inflow": -1e7,
        "small_inflow": -2e7,
        "inflow_ratio": 5.0,
        "super_ratio": 3.0,
        "big_ratio": 1.5,
    }
    f = tr._extract_fund_fields(snap)
    assert f["net_inflow"] == 1e8
    assert abs(f["large_force_inflow"] - 9e7) < 1e-6


def test_attach_fund_stale_does_not_override_streak_order():
    themes = [
        {
            "label": "长连续",
            "max_streak": 5,
            "days_in_top": 6,
            "mean_turnover": 1.0,
            "streak": 0,
            "active": False,
            "rank": None,
        },
        {
            "label": "短连续高资金",
            "max_streak": 2,
            "days_in_top": 2,
            "mean_turnover": 1.0,
            "streak": 2,
            "active": True,
            "rank": 1,
        },
    ]
    fund_by_name = {
        "短连续高资金": {"net_inflow": 9e9, "super_inflow": 5e9, "big_inflow": 4e9},
        "长连续": {"net_inflow": -1e9, "super_inflow": -5e8, "big_inflow": -5e8},
    }
    # 过期：不参与排序 → 长连续仍第一
    out, meta = tr._attach_fund_to_persistence(
        themes,
        fund_by_name=fund_by_name,
        fund_date="2026-10-01",
        trade_date="2026-11-17",
    )
    assert meta["fund_stale"] is True
    assert out[0]["label"] == "长连续"
    assert out[1]["fund_hit"] is True

    # 新鲜：资金可打散同分，但不压过更长连续
    out2, meta2 = tr._attach_fund_to_persistence(
        themes,
        fund_by_name=fund_by_name,
        fund_date="2026-11-17",
        trade_date="2026-11-17",
    )
    assert meta2["fund_fresh"] is True
    assert out2[0]["label"] == "长连续"
