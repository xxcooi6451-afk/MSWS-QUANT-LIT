"""Focused regression tests for theme index and member-score calculations."""

from __future__ import annotations

import json

from quant.analysis import theme_index_panel as panel


def test_industry_pct_index_compounds_and_carries_missing_days(
    tmp_path, monkeypatch
):
    snapshots = {
        "industry_20260102.json": {
            "trade_date": "2026-01-02",
            "items": [{"name": "半导体", "pct": 10}],
        },
        "industry_20260104.json": {
            "items": [{"name": "半导体", "pct": -5}],
        },
    }
    for name, payload in snapshots.items():
        (tmp_path / name).write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
    monkeypatch.setattr(panel, "_industry_roots", lambda: [tmp_path])

    result = panel.industry_pct_index(
        "半导体", ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"]
    )

    assert result == [None, 100.0, 110.0, 104.5]


def test_fractal_score_uses_recent_tops_bottoms_range_and_trend():
    bars = [
        {"high": high, "low": low, "close": close}
        for high, low, close in zip(
            [5, 6, 7, 10, 7, 6, 5, 6, 7],
            [4, 3, 2, 3, 4, 3, 4, 5, 6],
            [5, 4, 3, 4, 5, 6, 7, 8, 9],
            strict=True,
        )
    ]

    assert panel.fractal_score(bars) == 91.6


def test_theme_panel_scores_members_with_proxy_when_tdx_is_disabled(monkeypatch):
    monkeypatch.setattr(panel, "_tdx_enabled", lambda: False)
    monkeypatch.setattr(panel, "industry_pct_index", lambda _label, _dates: [None])
    board = {
        "items": [
            {
                "name": "半导体",
                "stocks": [
                    {"code": "600001", "name": "甲", "lbts": 2, "amount_wan": 5000},
                    {"code": "600002", "name": "乙", "lbts": 0, "amount_wan": 0},
                ],
            }
        ]
    }

    result = panel.build_theme_panel(
        "半导体", dates=["2026-01-02"], board=board, zs_map={}
    )

    assert result["member_n"] == 2
    assert result["theme_stock_score"] == 62.0
    assert result["top_stocks"] == [
        {"code": "600001", "name": "甲", "fractal_score": 84.0},
    ]
