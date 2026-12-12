"""题材窗口每日资金序列单测。"""

from __future__ import annotations

from deploy.theme_radar import (
    _attach_fund_hist_to_themes,
    _fund_window_gap_note,
    _match_fund_snap,
    _merge_fund_by_date,
    _prefer_ladder_asof_with_fund,
    _resolve_fund_day,
)


def test_resolve_fund_day_exact_and_soft():
    fund = {
        "2026-11-17": {
            "白酒": {"net_inflow": 1e8, "super_inflow": 1e7, "big_inflow": 2e7}
        },
        "2026-11-14": {"白酒": {"net_inflow": 2e8, "super_inflow": 0, "big_inflow": 0}},
    }
    by, snap, exact = _resolve_fund_day(
        "2026-11-17", fund, soft_days=3, carry_prior=False
    )
    assert exact and snap == "2026-11-17" and by is not None
    by2, snap2, exact2 = _resolve_fund_day(
        "2026-11-16", fund, soft_days=3, carry_prior=False
    )
    assert not exact2 and snap2 == "2026-11-14" and by2 is not None
    by3, snap3, exact3 = _resolve_fund_day(
        "2026-11-01", fund, soft_days=3, carry_prior=False
    )
    assert by3 is None and snap3 is None and not exact3
    # 结转：远早于快照窗仍有数
    by4, snap4, exact4 = _resolve_fund_day(
        "2026-11-01", fund, soft_days=3, carry_prior=True
    )
    assert not exact4 and snap4 == "2026-11-14" and by4 is not None
    # 前瞻：asof 后 2 日已有快照
    fund2 = {"2026-11-19": {"白酒": {"net_inflow": 3e8}}}
    by5, snap5, exact5 = _resolve_fund_day(
        "2026-11-17", fund2, soft_days=3, carry_prior=False, allow_forward=True
    )
    assert not exact5 and snap5 == "2026-11-19"


def test_attach_fund_hist_aligns_dates():
    themes = [{"label": "白酒", "max_streak": 2}]
    dates = ["2026-11-14", "2026-11-15", "2026-11-17"]
    fund = {
        "2026-11-14": {
            "白酒": {
                "net_inflow": 1e8,
                "super_inflow": 3e7,
                "big_inflow": 2e7,
                "mid_inflow": 1e7,
                "small_inflow": -4e7,
            },
        },
        "2026-11-17": {
            "白酒概念": {
                "net_inflow": -5e7,
                "super_inflow": -1e7,
                "big_inflow": -2e7,
                "mid_inflow": -5e6,
                "small_inflow": 1.5e7,
            },
        },
    }
    out, meta = _attach_fund_hist_to_themes(
        themes, dates=dates, fund_by_date=fund, soft_days=3, carry_prior=False
    )
    row = out[0]
    assert len(row["net_inflow_hist"]) == 3
    assert row["net_inflow_hist"][0] == 1e8
    # 11-15 软填充到 11-14
    assert row["net_inflow_hist"][1] == 1e8
    assert row["fund_exact_hist"][1] is False
    assert row["net_inflow_hist"][2] == -5e7
    assert row["super_inflow_hist"][0] == 3e7
    assert row["big_inflow_hist"][0] == 2e7
    assert row["mid_inflow_hist"][0] == 1e7
    assert row["small_inflow_hist"][0] == -4e7
    assert row["mid_inflow_hist"][2] == -5e6
    assert row["small_inflow_hist"][2] == 1.5e7
    assert row["sum_super_inflow"] is not None
    assert row["sum_mid_inflow"] is not None
    assert row["fund_hit_days"] >= 2
    assert meta["window_exact_n"] == 2
    assert meta["window_soft_n"] == 1


def test_fund_window_gap_note_detects_断档():
    dates = ["2026-10-19", "2026-11-17"]
    fund = {"2026-10-08": {"A": {}}, "2026-11-19": {"A": {}}}
    gap = _fund_window_gap_note(dates, fund)
    assert gap["gap"] is True
    assert gap["nearest_before"] == "2026-10-08"
    assert gap["nearest_after"] == "2026-11-19"
    assert "不可回补" in gap["note"]


def test_fund_window_gap_note_hole_with_edge_exact():
    dates = [f"2026-11-{d:02d}" for d in range(1, 18)]  # 17 calendar stubs as stand-ins
    fund = {"2026-11-01": {"A": {}}, "2026-11-17": {"A": {}}}
    gap = _fund_window_gap_note(dates, fund)
    assert gap["gap"] is False
    assert gap["hole"] is True
    assert gap["window_miss_n"] >= 5
    assert "不可回补" in gap["note"]


def test_prefer_asof_keeps_explicit_date():
    assert _prefer_ladder_asof_with_fund("2026-11-17") == "20261117"


def test_merge_fund_by_date_industry_overlays_concept():
    concept = {
        "2026-11-24": {
            "绿色电力": {"name": "绿色电力", "net_inflow": 1.0},
            "化学制药": {"name": "化学制药", "net_inflow": 2.0},
        }
    }
    industry = {
        "2026-11-24": {
            "化学制药": {"name": "化学制药", "net_inflow": 9.0, "super_inflow": 3.0},
            "一般零售": {"name": "一般零售", "net_inflow": 4.0},
        }
    }
    merged = _merge_fund_by_date(concept, industry)
    day = merged["2026-11-24"]
    assert day["化学制药"]["net_inflow"] == 9.0
    assert day["化学制药"]["super_inflow"] == 3.0
    assert day["绿色电力"]["net_inflow"] == 1.0
    assert day["一般零售"]["net_inflow"] == 4.0


def test_attach_fund_hist_matches_industry_hybk_label():
    themes = [{"label": "化学制药", "max_streak": 1}]
    dates = ["2026-11-24", "2026-11-25"]
    fund = {
        "2026-11-24": {
            "化学制药": {
                "net_inflow": 1e8,
                "super_inflow": 4e7,
                "big_inflow": 3e7,
                "mid_inflow": 2e7,
                "small_inflow": 1e7,
            }
        },
        "2026-11-25": {
            "化学制药": {
                "net_inflow": -2e8,
                "super_inflow": -5e7,
                "big_inflow": -4e7,
                "mid_inflow": -3e7,
                "small_inflow": -1e7,
            }
        },
    }
    out, meta = _attach_fund_hist_to_themes(
        themes, dates=dates, fund_by_date=fund, soft_days=3, carry_prior=False
    )
    assert out[0]["net_inflow_hist"] == [1e8, -2e8]
    assert out[0]["super_inflow_hist"][0] == 4e7
    assert meta["theme_with_fund_n"] == 1


def test_match_fund_snap_海峡西岸_via_福建自贸区():
    fund = {"福建自贸区": {"net_inflow": 1e8, "super_inflow": 1e7, "big_inflow": 2e7}}
    snap = _match_fund_snap("海峡西岸", fund)
    assert snap is not None
    assert snap["net_inflow"] == 1e8


def test_match_fund_snap_near_fills_new_board_gap():
    from deploy.theme_radar import _match_fund_snap_near

    fund = {
        "2026-11-12": {"白酒": {"net_inflow": 1.0}},
        "2026-11-13": {
            "福建自贸区": {
                "net_inflow": -1e8,
                "super_inflow": -5e7,
                "big_inflow": -2e7,
                "mid_inflow": 1e7,
                "small_inflow": 6e7,
            }
        },
    }
    # 当日有表但无该新板 → 前瞻软填到上市首日
    snap, ymd, exact = _match_fund_snap_near(
        "海峡西岸", "2026-11-12", fund, soft_days=5, allow_forward=True
    )
    assert exact is False
    assert ymd == "2026-11-13"
    assert snap is not None
    assert snap["mid_inflow"] == 1e7


def test_build_daily_fund_top_lists_ranks_by_net_each_day():
    from deploy.theme_radar import build_daily_fund_top_lists

    fund = {
        "2026-11-18": {
            "A板": {
                "name": "A板",
                "code": "BK1",
                "net_inflow": 3e8,
                "super_inflow": 1e8,
                "big_inflow": 1e8,
                "mid_inflow": 0,
                "small_inflow": 1e8,
            },
            "B板": {
                "name": "B板",
                "code": "BK2",
                "net_inflow": 5e8,
                "super_inflow": 2e8,
                "big_inflow": 1e8,
                "mid_inflow": 1e8,
                "small_inflow": 1e8,
            },
            "C板": {
                "name": "C板",
                "code": "BK3",
                "net_inflow": 1e8,
                "super_inflow": 0,
                "big_inflow": 0,
                "mid_inflow": 0,
                "small_inflow": 1e8,
            },
        },
        "2026-11-19": {
            "A板": {
                "name": "A板",
                "code": "BK1",
                "net_inflow": 9e8,
                "super_inflow": 4e8,
                "big_inflow": 2e8,
                "mid_inflow": 1e8,
                "small_inflow": 2e8,
            },
            "B板": {
                "name": "B板",
                "code": "BK2",
                "net_inflow": 2e8,
                "super_inflow": 1e8,
                "big_inflow": 0,
                "mid_inflow": 0,
                "small_inflow": 1e8,
            },
            "C板": {
                "name": "C板",
                "code": "BK3",
                "net_inflow": 4e8,
                "super_inflow": 1e8,
                "big_inflow": 1e8,
                "mid_inflow": 1e8,
                "small_inflow": 1e8,
            },
        },
    }
    days = build_daily_fund_top_lists(
        ["2026-11-18", "2026-11-19"], top_n=30, fund_by_date=fund
    )
    assert len(days) == 2
    assert [x["name"] for x in days[0]["items"][:3]] == ["B板", "A板", "C板"]
    assert [x["name"] for x in days[1]["items"][:3]] == ["A板", "C板", "B板"]
    assert days[0]["items"][0]["rank"] == 1
    assert days[1]["exact"] is True
