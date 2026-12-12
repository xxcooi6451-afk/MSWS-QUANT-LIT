"""连板天梯脚本：纯函数 + 本机缓存烟雾。"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from scripts.tdx_lianban import (
    board_of,
    cache_ladder,
    daily_ladder_from_data,
    group_rows,
    is_stock,
    latdate,
    limit_price,
)


def test_board_and_limit_price():
    assert board_of("sh", "600000", "浦发银行")[0] == "主板"
    assert board_of("sz", "300750", "宁德时代") == ("创业板", Decimal("0.20"))
    assert board_of("sh", "688981", "中芯国际")[0] == "科创板"
    assert board_of("bj", "430047", "某某")[1] == Decimal("0.30")
    assert limit_price(10.0, Decimal("0.10")) == 11.0
    assert latdate(20261117) == "2026-11-17"


def test_is_stock_filters_non_equity():
    assert is_stock("sh", "600519")
    assert not is_stock("sh", "510300")  # ETF
    assert is_stock("sz", "000001")
    assert not is_stock("sz", "159915")


def test_group_rows_promote_rate():
    rows = [
        {"lbts": 2, "name": "A", "code": "1"},
        {"lbts": 1, "name": "B", "code": "2"},
        {"lbts": 1, "name": "C", "code": "3"},
    ]
    groups = group_rows(rows, prev_counts={1: 10}, prev_total=20)
    by_lb = {g["lbts"]: g for g in groups}
    assert by_lb[1]["count"] == 2
    assert by_lb[1]["promote_rate"] == 10.0  # 2/20
    assert by_lb[2]["promote_rate"] == 10.0  # 1/10


def test_daily_ladder_is_point_in_time_and_counts_consecutive_limits():
    def bar(day, prev_close, close):
        return (day, prev_close, close, prev_close, close, 1e8, 1e6)

    bars = [
        bar(20261109, 9.0, 9.0),
        bar(20261110, 9.0, 10.0),
        bar(20261111, 10.0, 11.0),
        bar(20261112, 11.0, 12.1),
        bar(20261113, 12.1, 13.31),
        bar(20261114, 13.31, 14.64),
        bar(20261115, 14.64, 15.0),  # Future non-limit bar must not affect asof.
    ]
    data = {("sh", "600000"): bars}

    rows, groups, asof, prev_day = daily_ladder_from_data(
        data,
        {"600000": "测试股"},
        {"600000": 10000.0},
        20261114,
    )

    assert asof == 20261114
    assert prev_day == 20261113
    assert len(rows) == 1
    assert rows[0]["lbts"] == 4
    assert rows[0]["date"] == "2026-11-14"
    assert rows[0]["streak_chg_pct"] == 46.4
    assert groups[0]["lbts"] == 4
    assert groups[0]["promote_rate"] == 100.0


@pytest.mark.skipif(
    not Path(r"D:\tdx\T0002\cloud_cache\list\func_zdtfx101_1.jsn").is_file(),
    reason="tdx cloud cache not present",
)
def test_cache_ladder_live_smoke():
    stocks, sectors, date = cache_ladder(r"D:\tdx")
    assert date
    assert stocks
    assert all(r["lbts"] >= 1 for r in stocks if r.get("source") == "tdx_cache")
