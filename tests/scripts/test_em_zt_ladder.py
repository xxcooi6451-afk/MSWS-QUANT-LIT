"""东财涨停池 → 天梯映射单测（不联网）。"""
from __future__ import annotations

from scripts.em_zt_ladder import pool_to_rows


def test_pool_to_rows_maps_core_fields():
    pool = [{
        "c": "2",
        "n": "测试股",
        "p": 10500,  # 10.5
        "zdp": 10.01,
        "lbc": 2,
        "fbt": 93000,
        "lbt": 140000,
        "zbc": 1,
        "fund": 5e7,
        "amount": 2e8,
        "hs": 8.5,
        "hybk": "雅江水电",
    }]
    ladder, reasons = pool_to_rows(pool, "20261119")
    assert len(ladder) == 1
    row = ladder[0]
    assert row["code"] == "000002"
    assert row["lbts"] == 2
    assert row["close"] == 10.5
    assert row["theme"] == "雅江水电"
    assert row["source"] == "em_zt_pool"
    assert row["first_zt_time"] == "09:30:00"
    assert reasons[0]["theme"] == "雅江水电"
