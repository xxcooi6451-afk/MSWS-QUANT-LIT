"""题材×连板个股交叉评分单元测试。"""
from quant.pool.theme_lianban_score import score_row
from quant.pool.theme_lanes import LANE_CONFIRMED


def test_score_row_priority_confirmed_high_board():
    row = score_row({
        "lane": LANE_CONFIRMED,
        "lbts": 4,
        "fund_in": False,
        "fund_out": False,
        "reclaim": False,
        "turnover_pct": 8.0,
    })
    assert row["grade"] == "A"
    assert row["bucket"] == "priority"
    assert row["score"] >= 3.0


def test_score_row_fund_out_penalty():
    row = score_row({
        "lane": LANE_CONFIRMED,
        "lbts": 3,
        "fund_out": True,
        "reclaim": False,
        "turnover_pct": 5.0,
    })
    assert row["bucket"] == "fund_penalty"
    assert row["grade"] == "D"
    assert row["score"] < 2.0


def test_score_row_hot_turnover():
    row = score_row({
        "lane": "",
        "lbts": 1,
        "turnover_pct": 25.0,
        "fund_out": False,
        "reclaim": False,
    })
    assert row["bucket"] == "hot_turnover"
    assert any(f["id"] == "hot_turnover" for f in row["factors"])
