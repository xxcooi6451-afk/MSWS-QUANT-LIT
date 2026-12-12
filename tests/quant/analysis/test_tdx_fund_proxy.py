"""通达信日线资金代理单测。"""
from __future__ import annotations

from quant.analysis.tdx_fund_proxy import (
    SOURCE_TDX_PROXY,
    aggregate_theme_day,
    bar_money_flow,
    calibrate_em_vs_tdx,
    carry_codes_forward,
    fill_theme_fund_hist_with_tdx,
)


def test_bar_money_flow_close_near_high():
    # 收近高 → 正流入
    out = bar_money_flow(
        {"open": 10, "high": 11, "low": 9, "close": 10.8, "amount": 1e8}
    )
    assert out["mf"] is not None and out["mf"] > 0
    assert out["net_proxy"] is not None and out["net_proxy"] > 0
    assert out["force_proxy"] is not None and out["force_proxy"] > 0


def test_bar_money_flow_flat_bar_uses_direction():
    out = bar_money_flow(
        {"open": 10, "high": 10, "low": 10, "close": 10.5, "amount": 2e8},
        prev_close=10.0,
    )
    assert out["mf"] == 1.0
    assert out["net_proxy"] == 2e8


def test_aggregate_theme_day():
    agg = aggregate_theme_day([
        {"net_proxy": 1e8, "force_proxy": 1e8, "amount": 1e8},
        {"net_proxy": -3e7, "force_proxy": 3e7, "amount": 3e7},
        None,
    ])
    assert agg["n_stocks"] == 2
    assert abs(agg["net_proxy"] - 7e7) < 1
    assert agg["source"] == SOURCE_TDX_PROXY


def test_carry_codes_forward():
    dates = ["2026-11-16", "2026-11-17", "2026-11-18"]
    carried = carry_codes_forward({"2026-11-16": ["000001"]}, dates)
    assert carried["2026-11-17"] == ["000001"]
    assert carried["2026-11-18"] == ["000001"]


def test_calibrate_sign_agree():
    cal = calibrate_em_vs_tdx(
        [1.0, -1.0, 2.0], [3.0, -0.5, None], allow_lag1=False
    )
    assert cal["n_overlap"] == 2
    assert cal["sign_agree_rate"] == 1.0


def test_calibrate_skips_soft_when_only_exact():
    cal = calibrate_em_vs_tdx(
        [1.0, -1.0],
        [3.0, -0.5],
        exact_flags=[True, False],
        only_exact=True,
    )
    assert cal["n_overlap"] == 1
    assert cal["sign_agree_rate"] == 1.0


def test_calibrate_allow_lag1_when_exact_day_missing_proxy():
    # 精确日无当日代理，用前一日代理
    cal = calibrate_em_vs_tdx(
        [None, 1.0],
        [-2.0, None],
        exact_flags=[False, True],
        only_exact=True,
        allow_lag1=True,
    )
    assert cal["n_overlap"] == 1
    assert cal["n_lag1"] == 1
    assert cal["sign_agree_rate"] == 0.0  # +1 vs -2


def test_fill_only_missing_cells(monkeypatch):
    dates = ["2026-11-16", "2026-11-17"]
    themes = [{
        "label": "测题材",
        "net_inflow_hist": [1e8, None],
        "large_force_hist": [1e8, None],
        "fund_present_hist": [True, False],
        "fund_exact_hist": [True, False],
        "fund_source_hist": ["em_exact", None],
    }]
    boards = [
        {
            "date": "2026-11-16",
            "items": [{"label": "测题材", "stocks": [{"code": "000001"}]}],
        },
        {
            "date": "2026-11-17",
            "items": [{"label": "测题材", "stocks": [{"code": "000001"}]}],
        },
    ]

    def fake_cache(*_args, **_kwargs):
        return {
            "000001": {
                "2026-11-16": {"net_proxy": 9e9, "force_proxy": 9e9, "amount": 9e9},
                "2026-11-17": {"net_proxy": 5e7, "force_proxy": 5e7, "amount": 5e7},
            }
        }

    monkeypatch.setattr(
        "quant.analysis.tdx_fund_proxy.build_stock_flow_cache", fake_cache
    )
    out, meta = fill_theme_fund_hist_with_tdx(
        themes, dates=dates, daily_boards=boards, only_when_missing=True
    )
    assert out[0]["net_inflow_hist"][0] == 1e8  # 东财精确保留
    assert out[0]["net_inflow_hist"][1] == 5e7  # 空格被代理填
    assert out[0]["fund_source_hist"][1] == SOURCE_TDX_PROXY
    # 禁止 |mf|×额 写入超大+大（假绿）
    assert out[0]["large_force_hist"][1] is None
    assert out[0]["large_force_hist"][0] == 1e8
    assert meta["filled_cells"] == 1
    assert meta.get("calibrate", {}).get("n_overlap") == 1


def test_fill_uses_carried_codes(monkeypatch):
    """未上榜日用前一日成分仍可补洞。"""
    dates = ["2026-11-16", "2026-11-17"]
    themes = [{
        "label": "测题材",
        "net_inflow_hist": [None, None],
        "large_force_hist": [None, None],
        "fund_present_hist": [False, False],
        "fund_exact_hist": [False, False],
        "fund_source_hist": [None, None],
    }]
    boards = [
        {
            "date": "2026-11-16",
            "items": [{"label": "测题材", "stocks": [{"code": "000001"}]}],
        },
        {"date": "2026-11-17", "items": []},
    ]

    def fake_cache(*_args, **_kwargs):
        return {
            "000001": {
                "2026-11-16": {"net_proxy": 1e8, "force_proxy": 1e8, "amount": 1e8},
                "2026-11-17": {"net_proxy": 2e8, "force_proxy": 2e8, "amount": 2e8},
            }
        }

    monkeypatch.setattr(
        "quant.analysis.tdx_fund_proxy.build_stock_flow_cache", fake_cache
    )
    out, meta = fill_theme_fund_hist_with_tdx(
        themes, dates=dates, daily_boards=boards, carry_codes=True
    )
    assert out[0]["net_inflow_hist"][1] == 2e8
    assert meta["filled_cells"] == 2
