"""选股因子库 + 声明式注册中心契约测试（宽表输出契约）。

与 zoo 契约一致：compute_library_factor 输出宽表 DataFrame（index=日期、
columns=symbol），便于被 cross_section / apply_recipes 消费；缺列抛
ConfigurationError、缺登记抛 KeyError。

合成 panel 竖立：index=日期、columns=sid>=3、bar 数 60+（520，覆盖 max_dd_250
与 beta_60 的 warmup）；覆盖 215 个因子全部可算非空、momentum 前 n 行 NaN、
value=比率、size 单调、vol>0、beta_60 范围、缺列/缺 id 报错、register_factor
回读、宽表形态。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant.exceptions import ConfigurationError
from quant.factors.basic_library import (
    FACTOR_LIBRARY,
    FactorSpec,
    compute_library_factor,
    list_library_factors,
    register_factor,
)

SIDS = ["A", "B", "C"]
N = 520  # bar 数：覆盖库内最长 warmup（max_dd_250 为双层 250 窗口，需 ~500+）

KIND_COUNTS = {
    "alternative": 8,
    "market": 3,
    "momentum": 35,
    "quality": 25,
    "reversal": 23,
    "size": 4,
    "technical": 22,
    "value": 18,
    "volatility": 50,
    "volume": 29,
}

EXPECTED_IDS = {
    "accruals", "ad_line", "adx_14", "amihud_20",
    "amihud_60", "analyst_revision", "aroon_down_25", "aroon_up_25",
    "asset_growth", "asset_yield", "at", "atr_norm_14",
    "avg_turnover_20", "avg_turnover_60", "beta_10", "beta_120",
    "beta_20", "beta_250", "beta_30", "beta_60",
    "beta_90", "boll_pos_20", "book_yield_lf", "bp",
    "bp_lf", "cash_yield_ttm", "cci_20", "cfp",
    "cfp_ttm", "chaikin_osc", "cmf_20", "cmf_60",
    "corr_10", "corr_120", "corr_20", "corr_30",
    "corr_60", "corr_90", "current_ratio", "cvar_95_60",
    "cvar_99_60", "debt_to_equity", "dist_52w_high", "dist_52w_low",
    "div_yield", "downside_vol_20", "downside_vol_60", "earnings_yield_ttm",
    "ebit_yield", "ep", "ep_ttm", "eps_growth",
    "equity_growth", "fcf_ps_yield", "fcf_yield", "force_index_13",
    "gm", "gross_margin_ttm", "gross_profitability", "idio_vol_60",
    "illiquidity_turnover_20", "interest_coverage", "intraday_ret", "kurt_120",
    "kurt_20", "kurt_60", "leverage", "log_float_mktcap",
    "log_mktcap", "ma_ratio_10_60", "ma_ratio_20_120", "ma_ratio_5_20",
    "macd", "margin_change_20", "margin_ratio", "market_turnover",
    "market_up_ratio", "max_dd_120",
    "max_dd_20", "max_dd_250", "max_dd_60", "max_ret_20",
    "max_ret_60", "mfi_14", "min_ret_20", "min_ret_60",
    "mktcap_rank", "mom_1", "mom_10", "mom_120",
    "mom_12_1", "mom_150", "mom_180", "mom_2",
    "mom_20", "mom_200", "mom_250", "mom_3",
    "mom_30", "mom_40", "mom_45", "mom_5",
    "mom_60", "mom_75", "mom_90", "mom_accel_20",
    "mom_accel_60", "mom_rel_120", "mom_rel_20", "mom_rel_60",
    "mom_sharpe_20", "mom_sharpe_60", "mom_vol_adj_20", "mom_vol_adj_60",
    "net_cash_yield", "net_margin_ttm", "news_sentiment", "northbound_flow",
    "northbound_flow_5", "npm", "obv", "om",
    "overnight_ret", "price_ma_dev_20", "price_ma_dev_250", "price_ma_dev_60",
    "profit_growth", "quick_ratio", "range_vol_20", "range_vol_60",
    "resid_mom_120", "resid_mom_60", "rev_1", "rev_10",
    "rev_120", "rev_15", "rev_180", "rev_2",
    "rev_20", "rev_3", "rev_30", "rev_40",
    "rev_5", "rev_60", "rev_90", "rev_intraday_20",
    "rev_intraday_60", "rev_overnight_20", "rev_overnight_60", "revenue_growth",
    "robust_vol_20", "robust_vol_60",
    "roa", "roa_ttm", "roe", "roe_stability",
    "roe_ttm", "roic", "rsi_14", "rsi_21",
    "rsi_28", "rsi_6", "rsi_9", "sales_yield_ttm",
    "short_change_20", "short_ratio", "skew_120", "skew_20",
    "skew_60", "sp", "sp_ttm", "sqrt_mktcap",
    "stoch_d_14", "stoch_k_14", "total_asset_growth", "trix_12",
    "turnover_10", "turnover_120", "turnover_15", "turnover_20",
    "turnover_250", "turnover_30", "turnover_5", "turnover_60",
    "turnover_90", "turnover_rel_market", "ultimate_osc", "upside_vol_20",
    "upside_vol_60",
    "var_95_60", "var_99_60", "vol_10", "vol_120",
    "vol_15", "vol_150", "vol_180", "vol_20",
    "vol_250", "vol_30", "vol_45", "vol_5",
    "vol_60", "vol_75", "vol_90", "vol_of_vol_60",
    "volume_momentum", "volume_price_corr_20", "volume_price_corr_60", "volume_ratio_20",
    "volume_ratio_5", "volume_ratio_60", "volume_vol_20", "volume_vol_60",
    "vpt_20", "vwap_dev_20", "williams_r_14", "zero_return_days_20",
}


def _make_panel(*, with_fundamentals: bool = True,
                with_market: bool = True):
    dates = pd.date_range("2025-01-01", periods=N, freq="D")
    idx = np.arange(N, dtype=float)
    close = pd.DataFrame(
        {s: 10.0 + 1.0 * np.sin(2.0 * np.pi * idx / 40.0 + i)
         + 0.01 * idx
         for i, s in enumerate(SIDS)},
        index=dates,
    )
    panel: dict = {"close": close, "volume": close * 100.0}
    panel["open"] = close * 0.995
    panel["high"] = close * 1.01
    panel["low"] = close * 0.99
    panel["amount"] = close * panel["volume"]
    if with_fundamentals:
        per_share = {
            "earnings_ps": 1.0, "earnings_ttm_ps": 4.0,
            "book_ps": 8.0, "book_ps_lf": 8.5,
            "sales_ps": 5.0, "sales_ttm_ps": 20.0,
            "revenue_ps": 5.0,
            "cash_flow_ps": 1.2, "cash_flow_ttm_ps": 4.8,
            "fcf_ps": 0.9, "free_cash_flow_ps": 0.9,
            "ebit_ps": 1.5, "dividend_ps": 0.3, "net_cash_ps": 2.0,
        }
        ratios = {
            "roa": 0.05, "roa_ttm": 0.055, "roe": 0.12, "roe_ttm": 0.13,
            "gross_margin": 0.35, "gross_margin_ttm": 0.36,
            "net_margin": 0.11, "net_margin_ttm": 0.12,
            "operating_margin": 0.18, "gross_profitability": 0.30,
            "asset_turnover": 0.7, "current_ratio": 1.8, "quick_ratio": 1.2,
            "debt_to_equity": 0.5, "interest_coverage": 6.0,
            "leverage": 0.4, "roic": 0.09, "accruals": -0.02,
        }
        for name, value in {**per_share, **ratios}.items():
            panel[name] = pd.DataFrame(value, index=dates, columns=SIDS)
        panel["mktcap"] = pd.DataFrame(
            {s: float(i + 1) * 1e9 * (1.0 + 0.01 * idx)
             for i, s in enumerate(SIDS)},
            index=dates,
        )
        panel["float_mktcap"] = panel["mktcap"] * 0.8
        panel["float_shares"] = panel["float_mktcap"] / close
        growth = 1.0 + 0.001 * idx
        for name, scale in (
            ("revenue", 1e9), ("net_profit", 1e8),
            ("total_assets", 5e9), ("total_equity", 2e9),
            ("margin_balance", 1e7), ("short_interest", 1e6),
        ):
            panel[name] = pd.DataFrame(
                dict.fromkeys(SIDS, scale * growth), index=dates)
        panel["news_sentiment"] = pd.DataFrame(
            {s: 0.1 * np.sin(idx / 10.0 + i) for i, s in enumerate(SIDS)},
            index=dates)
        panel["northbound_net_buy"] = pd.DataFrame(
            {s: 1e6 * np.cos(idx / 15.0 + i) for i, s in enumerate(SIDS)},
            index=dates)
        panel["analyst_revision"] = pd.DataFrame(
            {s: 0.02 * np.sin(idx / 20.0 + i) for i, s in enumerate(SIDS)},
            index=dates)
    if with_market:
        panel["market_ret"] = close.pct_change().mean(axis=1)
    return panel


def test_library_covers_all_factor_ids_wide():
    ids = list_library_factors()
    specs = {sid: FACTOR_LIBRARY[sid] for sid in ids}
    assert len(ids) == len(set(ids))  # id 唯一
    assert set(specs) == EXPECTED_IDS            # 枚举 id == 预期因子清单
    assert {s.kind for s in specs.values()} == {
        "alternative",
        "market",
        "momentum",
        "quality",
        "reversal",
        "size",
        "technical",
        "value",
        "volatility",
        "volume"
    }
    total = 0
    for kind, expect in KIND_COUNTS.items():
        n = sum(1 for s in specs.values() if s.kind == kind)
        assert n == expect, f"{kind} 期望 {expect} 个，实际 {n} 个"
        total += n
    assert total == len(ids)  # 与注册清单完全一致


def test_every_registered_factor_computes_nonempty_wide():
    panel = _make_panel()
    for spec_id in list_library_factors():
        out = compute_library_factor(spec_id, panel)
        assert isinstance(out, pd.DataFrame), spec_id
        assert out.shape[0] == N, f"{spec_id} 应保留全部 {N} 根 bar"
        assert list(out.columns) == SIDS, spec_id
        assert out.shape[1] == len(SIDS), spec_id
    # warmup 后尾部（最后 20 根）对全部因子均应非空（含 mom/beta 最长 warmup）
    for spec_id in list_library_factors():
        tail = compute_library_factor(spec_id, panel).tail(20)
        assert tail.notna().all().all(), f"{spec_id} 尾部应全部非空"


def test_momentum_first_n_rows_are_nan():
    panel = _make_panel()
    out = compute_library_factor("mom_20", panel)
    assert out.iloc[:20].isna().all().all()          # warmup 前导 NaN
    assert out.iloc[60:].notna().all().all()
    expected = panel["close"] / panel["close"].shift(20) - 1.0
    pd.testing.assert_frame_equal(out.iloc[20:].astype(float),
                                  expected.iloc[20:].astype(float),
                                  check_like=True)


def test_value_ep_is_ratio_of_earnings_to_price():
    panel = _make_panel()
    out = compute_library_factor("ep", panel)
    expected = panel["earnings_ps"] / panel["close"]
    pd.testing.assert_frame_equal(out.astype(float), expected.astype(float))


def test_size_factor_is_monotonic():
    panel = _make_panel()
    for spec_id in ("log_mktcap", "sqrt_mktcap"):
        out = compute_library_factor(spec_id, panel)
        for s in SIDS:
            assert out[s].is_monotonic_increasing, (spec_id, s)
            assert out[s].iloc[0] < out[s].iloc[-1], (spec_id, s)


def test_volatility_positive():
    panel = _make_panel()
    out = compute_library_factor("vol_20", panel)
    assert out.iloc[:19].isna().all().all()          # min_periods={20} 前导 NaN
    assert out.tail(60).gt(0).all().all()            # 收益波动恒正


def test_beta_60_in_range():
    panel = _make_panel(with_market=True)
    out = compute_library_factor("beta_60", panel)
    last = out.iloc[-1]
    assert last.notna().all()
    assert last.between(-20.0, 20.0).all()


def test_output_is_wide_frame_with_date_and_symbol_axes():
    panel = _make_panel()
    out = compute_library_factor("roe", panel)
    assert isinstance(out, pd.DataFrame)
    assert (out.index == panel["close"].index).all()   # index=日期
    assert list(out.columns) == SIDS                    # columns=symbol
    assert out["A"].dtype.kind == "f"                   # 每列为该 symbol 的浮点序列


def test_missing_close_column_raises_configuration_error():
    panel = _make_panel()
    del panel["close"]
    with pytest.raises(ConfigurationError):
        compute_library_factor("mom_20", panel)


def test_missing_value_column_raises_configuration_error():
    panel = _make_panel(with_fundamentals=False)  # 无 earnings_ps
    with pytest.raises(ConfigurationError):
        compute_library_factor("ep", panel)


def test_beta_60_missing_market_ret_raises():
    panel = _make_panel(with_market=False)
    with pytest.raises(ConfigurationError):
        compute_library_factor("beta_60", panel)


def test_unknown_spec_id_raises_key_error():
    panel = _make_panel()
    with pytest.raises(KeyError):
        compute_library_factor("not_a_factor", panel)


def test_register_factor_then_list_visible():
    panel = _make_panel()

    def _load(p):
        return p["close"].copy()

    spec = FactorSpec(
        id="_test_custom",
        kind="momentum",
        class_="测试",
        load=_load,
        prep=None,
        description="临时登记测试因子",
    )
    register_factor(spec)
    try:
        assert "_test_custom" in list_library_factors()
        out = compute_library_factor("_test_custom", panel)
        assert isinstance(out, pd.DataFrame)
        assert list(out.columns) == SIDS
        assert out.notna().all().all()
    finally:
        FACTOR_LIBRARY.pop("_test_custom", None)


def test_output_consumable_by_factorprep_cross_section():
    from quant.factors.preprocess import FactorPrep

    panel = _make_panel()
    wide = compute_library_factor("mom_20", panel)
    xs = wide.iloc[-1].dropna().to_dict()          # 末行横截面 {sid: value}
    prepped = FactorPrep(name="t").apply(xs)
    assert all(math.isfinite(v) for v in prepped.values())
    assert set(prepped) == set(SIDS)


def test_robust_vol_uses_symbol_specific_limit_threshold():
    dates = pd.date_range("2025-01-01", periods=22, freq="D")
    returns = np.where(np.arange(len(dates)) % 2 == 0, 0.01, -0.005)
    returns[0] = 0.0
    close = 10.0 * np.cumprod(1.0 + returns)
    frame = pd.DataFrame({"600000": close, "300000": close}, index=dates)
    frame.iloc[-1] = frame.iloc[-2] * 1.10

    out = compute_library_factor("robust_vol_20", {"close": frame})

    expected_main = frame["600000"].pct_change().iloc[-20:-1].std()
    expected_gem = frame["300000"].pct_change().iloc[-20:].std()
    assert out.iloc[-1]["600000"] == pytest.approx(expected_main)
    assert out.iloc[-1]["300000"] == pytest.approx(expected_gem)
