"""因子端到端闭环契约测试（纯库函数，零网络）。

构造合成宽 panel（index=日期、columns=symbol ≥6），注入与收益率强相关的
逐标的漂移信号，驱动完整闭环：
  ① compute_library_factor 基础因子宽表 → cross_section/as_of 末段横截面
     → FactorSeries 组装与下期收益 → evaluate_many（字段present、observations>0）；
  ② zoo_screener.compute_factors(alpha, prep) → FactorValues → FactorSeries
     → evaluate_factor 字段齐全；
  ③ grouped_returns 注入相关信号下分层基本单调（至少 max>min）；
  ④ 数据可得性：缺 size/value 依赖列抛异常而非静默错值。

所有断言用容差与符号性（不追求精确数值）。只复用 basic_library / evaluation /
zoo_screener 既有函数，不重复实现。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.exceptions import ConfigurationError
from quant.factors.basic_library import compute_library_factor
from quant.factors.evaluation import evaluate_factor, evaluate_many, grouped_returns
from quant.factors.preprocess import FactorPrep
from quant.factors.zoo_screener import _cross_section, compute_factors

N_BARS = 150                     # 交易日 >= 130，覆盖 mom_120/beta_60 warmup
N_SYMS = 8                      # symbol >= 6
H_FWD = 5                       # 前视收益窗口（日）

LIB_IDS = ["mom_20", "mom_60", "log_mktcap", "ep"]  # 基础因子：动量 + size ≥3


def _make_panel(*, n: int = N_BARS, seed: int = 1, with_all_columns: bool = True):
    """确定性合成宽 panel。

    每标的分配单调递增的日均漂移 b_s，使 close 走势、动量与未来收益同源相关
    信号（drift）强相关；open/high/low/volume/_amount/财务/市值/市场收益齐备。
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n)      # 交易日
    symbols = [f"S{i + 1}" for i in range(N_SYMS)]
    k = np.arange(N_SYMS, dtype=float)
    drift = 0.0025 * k                                   # 0..0.0175 / 日，强信号

    close = pd.DataFrame(
        {s: 100.0 * np.exp(np.cumsum(rng.normal(drift[i], 0.005, n)))
         for i, s in enumerate(symbols)},
        index=dates, columns=symbols,
    )
    open_ = close * (1.0 + rng.normal(0.0, 0.004, (n, N_SYMS)))
    high = pd.DataFrame(
        np.maximum(close.values, open_.values) * (1.0 + rng.uniform(0.0, 0.01, (n, N_SYMS))),
        index=dates, columns=symbols)
    low = pd.DataFrame(
        np.minimum(close.values, open_.values) * (1.0 - rng.uniform(0.0, 0.01, (n, N_SYMS))),
        index=dates, columns=symbols)
    volume = pd.DataFrame(
        rng.integers(1_000_000, 5_000_000, size=(n, N_SYMS)),
        index=dates, columns=symbols)
    amount = volume.astype(float) * close

    panel = {
        "close": close,
        "open": open_,
        "high": high,
        "low": low,
        "volume": volume,
        "_amount": amount,
    }
    if with_all_columns:
        eps = np.linspace(0.5, 5.0, N_SYMS)
        book = np.linspace(5.0, 40.0, N_SYMS)
        sales = np.linspace(2.0, 30.0, N_SYMS)
        roa = np.linspace(0.03, 0.15, N_SYMS)
        roe = np.linspace(0.06, 0.30, N_SYMS)
        gm = np.linspace(0.20, 0.60, N_SYMS)
        panel["earnings_ps"] = _fund_frame(eps, dates, symbols)
        panel["book_ps"] = _fund_frame(book, dates, symbols)
        panel["sales_ps"] = _fund_frame(sales, dates, symbols)
        panel["roa"] = _fund_frame(roa, dates, symbols)
        panel["roe"] = _fund_frame(roe, dates, symbols)
        panel["gross_margin"] = _fund_frame(gm, dates, symbols)
        # 市值与漂移同源：size 因子同样与未来收益相关（scale 容差足够，非精确）
        growth = (1.0 + 0.001 * np.arange(n))[:, None]
        panel["mktcap"] = _fund_frame(1e9 * (1.0 + k), dates, symbols) * growth
        panel["market_ret"] = close.pct_change().mean(axis=1)
    return panel, dates, symbols


def _fund_frame(base, dates, symbols) -> pd.DataFrame:
    """把逐标的 1D base 广播成逐日期恒定的 (n, nsym) 宽表。"""
    arr = np.broadcast_to(np.asarray(base, dtype=float),
                          (len(dates), len(symbols)))
    return pd.DataFrame(arr.copy(), index=dates, columns=symbols)


def _factor_series(wide: pd.DataFrame, panel, *, h: int = H_FWD):
    """宽表因子帧 → {date: {sid: value}} + 前视 {h} 日收益 FactorSeries。"""
    fwd = panel["close"].shift(-h) / panel["close"] - 1.0
    xs: dict = {}
    rets: dict = {}
    for d in wide.index:
        common = [s for s in wide.loc[d].dropna().index
                  if s in fwd.loc[d].dropna().index]
        if len(common) < 2:
            continue
        xs[d] = {s: float(wide.at[d, s]) for s in common}
        rets[d] = {s: float(fwd.at[d, s]) for s in common}
    return xs, rets


# ---------- ① 基础因子 wide → cross_section/as_of → evaluate_many 闭环 ----------

def test_library_factors_evaluate_many_closed_loop():
    panel, dates, symbols = _make_panel()

    library = {}
    for fid in LIB_IDS:
        wide = compute_library_factor(fid, panel)
        xs, rets = _factor_series(wide, panel)
        library[fid] = (xs, rets)

    rows = evaluate_many(library)
    asserted = set()
    for row in rows:
        fid = row["factor"]
        asserted.add(fid)
        assert fid in LIB_IDS
        assert row["observations"] > 0               # 各因子均算出统计关系
        assert row["ic"] and row["rank_ic"]          # IC 序列非空
        assert row["groups"]                          # 分层收益存在
    assert asserted == set(LIB_IDS)                  # 全部因子 present


def test_library_factor_cross_section_as_of_end_slice():
    panel, dates, symbols = _make_panel()
    # ① base：wide → cross_section/as_of 取末期横截面（PIT 末日有效值）。
    wide = compute_library_factor("log_mktcap", panel)
    cs = _cross_section(wide, as_of=None)
    assert isinstance(cs, dict)
    assert set(cs) == set(symbols)                   # 无缺失标的
    assert all(np.isfinite(v) for v in cs.values())
    # 只取 as_of 之前的子集：更靠前的时点标的数一致、值更小（市值增长）。
    early = _cross_section(wide, as_of=str(dates[20].date()))
    assert set(early) == set(symbols)
    assert max(early.values()) < max(cs.values())    # 数值随日期递增（符号性）


# ---------- ② zoo alpha FactorValues → FactorSeries → evaluate_factor 闭环 ----------

def test_zoo_alpha_factor_evaluate_factor_fields_complete():
    panel, dates, symbols = _make_panel()
    raw = FactorPrep(name="raw", winsorize=False, neutralize=False,
                     standardize=False)
    asof = [str(dates[110].date()), str(dates[130].date())]  # 需越过 warmup 25
    xs, rets = {}, {}
    for d in asof:
        fv = compute_factors(["alpha101_001"], panel, as_of=d,
                             prep={"alpha101_001": raw})
        alpha = fv["alpha101_001"]
        if not alpha:
            continue
        td = pd.Timestamp(d)
        fwd = (panel["close"].shift(-H_FWD) / panel["close"] - 1.0).loc[td]
        common = [s for s in alpha if s in fwd.dropna().index]
        xs[d] = {s: alpha[s] for s in common}
        rets[d] = {s: float(fwd[s]) for s in common}
    res = evaluate_factor(xs, rets, n_groups=3)
    expected = {
        "ic_mean", "ic", "rank_ic_mean", "rank_ic",
        "icir", "ic_positive_ratio", "groups", "long_short", "observations",
    }
    assert expected <= set(res)
    assert res["observations"] > 0                   # 真实观测而非空序列
    assert res["ic"]


# ---------- ③ 注入相关信号后分层收益基本单调（至少 max>min） ----------

def test_grouped_returns_monotonic_with_injected_signal():
    panel, dates, symbols = _make_panel()
    wide = compute_library_factor("mom_20", panel)
    xs, rets = _factor_series(wide, panel, h=H_FWD)
    res = grouped_returns(xs, rets, n_groups=5)
    means = res["means"]
    assert means                                  # 非空分层
    assert res["long_short"] > 0                  # 末组-首组为正（同向相关）
    hi_g = max(means, key=means.get)
    lo_g = min(means, key=means.get)
    assert hi_g > lo_g                             # 符号性 max>min
    assert means[hi_g] > means[lo_g]               # 数值上高组确实更高


# ---------- ④ 数据可得性：缺列抛异常而非静默错值 ----------

def test_missing_size_column_raises_not_silent():
    panel, _, _ = _make_panel(with_all_columns=False)   # 无 mktcap
    with pytest.raises(ConfigurationError):
        compute_library_factor("log_mktcap", panel)     # size 依赖 mktcap


def test_missing_value_column_raises_not_silent():
    panel, _, _ = _make_panel(with_all_columns=False)   # 无 earnings_ps
    with pytest.raises(ConfigurationError):
        compute_library_factor("ep", panel)             # value 依赖 earnings_ps
