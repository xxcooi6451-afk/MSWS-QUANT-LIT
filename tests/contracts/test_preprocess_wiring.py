"""compute_factors / screen 的预处理接线契约测试（合成 panel，零网络）。

验证新加的关键字参数接线语义：
  1. prep 缺省（None）回落 STANDARD_PREP：未登记因子去极值+标准化，键结构不变且有限；
  2. 显式 prep dict 抑制标准化：关闭去极值/标准化时数值与原值一致；
  3. exposures/groups 透传后因子被中性化（去均值约 0）；
  4. screen 逐字透传 prep 不干扰既有排名/结构逻辑。

严格向后兼容：prep=None 时按键集合、set(fv[...]) 键集合、isfinite、as_of 切片、
未知因子抛错等既有契约均由既有 test_zoo_screener 复跑守护，此处不改其断言。
"""
import math

import numpy as np
import pandas as pd
import pytest

from quant.factors.preprocess import FactorPrep
from quant.factors.screener import rank_scores
from quant.factors.zoo_library import compute_alpha
from quant.factors.zoo_screener import (
    _cross_section,
    compute_factors,
    screen,
)


def _make_panel(n=120, seed=7):
    """确定性合成 OHLCV+ 面板；close 随机游走，vwap != close。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-01", periods=n)
    symbols = ["AAA", "BBB", "CCC"]
    close = {s: 100.0 * np.exp(np.cumsum(rng.normal(0.0008, 0.01, n)))
             for s in symbols}
    panel = {"close": pd.DataFrame(close, index=dates)}
    return panel, dates, symbols


def _raw(alpha_id, panel, as_of=None):
    """直接取未经预处理的横截面原始因子值（作为对照基准）。"""
    return _cross_section(compute_alpha(alpha_id, panel), as_of)


# ── 1. prep 缺省回落 STANDARD_PREP ─────────────────────────────────────────
def test_prep_default_falls_back_to_standard():
    panel, _, symbols = _make_panel()
    default_out = compute_factors(["alpha101_001"], panel)
    assert set(default_out) == {"alpha101_001"}
    assert set(default_out["alpha101_001"]) == set(symbols)
    for v in default_out["alpha101_001"].values():
        assert math.isfinite(v), v
    # prep=None 与显式登记 STANDARD_PREP 数值全等（回落路径一致）。
    explicit = compute_factors(
        ["alpha101_001"], panel,
        prep={"alpha101_001": FactorPrep(name="standard")})
    assert default_out == explicit


def test_prep_default_keeps_key_structure_when_unregistered():
    panel, _, _ = _make_panel()
    # 不传 prep 时，未登记因子也经 STANDARD_PREP：键集合不外扩、不丢失、有限。
    out = compute_factors(["alpha101_001"], panel, prep=None)
    raw = _raw("alpha101_001", panel)
    assert set(out["alpha101_001"]) == set(raw)


# ── 2. 显式 prep dict 抑制标准化 ────────────────────────────────────────────
def test_prep_dict_can_disable_standardization():
    panel, _, symbols = _make_panel()
    raw_prep = FactorPrep(name="raw", winsorize=False,
                          neutralize=False, standardize=False)
    out = compute_factors(["alpha101_001"], panel,
                          prep={"alpha101_001": raw_prep})
    expected = _raw("alpha101_001", panel)
    assert out["alpha101_001"] == pytest.approx(expected)
    assert set(out["alpha101_001"]) == set(symbols)
    # 与默认标准化结果确实不同 → 标准化被显式抑制、有效接线。
    default_out = compute_factors(["alpha101_001"], panel)
    assert out["alpha101_001"] != default_out["alpha101_001"]


# ── 3. exposures/groups 透传 → 中性化去均值约 0 ─────────────────────────────
def test_groups_neutralization_demeans():
    panel, _, symbols = _make_panel()
    prep = FactorPrep(name="neu", winsorize=False,
                      neutralize=True, standardize=False)
    groups = dict.fromkeys(symbols, "g")
    out = compute_factors(["alpha101_001"], panel,
                          prep={"alpha101_001": prep}, groups=groups)
    assert set(out["alpha101_001"]) == set(symbols)
    vals = list(out["alpha101_001"].values())
    assert sum(vals) == pytest.approx(0.0, abs=1e-6)


def test_exposures_neutralization_demeans():
    panel, _, symbols = _make_panel()
    prep = FactorPrep(name="neu", winsorize=False,
                      neutralize=True, standardize=False)
    # 真实暴露向量（带截距 OLS 残差）：透传后残差和≈0。
    exposures = [{s: float(i + 1) for i, s in enumerate(symbols)}]
    out = compute_factors(["alpha101_001"], panel,
                          prep={"alpha101_001": prep}, exposures=exposures)
    assert set(out["alpha101_001"]) == set(symbols)
    vals = list(out["alpha101_001"].values())
    assert sum(vals) == pytest.approx(0.0, abs=1e-6)


# ── 4. screen 逐字透传不影响既有排名/结构 ───────────────────────────────────
def test_screen_passes_prep_through_without_affecting_ranking():
    panel, _, symbols = _make_panel()
    prices = dict.fromkeys(symbols, 100.0)
    raw = FactorPrep(name="id", winsorize=False,
                     neutralize=False, standardize=False)
    out = screen(["alpha101_001"], panel, prices, cash=100_000,
                 top_n=2, lot_size=100, prep={"alpha101_001": raw})
    assert set(out) == {"factor_values", "ranked", "targets"}
    ranked = out["ranked"]
    assert len(ranked) >= 1
    assert ranked[0][1] >= ranked[-1][1]
    assert len(out["targets"]) == min(2, len(ranked))
    assert list(out["targets"]) == [s for s, _ in ranked[:2]]
    assert set(out["targets"]) <= {s for s, _ in ranked}
    for qty in out["targets"].values():
        assert qty % 100 == 0 and qty > 0
    # 排名由 factor_values 直接推出：逐字透传不干扰排名逻辑。
    assert rank_scores(out["factor_values"])[0] == ranked[0]
    # 透传生效：screen 结果里的 factor_values 是 raw 原始值。
    assert out["factor_values"]["alpha101_001"] == pytest.approx(
        _raw("alpha101_001", panel))
