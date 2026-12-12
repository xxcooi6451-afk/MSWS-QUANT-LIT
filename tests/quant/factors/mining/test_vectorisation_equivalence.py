"""把 2026-11-13 的向量化改造钉在「逐日循环」参照实现上。

本轮把三处「每个交易日一次 pandas 调用」的热点改成了整块 numpy：
  - ``fast_metrics`` 的秩复用（IC/ICIR/稳定性/换手共用一次排序）
  - ``tiered_returns`` 的分位打标与分组均值
  - ``beta_neutral`` 的滚动 β 中性化 IC

改造前已有的 ``test_extended_eval`` 覆盖聚合口径，这里额外锁定**逐日
粒度**的等价性：分组逐期均值、中性化 IC 序列、β 序列都必须是同一组数字。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors.mining.gp_v2.evaluation import fast_metrics as fm
from quant.factors.mining.gp_v2.extended_eval import (
    BetaNeutralConfig,
    TieredReturnsConfig,
    analyze_tiered_returns,
    compute_beta_neutral_ic,
)
from quant.factors.mining.gp_v2.extended_eval import beta_neutral as bn
from quant.factors.mining.gp_v2.extended_eval.tiered_returns import (
    _group_means_by_label,
    _quantile_labels,
)


def _tie_heavy_panel(n=120, m=30, seed=29, nan_ratio=0.0):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    assets = [f"A{i:03d}" for i in range(m)]
    factor = pd.DataFrame(
        rng.randint(0, 5, (n, m)).astype(float), index=dates, columns=assets
    )
    fwd = pd.DataFrame(rng.randn(n, m) * 0.01, index=dates, columns=assets)
    if nan_ratio:
        factor = factor.mask(rng.random((n, m)) < nan_ratio)
        fwd = fwd.mask(rng.random((n, m)) < nan_ratio)
    return factor, fwd


def _reference_per_date_quantiles(factor, fwd, n_quantiles, min_periods):
    """逐日 qcut + groupby 的参照实现，返回 (n_dates, n_quantiles) 矩阵。"""
    per_date = []
    for date in factor.index:
        f_row = factor.loc[date].dropna()
        r_row = fwd.loc[date].dropna()
        common = f_row.index.intersection(r_row.index)
        if len(common) < min_periods:
            per_date.append(np.full(n_quantiles, np.nan))
            continue
        f_row, r_row = f_row[common], r_row[common]
        labels = pd.qcut(f_row, n_quantiles, labels=False, duplicates="drop")
        row = np.full(n_quantiles, np.nan)
        for label, value in r_row.groupby(labels.values).mean().items():
            row[int(label)] = value
        per_date.append(row)
    return np.array(per_date)


@pytest.mark.parametrize("nan_ratio", [0.0, 0.1])
@pytest.mark.parametrize("seed", [29, 41])
def test_tiered_quantile_means_match_per_date_loop(seed, nan_ratio):
    """整面板分位打标必须逐日、逐分位复现 qcut + groupby 的结果。"""
    cfg = TieredReturnsConfig(n_quantiles=10, min_periods=20, forward_periods=[1, 3])
    factor, fwd = _tie_heavy_panel(seed=seed, nan_ratio=nan_ratio)
    period = 3
    period_returns = fwd.shift(-period).iloc[:-period]
    factor_period = factor.iloc[:-period]

    reference = _reference_per_date_quantiles(
        factor_period, period_returns, cfg.n_quantiles, cfg.min_periods
    )
    labels = _quantile_labels(
        factor_period.to_numpy(dtype=float),
        period_returns.to_numpy(dtype=float),
        cfg.n_quantiles,
        cfg.min_periods,
    )
    grouped = _group_means_by_label(
        labels, period_returns.to_numpy(dtype=float), cfg.n_quantiles
    )

    for q in range(1, cfg.n_quantiles + 1):
        expected = reference[:, q - 1]
        expected = expected[~np.isnan(expected)]
        got = np.asarray(grouped[q])
        assert len(got) == len(expected)
        assert np.allclose(got, expected, atol=1e-12)


def test_tiered_full_analysis_matches_per_date_loop_fields():
    """整条分层收益链路（含多空/单调性）与逐日循环口径一致。"""
    cfg = TieredReturnsConfig(n_quantiles=5, min_periods=20, forward_periods=[1, 5])
    factor, fwd = _tie_heavy_panel(n=140, m=35, seed=53, nan_ratio=0.08)
    result = analyze_tiered_returns(factor, fwd, cfg, factor_name="probe")

    for period, stats in result.items():
        period_returns = fwd.shift(-period).iloc[:-period]
        factor_period = factor.iloc[:-period]
        reference = _reference_per_date_quantiles(
            factor_period, period_returns, cfg.n_quantiles, cfg.min_periods
        )
        for quantile in stats.quantile_stats:
            expected = reference[:, quantile.quantile - 1]
            expected = expected[~np.isnan(expected)]
            if len(expected) >= cfg.min_periods:
                assert quantile.count == len(expected)
                assert quantile.mean_return == pytest.approx(
                    float(np.mean(expected)), abs=1e-12
                )
            else:
                assert quantile.count == 0


def _force_per_date_loop(monkeypatch):
    """让 β 中性化回退到逐日循环，作为等价性参照。"""

    def _pending(
        _config,
        _rolling_betas,
        _factor,
        _returns,
        _market_ret,
        window,
        n_dates,
        _raw_ics,
        _neutral_ics,
        _betas,
    ):
        return list(range(window, n_dates))

    monkeypatch.setattr(
        bn,
        "_rolling_neutral_pending",
        _pending,
    )


@pytest.mark.parametrize("nan_ratio", [0.0, 0.12])
def test_beta_neutral_vectorised_matches_per_date_loop(monkeypatch, nan_ratio):
    """整块滚动 β 中性化必须复现逐日循环的每一项统计量。"""
    rng = np.random.RandomState(97)
    n, m = 150, 28
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    assets = [f"A{i:03d}" for i in range(m)]
    returns = pd.DataFrame(rng.randn(n, m) * 0.02, index=dates, columns=assets)
    factor = returns.rolling(10).mean().shift(1) * -1.0
    if nan_ratio:
        factor = factor.mask(rng.random((n, m)) < nan_ratio)
        returns = returns.mask(rng.random((n, m)) < nan_ratio)

    cfg = BetaNeutralConfig()
    fast = compute_beta_neutral_ic(factor, returns, cfg)
    _force_per_date_loop(monkeypatch)
    slow = compute_beta_neutral_ic(factor, returns, cfg)

    for field in fast.__dataclass_fields__:
        if field == "factor_name":
            continue
        got, want = getattr(fast, field), getattr(slow, field)
        assert np.isnan(got) == np.isnan(want), field
        if not np.isnan(want):
            assert got == pytest.approx(want, abs=1e-9), field


def test_rank_reuse_matches_recomputing_ranks():
    """预计算秩的复用路径必须与「每个指标各自排序」逐位一致。"""
    rng = np.random.default_rng(17)
    n, m = 180, 45
    factor_values = rng.normal(size=(n, m))
    returns_values = rng.normal(size=(n, m)) * 0.01
    factor_values[rng.random((n, m)) < 0.08] = np.nan
    returns_values[rng.random((n, m)) < 0.08] = np.nan

    factor_rank = fm._rank_rows(factor_values)
    returns_rank = fm._rank_rows(returns_values)

    assert fm.compute_icir(
        factor_values,
        returns_values,
        20,
        factor_rank=factor_rank,
        returns_rank=returns_rank,
    ) == fm.compute_icir(factor_values, returns_values, 20)
    assert fm.compute_stability(
        factor_values,
        returns_values,
        20,
        factor_rank=factor_rank,
        returns_rank=returns_rank,
    ) == fm.compute_stability(factor_values, returns_values, 20)
    assert fm.compute_decay(
        factor_values,
        returns_values,
        factor_rank=factor_rank,
        returns_rank=returns_rank,
    ) == fm.compute_decay(factor_values, returns_values)
    assert fm.compute_turnover(
        factor_values, factor_rank=factor_rank
    ) == fm.compute_turnover(factor_values)
    assert np.allclose(
        fm.rank_ic_series(
            factor_values,
            returns_values,
            20,
            factor_rank=factor_rank,
            returns_rank=returns_rank,
        ),
        fm.rank_ic_series(factor_values, returns_values, 20),
        equal_nan=True,
    )


def test_rank_rows_keeps_finite_ranks_despite_nan():
    """回归守卫：scipy.rankdata(axis=1) 含 NaN 时会把整行变 NaN，不可用。"""
    from scipy import stats

    row = np.array([[3.0, 3.0, np.nan, 1.0, 1.0, 2.0]])
    expected = np.array([[4.5, 4.5, np.nan, 1.5, 1.5, 3.0]])
    assert np.allclose(fm._rank_rows(row), expected, equal_nan=True)
    assert np.isnan(stats.rankdata(row, axis=1)).all()


def _evaluator():
    from quant.factors.mining.gp_v2.evaluation.vectorized_eval import (
        VectorizedConfig,
        VectorizedEvaluator,
    )

    rng = np.random.default_rng(23)
    n, m = 150, 32
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    assets = [f"A{i:03d}" for i in range(m)]
    close = pd.DataFrame(
        np.cumprod(1 + rng.normal(size=(n, m)) * 0.02, axis=0) * 100,
        index=dates,
        columns=assets,
    )
    fwd = close.pct_change(5).shift(-5)
    cfg = VectorizedConfig(n_jobs=1, use_cache=False, use_disk_cache=False)
    evaluator = VectorizedEvaluator(cfg)
    evaluator.set_data(close, fwd)
    return evaluator, close.rolling(10).mean().values, fwd.values


def test_explicit_returns_panel_is_not_shadowed_by_rank_cache():
    """秩缓存只能服务评估器自己的面板，显式传入的面板必须现场排序。

    2026-11-13 检修发现的缺陷：缓存命中后会静默用错面板，
    ``compute_ic_vectorized(fv, -fwd)`` 曾返回与 ``+fwd`` 相同的 IC（差 1.03）。
    """
    evaluator, factor_values, returns_values = _evaluator()
    negated = -returns_values

    evaluator.compute_ic_vectorized(factor_values)  # 先灌满缓存
    got = evaluator.compute_ic_vectorized(factor_values, negated)
    expected = fm.rank_ic_series(factor_values, negated, 20)
    assert np.allclose(got, expected, equal_nan=True, atol=1e-12)
    # 面板取反后 IC 必须整体反号，而不是沿用缓存
    baseline = evaluator.compute_ic_vectorized(factor_values)
    assert not np.allclose(got, baseline, equal_nan=True)


@pytest.mark.skip(reason="GPU 评估器在已删除的分布式模块中，测试暂时跳过")
def test_gpu_evaluator_default_returns_uses_the_returns_panel():
    """GPU 路径默认收益面板不传时，不能退化成"横截面均值"。

    2026-11-13 检修发现的缺陷：``compute_ic_gpu`` 在未显式传参时用
    ``returns.mean(axis=1)``，按行广播后离差恒为 0，整条 IC 静默变 NaN。
    """
    from quant.factors.mining.gp_v2.distributed.gpu_eval import (
        CUPY_AVAILABLE,
        NUMBA_CUDA_AVAILABLE,
        GPUConfig,
        GPUEvaluator,
    )

    if CUPY_AVAILABLE or NUMBA_CUDA_AVAILABLE:
        pytest.skip("GPU 后端在此环境不可用，避免在不同排序语义下比较")

    evaluator, factor_values, returns_values = _evaluator()
    evaluator.compute_ic_vectorized(factor_values)
    ics = GPUEvaluator(evaluator, GPUConfig()).compute_ic_gpu(factor_values)
    assert not np.all(np.isnan(ics))
    assert np.allclose(
        ics,
        fm.rank_ic_series(factor_values, returns_values, 20),
        equal_nan=True,
        atol=1e-12,
    )


def _reference_long_short(factor, fwd, quantile=0.2):
    """改造前的逐日 pandas 多空实现，原样保留作为参照。"""
    dates = factor.index.intersection(fwd.index)
    assets = factor.columns.intersection(fwd.columns)
    fp = factor.loc[dates, assets]
    rp = fwd.loc[dates, assets]
    series = []
    for date in dates:
        f_row = fp.loc[date]
        r_row = rp.loc[date]
        mask = f_row.notna() & r_row.notna()
        if mask.sum() < 4:
            series.append(np.nan)
            continue
        f_valid = f_row[mask]
        r_valid = r_row[mask]
        k = max(1, int(len(f_valid) * quantile))
        order = f_valid.sort_values()
        series.append(
            float(
                r_valid.loc[order.index[-k:]].mean()
                - r_valid.loc[order.index[:k]].mean()
            )
        )
    return pd.Series(series, index=dates).dropna()


@pytest.mark.parametrize("mode", ["continuous", "rounded", "integers", "binary"])
@pytest.mark.parametrize("nan_ratio", [0.0, 0.1])
def test_long_short_returns_match_per_date_reference(mode, nan_ratio):
    """多空收益的 numpy 改写必须与逐日 pandas 口径逐位一致。

    离散因子（``ts_rank`` 型整数、二值信号）的并列值会落在分位边界上，
    "整面板一次 argsort" 会改变取到的资产集合（实测 332/400 天不同、
    IC 变 14%），因此实现必须保持"逐行压缩后排序"。
    """
    from quant.factors.mining.factor_library.auto_mining import (
        _long_short_row_returns,
    )

    rng = np.random.RandomState(71)
    n, m = 180, 45
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    assets = [f"S{i:03d}" for i in range(m)]
    raw = rng.randn(n, m)
    if mode == "rounded":
        raw = np.round(raw, 1)
    elif mode == "integers":
        raw = rng.randint(1, 21, (n, m)).astype(float)
    elif mode == "binary":
        raw = (rng.random((n, m)) < 0.3).astype(float)
    factor = pd.DataFrame(raw, index=dates, columns=assets)
    fwd = pd.DataFrame(rng.randn(n, m) * 0.01, index=dates, columns=assets)
    if nan_ratio:
        factor = factor.mask(rng.random((n, m)) < nan_ratio)
        fwd = fwd.mask(rng.random((n, m)) < nan_ratio)

    expected = _reference_long_short(factor, fwd)
    got = _long_short_row_returns(
        factor.to_numpy(dtype=float), fwd.to_numpy(dtype=float), 0.2
    )
    got = pd.Series(got, index=dates).dropna()

    assert len(got) == len(expected)
    assert np.array_equal(got.to_numpy(), expected.to_numpy())


def _beta_panels(n=200, m=30, seed=13, nan_ratio=0.0):
    rng = np.random.RandomState(seed)
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    assets = [f"S{i:03d}" for i in range(m)]
    fwd = pd.DataFrame(rng.randn(n, m) * 0.02, index=dates, columns=assets)
    factor = fwd.rolling(10).mean().shift(1) * -1.0
    if nan_ratio:
        factor = factor.mask(rng.random((n, m)) < nan_ratio)
        fwd = fwd.mask(rng.random((n, m)) < nan_ratio)
    return factor, fwd


def _assert_same_result(left, right):
    for field in left.__dataclass_fields__:
        if field == "factor_name":
            continue
        got, want = getattr(left, field), getattr(right, field)
        assert np.isnan(got) == np.isnan(want), field
        if not np.isnan(want):
            assert got == want, field


@pytest.mark.parametrize("nan_ratio", [0.0, 0.12])
def test_rolling_beta_cache_matches_fresh_computation(nan_ratio):
    """整批复用滚动 β 面板必须与"每个因子各算一遍"完全一致。"""
    from quant.factors.mining.gp_v2.extended_eval import rolling_beta_panel

    factor, fwd = _beta_panels(nan_ratio=nan_ratio)
    config = BetaNeutralConfig()
    cache = rolling_beta_panel(fwd, config)
    for window in (5, 40):
        candidate = fwd.rolling(window).mean().shift(1) * -1.0
        _assert_same_result(
            compute_beta_neutral_ic(candidate, fwd, config),
            compute_beta_neutral_ic(candidate, fwd, config, beta_cache=cache),
        )


def test_rolling_beta_cache_is_ignored_when_inputs_differ():
    """缓存与当前收益面板或配置不符时必须回退重算，不能静默误用。"""
    from quant.factors.mining.gp_v2.extended_eval import rolling_beta_panel

    factor, fwd = _beta_panels()
    config = BetaNeutralConfig()
    rng = np.random.RandomState(99)
    other = pd.DataFrame(
        rng.randn(*fwd.shape) * 0.02, index=fwd.index, columns=fwd.columns
    )

    # 1) 缓存来自另一个收益面板
    stale = rolling_beta_panel(other, config)
    _assert_same_result(
        compute_beta_neutral_ic(factor, fwd, config),
        compute_beta_neutral_ic(factor, fwd, config, beta_cache=stale),
    )

    # 2) 缓存来自收益面板的列子集（市场均值不同）
    subset = rolling_beta_panel(fwd.iloc[:, : len(fwd.columns) // 2], config)
    _assert_same_result(
        compute_beta_neutral_ic(factor, fwd, config),
        compute_beta_neutral_ic(factor, fwd, config, beta_cache=subset),
    )

    # 3) 缓存窗口与请求窗口不同
    narrow = BetaNeutralConfig(regression_window=20)
    _assert_same_result(
        compute_beta_neutral_ic(factor, fwd, narrow),
        compute_beta_neutral_ic(
            factor, fwd, narrow, beta_cache=rolling_beta_panel(fwd, config)
        ),
    )


def _reference_qcut_labels(factor, fwd, n_quantiles, min_periods):
    """逐日 ``pd.qcut(..., duplicates="drop")`` 的标签参照（1 起，0 表示排除）。"""
    labels = np.zeros(factor.shape, dtype=np.int32)
    positions = {col: i for i, col in enumerate(factor.columns)}
    for i, date in enumerate(factor.index):
        f_row = factor.loc[date].dropna()
        r_row = fwd.loc[date].dropna()
        common = f_row.index.intersection(r_row.index)
        if len(common) < min_periods or len(common) == 0:
            continue
        raw = pd.qcut(
            f_row[common], n_quantiles, labels=False, duplicates="drop"
        ).to_numpy(dtype=float)
        filled = np.where(np.isnan(raw), 0, raw + 1).astype(np.int32)
        for asset, value in zip(common, filled, strict=False):
            labels[i, positions[asset]] = value
    return labels


@pytest.mark.parametrize("mode", ["constant", "binary", "coarse", "sparse_rows"])
def test_quantile_labels_match_qcut_on_degenerate_inputs(mode):
    """并列/退化形态下，整块打标必须与逐日 qcut 的标签逐格相同。

    专门锁 ``duplicates="drop"`` 的去重逻辑：边界重复会让箱数变少，
    常量行与有效样本不足的行则整体排除（pandas 给全 NaN）。
    """
    from quant.factors.mining.gp_v2.extended_eval.tiered_returns import (
        _quantile_labels,
    )

    rng = np.random.RandomState(37)
    n, m = 90, 40
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    assets = [f"S{i:03d}" for i in range(m)]
    raw = rng.randn(n, m)
    if mode == "constant":
        raw = np.full((n, m), 2.5)
    elif mode == "binary":
        raw = (rng.random((n, m)) < 0.3).astype(float)
    elif mode == "coarse":
        raw = np.round(raw, 0)
    elif mode == "sparse_rows":
        raw = np.where(rng.random((n, m)) < 0.75, np.nan, raw)
        raw[::5, :] = 2.5
    factor = pd.DataFrame(raw, index=dates, columns=assets)
    fwd = pd.DataFrame(rng.randn(n, m) * 0.01, index=dates, columns=assets)
    if mode == "sparse_rows":
        fwd = fwd.mask(rng.random((n, m)) < 0.2)

    for n_quantiles, min_periods in ((5, 5), (10, 10), (4, 20)):
        expected = _reference_qcut_labels(factor, fwd, n_quantiles, min_periods)
        got = _quantile_labels(
            factor.to_numpy(dtype=float),
            fwd.to_numpy(dtype=float),
            n_quantiles,
            min_periods,
        )
        assert np.array_equal(got, expected), (mode, n_quantiles, min_periods)
