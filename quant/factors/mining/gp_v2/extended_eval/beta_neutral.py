"""β 中性化 IC 分析

实现：
- β 中性化因子收益
- β 调整后的 IC/ICIR
- 多因子 β 回归
- 因子残差动量
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def _pairwise_spearman_series(
    f_values: np.ndarray,
    g_values: np.ndarray,
    min_pairs: int,
) -> np.ndarray:
    """行内 Spearman IC，**先取交集再排序**。

    ``pandas.Series.corr(method="spearman")`` 只对两列都有效的观测排序；
    先各自整列排序再按掩码相关，会在两侧缺失模式不同时给出不同结果。
    这里先把无效位置置 NaN 再排序，等价于"先取交集、再排序、再相关"，
    但整体走 numpy，避免每个交易日一次 pandas 调用。
    """
    from quant.factors.mining.gp_v2.evaluation import fast_metrics as _fm

    mask = np.isfinite(f_values) & np.isfinite(g_values)
    rf = _fm._rank_rows(np.where(mask, f_values, np.nan))
    rg = _fm._rank_rows(np.where(mask, g_values, np.nan))
    return _fm.rowwise_corr(rf, rg, min_periods=min_pairs)


def _append_if_finite(target: list[float], value: float) -> None:
    """按原实现的 ``if not np.isnan(x)`` 语义追加。"""
    if np.isfinite(value):
        target.append(float(value))


def _vectorised_rolling_neutral(
    factor_panel: pd.DataFrame,
    return_panel: pd.DataFrame,
    market_ret: pd.Series,
    rolling_betas: pd.DataFrame,
    window: int,
    min_pairs: int = 10,
) -> dict[str, np.ndarray]:
    """把 rolling_regression 中性化的逐日循环整块预计算。

    对每个日期给出 ``kind``：

    * ``1`` —— 可用整面板 rolling β 直接算完（大多数日期）；
    * ``0`` —— β 有限值不足 ``min_pairs``，原实现会逐资产解 OLS，必须
      回落到原循环；
    * ``2`` —— 市场窗口有效值不足，只能产出原始 IC。

    该函数只做"整块可算部分"的等价改写，控制流与追加条件保持不变，
    由调用方按日期顺序消费，从而保证 ``raw_ics``/``neutral_ics``/
    ``betas`` 三个列表的顺序与原实现逐位一致。
    """
    n_dates, n_assets = factor_panel.shape
    factor_values = factor_panel.to_numpy(dtype=float)
    return_values = return_panel.to_numpy(dtype=float)
    market_values = market_ret.to_numpy(dtype=float)

    # 前一日的滚动 beta 与当前行对齐。
    beta_prev = rolling_betas.shift(1).to_numpy(dtype=float)
    beta_finite = np.isfinite(beta_prev)
    beta_count = beta_finite.sum(axis=1)
    beta_mean = np.where(beta_finite, beta_prev, 0.0).sum(axis=1) / np.maximum(
        beta_count, 1
    )

    # 原实现的 market_curr 取窗口内最后一个有效值（等价于前值填充后取 i-1）。
    market_valid = np.isfinite(market_values)
    market_count = (
        pd.Series(market_valid.astype(float))
        .rolling(window, min_periods=1)
        .sum()
        .shift(1)
        .to_numpy()
    )
    prev_market = market_ret.ffill().shift(1).to_numpy(dtype=float)

    pairs = (np.isfinite(factor_values) & np.isfinite(return_values)).sum(axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        neutral_returns = np.where(
            beta_finite,
            return_values - beta_prev * prev_market[:, None],
            return_values,
        )

    kind = np.full(n_dates, 2, dtype=np.int8)
    market_ok = (market_count >= min_pairs) & (n_assets >= min_pairs)
    eligible = pairs >= min_pairs
    kind[eligible & market_ok] = 0
    kind[eligible & market_ok & (beta_count >= min_pairs)] = 1

    return {
        "kind": kind,
        "raw_ic": _pairwise_spearman_series(factor_values, return_values, min_pairs),
        "neutral_ic": _pairwise_spearman_series(
            factor_values, neutral_returns, min_pairs
        ),
        "beta_mean": beta_mean,
    }


def _consume_vectorised_dates(
    vec: dict[str, np.ndarray],
    window: int,
    n_dates: int,
    raw_ics: list[float],
    neutral_ics: list[float],
    betas: list[float],
) -> list[int]:
    """按日期顺序取用整块结果，返回仍需逐资产 OLS 回落的日期索引。

    顺序消费很关键：原实现按日期升序追加 ``raw_ics``/``neutral_ics``/
    ``betas``，下游的 ``[-min_len:]`` 对齐与 ``np.mean`` 都依赖它，因此
    这里不能"先批量、后补算"。
    """
    fallback: list[int] = []
    for i in range(window, n_dates):
        kind = int(vec["kind"][i])
        if kind == 1:
            _append_if_finite(raw_ics, vec["raw_ic"][i])
            _append_if_finite(neutral_ics, vec["neutral_ic"][i])
            betas.append(float(vec["beta_mean"][i]))
        elif kind == 2:
            _append_if_finite(raw_ics, vec["raw_ic"][i])
        else:
            fallback.append(i)
    return fallback


def _rolling_neutral_pending(
    config: BetaNeutralConfig,
    rolling_betas: pd.DataFrame | None,
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    market_ret: pd.Series,
    window: int,
    n_dates: int,
    raw_ics: list[float],
    neutral_ics: list[float],
    betas: list[float],
) -> list[int]:
    """整块路径可用时先消费它，返回仍需逐日回落的日期索引。

    不可用时返回全部日期，等价于原来的逐日循环。
    """
    if config.method != "rolling_regression" or rolling_betas is None or window < 1:
        return list(range(window, n_dates))
    vec = _vectorised_rolling_neutral(
        factor, returns, market_ret, rolling_betas, window
    )
    return _consume_vectorised_dates(vec, window, n_dates, raw_ics, neutral_ics, betas)


@dataclass
class BetaNeutralConfig:
    """β 中性化配置"""

    # 市场基准收益率
    market_returns: pd.Series | None = None

    # 回归窗口
    regression_window: int = 60
    min_periods: int = 20

    # 正则化
    ridge_alpha: float = 1e-4

    # 中性化方法
    method: str = (
        "rolling_regression"  # "rolling_regression", "cross_sectional", "residual"
    )

    # 多因子模型
    risk_factors: pd.DataFrame | None = None  # 风格因子收益

    # 裁剪
    clip_beta: bool = True
    beta_clip_range: tuple[float, float] = (-3.0, 3.0)


@dataclass
class BetaNeutralICResult:
    """β 中性化 IC 结果"""

    factor_name: str

    # 原始 IC
    raw_ic_mean: float
    raw_ic_std: float
    raw_icir: float
    raw_ic_positive_ratio: float

    # β 中性化 IC
    neutral_ic_mean: float
    neutral_ic_std: float
    neutral_icir: float
    neutral_ic_positive_ratio: float

    # β 暴露
    avg_beta: float
    beta_stability: float  # β 的稳定性 (IC)
    beta_t_stat: float
    beta_p_value: float

    # 残差 IC
    residual_ic_mean: float
    residual_icir: float

    # 统计显著性
    ic_difference: float  # neutral - raw
    ic_diff_t_stat: float
    ic_diff_p_value: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "raw_ic_mean": self.raw_ic_mean,
            "raw_ic_std": self.raw_ic_std,
            "raw_icir": self.raw_icir,
            "raw_ic_positive_ratio": self.raw_ic_positive_ratio,
            "neutral_ic_mean": self.neutral_ic_mean,
            "neutral_ic_std": self.neutral_ic_std,
            "neutral_icir": self.neutral_icir,
            "neutral_ic_positive_ratio": self.neutral_ic_positive_ratio,
            "avg_beta": self.avg_beta,
            "beta_stability": self.beta_stability,
            "beta_t_stat": self.beta_t_stat,
            "beta_p_value": self.beta_p_value,
            "residual_ic_mean": self.residual_ic_mean,
            "residual_icir": self.residual_icir,
            "ic_difference": self.ic_difference,
            "ic_diff_t_stat": self.ic_diff_t_stat,
            "ic_diff_p_value": self.ic_diff_p_value,
        }


def rolling_beta_panel(
    forward_returns: pd.DataFrame,
    config: BetaNeutralConfig | None = None,
) -> tuple[pd.DataFrame | None, pd.Series, tuple]:
    """整面板滚动 β（含裁剪）与它使用的市场序列。

    ``returns.rolling(window).cov(market)/var(market)`` 只依赖收益面板与
    市场序列，**与因子无关**：同一批因子里每个因子都重算一遍，300x100
    面板实测 0.081 s/因子，占扩展指标约 25%。这里把面板、市场序列以及
    生成时用的参数指纹一起返回，调用方原样传给
    ``compute_beta_neutral_ic(beta_cache=...)`` 复用；该函数会校验市场
    序列**与参数**都一致后才采用，否则回退重算。
    """
    config = config or BetaNeutralConfig()
    window = int(config.regression_window)
    if config.market_returns is not None:
        market = config.market_returns.reindex(forward_returns.index).ffill()
    else:
        market = forward_returns.mean(axis=1)
    if window < 1:
        return None, market, _beta_cache_key(config)
    market_var = market.rolling(window).var()
    betas = forward_returns.rolling(window).cov(market).div(market_var, axis=0)
    if config.clip_beta:
        betas = betas.clip(*config.beta_clip_range)
    return betas, market, _beta_cache_key(config)


def _beta_cache_key(config: BetaNeutralConfig) -> tuple:
    """缓存指纹：窗口 / 裁剪 / 中性化方式变了就必须重算。"""
    return (
        int(config.regression_window),
        bool(config.clip_beta),
        tuple(config.beta_clip_range),
        config.method,
    )


def _cached_betas(beta_cache, market_ret: pd.Series, config: BetaNeutralConfig):
    """只有当缓存的市场序列与参数都一致时才复用，避免误用。"""
    if not beta_cache:
        return None
    betas, market, key = beta_cache
    if betas is None or market is None or key != _beta_cache_key(config):
        return None
    if len(market) != len(market_ret):
        return None
    return betas if market.equals(market_ret) else None


def _resolve_rolling_betas(
    beta_cache, market_ret, returns, common_dates, common_assets, config
):
    """取用缓存或现场重算整面板滚动 β。"""
    cached = _cached_betas(beta_cache, market_ret, config)
    if cached is not None:
        return cached.reindex(index=common_dates, columns=common_assets)
    market_var = market_ret.rolling(config.regression_window).var()
    betas = (
        returns.rolling(config.regression_window)
        .cov(market_ret)
        .div(market_var, axis=0)
    )
    if config.clip_beta:
        betas = betas.clip(*config.beta_clip_range)
    return betas


def _residual_ic_stats(
    raw_ics: np.ndarray, neutral_ics: np.ndarray
) -> tuple[float, float, float, float, float]:
    min_len = min(len(raw_ics), len(neutral_ics))
    if min_len <= 5:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    raw_aligned = raw_ics[-min_len:]
    neutral_aligned = neutral_ics[-min_len:]
    residual_ics = neutral_aligned - raw_aligned
    residual_ic_mean = np.mean(residual_ics)
    residual_icir = (
        residual_ic_mean / np.std(residual_ics, ddof=1)
        if np.std(residual_ics, ddof=1) > 0
        else 0
    )
    ic_diff_t, ic_diff_p = stats.ttest_1samp(residual_ics, 0)
    return residual_ic_mean, residual_icir, np.mean(residual_ics), ic_diff_t, ic_diff_p


def _prepare_beta_inputs(factor_panel, forward_returns, config):
    common_dates = factor_panel.index.intersection(forward_returns.index)
    common_assets = factor_panel.columns.intersection(forward_returns.columns)
    factor = factor_panel.loc[common_dates, common_assets]
    returns = forward_returns.loc[common_dates, common_assets]
    if config.market_returns is not None:
        market_ret = config.market_returns.reindex(common_dates).ffill()
    else:
        market_ret = returns.mean(axis=1)
    return (
        factor,
        returns,
        market_ret,
        len(common_dates),
        config.regression_window,
        common_dates,
        common_assets,
    )


def _neutral_for_date(
    *,
    config,
    factor_window,
    ret_window,
    market_window,
    factor_curr,
    return_curr,
    raw_ic,
    rolling_betas,
    index,
    market_ret,
):
    if config.method == "rolling_regression":
        betas_row = None
        if rolling_betas is not None and index - 1 >= 0:
            raw_row = rolling_betas.iloc[index - 1].dropna()
            if len(raw_row) >= 10:
                betas_row = raw_row.to_dict()
        return _rolling_regression_neutral(
            factor_window,
            ret_window,
            market_window,
            factor_curr,
            return_curr,
            config,
            precomputed_betas=betas_row,
        )
    if config.method == "cross_sectional":
        return _cross_sectional_neutral(
            factor_curr, return_curr, market_ret.iloc[index], config
        )
    if config.method == "residual":
        return _residual_neutral(
            factor_window,
            ret_window,
            market_window,
            factor_curr,
            return_curr,
            config,
        )
    return raw_ic, 1.0


def _beta_ic_result(
    factor_name: str,
    raw_ics: np.ndarray,
    neutral_ics: np.ndarray,
    betas: np.ndarray,
) -> BetaNeutralICResult:
    raw_mean = np.mean(raw_ics) if len(raw_ics) > 0 else 0
    raw_std = np.std(raw_ics, ddof=1) if len(raw_ics) > 1 else 0
    raw_icir = raw_mean / raw_std if raw_std > 0 else 0
    neutral_mean = np.mean(neutral_ics) if len(neutral_ics) > 0 else 0
    neutral_std = np.std(neutral_ics, ddof=1) if len(neutral_ics) > 1 else 0
    neutral_icir = neutral_mean / neutral_std if neutral_std > 0 else 0
    avg_beta = np.mean(betas) if len(betas) > 0 else 1.0
    beta_t, beta_p = stats.ttest_1samp(betas, 1.0) if len(betas) > 10 else (0, 0)
    residual_mean, residual_icir, diff, diff_t, diff_p = _residual_ic_stats(
        raw_ics, neutral_ics
    )
    return BetaNeutralICResult(
        factor_name=factor_name,
        raw_ic_mean=float(raw_mean),
        raw_ic_std=float(raw_std),
        raw_icir=float(raw_icir),
        raw_ic_positive_ratio=float(np.mean(raw_ics > 0)) if len(raw_ics) > 0 else 0,
        neutral_ic_mean=float(neutral_mean),
        neutral_ic_std=float(neutral_std),
        neutral_icir=float(neutral_icir),
        neutral_ic_positive_ratio=float(np.mean(neutral_ics > 0))
        if len(neutral_ics) > 0
        else 0,
        avg_beta=float(avg_beta),
        beta_stability=0.0,
        beta_t_stat=float(beta_t),
        beta_p_value=float(beta_p),
        residual_ic_mean=float(residual_mean),
        residual_icir=float(residual_icir),
        ic_difference=float(diff),
        ic_diff_t_stat=float(diff_t),
        ic_diff_p_value=float(diff_p),
    )


def _beta_ic_series(
    *, config, rolling_betas, factor, returns, market_ret, window, n_dates
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw_ics = []
    neutral_ics = []
    betas = []
    for i in _rolling_neutral_pending(
        config,
        rolling_betas,
        factor,
        returns,
        market_ret,
        window,
        n_dates,
        raw_ics,
        neutral_ics,
        betas,
    ):
        start_idx = i - window
        factor_window = factor.iloc[start_idx:i]
        ret_window = returns.iloc[start_idx:i]
        market_window = market_ret.iloc[start_idx:i]
        factor_curr = factor.iloc[i].dropna()
        ret_curr = returns.iloc[i].dropna()
        common_assets_curr = factor_curr.index.intersection(ret_curr.index)
        if len(common_assets_curr) < 10:
            continue
        f_curr = factor_curr[common_assets_curr]
        r_curr = ret_curr[common_assets_curr]
        raw_ic = f_curr.corr(r_curr, method="spearman")
        if not np.isnan(raw_ic):
            raw_ics.append(raw_ic)
        neutral_ic, beta = _neutral_for_date(
            config=config,
            factor_window=factor_window,
            ret_window=ret_window,
            market_window=market_window,
            factor_curr=f_curr,
            return_curr=r_curr,
            raw_ic=raw_ic,
            rolling_betas=rolling_betas,
            index=i,
            market_ret=market_ret,
        )
        if neutral_ic is not None and not np.isnan(neutral_ic):
            neutral_ics.append(neutral_ic)
        if beta is not None:
            betas.append(beta)
    return np.array(raw_ics), np.array(neutral_ics), np.array(betas)


def compute_beta_neutral_ic(
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    config: BetaNeutralConfig | None = None,
    factor_name: str = "factor",
    beta_cache: tuple[pd.DataFrame, pd.Series, tuple] | None = None,
) -> BetaNeutralICResult:
    """计算 β 中性化 IC

    Args:
        factor_panel: (n_dates, n_assets) 因子面板
        forward_returns: (n_dates, n_assets) 前瞻收益率
        config: β 中性化配置
        factor_name: 因子名称
        beta_cache: ``rolling_beta_panel(...)`` 的返回值；不匹配时自动忽略。

    Returns:
        BetaNeutralICResult
    """
    config = config or BetaNeutralConfig()

    factor, returns, market_ret, n_dates, window, common_dates, common_assets = (
        _prepare_beta_inputs(factor_panel, forward_returns, config)
    )

    # Precompute rolling betas once for the whole panel. The per-date window
    # [i-window : i] is exactly what pandas' rolling(window) covers at row
    # i-1, so beta(i) == rolling_betas.iloc[i-1]. This replaces an
    # O(dates x assets) loop of small OLS solves with one vectorised pass.
    rolling_betas = None
    if config.method == "rolling_regression":
        try:
            rolling_betas = _resolve_rolling_betas(
                beta_cache, market_ret, returns, common_dates, common_assets, config
            )
        except Exception:
            rolling_betas = None

    raw_ics, neutral_ics, betas = _beta_ic_series(
        config=config,
        rolling_betas=rolling_betas,
        factor=factor,
        returns=returns,
        market_ret=market_ret,
        window=window,
        n_dates=n_dates,
    )
    return _beta_ic_result(factor_name, raw_ics, neutral_ics, betas)


def _rolling_regression_neutral(
    factor_window: pd.DataFrame,
    ret_window: pd.DataFrame,
    market_window: pd.Series,
    factor_curr: pd.Series,
    ret_curr: pd.Series,
    config: BetaNeutralConfig,
    precomputed_betas: dict | None = None,
) -> tuple[float | None, float | None]:
    """滚动回归中性化"""
    common = factor_window.columns.intersection(ret_window.columns)
    if len(common) < 10:
        return None, None

    # 截面回归：每日 r = alpha + beta * market + epsilon
    # 这里简化：使用市场模型计算 β
    market_returns = market_window.dropna()
    if len(market_returns) < 10:
        return None, None

    # 计算计算每个资产的 β
    if precomputed_betas is not None:
        # Vectorised path: betas were computed once for the whole panel
        # as rolling cov/var, which is mathematically identical to the
        # per-asset OLS below (single regressor with intercept).
        betas = {a: precomputed_betas[a] for a in common if a in precomputed_betas}
    else:
        betas = {}
        for asset in common:
            asset_ret = ret_window[asset].dropna()
            common_dates = asset_ret.index.intersection(market_returns.index)
            if len(common_dates) < 10:
                continue
            y = ret_window.loc[common_dates, asset]
            x = market_returns.loc[common_dates]
            try:
                X = np.column_stack([np.ones(len(x)), x])
                beta = np.linalg.lstsq(X, y, rcond=None)[0][1]
                if config.clip_beta:
                    beta = np.clip(beta, *config.beta_clip_range)
                betas[asset] = beta
            except Exception:
                betas[asset] = 1.0

    if not betas:
        return None, None

    np.mean(list(betas.values()))

    # 计算中性化收益：r_neutral = r - beta * market_ret
    market_curr = market_returns.iloc[-1] if len(market_returns) > 0 else 0

    # 当期中性化 IC
    common_curr = factor_curr.index.intersection(ret_curr.index)
    if len(common_curr) < 10:
        return None, None

    f = factor_curr[common_curr]
    r = ret_curr[common_curr]

    # 调整收益
    r_neutral = r.copy()
    for asset in common_curr:
        if asset in betas:
            r_neutral[asset] = r[asset] - betas[asset] * market_curr

    neutral_ic = f.corr(r_neutral, method="spearman")

    return neutral_ic if not np.isnan(neutral_ic) else None, np.mean(
        list(betas.values())
    )


def _cross_sectional_neutral(
    factor_curr: pd.Series,
    ret_curr: pd.Series,
    market_ret: float,
    config: BetaNeutralConfig,
) -> tuple[float | None, float | None]:
    """截面中性化"""
    del config
    common = factor_curr.index.intersection(ret_curr.index)
    if len(common) < 10:
        return None, None

    f = factor_curr[common]
    r = ret_curr[common]

    # 截面回归：r = a + b * f + c * market + e
    # 这里简化：直接用市场收益率中性化
    r_neutral = r - market_ret
    neutral_ic = f.corr(r_neutral, method="spearman")

    return neutral_ic if not np.isnan(neutral_ic) else None, 1.0


def _residual_neutral(
    factor_window: pd.DataFrame,
    ret_window: pd.DataFrame,
    market_window: pd.Series,
    factor_curr: pd.Series,
    ret_curr: pd.Series,
    config: BetaNeutralConfig,
) -> tuple[float | None, float | None]:
    """残差中性化：使用因子残差作为中性化因子"""
    common = factor_window.columns.intersection(ret_window.columns)
    if len(common) < 10:
        return None, None

    # 计算因子残差：factor = alpha + beta * market + residual
    residuals = {}
    betas = {}
    market_returns = market_window.dropna()

    for asset in common:
        f_asset = factor_window[asset].dropna()
        common_dates = f_asset.index.intersection(market_returns.index)
        if len(common_dates) < 10:
            continue

        y = f_asset.loc[common_dates]
        x = market_returns.loc[common_dates]

        try:
            X = np.column_stack([np.ones(len(x)), x])
            coeff = np.linalg.lstsq(X, y, rcond=None)[0]
            beta = coeff[1] if len(coeff) > 1 else 1.0
            if config.clip_beta:
                beta = np.clip(beta, *config.beta_clip_range)
            betas[asset] = beta
            residuals[asset] = y - coeff[0] - beta * x
        except Exception:
            betas[asset] = 1.0
            residuals[asset] = f_asset - f_asset.mean()

    if not residuals:
        return None, None

    avg_beta = np.mean(list(betas.values()))

    # 当期残差
    common_curr = factor_curr.index.intersection(ret_curr.index)
    if len(common_curr) < 10:
        return None, None

    # 简化：直接使用因子值作为中性化因子
    f = factor_curr[common_curr]
    r = ret_curr[common_curr]

    neutral_ic = f.corr(r, method="spearman")

    return neutral_ic if not np.isnan(neutral_ic) else None, avg_beta


def compute_beta_neutral_factor(
    factor: pd.Series,
    market_returns: pd.Series,
    config: BetaNeutralConfig | None = None,
) -> tuple[pd.Series, float]:
    """计算 β 中性化因子 (便捷函数)"""
    config = config or BetaNeutralConfig()
    common = factor.index.intersection(market_returns.index)

    if len(common) < 20:
        return factor, 1.0

    factor[common]
    m = market_returns[common]

    # 回归
    X = np.column_stack([np.ones(len(m)), m])
    coeff = np.linalg.lstsq(X, factor[common], rcond=None)[0]
    beta = coeff[1]

    if config.clip_beta:
        beta = np.clip(beta, *config.beta_clip_range)

    # 残差
    residual = factor[common] - coeff[0] - beta * m

    result = pd.Series(index=factor.index, dtype=float)
    result[common] = residual
    result = result.reindex(factor.index).ffill()

    return result, float(beta)


def compute_beta_adjusted_ic(
    factor: pd.Series,
    forward_returns: pd.Series,
    market_returns: pd.Series,
    window: int = 60,
) -> tuple[float, float, float]:
    """计算 β 调整后 IC (便捷函数)"""
    common = factor.index.intersection(forward_returns.index).intersection(
        market_returns.index
    )
    common = common[common >= common[0] + pd.Timedelta(days=window)]

    if len(common) < window + 10:
        return 0, 0, 1.0

    ics = []
    betas = []

    for date in common:
        idx = common.get_loc(date)
        start_idx = idx - window

        f_window = factor.iloc[start_idx:idx]
        forward_returns.iloc[start_idx:idx]
        m_window = market_returns.iloc[start_idx:idx]

        # 当期
        f_curr = factor[date]
        r_curr = forward_returns[date]

        # 简化 β 调整
        X = np.column_stack([np.ones(len(m_window)), m_window])
        try:
            beta = np.linalg.lstsq(X, f_window, rcond=None)[0][1]
            betas.append(beta)

            r_neutral = r_curr - beta * market_returns[date]
            ic = np.corrcoef([f_curr], [r_neutral])[0, 1]
            ics.append(ic)
        except Exception:
            continue

    if len(ics) < 10:
        return 0, 0, 1.0

    neutral_ic = np.nanmean(ics)
    avg_beta = np.nanmean(betas)
    raw_ic = factor[common].corr(forward_returns[common], method="spearman")

    return float(raw_ic), float(neutral_ic), float(avg_beta)


__all__ = [
    "BetaNeutralConfig",
    "BetaNeutralICResult",
    "compute_beta_neutral_ic",
    "rolling_beta_panel",
    "compute_beta_neutral_factor",
    "compute_beta_adjusted_ic",
]
