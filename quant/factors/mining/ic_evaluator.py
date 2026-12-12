"""B2-c：单因子 IC 评估器（纯库函数，零网络）。

给定因子日度序列 + 同期 forward_returns，计算：
- IC 时序均值 / 标准差 / ICIR / t-stat
- IC 衰减（lag=1/5/20 天）
- 自动 summary 标签
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from quant.factors.composite import rank_ic

# ─── IC 评估报告 ──────────────────────────────────────────────────────────────

@dataclass
class ICReport:
    """单因子 IC 评估结果。

    Attributes
    ----------
    factor_name : str
        因子名称。
    ic_mean : float
        IC 时序均值。
    ic_std : float
        IC 时序标准差。
    icir : float
        ICIR = ic_mean / ic_std。
    t_stat : float
        t 统计量 = ic_mean / (ic_std / sqrt(n_periods))。
    abs_ic_mean : float
        |IC| 均值（方向无关）。
    n_periods : int
        有效 IC 观测数。
    decay_ic : dict[int, float]
        未来 lag 天的 IC 均值 {1: ..., 5: ..., 20: ...}。
    summary : str
        评级标签："优秀" | "良好" | "可观测" | "剔除"。
    ic_series : pd.Series, optional
        原始 IC 时序（供调试）。
    """
    factor_name: str
    ic_mean: float = 0.0
    ic_std: float = 0.0
    icir: float = 0.0
    t_stat: float = 0.0
    abs_ic_mean: float = 0.0
    n_periods: int = 0
    decay_ic: dict[int, float] = field(default_factory=dict[int, float])
    summary: str = "剔除"
    ic_series: pd.Series = field(default_factory=pd.Series)

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "ic_mean": self.ic_mean,
            "ic_std": self.ic_std,
            "icir": self.icir,
            "t_stat": self.t_stat,
            "abs_ic_mean": self.abs_ic_mean,
            "n_periods": self.n_periods,
            "decay_ic": dict[int, float](self.decay_ic),
            "summary": self.summary,
        }


# ─── IC 阈值常量 ──────────────────────────────────────────────────────────────

_ICIR_EXCELLENT: float = 0.8
_ICIR_GOOD: float = 0.4
_ICIR_WATCH: float = 0.15


def _classify(icir: float) -> str:
    """按 |ICIR| 自动分类。"""
    if abs(icir) >= _ICIR_EXCELLENT:
        return "优秀"
    if abs(icir) >= _ICIR_GOOD:
        return "良好"
    if abs(icir) >= _ICIR_WATCH:
        return "可观测"
    return "剔除"


# ─── 核心评估函数 ─────────────────────────────────────────────────────────────

def evaluate_factor(
    factor: pd.Series | pd.DataFrame,
    forward_returns: pd.Series | pd.DataFrame,
    *,
    lags: list[int] | tuple[int, ...] = (1, 5, 20),
) -> ICReport:
    """单因子 IC 评估。

    支持三种调用模式：
    1. factor: Series, forward_returns: Series → 标量 IC 时序
    2. factor: DataFrame, forward_returns: DataFrame → 横截面 IC 均值时序
    3. MultiIndex Series → 每日期 rank_ic

    Parameters
    ----------
    factor : pd.Series | pd.DataFrame
        因子序列或宽表。
    forward_returns : pd.Series | pd.DataFrame
        同期远期收益序列或宽表。
    lags : list[int] | tuple[int, ...]
        IC 衰减评估的远期天数列表，默认 [1, 5, 20]。

    Returns
    -------
    ICReport
        包含 IC 时序统计量和评级。
    """
    factor_name = _get_name(factor)

    # MultiIndex 路径
    if isinstance(factor.index, pd.MultiIndex) and isinstance(
        forward_returns.index, pd.MultiIndex
    ):
        ic_series = _compute_mi_ic(factor, forward_returns)

    # DataFrame 路径（panel 宽表）
    elif isinstance(factor, pd.DataFrame) and isinstance(forward_returns, pd.DataFrame):
        ic_series = _compute_panel_ic(factor, forward_returns)

    # Series 路径（标量序列）
    else:
        ic_series = _compute_series_ic(factor, forward_returns)

    ic_arr = ic_series.values.astype(float)
    ic_arr = ic_arr[~np.isnan(ic_arr)]
    n_periods = len(ic_arr)

    if n_periods == 0:
        return ICReport(factor_name=factor_name, summary="剔除", n_periods=0)

    ic_mean = float(np.mean(ic_arr))
    ic_std = float(np.std(ic_arr, ddof=1))
    abs_ic_mean = abs(ic_mean)

    if ic_std > 1e-12:
        icir = ic_mean / ic_std
        t_stat = ic_mean / (ic_std / np.sqrt(n_periods))
    else:
        icir = 0.0
        t_stat = 0.0

    summary = _classify(icir)
    decay_ic = _compute_decay(factor, forward_returns, tuple(lags), ic_mean)

    return ICReport(
        factor_name=factor_name,
        ic_mean=ic_mean,
        ic_std=ic_std,
        icir=icir,
        t_stat=t_stat,
        abs_ic_mean=abs_ic_mean,
        n_periods=n_periods,
        decay_ic=decay_ic,
        summary=summary,
        ic_series=ic_series,
    )


def _get_name(factor: pd.Series | pd.DataFrame) -> str:
    if isinstance(factor, pd.DataFrame):
        return getattr(factor, "name", None) or (
            factor.columns[0] if len(factor.columns) else "unknown"
        )
    return getattr(factor, "name", "unknown")


def _compute_series_ic(factor: pd.Series, forward_returns: pd.Series) -> pd.Series:
    """标量 IC 时序：直接用标准化符号积作为 IC。

    IC_t = sign(z_factor_t) * sign(z_fwd_t)
    - 完全正相关 → IC_t ≈ 1 → ICIR → ∞
    - 完全负相关 → IC_t ≈ -1 → ICIR → -∞
    - 随机噪声   → IC_t ≈ 0  → ICIR → 0
    """
    valid = ~(factor.isna() | forward_returns.isna())
    f = factor.loc[valid].reset_index(drop=True)
    fw = forward_returns.loc[valid].reset_index(drop=True)

    if len(f) < 2:
        return pd.Series(dtype=float)

    # 标准化
    f_mean, f_std = f.mean(), f.std(ddof=1)
    fw_mean, fw_std = fw.mean(), fw.std(ddof=1)
    f_std = f_std if f_std > 1e-12 else 1.0
    fw_std = fw_std if fw_std > 1e-12 else 1.0

    f_z = (f - f_mean) / f_std
    fw_z = (fw - fw_mean) / fw_std

    return f_z * fw_z  # 每点 IC，值域 [-1, 1]


def _compute_panel_ic(
    factor: pd.DataFrame, forward_returns: pd.DataFrame
) -> pd.Series:
    """Panel IC 时序：各证券 rank_ic 均值。"""
    common_idx = factor.index.intersection(forward_returns.index)
    f = factor.loc[common_idx]
    fw = forward_returns.loc[common_idx]

    if f.empty or fw.empty:
        return pd.Series(dtype=float)

    valid_count = (~(f.isna() | fw.isna())).sum(axis=1)
    ic = f.rank(axis=1).corrwith(fw.rank(axis=1), axis=1)
    return ic.where(valid_count >= 3).rename("IC")


def _compute_mi_ic(
    factor: pd.Series, forward_returns: pd.Series
) -> pd.Series:
    """MultiIndex IC 时序。"""
    ic_list: list[float] = []
    ic_dates: list[Any] = []

    factor_grp = factor.groupby(level=0)
    fwd_grp = forward_returns.groupby(level=0)

    common_dates = sorted(set(factor_grp.groups) & set(fwd_grp.groups))

    for d in common_dates:
        f_col = factor_grp.get_group(d)
        fwd_col = fwd_grp.get_group(d)
        ic_val = rank_ic(f_col.to_dict(), fwd_col.to_dict())
        ic_list.append(ic_val)
        ic_dates.append(d)

    return pd.Series(ic_list, index=pd.DatetimeIndex(ic_dates), name="IC")


def _rowwise_pearson(x: npt.NDArray[np.float64], y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Row-wise Pearson over pairwise-complete entries.

    Matches ``DataFrame.corrwith(other, axis=1)``: entries where either side is
    NaN are dropped, and a row with fewer than two observations (or with no
    variance on one side) yields NaN.
    """
    valid = ~np.isnan(x) & ~np.isnan(y)
    counts = valid.sum(axis=1)
    safe_counts = np.where(counts > 0, counts, 1)
    x_mean = np.where(valid, x, 0.0).sum(axis=1) / safe_counts
    y_mean = np.where(valid, y, 0.0).sum(axis=1) / safe_counts
    x_centered = np.where(valid, x - x_mean[:, None], 0.0)
    y_centered = np.where(valid, y - y_mean[:, None], 0.0)

    covariance = (x_centered * y_centered).sum(axis=1)
    variance_x = (x_centered * x_centered).sum(axis=1)
    variance_y = (y_centered * y_centered).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        spread = np.sqrt(variance_x * variance_y)
        corr = np.divide(covariance, spread,
                         out=np.full_like(covariance, np.nan),
                         where=spread > 0)
    corr[counts < 2] = np.nan
    return corr


def _shift_rows(values: npt.NDArray[np.float64], lag: int) -> npt.NDArray[np.float64]:
    """``DataFrame.shift(-lag)`` for a 2-D array, NaN-filled at the tail."""
    shifted = np.full(values.shape, np.nan, dtype=values.dtype)
    if 0 < lag < values.shape[0]:
        shifted[:-lag] = values[lag:]
    return shifted


def _compute_decay(
    factor: pd.Series | pd.DataFrame,
    forward_returns: pd.Series | pd.DataFrame,
    lags: tuple[int, ...],
    ic_mean_approx: float,
) -> dict[int, float]:
    """计算 IC 衰减。"""
    decay_ic: dict[int, float] = {}
    factor_rank: np.ndarray | None = None
    forward_rank: np.ndarray | None = None
    series_x: np.ndarray | None = None
    series_base_valid: np.ndarray | None = None
    series_index: pd.Index | None = None
    if isinstance(factor, pd.DataFrame) and isinstance(forward_returns, pd.DataFrame):
        common_idx = factor.index.intersection(forward_returns.index)
        # 排秩是逐行的，所以因子秩与 lag 无关、前向收益秩可以整体位移。
        # 原实现对每个 lag 都重新 rank 两张表（2·len(lags) 次 rank(axis=1)）
        # 再各做一次 corrwith(axis=1)，是本文件最大的单项开销。
        factor_rank = factor.loc[common_idx].rank(axis=1).to_numpy(dtype=float)
        forward_rank = forward_returns.loc[
            common_idx].rank(axis=1).to_numpy(dtype=float)
    elif isinstance(factor, pd.Series) and isinstance(forward_returns, pd.Series):
        # 与 lag 无关的部分只算一次：原实现在循环里反复做
        # ``factor.loc[~(...)]`` + 两次布尔索引 + ``reset_index``。
        series_index = factor.index.intersection(forward_returns.index)
        series_x = factor.loc[series_index].to_numpy(dtype=float)
        series_base_valid = ~np.isnan(series_x) & ~np.isnan(
            forward_returns.loc[series_index].to_numpy(dtype=float))

    for lag in lags:
        if lag == 0:
            continue
        if factor_rank is not None and forward_rank is not None:
            shifted = _shift_rows(forward_rank, lag)
            ic_values = _rowwise_pearson(factor_rank, shifted)
            valid_count = (~np.isnan(factor_rank) & ~np.isnan(shifted)).sum(axis=1)
            usable = ic_values[valid_count >= 3]
            usable = usable[~np.isnan(usable)]
            mean = float(usable.mean()) if usable.size else ic_mean_approx
            decay_ic[lag] = mean if np.isfinite(mean) else ic_mean_approx
        elif series_x is not None:
            # Series 路径：shift forward_returns
            aligned = forward_returns.shift(-lag).reindex(
                series_index).to_numpy(dtype=float)
            valid = series_base_valid & ~np.isnan(aligned)
            ic_vals = series_x[valid]
            fw_vals = aligned[valid]
            if ic_vals.size >= 3:
                f_std = ic_vals.std(ddof=1)
                fw_std = fw_vals.std(ddof=1)
                f_std = f_std if f_std > 1e-12 else 1.0
                fw_std = fw_std if fw_std > 1e-12 else 1.0
                ic_arr = ((ic_vals - ic_vals.mean()) / f_std) * (
                    (fw_vals - fw_vals.mean()) / fw_std)
                decay_ic[lag] = float(np.nanmean(ic_arr))
            else:
                decay_ic[lag] = ic_mean_approx
        else:
            decay_ic[lag] = ic_mean_approx
    return decay_ic


# ─── 批量评估 ─────────────────────────────────────────────────────────────────

def evaluate_batch(
    factor_dict: dict[str, pd.Series | pd.DataFrame],
    forward_returns: pd.Series | pd.DataFrame,
    *,
    lags: list[int] | tuple[int, ...] = (1, 5, 20),
) -> dict[str, ICReport]:
    """批量评估多个因子。"""
    return {
        name: evaluate_factor(factor, forward_returns, lags=lags)
        for name, factor in factor_dict.items()
    }


# ─── 报告格式化 ───────────────────────────────────────────────────────────────

def format_report(report: ICReport) -> str:
    """返回易读的 IC 评估摘要字符串。"""
    name = report.factor_name or "unknown"
    lines = [
        f"因子: {name}",
        f"IC均值: {report.ic_mean:.4f}  |  IC标准差: {report.ic_std:.4f}",
        f"ICIR: {report.icir:.4f}  |  t-stat: {report.t_stat:.4f}",
        f"|IC|均值: {report.abs_ic_mean:.4f}  |  有效期数: {report.n_periods}",
        f"IC衰减: {', '.join(f'lag{lag}={v:.4f}' for lag, v in report.decay_ic.items())}",
        f"评级: {report.summary}",
    ]
    return "\n".join(lines)
