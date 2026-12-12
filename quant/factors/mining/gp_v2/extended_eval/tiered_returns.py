"""分层收益分析

将因子按分位数分组，计算各分组的未来收益率表现，支持：
- 多空分层
- 分层收益统计
- 单调性检验
- 分层收益衰减
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from quant.backtest.performance import PerformanceEngine


@dataclass
class TieredReturnsConfig:
    """分层收益分析配置"""

    n_quantiles: int = 10  # 分位数组数
    forward_periods: list[int] = field(
        default_factory=lambda: [1, 5, 10, 20]
    )  # 前瞻期数
    weighting: str = "equal"  # "equal", "value_weighted"
    min_periods: int = 20  # 最小样本量
    benchmark_neutral: bool = False  # 是否市场中性化
    transaction_cost: float = 0.0  # 交易成本


@dataclass
class QuantileStats:
    """单个分位数统计"""

    quantile: int
    mean_return: float
    std_return: float
    sharpe: float
    t_stat: float
    p_value: float
    count: int
    ic: float = 0.0
    ir: float = 0.0


@dataclass
class TieredReturnsResult:
    """分层收益分析结果"""

    factor_name: str
    n_quantiles: int
    forward_period: int
    quantile_stats: list[QuantileStats]

    # 整体指标
    ls_return: float  # 多空收益 (Q10 - Q1)
    ls_sharpe: float
    ls_t_stat: float
    ls_p_value: float

    # 单调性
    monotonicity: float  # Spearman 秩相关
    monotonicity_p: float

    # 分位数收益差
    quantile_spread: dict[str, float]  # Q10-Q1, Q9-Q2)

    # 收益衰减
    decay_half_life: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "n_quantiles": self.n_quantiles,
            "forward_period": self.forward_period,
            "quantile_stats": [
                {
                    "quantile": q.quantile,
                    "mean_return": q.mean_return,
                    "std_return": q.std_return,
                    "sharpe": q.sharpe,
                    "t_stat": q.t_stat,
                    "p_value": q.p_value,
                    "count": q.count,
                    "ic": q.ic,
                    "ir": q.ir,
                }
                for q in self.quantile_stats
            ],
            "ls_return": self.ls_return,
            "ls_sharpe": self.ls_sharpe,
            "ls_t_stat": self.ls_t_stat,
            "ls_p_value": self.ls_p_value,
            "monotonicity": self.monotonicity,
            "monotonicity_p": self.monotonicity_p,
            "quantile_spread": self.quantile_spread,
            "decay_half_life": self.decay_half_life,
        }


def analyze_tiered_returns(
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    config: TieredReturnsConfig | None = None,
    factor_name: str = "factor",
) -> dict[int, TieredReturnsResult]:
    """分层收益分析主函数

    Args:
        factor_panel: (n_dates, n_assets) 因子面板
        forward_returns: (n_dates, n_assets) 前瞻收益率面板
        config: 分析配置
        factor_name: 因子名称

    Returns:
        Dict[forward_period, TieredReturnsResult]
    """
    config = config or TieredReturnsConfig()
    results = {}

    # 对齐数据
    common_dates = factor_panel.index.intersection(forward_returns.index)
    common_assets = factor_panel.columns.intersection(forward_returns.columns)

    factor_aligned = factor_panel.loc[common_dates, common_assets]
    returns_aligned = forward_returns.loc[common_dates, common_assets]

    for period in config.forward_periods:
        # 计算该前瞻期的收益
        period_returns = returns_aligned.shift(-period).iloc[:-period]
        factor_period = factor_aligned.iloc[:-period]

        result = _analyze_single_period(
            factor_period,
            period_returns,
            config,
            factor_name,
            period,
        )
        results[period] = result

    return results


def _rowwise_quantiles(
    values: np.ndarray,
    valid_mask: np.ndarray,
    positions: np.ndarray,
) -> np.ndarray:
    """行内分位数（线性插值），等价于 ``np.nanquantile(values, q, axis=1)``。

    ``np.nanquantile`` 传 ``axis=1`` 时内部是**逐行 Python 循环**
    （``_nanquantile_1d`` 每行调一次并各自排序）：在 300x100 面板上实测
    每个前瞻期要触发约 300 次内部调用，占扩展指标的 40%。这里改为
    "整块排一次序 + 按位置索引 + 线性插值"，插值写法对齐 numpy 的
    ``_lerp``（``t >= 0.5`` 时用 ``b - (b-a)*(1-t)``）以保证边界逐位一致。
    """
    ordered = np.sort(values, axis=1)  # NaN 排在最后，正好是无效单元
    last = np.maximum(valid_mask.sum(axis=1) - 1, 0)[:, None]
    index = last * np.asarray(positions, dtype=float)[None, :]
    low = np.minimum(np.floor(index).astype(np.intp), last)
    high = np.minimum(low + 1, last)
    frac = index - low
    lower = np.take_along_axis(ordered, low, axis=1)
    upper = np.take_along_axis(ordered, high, axis=1)
    delta = upper - lower
    # 与 numpy `_lerp` 同形：t >= 0.5 用 b - (b-a)*(1-t)，保证边界逐位一致。
    out = lower + delta * frac
    return np.where(frac >= 0.5, upper - delta * (1.0 - frac), out).T


def _quantile_bin_labels(
    block: np.ndarray,
    valid_mask: np.ndarray,
    edges: np.ndarray,
    row_valid: np.ndarray,
) -> np.ndarray:
    """把每行取值映射成与 ``pd.qcut(duplicates="drop")`` 一致的分位标签。

    原实现每行调一次 ``np.unique`` + ``np.searchsorted``（300 日账面就是
    300 次小数组调用，占分位打标一半时间）。这里用整块运算等价复现：

    * ``raw = #{edge < v}``（行内边界已排序，广播比较即可）；
    * 去重后的严格小于个数 ``c = raw - dup_prefix[raw]``，其中
      ``dup_prefix[i]`` 是前 i 条边界里的相邻重复个数（``cumsum`` + 错位）；
    * 标签 ``= clip(c, 1, 去重后边界数 - 1)``；
    * 边界去重后不足两条（各行取值全同）与不满足 ``min_periods`` 的行
      整体记为 0（排除），与 pandas 给全 NaN 的行为一致。

    ``edges`` 形状 ``(n_rows, n_quantiles + 1)``，按行非递减。
    """
    n_edges = edges.shape[1]
    raw = (edges[:, None, :] < block[:, :, None]).sum(axis=2)
    is_dup = np.zeros(edges.shape, dtype=np.int64)
    is_dup[:, 1:] = edges[:, 1:] == edges[:, :-1]
    cum = np.cumsum(is_dup, axis=1)
    dup_prefix = np.zeros_like(cum)
    dup_prefix[:, 1:] = cum[:, :-1]
    distinct_below = raw - np.take_along_axis(
        dup_prefix, np.clip(raw, 0, n_edges - 1), axis=1
    )
    upper = (n_edges - 1) - cum[:, -1]
    usable = row_valid & (upper >= 1)
    clipped = np.clip(distinct_below, 1, np.maximum(upper, 1)[:, None])
    return np.where(valid_mask & usable[:, None], clipped, 0).astype(np.int32)


def _quantile_labels(
    factor_values: np.ndarray,
    return_values: np.ndarray,
    n_quantiles: int,
    min_periods: int,
    chunk: int = 512,
) -> np.ndarray:
    """整面板分位打标，替代"逐日一次 ``pd.qcut``"。

    对每个交易日用与 ``pd.qcut(..., duplicates="drop")`` 相同的规则计算
    分位边界（线性插值），去重后按 ``(edge_i, edge_{i+1}]`` 左开右闭分箱。
    pandas 的分位边界与 ``np.nanquantile`` 逐位一致，唯一需要注意的差异是
    区间端点归属：取值恰好落在内部边界上时归入**下**一箱，因此这里用
    ``searchsorted(..., side="left") - 1`` 而不是 ``side="right"``。

    返回值为 1..k 的整数标签（``k <= n_quantiles``，重复边界被丢弃后可能
    变小），0 表示该单元被排除（因子或收益缺失、或当日有效样本不足）。
    边界退化到只剩一条（因子当日取值全同）时与 pandas 一致地整体排除。
    """
    mask = np.isfinite(factor_values) & np.isfinite(return_values)
    row_valid = mask.sum(axis=1) >= min_periods
    labels = np.zeros(factor_values.shape, dtype=np.int32)
    if not row_valid.any():
        return labels

    positions = np.linspace(0.0, 1.0, n_quantiles + 1)
    values = np.where(mask, factor_values, np.nan)
    n_dates = values.shape[0]

    for start in range(0, n_dates, chunk):
        stop = min(start + chunk, n_dates)
        block = values[start:stop]
        # 全 NaN 行会让 nanquantile 抛 "All-NaN slice" 警告；这些行本来
        # 就不满足 min_periods，填一个占位值后跳过即可。
        empty_rows = ~np.isfinite(block).any(axis=1)
        if empty_rows.any():
            block = block.copy()
            block[empty_rows, 0] = 0.0
        edges = _rowwise_quantiles(block, mask[start:stop], positions).T
        labels[start:stop] = _quantile_bin_labels(
            block, mask[start:stop], edges, row_valid[start:stop]
        )
    return labels


def _group_means_by_label(
    labels: np.ndarray,
    return_values: np.ndarray,
    n_quantiles: int,
    chunk: int = 512,
) -> dict[int, list[float]]:
    """按 (交易日, 分位标签) 求收益均值，等价于逐日 ``groupby(...).mean()``。

    只保留实际出现过的分组（与 ``groupby`` 丢弃空组的行为一致），并按
    交易日升序累积，保证下游 ``[-min_len:]`` 对齐多空收益时的顺序不变。
    """
    n_dates = labels.shape[0]
    valid = labels > 0
    counts = np.zeros((n_dates, n_quantiles), dtype=np.int64)
    totals = np.zeros((n_dates, n_quantiles), dtype=float)
    if valid.any():
        bins = np.arange(n_quantiles)
        filled = np.where(valid, return_values, 0.0)
        index = labels - 1
        for start in range(0, n_dates, chunk):
            stop = min(start + chunk, n_dates)
            one_hot = (index[start:stop, :, None] == bins) & valid[start:stop, :, None]
            counts[start:stop] = one_hot.sum(axis=1)
            totals[start:stop] = (one_hot * filled[start:stop, :, None]).sum(axis=1)

    quantile_returns: dict[int, list[float]] = {
        q: [] for q in range(1, n_quantiles + 1)
    }
    for q in range(1, n_quantiles + 1):
        present = counts[:, q - 1] > 0
        if present.any():
            quantile_returns[q] = list(totals[present, q - 1] / counts[present, q - 1])
    return quantile_returns


def _batch_ttest_1samp(
    arrays: list[np.ndarray | None],
) -> tuple[np.ndarray, np.ndarray]:
    """批量单样本 t 检验，等价加速版。

    ``scipy.stats.ttest_1samp`` 每次调用都要过 ``axis_nan_policy_wrapper``
    （签名检查 + 形状广播），单次约 0.5 ms；每个前瞻期有 ``n_quantiles``
    次调用，占该期 51% 的耗时。把各分位序列堆成 2 维、用 NaN 右填充 +
    ``nan_policy="omit"`` 一次算完，实测与逐个调用**逐位一致**且快约 7 倍。

    ``arrays`` 中 ``None`` 表示该分位样本不足，结果对应位置为 NaN。
    """
    t_out = np.full(len(arrays), np.nan)
    p_out = np.full(len(arrays), np.nan)
    rows = [a for a in arrays if a is not None]
    if not rows:
        return t_out, p_out
    padded = np.full((len(rows), max(row.size for row in rows)), np.nan)
    for i, row in enumerate(rows):
        padded[i, : row.size] = row
    t_arr, p_arr = stats.ttest_1samp(padded, 0.0, axis=1, nan_policy="omit")
    slot = 0
    for i, array in enumerate(arrays):
        if array is None:
            continue
        t_out[i] = t_arr[slot]
        p_out[i] = p_arr[slot]
        slot += 1
    return t_out, p_out


def _analyze_single_period(
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    config: TieredReturnsConfig,
    factor_name: str,
    period: int,
) -> TieredReturnsResult:
    """分析单个前瞻期

    分位数打标与分组均值都已下推到整块 numpy 运算：原实现对每个交易日
    调用一次 ``pd.qcut`` + ``Series.quantile``，在 270 日 x 150 资产的面板上
    实测单因子单期就要 6ms 级别（纯 pandas 调用开销），是扩展指标里最大
    的热点。这里改为"每期一次分位边界 + 一次广播打标 + 一次分组求和"，
    语义（含并列值下 ``duplicates="drop"`` 的降箱行为）保持逐位一致。
    """
    n_quantiles = config.n_quantiles
    factor_values = factor_panel.to_numpy(dtype=float)
    return_values = forward_returns.to_numpy(dtype=float)

    labels = _quantile_labels(
        factor_values, return_values, n_quantiles, config.min_periods
    )
    quantile_returns = _group_means_by_label(labels, return_values, n_quantiles)
    series = [np.array(quantile_returns[q]) for q in range(1, n_quantiles + 1)]
    usable = [s if len(s) >= config.min_periods else None for s in series]
    # t 检验合并成一次批量调用（见 `_batch_ttest_1samp`）。
    t_stats, p_values = _batch_ttest_1samp(usable)
    quantile_stats = _build_quantile_stats(series, usable, t_stats, p_values)

    # 多空收益
    q1_rets = np.array(quantile_returns[1])
    qn_rets = np.array(quantile_returns[n_quantiles])

    if len(q1_rets) > 0 and len(qn_rets) > 0:
        min_len = min(len(q1_rets), len(qn_rets))
        ls_rets = qn_rets[-min_len:] - q1_rets[-min_len:]
        ls_mean = np.mean(ls_rets)
        ls_sharpe = PerformanceEngine.sharpe_from_returns(ls_rets, ddof=1)
        ls_t, ls_p = stats.ttest_1samp(ls_rets, 0)
    else:
        ls_mean = ls_sharpe = ls_t = ls_p = 0.0

    # 单调性检验
    q_means = [qs.mean_return for qs in quantile_stats]
    monotonicity, mono_p = stats.spearmanr(range(1, n_quantiles + 1), q_means)

    # 分位数收益差
    quantile_spread = {
        f"Q{n_quantiles}-Q1": quantile_stats[-1].mean_return
        - quantile_stats[0].mean_return,
        f"Q{n_quantiles - 1}-Q2": quantile_stats[-2].mean_return
        - quantile_stats[1].mean_return
        if n_quantiles >= 4
        else 0,
    }

    return TieredReturnsResult(
        factor_name=factor_name,
        n_quantiles=n_quantiles,
        forward_period=period,
        quantile_stats=quantile_stats,
        ls_return=float(ls_mean),
        ls_sharpe=float(ls_sharpe),
        ls_t_stat=float(ls_t),
        ls_p_value=float(ls_p),
        monotonicity=float(monotonicity) if not np.isnan(monotonicity) else 0.0,
        monotonicity_p=float(mono_p) if not np.isnan(mono_p) else 1.0,
        quantile_spread=quantile_spread,
    )


def _build_quantile_stats(
    series: list[np.ndarray],
    usable: list[np.ndarray | None],
    t_stats: np.ndarray,
    p_values: np.ndarray,
) -> list[QuantileStats]:
    quantile_stats = []
    for index, rets in enumerate(series):
        quantile = index + 1
        if usable[index] is None:
            quantile_stats.append(
                QuantileStats(
                    quantile=quantile,
                    mean_return=0.0,
                    std_return=0.0,
                    sharpe=0.0,
                    t_stat=0.0,
                    p_value=1.0,
                    count=0,
                )
            )
            continue
        quantile_stats.append(
            QuantileStats(
                quantile=quantile,
                mean_return=float(np.mean(rets)),
                std_return=float(np.std(rets, ddof=1)),
                sharpe=float(PerformanceEngine.sharpe_from_returns(rets, ddof=1)),
                t_stat=float(t_stats[index]),
                p_value=float(p_values[index]),
                count=len(rets),
                ic=float("nan"),
                ir=float("nan"),
            )
        )
    return quantile_stats


def compute_quantile_returns(
    factor_values: pd.Series,
    forward_returns: pd.Series,
    n_quantiles: int = 10,
) -> pd.DataFrame:
    """计算单期分位数收益 (便捷函数)"""
    common = factor_values.index.intersection(forward_returns.index)
    f = factor_values[common]
    r = forward_returns[common]

    try:
        quantiles = pd.qcut(f, n_quantiles, labels=False, duplicates="drop") + 1
    except ValueError:
        ranks = f.rank(method="first")
        quantiles = pd.cut(ranks, n_quantiles, labels=False) + 1

    result = pd.DataFrame({"quantile": quantiles, "return": r})
    return (
        result.groupby("quantile")["return"].agg(["mean", "std", "count"]).reset_index()
    )


__all__ = [
    "TieredReturnsConfig",
    "analyze_tiered_returns",
    "TieredReturnsResult",
    "QuantileStats",
    "compute_quantile_returns",
]
