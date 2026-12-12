"""扩展因子评价指标 - M4: Extended Metrics。

提供：
- 分位/十分位收益分析 - 因子多空分层收益、单调性、分位差
- 换手率和容量指标 - 交易成本建模、容量估算、流动性风险
- 拥挤度/重叠度检测 - 因子相似度、拥挤度预警、重叠度分析
- 稳定性和鲁棒性评分 - IC 稳定性、参数敏感性、样本外表现
- 综合评分卡 - 多维度因子质量评分
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from quant.factors.mining.ic_evaluator import evaluate_factor

ParamEvaluator = Callable[[str, Any], pd.DataFrame]

# ─── 枚举与数据结构 ────────────────────────────────────────────────────────────

class FactorQuality(Enum):
    """因子质量等级。"""
    EXCELLENT = "excellent"      # 综合评分 > 80
    GOOD = "good"                # 60-80
    AVERAGE = "average"          # 40-60
    POOR = "poor"                # 20-40
    REJECT = "reject"            # < 20


@dataclass
class QuantileReturns:
    """分位收益分析结果。"""
    factor_name: str
    n_quantiles: int
    quantile_returns: pd.Series          # 各分位平均收益
    quantile_ic: pd.Series               # 各分位 IC
    long_short_return: float             # 多头-空头收益
    long_short_tstat: float              # 多空 t-stat
    monotonicity_score: float            # 单调性评分 (0-1)
    quantile_spread: float               # 分位差 (Q5-Q1 or Q10-Q1)
    turnover_by_quantile: pd.Series      # 各分位换手率

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "n_quantiles": self.n_quantiles,
            "quantile_returns": self.quantile_returns.to_dict(),
            "quantile_ic": self.quantile_ic.to_dict(),
            "long_short_return": self.long_short_return,
            "long_short_tstat": self.long_short_tstat,
            "monotonicity_score": self.monotonicity_score,
            "quantile_spread": self.quantile_spread,
            "turnover_by_quantile": self.turnover_by_quantile.to_dict(),
        }


@dataclass
class TurnoverMetrics:
    """换手率与容量指标。"""
    factor_name: str
    avg_turnover: float                  # 平均换手率
    turnover_vol: float                  # 换手率波动率
    max_turnover: float                  # 最大换手率
    capacity_estimate: float             # 容量估算 (按 10% 日成交量)
    liquidity_score: float               # 流动性评分 (0-1)
    transaction_cost_bps: float          # 交易成本 (bps)
    net_return_after_cost: float         # 扣除成本后收益

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "avg_turnover": self.avg_turnover,
            "turnover_vol": self.turnover_vol,
            "max_turnover": self.max_turnover,
            "capacity_estimate": self.capacity_estimate,
            "liquidity_score": self.liquidity_score,
            "transaction_cost_bps": self.transaction_cost_bps,
            "net_return_after_cost": self.net_return_after_cost,
        }


@dataclass
class CrowdingMetrics:
    """拥挤度与重叠度指标。"""
    factor_name: str
    similarity_to_peers: dict[str, float]    # 与同类因子相似度
    max_similarity: float                    # 最大相似度
    crowding_score: float                    # 拥挤度评分 (0-1, 越高越拥挤)
    overlap_ratio: float                     # 重叠度 (与前N因子重叠比例)
    crowded_warning: bool                    # 拥挤预警
    peer_factors: list[str]                  # 同类因子列表

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "similarity_to_peers": self.similarity_to_peers,
            "max_similarity": self.max_similarity,
            "crowding_score": self.crowding_score,
            "overlap_ratio": self.overlap_ratio,
            "crowded_warning": self.crowded_warning,
            "peer_factors": self.peer_factors,
        }


@dataclass
class StabilityMetrics:
    """稳定性与鲁棒性指标。"""
    factor_name: str
    ic_stability: float                    # IC 稳定性 (滚动 IC 相关性)
    param_sensitivity: float               # 参数敏感性 (参数扰动下的 IC 变化)
    out_of_sample_ic: float                # 样本外 IC
    subperiod_consistency: float           # 子周期一致性
    regime_stability: dict[str, float]     # 不同市场环境下的稳定性
    robustness_score: float                # 鲁棒性综合评分 (0-1)
    half_life_stability: float             # 半衰期稳定性

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "ic_stability": self.ic_stability,
            "param_sensitivity": self.param_sensitivity,
            "out_of_sample_ic": self.out_of_sample_ic,
            "subperiod_consistency": self.subperiod_consistency,
            "regime_stability": self.regime_stability,
            "robustness_score": self.robustness_score,
            "half_life_stability": self.half_life_stability,
        }


@dataclass
class FactorScoreCard:
    """因子综合评分卡。"""
    factor_name: str

    ic_score: float = 0.0
    quantile_score: float = 0.0
    turnover_score: float = 0.0
    crowding_score: float = 0.0
    stability_score: float = 0.0

    # 加权总分
    total_score: float = 0.0
    quality: FactorQuality = FactorQuality.REJECT

    # 详细指标
    quantile_metrics: QuantileReturns | None = None
    turnover_metrics: TurnoverMetrics | None = None
    crowding_metrics: CrowdingMetrics | None = None
    stability_metrics: StabilityMetrics | None = None

    # 权重配置
    weights: dict[str, float] = field(default_factory=lambda: {
        "ic": 0.30,
        "quantile": 0.20,
        "turnover": 0.15,
        "crowding": 0.15,
        "stability": 0.20,
    })

    def calculate_total(self) -> float:
        """计算加权总分。"""
        self.total_score = (
            self.ic_score * self.weights["ic"] +
            self.quantile_score * self.weights["quantile"] +
            self.turnover_score * self.weights["turnover"] +
            self.crowding_score * self.weights["crowding"] +
            self.stability_score * self.weights["stability"]
        )

        if self.total_score >= 80:
            self.quality = FactorQuality.EXCELLENT
        elif self.total_score >= 60:
            self.quality = FactorQuality.GOOD
        elif self.total_score >= 40:
            self.quality = FactorQuality.AVERAGE
        elif self.total_score >= 20:
            self.quality = FactorQuality.POOR
        else:
            self.quality = FactorQuality.REJECT

        return self.total_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "total_score": self.total_score,
            "quality": self.quality.value,
            "ic_score": self.ic_score,
            "quantile_score": self.quantile_score,
            "turnover_score": self.turnover_score,
            "crowding_score": self.crowding_score,
            "stability_score": self.stability_score,
            "weights": self.weights,
            "quantile_metrics": self.quantile_metrics.to_dict() if self.quantile_metrics else None,
            "turnover_metrics": self.turnover_metrics.to_dict() if self.turnover_metrics else None,
            "crowding_metrics": self.crowding_metrics.to_dict() if self.crowding_metrics else None,
            "stability_metrics": self.stability_metrics.to_dict() if self.stability_metrics else None,
        }


# ─── 分位收益分析 ────────────────────────────────────────────────────────────

def analyze_quantile_returns(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    n_quantiles: int = 5,
    holding_period: int = 5,
) -> QuantileReturns:
    """
    分位收益分析。

    Parameters
    ----------
    factor : pd.DataFrame
        因子值面板 (dates x assets)
    forward_returns : pd.DataFrame
        未来收益面板
    n_quantiles : int
        分位数 (5 或 10)
    holding_period : int
        持有期

    Returns
    -------
    QuantileReturns
        分位收益分析结果
    """
    del holding_period  # 前瞻收益已由调用方给定，保留旧签名。
    # 对齐
    common_dates = factor.index.intersection(forward_returns.index)
    common_assets = factor.columns.intersection(forward_returns.columns)
    factor = factor.loc[common_dates, common_assets]
    forward_returns = forward_returns.loc[common_dates, common_assets]

    len(common_dates)
    quantile_returns_list = []
    quantile_ic_list = []
    for date in common_dates:
        f_vals = factor.loc[date].dropna()
        r_vals = forward_returns.loc[date].reindex(f_vals.index).dropna()

        if len(f_vals) < n_quantiles * 3:
            continue

        common = f_vals.index.intersection(r_vals.index)
        if len(common) < n_quantiles * 3:
            continue

        f_vals = f_vals.loc[common]
        r_vals = r_vals.loc[common]

        # 分位分组
        try:
            quantiles = pd.qcut(f_vals, n_quantiles, labels=False, duplicates="drop")
        except ValueError:
            continue

        # 计算各分位收益
        q_returns = r_vals.groupby(quantiles).mean()
        quantile_returns_list.append(q_returns)

        # 分位 IC
        q_ic = f_vals.groupby(quantiles).apply(
            lambda x, returns=r_vals: (
                x.corr(returns.loc[x.index]) if len(x) > 2 else np.nan
            )
        )
        quantile_ic_list.append(q_ic)

        # 换手率 (简化：相邻期分位变化)
        # 这里简化处理，实际需要时序

    if not quantile_returns_list:
        return QuantileReturns(
            factor_name=factor.columns[0] if len(factor.columns) > 0 else "unknown",
            n_quantiles=n_quantiles,
            quantile_returns=pd.Series(dtype=float),
            quantile_ic=pd.Series(dtype=float),
            long_short_return=0.0,
            long_short_tstat=0.0,
            monotonicity_score=0.0,
            quantile_spread=0.0,
            turnover_by_quantile=pd.Series(dtype=float),
        )

    # 汇总
    mean_q_returns = pd.concat(quantile_returns_list, axis=1).mean(axis=1)
    mean_q_ic = pd.concat(quantile_ic_list, axis=1).mean(axis=1) if quantile_ic_list else pd.Series(dtype=float)

    # 多空收益
    long_short = mean_q_returns.iloc[-1] - mean_q_returns.iloc[0]

    # t-stat
    if len(quantile_returns_list) > 1:
        ls_values = [qr.iloc[-1] - qr.iloc[0] for qr in quantile_returns_list]
        ls_mean = np.mean(ls_values)
        ls_std = np.std(ls_values)
        ls_tstat = ls_mean / (ls_std / np.sqrt(len(ls_values))) if ls_std > 0 else 0
    else:
        ls_tstat = 0.0

    # 单调性评分 (Spearman 相关性)
    try:
        monotonicity, _ = stats.spearmanr(mean_q_returns.index, mean_q_returns.values)
        monotonicity = max(0, monotonicity) if not np.isnan(monotonicity) else 0
    except Exception:
        monotonicity = 0.0

    # 分位差
    quantile_spread = mean_q_returns.iloc[-1] - mean_q_returns.iloc[0]

    return QuantileReturns(
        factor_name=factor.columns[0] if len(factor.columns) > 0 else "unknown",
        n_quantiles=n_quantiles,
        quantile_returns=mean_q_returns,
        quantile_ic=mean_q_ic,
        long_short_return=long_short,
        long_short_tstat=ls_tstat,
        monotonicity_score=monotonicity,
        quantile_spread=quantile_spread,
        turnover_by_quantile=pd.Series(dtype=float),  # 简化
    )


# ─── 换手率与容量分析 ────────────────────────────────────────────────────────

def analyze_turnover_capacity(
    factor: pd.DataFrame,
    volume: pd.DataFrame,
    price: pd.DataFrame,
    n_quantiles: int = 5,
    participation_rate: float = 0.1,
    cost_bps: float = 10.0,
) -> TurnoverMetrics:
    """
    换手率与容量分析。

    Parameters
    ----------
    factor : pd.DataFrame
        因子值面板
    volume : pd.DataFrame
        成交量面板
    price : pd.DataFrame
        价格面板
    n_quantiles : int
        分位数
    participation_rate : float
        参与率 (占日成交量比例)
    cost_bps : float
        单边交易成本 (bps)

    Returns
    -------
    TurnoverMetrics
        换手率与容量指标
    """
    del n_quantiles  # 当前实现固定五分位，保留旧签名。
    # 对齐
    common_dates = factor.index.intersection(volume.index).intersection(price.index)
    common_assets = factor.columns.intersection(volume.columns).intersection(price.columns)
    if len(common_dates) < 2 or len(common_assets) < 10:
        return TurnoverMetrics(
            factor_name="unknown",
            avg_turnover=0.0,
            turnover_vol=0.0,
            max_turnover=0.0,
            capacity_estimate=0.0,
            liquidity_score=0.0,
            transaction_cost_bps=cost_bps,
            net_return_after_cost=0.0,
        )

    factor = factor.loc[common_dates, common_assets]
    volume = volume.loc[common_dates, common_assets]
    price = price.loc[common_dates, common_assets]

    # 计算分位持仓变化
    turnovers = []
    for i in range(1, len(common_dates)):
        date_prev = common_dates[i-1]
        date_curr = common_dates[i]

        f_prev = factor.loc[date_prev].dropna()
        f_curr = factor.loc[date_curr].dropna()

        common = f_prev.index.intersection(f_curr.index)
        if len(common) < 10:
            continue

        # 分位分配
        try:
            q_prev = pd.qcut(f_prev.loc[common], 5, labels=False, duplicates="drop")
            q_curr = pd.qcut(f_curr.loc[common], 5, labels=False, duplicates="drop")
        except ValueError:
            continue

        changes = (q_prev != q_curr).mean()
        turnovers.append(changes)

    if not turnovers:
        return TurnoverMetrics(
            factor_name="unknown",
            avg_turnover=0.0,
            turnover_vol=0.0,
            max_turnover=0.0,
            capacity_estimate=0.0,
            liquidity_score=0.0,
            transaction_cost_bps=cost_bps,
            net_return_after_cost=0.0,
        )

    avg_turnover = np.mean(turnovers)
    turnover_vol = np.std(turnovers)
    max_turnover = np.max(turnovers)

    # 容量估算：基于平均日成交量
    avg_daily_volume = volume.mean().mean()  # 平均每只股票日成交量
    avg_price = price.mean().mean()
    daily_turnover_value = avg_daily_volume * avg_price
    capacity = daily_turnover_value * participation_rate * len(common_assets) / avg_turnover if avg_turnover > 0 else 0

    # 流动性评分
    liquidity_score = min(1.0, capacity / 1e8)  # 1亿基准

    # 交易成本影响
    net_return_after_cost = -avg_turnover * cost_bps * 2 / 10000  # 双边成本

    return TurnoverMetrics(
        factor_name="unknown",
        avg_turnover=avg_turnover,
        turnover_vol=turnover_vol,
        max_turnover=max_turnover,
        capacity_estimate=capacity,
        liquidity_score=liquidity_score,
        transaction_cost_bps=cost_bps,
        net_return_after_cost=net_return_after_cost,
    )


# ─── 拥挤度与重叠度检测 ──────────────────────────────────────────────────────

def analyze_crowding_overlap(
    factor: pd.DataFrame,
    peer_factors: dict[str, pd.DataFrame],
    top_n: int = 10,
    similarity_threshold: float = 0.7,
) -> CrowdingMetrics:
    """
    拥挤度与重叠度检测。

    Parameters
    ----------
    factor : pd.DataFrame
        目标因子面板
    peer_factors : Dict[str, pd.DataFrame]
        同类因子字典 {name: factor_panel}
    top_n : int
        关注前N大分位重叠
    similarity_threshold : float
        相似度预警阈值

    Returns
    -------
    CrowdingMetrics
        拥挤度指标
    """
    del top_n  # 当前返回全部同类因子，保留旧签名。
    factor_name = factor.columns[0] if len(factor.columns) > 0 else "unknown"

    similarities = {}
    overlaps = {}
    for pname, pfactor in peer_factors.items():
        # 对齐
        common_dates = factor.index.intersection(pfactor.index)
        common_assets = factor.columns.intersection(pfactor.columns)

        if len(common_dates) < 20 or len(common_assets) < 20:
            continue

        f1 = factor.loc[common_dates, common_assets]
        f2 = pfactor.loc[common_dates, common_assets]

        ics = []
        for date in common_dates:
            f1_vals = f1.loc[date].dropna()
            f2_vals = f2.loc[date].reindex(f1_vals.index).dropna()
            common = f1_vals.index.intersection(f2_vals.index)
            if len(common) > 10:
                ic = f1_vals.loc[common].corr(f2_vals.loc[common], method="spearman")
                if not np.isnan(ic):
                    ics.append(ic)

        if ics:
            sim = np.mean(ics)
            similarities[pname] = sim

            # 重叠度：前 top_n 分位重叠比例
            # 简化：使用因子值相关性作为代理
            overlaps[pname] = max(0, sim)

    if not similarities:
        return CrowdingMetrics(
            factor_name=factor_name,
            similarity_to_peers={},
            max_similarity=0.0,
            crowding_score=0.0,
            overlap_ratio=0.0,
            crowded_warning=False,
            peer_factors=[],
        )

    max_sim = max(similarities.values())
    crowding_score = max_sim  # 简化：最大相似度即拥挤度
    overlap_ratio = np.mean(list(overlaps.values())) if overlaps else 0.0
    crowded_warning = max_sim > similarity_threshold

    return CrowdingMetrics(
        factor_name=factor_name,
        similarity_to_peers=similarities,
        max_similarity=max_sim,
        crowding_score=crowding_score,
        overlap_ratio=overlap_ratio,
        crowded_warning=crowded_warning,
        peer_factors=list(similarities.keys()),
    )


# ─── 稳定性与鲁棒性分析 ──────────────────────────────────────────────────────

def _full_sample_spearman(
    factor: pd.DataFrame, forward_returns: pd.DataFrame, param_name: str
) -> float:
    common_dates = factor.index.intersection(forward_returns.index)
    common_assets = factor.columns.intersection(forward_returns.columns)
    factor_mean = factor.loc[common_dates, common_assets].mean()
    return_mean = forward_returns.loc[common_dates, common_assets].mean()
    common = factor_mean.index.intersection(return_mean.index)
    if len(common) <= 10:
        raise ValueError(f"insufficient assets to evaluate parameter {param_name}")
    ic = factor_mean.loc[common].corr(return_mean.loc[common], method="spearman")
    if np.isnan(ic):
        raise ValueError(f"undefined IC while evaluating parameter {param_name}")
    return float(ic)


def _parameter_sensitivity(
    param_grid: dict[str, list],
    forward_returns: pd.DataFrame,
    param_evaluator: ParamEvaluator,
) -> float:
    sensitivities = []
    for param_name, values in param_grid.items():
        if not values:
            raise ValueError(f"param_grid values must not be empty for {param_name}")
        baseline_ic = None
        changes = []
        for value in values:
            param_factor = param_evaluator(param_name, value)
            if not isinstance(param_factor, pd.DataFrame):
                raise TypeError(
                    "param_evaluator must return a pandas DataFrame for "
                    f"{param_name}={value}; got {type(param_factor).__name__}"
                )
            ic = _full_sample_spearman(param_factor, forward_returns, param_name)
            if baseline_ic is None:
                baseline_ic = ic
            else:
                changes.append(abs(ic - baseline_ic))
        if changes:
            sensitivities.append(min(1.0, max(changes) / 2.0))
    return max(sensitivities, default=0.0)


def analyze_stability_robustness(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    param_grid: dict[str, list] | None = None,
    n_subperiods: int = 4,
    regime_indicator: pd.Series | None = None,
    param_evaluator: ParamEvaluator | None = None,
) -> StabilityMetrics:
    """
    稳定性与鲁棒性分析。

    Parameters
    ----------
    factor : pd.DataFrame
        因子面板
    forward_returns : pd.DataFrame
        未来收益面板
    param_grid : Dict[str, List]
        参数网格用于敏感性测试 {param_name: [values]}
    n_subperiods : int
        子周期分割数
    regime_indicator : pd.Series
        市场环境指标 (如波动率分位、趋势方向)

    Returns
    -------
    StabilityMetrics
        稳定性指标
    """
    factor_name = factor.columns[0] if len(factor.columns) > 0 else "unknown"

    # 对齐
    common_dates = factor.index.intersection(forward_returns.index)
    common_assets = factor.columns.intersection(forward_returns.columns)
    factor = factor.loc[common_dates, common_assets]
    forward_returns = forward_returns.loc[common_dates, common_assets]

    if len(common_dates) < 50:
        return StabilityMetrics(
            factor_name=factor_name,
            ic_stability=0.0,
            param_sensitivity=0.0,
            out_of_sample_ic=0.0,
            subperiod_consistency=0.0,
            regime_stability={},
            robustness_score=0.0,
            half_life_stability=0.0,
        )

    # 1. IC 稳定性 (滚动 IC 自相关)
    ic_series = []
    rolling_window = min(60, len(common_dates) // 3)
    for i in range(rolling_window, len(common_dates)):
        window_dates = common_dates[i-rolling_window:i]
        f_win = factor.loc[window_dates].mean()  # 简化：取均值
        r_win = forward_returns.loc[window_dates].mean()
        common = f_win.index.intersection(r_win.index)
        if len(common) > 10:
            ic = f_win.loc[common].corr(r_win.loc[common], method="spearman")
            if not np.isnan(ic):
                ic_series.append(ic)

    ic_stability = 0.0
    if len(ic_series) > 10:
        ic_series = pd.Series(ic_series)
        ic_stability = ic_series.autocorr(lag=1)
        if np.isnan(ic_stability):
            ic_stability = 0.0

    # 2. 参数敏感性
    param_sensitivity = 0.0
    if param_grid:
        if param_evaluator is None:
            raise ValueError("param_evaluator is required when param_grid is provided")
        param_sensitivity = _parameter_sensitivity(
            param_grid, forward_returns, param_evaluator
        )

    # 3. 样本外 IC (最后 30% 作为 OOS)
    split_idx = int(len(common_dates) * 0.7)
    common_dates[:split_idx]
    test_dates = common_dates[split_idx:]

    if len(test_dates) > 10:
        f_test = factor.loc[test_dates].mean()
        r_test = forward_returns.loc[test_dates].mean()
        common = f_test.index.intersection(r_test.index)
        if len(common) > 10:
            oos_ic = f_test.loc[common].corr(r_test.loc[common], method="spearman")
            out_of_sample_ic = oos_ic if not np.isnan(oos_ic) else 0.0
        else:
            out_of_sample_ic = 0.0
    else:
        out_of_sample_ic = 0.0

    # 4. 子周期一致性
    subperiod_ics = []
    period_len = len(common_dates) // n_subperiods
    for i in range(n_subperiods):
        start = i * period_len
        end = (i + 1) * period_len if i < n_subperiods - 1 else len(common_dates)
        pdates = common_dates[start:end]
        f_sub = factor.loc[pdates].mean()
        r_sub = forward_returns.loc[pdates].mean()
        common = f_sub.index.intersection(r_sub.index)
        if len(common) > 10:
            ic = f_sub.loc[common].corr(r_sub.loc[common], method="spearman")
            if not np.isnan(ic):
                subperiod_ics.append(ic)

    subperiod_consistency = 1.0 - np.std(subperiod_ics) if len(subperiod_ics) > 1 else 0.0
    subperiod_consistency = max(0, subperiod_consistency)

    # 5. 市场环境稳定性
    regime_stability = {}
    if regime_indicator is not None:
        regimes = pd.qcut(regime_indicator, 4, labels=["bear", "sideways", "bull", "strong_bull"], duplicates="drop")
        for regime_name in regimes.cat.categories:
            rdates = regimes[regimes == regime_name].index
            if len(rdates) > 20:
                f_reg = factor.loc[rdates].mean()
                r_reg = forward_returns.loc[rdates].mean()
                common = f_reg.index.intersection(r_reg.index)
                if len(common) > 10:
                    ic = f_reg.loc[common].corr(r_reg.loc[common], method="spearman")
                    regime_stability[regime_name] = ic if not np.isnan(ic) else 0.0

    # 6. 半衰期稳定性 (基于 IC 衰减)
    half_life_stability = 0.0
    # 简化占位

    # 综合鲁棒性评分
    robustness_score = np.mean([
        max(0, ic_stability),
        max(0, 1 - param_sensitivity),
        max(0, out_of_sample_ic),
        subperiod_consistency,
    ])

    return StabilityMetrics(
        factor_name=factor_name,
        ic_stability=ic_stability,
        param_sensitivity=param_sensitivity,
        out_of_sample_ic=out_of_sample_ic,
        subperiod_consistency=subperiod_consistency,
        regime_stability=regime_stability,
        robustness_score=robustness_score,
        half_life_stability=half_life_stability,
    )


def generate_factor_scorecard(
    factor: pd.DataFrame,
    forward_returns: pd.DataFrame,
    volume: pd.DataFrame | None = None,
    price: pd.DataFrame | None = None,
    peer_factors: dict[str, pd.DataFrame] | None = None,
    param_grid: dict[str, list] | None = None,
    regime_indicator: pd.Series | None = None,
    weights: dict[str, float] | None = None,
) -> FactorScoreCard:
    """
    生成因子综合评分卡。

    这是 M4 阶段的核心接口，整合所有维度指标生成综合评分。
    """
    del param_grid, regime_indicator  # 预留给后续敏感性/制度分析。
    factor.columns[0] if len(factor.columns) > 0 else "unknown"

    # 1. IC 评分
    ic_report = evaluate_factor(factor.mean(), forward_returns.mean())
    ic_score = min(100, max(0, 50 + 50 * ic_report.icir)) if ic_report.icir else 0

    # 2. 分位收益
    quantile_metrics = analyze_quantile_returns(factor, forward_returns)
    quantile_score = min(100, max(0,
        quantile_metrics.monotonicity_score * 50 +
        min(1, quantile_metrics.long_short_tstat / 3) * 50
    ))

    # 3. 换手率与容量
    turnover_metrics = None
    if volume is not None and price is not None:
        turnover_metrics = analyze_turnover_capacity(factor, volume, price)
        turnover_score = min(100, max(0, 100 - turnover_metrics.avg_turnover * 1000))
    else:
        turnover_score = 50  # 默认中性

    # 4. 拥挤度
    crowding_metrics = None
    if peer_factors:
        crowding_metrics = analyze_crowding_overlap(factor, peer_factors)
        crowding_score = min(100, max(0, 100 * (1 - crowding_metrics.crowding_score)))
    else:
        crowding_score = 50

    # 5. 稳定性
    stability_metrics = analyze_stability_robustness(factor, forward_returns)
    stability_score = min(100, max(0, stability_metrics.robustness_score * 100))

    # 创建评分卡
    scorecard = FactorScoreCard(
        factor_name=factor.columns[0] if len(factor.columns) > 0 else "unknown",
        ic_score=ic_score,
        quantile_score=quantile_score,
        turnover_score=turnover_score,
        crowding_score=crowding_score,
        stability_score=stability_score,
        quantile_metrics=quantile_metrics,
        turnover_metrics=turnover_metrics,
        crowding_metrics=crowding_metrics,
        stability_metrics=stability_metrics,
    )

    if weights:
        scorecard.weights.update(weights)

    scorecard.calculate_total()

    return scorecard


def batch_evaluate_factors(
    factors: dict[str, pd.DataFrame],
    forward_returns: pd.DataFrame,
    volume: pd.DataFrame | None = None,
    price: pd.DataFrame | None = None,
    peer_factors: dict[str, pd.DataFrame] | None = None,
    param_grid: dict[str, list] | None = None,
    regime_indicator: pd.Series | None = None,
    weights: dict[str, float] | None = None,
) -> list[FactorScoreCard]:
    """
    批量评估多个因子，返回评分卡列表 (按总分排序)。
    """
    del regime_indicator  # 预留给后续制度分析。
    scorecards = []
    for name, factor in factors.items():
        try:
            factor_df = factor if isinstance(factor, pd.DataFrame) else pd.DataFrame(factor)
            if factor_df.columns[0] != name:
                factor_df.columns = [name]

            scorecard = generate_factor_scorecard(
                factor_df, forward_returns, volume, price,
                peer_factors, param_grid, None, weights
            )
            scorecards.append(scorecard)
        except Exception as e:
            warnings.warn(f"Factor {name} evaluation failed: {e}", stacklevel=2)
            continue

    # 按总分降序排序
    scorecards.sort(key=lambda s: -s.total_score)
    return scorecards


def export_scorecards_to_dataframe(scorecards: list[FactorScoreCard]) -> pd.DataFrame:
    """导出评分卡为 DataFrame 便于分析。"""
    rows = []
    for sc in scorecards:
        row = {
            "factor_name": sc.factor_name,
            "total_score": sc.total_score,
            "quality": sc.quality.value,
            "ic_score": sc.ic_score,
            "quantile_score": sc.quantile_score,
            "turnover_score": sc.turnover_score,
            "crowding_score": sc.crowding_score,
            "stability_score": sc.stability_score,
        }
        if sc.quantile_metrics:
            row.update({
                "long_short_return": sc.quantile_metrics.long_short_return,
                "long_short_tstat": sc.quantile_metrics.long_short_tstat,
                "monotonicity": sc.quantile_metrics.monotonicity_score,
                "quantile_spread": sc.quantile_metrics.quantile_spread,
            })
        if sc.turnover_metrics:
            row.update({
                "avg_turnover": sc.turnover_metrics.avg_turnover,
                "capacity": sc.turnover_metrics.capacity_estimate,
                "liquidity_score": sc.turnover_metrics.liquidity_score,
            })
        if sc.crowding_metrics:
            row.update({
                "max_similarity": sc.crowding_metrics.max_similarity,
                "crowding_score": sc.crowding_metrics.crowding_score,
                "crowded_warning": sc.crowding_metrics.crowded_warning,
            })
        if sc.stability_metrics:
            row.update({
                "ic_stability": sc.stability_metrics.ic_stability,
                "oos_ic": sc.stability_metrics.out_of_sample_ic,
                "robustness": sc.stability_metrics.robustness_score,
            })
        rows.append(row)

    return pd.DataFrame(rows)


# ─── 导出 ────────────────────────────────────────────────────────────────────

__all__ = [
    # 数据结构
    "FactorQuality",
    "QuantileReturns",
    "TurnoverMetrics",
    "CrowdingMetrics",
    "StabilityMetrics",
    "FactorScoreCard",
    # 分析函数
    "analyze_quantile_returns",
    "analyze_turnover_capacity",
    "analyze_crowding_overlap",
    "analyze_stability_robustness",
    "generate_factor_scorecard",
    "batch_evaluate_factors",
    "export_scorecards_to_dataframe",
]
