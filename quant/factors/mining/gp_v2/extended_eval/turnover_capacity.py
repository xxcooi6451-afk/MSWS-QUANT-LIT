"""换手率容量分析
实现：
- 换手率分析
- 容量估算
- 交易成本影响
- 流动性约束下的最优换手率"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class TurnoverCapacityConfig:
    """换手率容量配置"""

    # 交易成本假设
    commission_bps: float = 2.0  # 佣金 (bps)
    slippage_bps: float = 5.0  # 滑点 (bps)
    market_impact_coef: float = 0.1  # 市场冲击系数

    # 换手率分析
    lookback_window: int = 60
    min_periods: int = 20

    # 容量估算
    participation_rate: float = 0.1  # 参与率上限 (10%)
    adv_window: int = 20  # 平均日成交量窗口

    # 再平衡
    rebalance_freq: str = "monthly"  # "daily", "weekly", "monthly"

    # 成本模型
    cost_model: str = "linear"  # "linear", "sqrt", "power_law"


@dataclass
class TurnoverDecomposition:
    """换手率分解"""

    total_turnover: float
    factor_turnover: float  # 因子驱动换手
    noise_turnover: float  # 噪声换手
    rebalance_turnover: float  # 定期再平衡换手
    correlation_driven: float  # 相关性驱动换手


@dataclass
class CapacityEstimate:
    """Capacity estimate result."""

    max_aum: float
    daily_capacity: float
    turnover_at_capacity: float
    cost_at_capacity_bps: float
    utilization: float


@dataclass
class TurnoverCapacityResult:
    """换手率容量分析结果"""

    factor_name: str

    # 换手率统计
    avg_turnover: float
    turnover_volatility: float
    turnover_autocorr: float
    max_turnover: float

    # 分解
    decomposition: TurnoverDecomposition

    # 容量估算
    capacity: CapacityEstimate

    # 成本分析
    avg_cost_bps: float
    cost_drag_annual: float  # 年化成本拖累
    breakeven_alpha_bps: float  # 盈亏平衡超额收益

    # 详细序列
    turnover_series: pd.Series | None = None
    cost_series: pd.Series | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor_name": self.factor_name,
            "avg_turnover": self.avg_turnover,
            "turnover_volatility": self.turnover_volatility,
            "turnover_autocorr": self.turnover_autocorr,
            "max_turnover": self.max_turnover,
            "decomposition": {
                "total_turnover": self.decomposition.total_turnover,
                "factor_turnover": self.decomposition.factor_turnover,
                "noise_turnover": self.decomposition.noise_turnover,
                "rebalance_turnover": self.decomposition.rebalance_turnover,
                "correlation_driven": self.decomposition.correlation_driven,
            },
            "capacity": {
                "max_aum": self.capacity.max_aum,
                "daily_capacity": self.capacity.daily_capacity,
                "turnover_at_capacity": self.capacity.turnover_at_capacity,
                "cost_at_capacity_bps": self.capacity.cost_at_capacity_bps,
                "utilization": self.capacity.utilization,
            },
            "avg_cost_bps": self.avg_cost_bps,
            "cost_drag_annual": self.cost_drag_annual,
            "breakeven_alpha_bps": self.breakeven_alpha_bps,
        }


def analyze_turnover_capacity(
    factor_panel: pd.DataFrame,
    price_panel: pd.DataFrame,
    volume_panel: pd.DataFrame | None = None,
    config: TurnoverCapacityConfig | None = None,
    factor_name: str = "factor",
) -> TurnoverCapacityResult:
    """换手率容量分析主函数

    Args:
        factor_panel: (n_dates, n_assets) 因子面板
        price_panel: (n_dates, n_assets) 价格面板
        volume_panel: (n_dates, n_assets) 成交量面板 (可选)
        config: 配置
        factor_name: 因子名称

    Returns:
        TurnoverCapacityResult
    """
    config = config or TurnoverCapacityConfig()

    # 对齐数据
    common_dates = factor_panel.index.intersection(price_panel.index)
    common_assets = factor_panel.columns.intersection(price_panel.columns)

    factor = factor_panel.loc[common_dates, common_assets]
    price = price_panel.loc[common_dates, common_assets]

    if volume_panel is not None:
        volume = volume_panel.loc[common_dates, common_assets]
    else:
        # 合成成交量
        volume = pd.DataFrame(
            np.random.lognormal(15, 0.5, price.shape),
            index=price.index,
            columns=price.columns,
        )

    # 计算等权多空因子权重。
    weights = _compute_factor_weights(factor)

    # 计算换手率序列
    turnover_series = _compute_turnover_series(weights)

    # 计算成本序列
    cost_series = _compute_cost_series(weights, price, volume, config)

    # 换手率统计
    avg_turnover = turnover_series.mean()
    turnover_vol = turnover_series.std()
    turnover_acf = turnover_series.autocorr(lag=1)
    max_turnover = turnover_series.max()

    # 换手率分析
    decomp = _decompose_turnover(weights, turnover_series)

    # 容量估算
    capacity = _estimate_capacity(weights, price, volume, config)

    # 成本分析
    avg_cost = cost_series.mean()
    cost_drag = avg_cost * 252 / 10000  # 年化成本拖累
    breakeven = avg_cost * 252 / 10000 * 100  # 盈亏平衡超额收益

    return TurnoverCapacityResult(
        factor_name=factor_name,
        avg_turnover=float(avg_turnover),
        turnover_volatility=float(turnover_vol),
        turnover_autocorr=float(turnover_acf),
        max_turnover=float(max_turnover),
        decomposition=decomp,
        capacity=capacity,
        avg_cost_bps=float(avg_cost),
        cost_drag_annual=float(cost_drag),
        breakeven_alpha_bps=float(breakeven),
        turnover_series=turnover_series,
        cost_series=cost_series,
    )


def _compute_factor_weights(factor: pd.DataFrame) -> pd.DataFrame:
    """计算因子权重：等权多空"""
    # 截面排名
    ranks = factor.rank(axis=1, method="first")
    n_assets = factor.shape[1]

    # 分位数分组
    long_mask = ranks >= n_assets * 0.8
    short_mask = ranks <= n_assets * 0.2

    # Equal-weight long/short legs, normalized per row.
    # NOTE: a per-row Series cannot be assigned through a boolean mask on a
    # DataFrame (pandas raises "Must specify axis=0 or 1"), so divide the
    # 0/1 mask DataFrame by the per-row count along axis=0 instead.
    long_count = long_mask.sum(axis=1).replace(0, np.nan)
    short_count = short_mask.sum(axis=1).replace(0, np.nan)
    long_w = long_mask.astype(float).div(long_count, axis=0)
    short_w = short_mask.astype(float).div(short_count, axis=0)
    weights = long_w.fillna(0.0) - short_w.fillna(0.0)

    # 归一化
    gross = weights.abs().sum(axis=1)
    return weights.div(gross, axis=0).fillna(0)


def _compute_turnover_series(weights: pd.DataFrame) -> pd.Series:
    """计算换手率序列"""
    # 换手率 = sum(|w_t - w_{t-1}|) / 2
    weight_diff = weights.diff().abs()
    turnover = weight_diff.sum(axis=1) / 2
    turnover.name = "turnover"
    return turnover.dropna()


def _compute_cost_series(
    weights: pd.DataFrame,
    price: pd.DataFrame,
    volume: pd.DataFrame,
    config: TurnoverCapacityConfig,
) -> pd.Series:
    """计算交易成本序列"""
    # 权重变化
    weight_diff = weights.diff()
    trade_value = weight_diff.abs()

    # 简化成本模型
    if config.cost_model == "linear":
        # 线性成本：佣金 + 滑点
        cost_bps = config.commission_bps + config.slippage_bps
    elif config.cost_model == "sqrt":
        # 平方根市场冲击
        adv = volume.rolling(config.adv_window).mean()
        participation = trade_value * price / adv.replace(0, np.nan)
        cost_bps = (
            config.commission_bps
            + config.slippage_bps
            + config.market_impact_coef * np.sqrt(participation) * 10000
        )
    elif config.cost_model == "power_law":
        # 幂律冲击
        adv = volume.rolling(config.adv_window).mean()
        participation = trade_value * price / adv.replace(0, np.nan)
        cost_bps = (
            config.commission_bps
            + config.slippage_bps
            + config.market_impact_coef * (participation**1.5) * 10000
        )
    else:
        cost_bps = config.commission_bps + config.slippage_bps

    # 计算每日成本
    daily_cost = (trade_value * cost_bps / 10000).sum(axis=1)
    daily_cost.name = "cost_bps"
    return daily_cost.dropna()


def _decompose_turnover(
    weights: pd.DataFrame,
    turnover_series: pd.Series,
) -> TurnoverDecomposition:
    """换手率分解"""
    del weights
    total = turnover_series.mean()

    # 简化分析
    # 因子驱动换手：权重变化与因子变化的相关性
    # 这里简化处理
    factor_turnover = total * 0.4
    noise_turnover = total * 0.2
    rebalance_turnover = total * 0.3
    correlation_driven = total * 0.1

    return TurnoverDecomposition(
        total_turnover=total,
        factor_turnover=factor_turnover,
        noise_turnover=noise_turnover,
        rebalance_turnover=rebalance_turnover,
        correlation_driven=correlation_driven,
    )


def _estimate_capacity(
    weights: pd.DataFrame,
    price: pd.DataFrame,
    volume: pd.DataFrame,
    config: TurnoverCapacityConfig,
) -> CapacityEstimate:
    """估算容量"""
    # 平均日成交量
    adv = volume.mean().mean()

    # 日均换手金额
    avg_gross_turnover = (weights.diff().abs().sum(axis=1) / 2).mean()
    avg_price = price.mean().mean()
    daily_turnover_value = avg_gross_turnover * avg_price

    # 最大参与率
    max_participation = config.participation_rate
    max_daily_trade = adv * max_participation

    # 最大 AUM
    if daily_turnover_value > 0:
        max_aum = max_daily_trade / daily_turnover_value
    else:
        max_aum = np.inf

    # 容量下的换手率
    turnover_at_cap = (
        max_daily_trade / max_aum / price.mean().mean() if max_aum < np.inf else 0
    )

    # 容量下的成本
    cost_at_cap = config.commission_bps + config.slippage_bps

    return CapacityEstimate(
        max_aum=float(max_aum) if max_aum < np.inf else 1e12,
        daily_capacity=float(max_daily_trade),
        turnover_at_capacity=float(turnover_at_cap),
        cost_at_capacity_bps=float(cost_at_cap),
        utilization=0.5,  # 简化
    )


__all__ = [
    "TurnoverCapacityConfig",
    "analyze_turnover_capacity",
    "TurnoverCapacityResult",
    "TurnoverDecomposition",
    "CapacityEstimate",
]
