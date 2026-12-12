"""
投资组合评估模块

提供组合绩效评估指标、风险指标、归因分析
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant.backtest.performance import PerformanceEngine


@dataclass
class PortfolioMetrics:
    """组合绩效指标"""
    total_return: float = 0.0
    annual_return: float = 0.0
    excess_return: float = 0.0
    annual_volatility: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_duration: int = 0
    var_95: float = 0.0
    cvar_95: float = 0.0
    downside_volatility: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    omega_ratio: float = 0.0
    alpha: float = 0.0
    beta: float = 1.0
    information_ratio: float = 0.0
    tracking_error: float = 0.0
    up_capture: float = 0.0
    down_capture: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    turnover: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_return": self.total_return,
            "annual_return": self.annual_return,
            "excess_return": self.excess_return,
            "annual_volatility": self.annual_volatility,
            "max_drawdown": self.max_drawdown,
            "max_drawdown_duration": self.max_drawdown_duration,
            "var_95": self.var_95,
            "cvar_95": self.cvar_95,
            "downside_volatility": self.downside_volatility,
            "sharpe_ratio": self.sharpe_ratio,
            "sortino_ratio": self.sortino_ratio,
            "calmar_ratio": self.calmar_ratio,
            "omega_ratio": self.omega_ratio,
            "alpha": self.alpha,
            "beta": self.beta,
            "information_ratio": self.information_ratio,
            "tracking_error": self.tracking_error,
            "up_capture": self.up_capture,
            "down_capture": self.down_capture,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "avg_win": self.avg_win,
            "avg_loss": self.avg_loss,
            "turnover": self.turnover,
        }


def calculate_portfolio_metrics(
    returns: pd.Series,
    benchmark: pd.Series | None = None,
    risk_free_rate: float = 0.02,
    positions: pd.DataFrame | None = None,
) -> PortfolioMetrics:
    metrics = PortfolioMetrics()
    returns = returns.dropna()

    if len(returns) == 0:
        return metrics

    metrics.total_return = float((1 + returns).prod() - 1)
    metrics.annual_return = float((1 + metrics.total_return) ** (252 / len(returns)) - 1)
    metrics.annual_volatility = float(returns.std() * np.sqrt(252))

    equity = (1 + returns).cumprod()
    running_max = equity.expanding().max()
    drawdown = (equity - running_max) / running_max
    metrics.max_drawdown = float(drawdown.min())

    dd_duration = (drawdown == 0).astype(int)
    dd_groups = (dd_duration == 0).cumsum()
    dd_duration = drawdown.groupby(dd_groups).apply(len).max()
    metrics.max_drawdown_duration = int(dd_duration) if not pd.isna(dd_duration) else 0

    metrics.var_95 = float(returns.quantile(0.05))
    metrics.cvar_95 = float(returns[returns <= metrics.var_95].mean())
    downside_returns = returns[returns < 0]
    metrics.downside_volatility = float(downside_returns.std() * np.sqrt(252)) if len(downside_returns) > 0 else 0.0

    excess_return = metrics.annual_return - risk_free_rate
    metrics.excess_return = float(excess_return)
    metrics.sharpe_ratio = float(excess_return / metrics.annual_volatility) if metrics.annual_volatility > 0 else 0.0
    metrics.sortino_ratio = float(excess_return / metrics.downside_volatility) if metrics.downside_volatility > 0 else 0.0
    metrics.calmar_ratio = float(metrics.annual_return / abs(metrics.max_drawdown)) if metrics.max_drawdown != 0 else 0.0

    threshold = risk_free_rate / 252
    gains = returns[returns > threshold].sum()
    losses = abs(returns[returns < threshold].sum())
    metrics.omega_ratio = float(gains / losses) if losses > 0 else 0.0

    metrics.win_rate = float((returns > 0).mean())
    avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0.0
    avg_loss = returns[returns < 0].mean() if (returns < 0).any() else 0.0
    metrics.avg_win = float(avg_win)
    metrics.avg_loss = float(avg_loss)
    metrics.profit_factor = float(abs(avg_win / avg_loss)) if avg_loss != 0 else 0.0

    if positions is not None:
        weight_diff = positions.diff().abs()
        daily_turnover = weight_diff.sum(axis=1).mean()
        metrics.turnover = float(daily_turnover * 252)

    if benchmark is not None:
        common_dates = returns.index.intersection(benchmark.index)
        if len(common_dates) > 10:
            r_p = returns.loc[common_dates]
            r_b = benchmark.loc[common_dates]

            cov = np.cov(r_p, r_b)[0, 1]
            var_b = np.var(r_b)
            metrics.beta = float(cov / var_b) if var_b > 0 else 1.0
            metrics.alpha = float(r_p.mean() * 252 - metrics.beta * r_b.mean() * 252)

            active_return = r_p - r_b
            tracking_error = active_return.std() * np.sqrt(252)
            metrics.tracking_error = float(tracking_error)
            metrics.information_ratio = float(active_return.mean() * 252 / tracking_error) if tracking_error > 0 else 0.0

            up_periods = r_b > 0
            down_periods = r_b < 0

            if up_periods.any():
                up_capture = r_p[up_periods].mean() / r_b[up_periods].mean() if r_b[up_periods].mean() != 0 else 0
                metrics.up_capture = float(up_capture)

            if down_periods.any():
                down_capture = r_p[down_periods].mean() / r_b[down_periods].mean() if r_b[down_periods].mean() != 0 else 0
                metrics.down_capture = float(down_capture)

    return metrics


# 夏普 / Sortino 只允许 PerformanceEngine 持有实现（铁律 5），此处仅做别名导出。
sharpe_ratio = PerformanceEngine.sharpe_from_returns
sortino_ratio = PerformanceEngine.sortino_from_returns


def calmar_ratio(returns: pd.Series) -> float:
    annual_return = (1 + returns).prod() ** (252 / len(returns)) - 1
    equity = (1 + returns).cumprod()
    running_max = equity.expanding().max()
    max_dd = ((equity - running_max) / running_max).min()
    return float(annual_return / abs(max_dd)) if max_dd != 0 else 0.0


def max_drawdown(returns: pd.Series) -> float:
    equity = (1 + returns).cumprod()
    running_max = equity.expanding().max()
    drawdown = (equity - running_max) / running_max
    return float(drawdown.min())


def information_ratio(returns: pd.Series, benchmark: pd.Series) -> float:
    common = returns.index.intersection(benchmark.index)
    if len(common) < 10:
        return 0.0
    active = returns.loc[common] - benchmark.loc[common]
    te = active.std() * np.sqrt(252)
    return float(active.mean() * 252 / te) if te > 0 else 0.0


def beta(returns: pd.Series, benchmark: pd.Series) -> float:
    common = returns.index.intersection(benchmark.index)
    if len(common) < 10:
        return 1.0
    r_p = returns.loc[common]
    r_b = benchmark.loc[common]
    cov = np.cov(r_p, r_b)[0, 1]
    # ddof must match np.cov (ddof=1); using the population variance here made
    # beta biased by (n-1)/n, so a series regressed on itself gave ~1.004.
    var_b = np.var(r_b, ddof=1)
    return float(cov / var_b) if var_b > 0 else 1.0


def alpha(returns: pd.Series, benchmark: pd.Series, risk_free_rate: float = 0.02) -> float:
    del risk_free_rate
    b = beta(returns, benchmark)
    common = returns.index.intersection(benchmark.index)
    if len(common) < 10:
        return 0.0
    r_p = returns.loc[common]
    r_b = benchmark.loc[common]
    return float(r_p.mean() * 252 - b * r_b.mean() * 252)


def treynor_ratio(returns: pd.Series, benchmark: pd.Series, risk_free_rate: float = 0.02) -> float:
    b = beta(returns, benchmark)
    excess = returns.mean() * 252 - risk_free_rate
    return float(excess / b) if b != 0 else 0.0


def jensen_alpha(returns: pd.Series, benchmark: pd.Series, risk_free_rate: float = 0.02) -> float:
    return alpha(returns, benchmark, risk_free_rate)


def omega_ratio(returns: pd.Series, threshold: float = 0.0) -> float:
    gains = returns[returns > threshold].sum()
    losses = abs(returns[returns < threshold].sum())
    return float(gains / losses) if losses > 0 else 0.0


def tail_ratio(returns: pd.Series, percentile: float = 0.95) -> float:
    right_tail = returns.quantile(percentile)
    left_tail = returns.quantile(1 - percentile)
    return float(abs(right_tail / left_tail)) if left_tail != 0 else 0.0


def gain_to_pain_ratio(returns: pd.Series) -> float:
    gains = returns[returns > 0].sum()
    losses = abs(returns[returns < 0].sum())
    return float(gains / losses) if losses > 0 else 0.0


def profit_factor(returns: pd.Series) -> float:
    avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0
    avg_loss = returns[returns < 0].mean() if (returns < 0).any() else 0
    return float(abs(avg_win / avg_loss)) if avg_loss != 0 else 0.0


def win_rate(returns: pd.Series) -> float:
    return float((returns > 0).mean())


__all__ = [
    "PortfolioMetrics",
    "calculate_portfolio_metrics",
    "sharpe_ratio",
    "sortino_ratio",
    "calmar_ratio",
    "max_drawdown",
    "information_ratio",
    "beta",
    "alpha",
    "treynor_ratio",
    "jensen_alpha",
    "omega_ratio",
    "tail_ratio",
    "gain_to_pain_ratio",
    "profit_factor",
    "win_rate",
]
