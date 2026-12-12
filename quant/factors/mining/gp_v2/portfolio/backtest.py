"""
投资组合回测模块

提供组合回测框架、绩效评估、归因分析
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd


class BacktestFrequency(Enum):
    """回测频率"""
    DAILY = "D"
    WEEKLY = "W"
    MONTHLY = "M"
    QUARTERLY = "Q"
    YEARLY = "Y"


@dataclass
class PortfolioBacktestConfig:
    """回测配置"""
    start_date: str | None = None
    end_date: str | None = None
    initial_capital: float = 1e6
    rebalance_freq: BacktestFrequency = BacktestFrequency.MONTHLY
    transaction_cost: float = 0.001
    slippage: float = 0.0005
    benchmark: str | None = None
    risk_free_rate: float = 0.02
    max_weight: float = 0.3
    min_weight: float = 0.0
    long_only: bool = True
    lookback_window: int = 252
    min_periods: int = 60
    rolling_window: int = 252


@dataclass
class PortfolioBacktestResult:
    """回测结果"""
    portfolio_weights: pd.DataFrame
    portfolio_returns: pd.Series
    benchmark_returns: pd.Series | None
    positions: pd.DataFrame
    turnover: pd.Series
    costs: pd.Series
    net_returns: pd.Series
    equity_curve: pd.Series
    metrics: dict[str, float]
    attribution: dict[str, Any]
    config: PortfolioBacktestConfig

    def to_dict(self) -> dict[str, Any]:
        return {
            "portfolio_returns": self.portfolio_returns.to_dict(),
            "benchmark_returns": self.benchmark_returns.to_dict() if self.benchmark_returns is not None else None,
            "net_returns": self.net_returns.to_dict(),
            "equity_curve": self.equity_curve.to_dict(),
            "metrics": self.metrics,
            "attribution": self.attribution,
        }


class PortfolioBacktester:
    """投资组合回测器"""

    def __init__(self, config: PortfolioBacktestConfig | None = None):
        self.config = config or PortfolioBacktestConfig()
        self.weights_history: list[np.ndarray] = []
        self.returns_history: list[float] = []
        self.dates: list[pd.Timestamp] = []

    def run(
        self,
        factor_returns: pd.DataFrame,
        factor_panel: pd.DataFrame | None = None,
        returns_panel: pd.DataFrame | None = None,
        weight_func: Callable[..., Any] | None = None,
    ) -> PortfolioBacktestResult:

        del factor_panel, returns_panel
        returns = factor_returns.copy()
        if returns.index.tz is not None:
            returns.index = returns.index.tz_localize(None)

        if self.config.start_date:
            returns = returns[returns.index >= pd.Timestamp(self.config.start_date)]
        if self.config.end_date:
            returns = returns[returns.index <= pd.Timestamp(self.config.end_date)]

        benchmark_returns = None
        if self.config.benchmark and self.config.benchmark in returns.columns:
            benchmark_returns = returns[self.config.benchmark]
            returns = returns.drop(columns=[self.config.benchmark])

        if weight_func is not None:
            weights = self._generate_weights_dynamic(returns, weight_func)
        else:
            weights = self._generate_weights_static(returns)

        portfolio_returns = self._calculate_portfolio_returns(returns, weights)
        turnover = self._calculate_turnover(weights)
        costs = turnover * (self.config.transaction_cost + self.config.slippage)
        net_returns = portfolio_returns - costs
        equity_curve = (1 + net_returns).cumprod() * self.config.initial_capital
        metrics = self._calculate_metrics(net_returns, benchmark_returns)
        attribution = self._calculate_attribution(returns, weights, net_returns)
        positions = weights * equity_curve.shift(1).values[:, np.newaxis]

        return PortfolioBacktestResult(
            portfolio_weights=weights,
            portfolio_returns=portfolio_returns,
            benchmark_returns=benchmark_returns,
            positions=positions,
            turnover=turnover,
            costs=costs,
            net_returns=net_returns,
            equity_curve=equity_curve,
            metrics=metrics,
            attribution=attribution,
            config=self.config,
        )

    def _generate_weights_static(self, returns: pd.DataFrame) -> pd.DataFrame:
        n_factors = len(returns.columns)
        weight = 1.0 / n_factors
        return pd.DataFrame(
            np.full((len(returns), n_factors), weight),
            index=returns.index,
            columns=returns.columns
        )

    def _generate_weights_dynamic(
        self,
        returns: pd.DataFrame,
        weight_func: Callable[..., Any],
    ) -> pd.DataFrame:
        weights_list = []
        dates_list = []

        lookback = self.config.lookback_window
        rebalance_dates = self._get_rebalance_dates(returns.index)

        for date in rebalance_dates:
            hist_data = returns.loc[:date].tail(lookback)
            if len(hist_data) < self.config.min_periods:
                continue

            try:
                w = weight_func(hist_data)
                w = np.array(w)
                w = np.clip(w, self.config.min_weight, self.config.max_weight)
                if self.config.long_only:
                    w = np.maximum(w, 0)
                if w.sum() > 0:
                    w = w / w.sum()
                weights_list.append(w)
                dates_list.append(date)
            except Exception as e:
                print(f"Warning: Weight function failed at {date}: {e}")
                n = len(returns.columns)
                weights_list.append(np.ones(n) / n)
                dates_list.append(date)

        weights_df = pd.DataFrame(weights_list, index=dates_list, columns=returns.columns)
        return weights_df.reindex(returns.index).ffill().fillna(1.0 / len(returns.columns))


    def _get_rebalance_dates(self, dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
        freq_map = {
            BacktestFrequency.DAILY: "D",
            BacktestFrequency.WEEKLY: "W",
            BacktestFrequency.MONTHLY: "M",
            BacktestFrequency.QUARTERLY: "Q",
            BacktestFrequency.YEARLY: "Y",
        }
        freq = freq_map.get(self.config.rebalance_freq, "M")
        return dates.to_series().resample(freq).last().dropna().index

    def _calculate_portfolio_returns(
        self,
        returns: pd.DataFrame,
        weights: pd.DataFrame,
    ) -> pd.Series:
        common_dates = returns.index.intersection(weights.index)
        common_factors = returns.columns.intersection(weights.columns)

        if len(common_dates) == 0 or len(common_factors) == 0:
            return pd.Series(index=returns.index, dtype=float)

        r = returns.loc[common_dates, common_factors]
        w = weights.loc[common_dates, common_factors]

        w_shifted = w.shift(1)
        port_ret = (r * w_shifted).sum(axis=1)
        return port_ret.reindex(returns.index)


    def _calculate_turnover(self, weights: pd.DataFrame) -> pd.Series:
        weight_diff = weights.diff().abs()
        return weight_diff.sum(axis=1)

    def _calculate_metrics(
        self,
        returns: pd.Series,
        benchmark: pd.Series | None = None,
    ) -> dict[str, float]:
        returns = returns.dropna()
        if len(returns) == 0:
            return {}

        total_return = (1 + returns).prod() - 1
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1
        annual_vol = returns.std() * np.sqrt(252)
        sharpe = (annual_return - self.config.risk_free_rate) / annual_vol if annual_vol > 0 else 0

        equity = (1 + returns).cumprod()
        running_max = equity.expanding().max()
        drawdown = (equity - running_max) / running_max
        max_drawdown = drawdown.min()

        calmar = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0

        downside_returns = returns[returns < 0]
        downside_vol = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
        sortino = (annual_return - self.config.risk_free_rate) / downside_vol if downside_vol > 0 else 0

        win_rate = (returns > 0).mean()
        avg_win = returns[returns > 0].mean() if (returns > 0).any() else 0
        avg_loss = returns[returns < 0].mean() if (returns < 0).any() else 0
        profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else 0

        metrics = {
            "total_return": float(total_return),
            "annual_return": float(annual_return),
            "annual_volatility": float(annual_vol),
            "sharpe_ratio": float(sharpe),
            "sortino_ratio": float(sortino),
            "calmar_ratio": float(calmar),
            "max_drawdown": float(max_drawdown),
            "win_rate": float(win_rate),
            "profit_factor": float(profit_factor),
            "avg_win": float(avg_win),
            "avg_loss": float(avg_loss),
        }

        if benchmark is not None:
            common_dates = returns.index.intersection(benchmark.index)
            if len(common_dates) > 10:
                r_p = returns.loc[common_dates]
                r_b = benchmark.loc[common_dates]

                active_return = r_p - r_b
                tracking_error = active_return.std() * np.sqrt(252)
                info_ratio = active_return.mean() * 252 / tracking_error if tracking_error > 0 else 0

                cov = np.cov(r_p, r_b)[0, 1]
                var_b = np.var(r_b)
                beta = cov / var_b if var_b > 0 else 1
                alpha = r_p.mean() * 252 - beta * r_b.mean() * 252

                metrics.update({
                    "information_ratio": float(info_ratio),
                    "tracking_error": float(tracking_error),
                    "alpha": float(alpha),
                    "beta": float(beta),
                })

        return metrics

    def _calculate_attribution(
        self,
        returns: pd.DataFrame,
        weights: pd.DataFrame,
        portfolio_returns: pd.Series,
    ) -> dict[str, Any]:
        common_dates = returns.index.intersection(weights.index)
        common_factors = returns.columns.intersection(weights.columns)

        if len(common_dates) == 0 or len(common_factors) == 0:
            return {}

        r = returns.loc[common_dates, common_factors]
        w = weights.loc[common_dates, common_factors].shift(1)

        factor_contrib = r * w
        factor_contrib_sum = factor_contrib.sum()
        total_return = portfolio_returns.loc[common_dates].sum()

        contrib_pct = factor_contrib_sum / total_return if total_return != 0 else pd.Series(0, index=common_factors)

        avg_weight = w.mean()
        avg_return = r.mean()

        allocation_effect = avg_weight * (avg_return - avg_return.mean())
        selection_effect = avg_return * (avg_weight - avg_weight.mean())

        return {
            "factor_contribution": factor_contrib_sum.to_dict(),
            "contribution_pct": contrib_pct.to_dict(),
            "allocation_effect": allocation_effect.to_dict(),
            "selection_effect": selection_effect.to_dict(),
            "avg_weight": avg_weight.to_dict(),
            "avg_return": avg_return.to_dict(),
        }


def run_portfolio_backtest(
    factor_returns: pd.DataFrame,
    config: PortfolioBacktestConfig | None = None,
    weight_func: Callable[..., Any] | None = None,
) -> PortfolioBacktestResult:
    backtester = PortfolioBacktester(config)
    return backtester.run(factor_returns, weight_func=weight_func)


__all__ = [
    "BacktestFrequency",
    "PortfolioBacktestConfig",
    "PortfolioBacktestResult",
    "PortfolioBacktester",
    "run_portfolio_backtest",
]
