"""Walk-forward 下的「自适应 vs 静态最优」对比。

为什么单独成模块：``walk_forward.py`` 已按 types/search/execution/metrics
分层，直接改内部会增加耦合。这里复用同样的滚动切窗思想，但只回答一个问题：

    在**样本外**窗口上，逐 bar 自适应的参数是否胜过「在样本内挑出的最优静态参数」？

反前视口径：
  - 选参只看样本内窗口 ``bars[is_start:is_end]``；
  - 样本外信号在 ``bars[:oos_end]`` 上计算（让指标有足够历史），**只取样本外那一段**评估；
  - 自适应钩子本身只能看到 ``bars[:i+1]``（见 ``adapters.adaptive_signals``）。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from quant.backtest.performance import PerformanceEngine
from quant.exceptions import ConfigurationError

from .strategies.adapters import adaptive_signals

if TYPE_CHECKING:
    from .strategies.legacy import SignalFn


@dataclass(frozen=True)
class FoldComparison:
    """单个滚动窗口的对比结果。"""

    fold: int
    best_static_params: Mapping[str, Any]
    static_metric: float
    adaptive_metric: float

    @property
    def adaptive_wins(self) -> bool:
        return self.adaptive_metric > self.static_metric


@dataclass(frozen=True)
class AdaptiveComparisonReport:
    """全部窗口的汇总。"""

    folds: tuple[FoldComparison, ...]
    metric: str
    train_bars: int
    test_bars: int

    @property
    def mean_static(self) -> float:
        return _mean([f.static_metric for f in self.folds])

    @property
    def mean_adaptive(self) -> float:
        return _mean([f.adaptive_metric for f in self.folds])

    @property
    def adaptive_win_rate(self) -> float:
        if not self.folds:
            return 0.0
        return sum(1 for f in self.folds if f.adaptive_wins) / len(self.folds)

    @property
    def adaptive_better(self) -> bool:
        """整体判定：自适应均值更高且胜率过半。"""
        return self.mean_adaptive > self.mean_static and self.adaptive_win_rate > 0.5


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def signals_to_nav(bars: Sequence[Mapping[str, Any]],
                   signals: Sequence[int], *, cash: float = 1.0,
                   cost_rate: float = 0.0) -> list[dict[str, Any]]:
    """极简多头/空仓净值（评估对比用）。

    ``cost_rate`` 为单边成本率，开仓与平仓各扣一次（用于成本敏感性检查）。
    """
    if cost_rate < 0:
        raise ConfigurationError("cost_rate 不能为负")
    equity = cash
    position: float | None = None
    nav: list[dict[str, Any]] = []
    round_trips = 0
    for bar, sig in zip(bars, signals, strict=False):
        close = float(bar["close"])
        if position is None and sig > 0:
            position = close
            equity *= (1.0 - cost_rate)
        elif position is not None and sig < 0:
            equity *= close / position
            equity *= (1.0 - cost_rate)
            position = None
            round_trips += 1
        value = equity if position is None else equity * close / position
        nav.append({"date": bar["date"], "value": value, "round_trips": round_trips})
    return nav


def _metric_of(bars: Sequence[Mapping[str, Any]],
               signals: Sequence[int], metric: str) -> float:
    nav = signals_to_nav(bars, signals)
    if len(nav) < 2:
        return 0.0
    metrics = PerformanceEngine.compute(nav)
    if metric == "sharpe":
        return float(metrics.sharpe)
    if metric == "total_return":
        return float(metrics.total_return)
    raise ConfigurationError(f"不支持的评估指标: {metric}")


def compare_adaptive_vs_static(
    bars: Sequence[Mapping[str, Any]],
    *,
    signals: SignalFn,
    param_grid: Sequence[Mapping[str, Any]],
    adapt: Callable[..., Any],
    base_params: Mapping[str, Any] | None = None,
    train_bars: int = 250,
    test_bars: int = 60,
    min_history: int = 60,
    metric: str = "sharpe",
) -> AdaptiveComparisonReport:
    """滚动比较：样本内选最优静态参数 vs 逐 bar 自适应。"""
    """滚动比较：样本内选最优静态参数 vs 逐 bar 自适应。"""
    if train_bars < 2 or test_bars < 2:
        raise ConfigurationError("train_bars / test_bars 必须 >= 2")
    if not param_grid:
        raise ConfigurationError("param_grid 不能为空")
    if len(bars) < train_bars + test_bars:
        raise ConfigurationError(
            f"bar 数 {len(bars)} 不足以切出一个窗口（需 {train_bars + test_bars}）"
        )

    folds: list[FoldComparison] = []
    fold_index = 0
    start = 0
    while start + train_bars + test_bars <= len(bars):
        is_end = start + train_bars
        oos_end = is_end + test_bars
        in_sample = list(bars[start:is_end])
        oos = list(bars[is_end:oos_end])
        history = list(bars[:oos_end])

        # 1) 样本内挑最优静态参数
        best_params: Mapping[str, Any] | None = None
        best_score = float("-inf")
        for params in param_grid:
            score = _metric_of(in_sample, list(signals(in_sample, dict(params))),  # type: ignore[arg-type]
                               metric)
            if score > best_score:
                best_score, best_params = score, params
        if best_params is None:
            break

        # 2) 用同一套参数在样本外评估（信号在完整历史上算，只取样本外段）
        static_full = list(signals(history, dict(best_params)))  # type: ignore[arg-type]
        static_oos = static_full[len(history) - len(oos):]
        static_metric = _metric_of(oos, static_oos, metric)

        # 3) 自适应参数在样本外评估
        adaptive_full = adaptive_signals(
            history, signals, dict(base_params or {}), adapt,  # type: ignore[arg-type]
            min_history=min_history)
        adaptive_oos = adaptive_full[len(history) - len(oos):]
        adaptive_metric = _metric_of(oos, adaptive_oos, metric)

        folds.append(FoldComparison(
            fold=fold_index,
            best_static_params=dict(best_params),
            static_metric=round(static_metric, 6),
            adaptive_metric=round(adaptive_metric, 6),
        ))
        fold_index += 1
        start += test_bars

    return AdaptiveComparisonReport(
        folds=tuple(folds), metric=metric,
        train_bars=train_bars, test_bars=test_bars,
    )
