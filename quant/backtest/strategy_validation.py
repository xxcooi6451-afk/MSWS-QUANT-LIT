"""策略有效性验证门禁（阶段 5）。

把「这条策略能不能上」变成可复现的流水线：按滚动窗口做样本内选参、样本外评估，
再从五个维度给结论——

1. 样本外夏普    oos_sharpe
2. 样本内→外衰减  is_oos_degradation
3. 多重检验校正   dsr_probability（Deflated Sharpe）
4. 参数敏感性     param_dispersion（网格内 OOS 绩效离散度）
5. 成本韧性       cost_resilience（加成本后绩效保留比例）
6. 容量           capacity（有量价数据时的一阶估算，否则跳过）

额外（**提供裁判时才有**）：

7. 裁判增益       referee_benefit（挂上 UMP 裁判后的样本外绩效变化）

第 7 项是「策略 + 裁判」的联合门禁：策略单独过门禁、裁判单独过门禁，并不保证
两者合作后样本外更好。传 ``ump_block``（见
:func:`quant.ump.integration.make_signal_blocker`）即启用。

任一硬性检查不过 → ``ValidationReport.passed`` 为 False，并给出原因。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union

from quant.exceptions import ConfigurationError

from .performance import PerformanceEngine
from .walk_forward_adaptive import signals_to_nav
from .walk_forward_metrics import deflated_sharpe_probability

if TYPE_CHECKING:
    from .strategies.legacy import SignalFn
    from .strategies._base import _DecoratedStrategy


@dataclass(frozen=True)
class ValidationThresholds:
    """门禁阈值（可按策略族调整）。"""

    min_oos_sharpe: float = 0.5
    max_is_oos_degradation: float = 0.6
    min_dsr_probability: float = 0.5
    max_param_dispersion: float = 0.6
    min_cost_resilience: float = 0.5
    min_capacity: float = 100_000.0
    cost_rate: float = 0.0005      # 单边成本率
    participation: float = 0.01    # 容量估算的成交参与率上限
    min_referee_benefit: float = 0.0   # 挂裁判后的样本外绩效提升下限


@dataclass(frozen=True)
class ValidationCheck:
    """单项检查结果。"""

    name: str
    passed: bool
    value: float | None
    threshold: float | None
    detail: str = ""


@dataclass(frozen=True)
class ValidationReport:
    """验证结论（可存档作为上线凭据）。"""

    checks: tuple[ValidationCheck, ...] = field(default_factory=tuple)
    folds: int = 0
    metric: str = "sharpe"
    n_trials: int = 1

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    @property
    def failures(self) -> tuple[ValidationCheck, ...]:
        return tuple(c for c in self.checks if not c.passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "folds": self.folds,
            "metric": self.metric,
            "n_trials": self.n_trials,
            "checks": [
                {"name": c.name, "passed": c.passed, "value": c.value,
                 "threshold": c.threshold, "detail": c.detail}
                for c in self.checks
            ],
        }

    def dump(self, path: str | Path) -> Path:
        """把验证报告落盘，作为上线凭据存档。"""
        import json

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target


def require_valid(report: ValidationReport) -> None:
    """门禁：报告未通过则拒绝入库，并列出全部失败项。"""
    if report is not None and getattr(report, "passed", False):
        return
    failures = getattr(report, "failures", ()) or ()
    reasons = "; ".join(
        f"{c.name}={c.value}（阈值 {c.threshold}）" for c in failures
    ) or "报告未通过且无失败明细"
    raise ConfigurationError(f"策略未通过有效性验证，拒绝入库：{reasons}")


def _metric(bars: Sequence[dict[str, float]],
            signals: Sequence[int], metric: str,
            cost_rate: float = 0.0) -> float:
    nav = signals_to_nav(bars, signals, cost_rate=cost_rate)
    if len(nav) < 2:
        return 0.0
    metrics = PerformanceEngine.compute(nav)
    if metric == "sharpe":
        return float(metrics.sharpe)
    if metric == "total_return":
        return float(metrics.total_return)
    raise ConfigurationError(f"不支持的评估指标: {metric}")


def _returns_of(nav: Sequence[dict[str, float]]) -> list[float]:
    values = [float(row["value"]) for row in nav]
    return [values[i] / values[i - 1] - 1.0
            for i in range(1, len(values)) if values[i - 1] > 0]


def _oos_metric(history: Sequence[dict[str, float]],
                oos_len: int, full_signals: Sequence[int],
                metric: str, cost_rate: float = 0.0) -> float:
    """在整段历史上算净值后只取样本外切片，从而**保留跨窗口持仓**。

    直接把样本外信号单独喂给净值函数会把「窗口开始前已建立的仓位」丢掉，
    使趋势类策略的样本外夏普被错误地算成 0。
    """
    nav = signals_to_nav(history, full_signals, cost_rate=cost_rate)
    oos_nav = nav[len(nav) - oos_len:]
    if len(oos_nav) < 2:
        return 0.0
    base = float(oos_nav[0]["value"]) or 1.0
    rebased = [{"date": row["date"], "value": float(row["value"]) / base}
               for row in oos_nav]
    return _metric_of_nav(rebased, metric)


def _metric_of_nav(nav: Sequence[dict[str, float]], metric: str) -> float:
    metrics = PerformanceEngine.compute(list(nav))
    if metric == "sharpe":
        return float(metrics.sharpe)
    if metric == "total_return":
        return float(metrics.total_return)
    raise ConfigurationError(f"不支持的评估指标: {metric}")


def _capacity_estimate(bars: Sequence[dict[str, Any]],
                       participation: float) -> float | None:
    """一阶容量估算：参与率 × 中位成交额（缺量价数据则返回 None）。"""
    amounts = []
    for bar in bars:
        volume = bar.get("volume")
        close = bar.get("close")
        if volume is None or close is None:
            return None
        amounts.append(float(volume) * float(close))
    if not amounts:
        return None
    amounts.sort()
    median = amounts[len(amounts) // 2]
    return participation * median


#: 裁判拦截器：给定「整段 bars 上的下标」返回该 bar 的买单是否应被拦下。
UmpBlocker = Callable[[int], bool]


def _apply_blocker(signals: Sequence[int], ump_block: UmpBlocker) -> list[int]:
    """把裁判作用到信号层：被拦的买单退化为「不动作」，卖出信号不动。

    与 :class:`quant.ump.plugin.UmpRiskPlugin` 的语义一致（只拦买单，卖出
    永不阻断），因此可以用信号层代理在验证阶段评估裁判的增益。
    """
    return [0 if sig > 0 and ump_block(index) else sig
            for index, sig in enumerate(signals)]


@dataclass
class _FoldStats:
    """Per-fold accumulators collected while walking the rolling windows."""

    is_scores: list[float] = field(default_factory=list)
    oos_scores: list[float] = field(default_factory=list)
    oos_cost_scores: list[float] = field(default_factory=list)
    oos_referee_scores: list[float] = field(default_factory=list)
    dispersion: list[float] = field(default_factory=list)
    stitched_returns: list[float] = field(default_factory=list)
    folds: int = 0


SignalFnOrDecorated = Union["SignalFn", "_DecoratedStrategy"]

def _rolling_folds(
    bars: Sequence[dict[str, Any]],
    *,
    signals: SignalFnOrDecorated,
    param_grid: Sequence[Mapping[str, Any]],
    th: ValidationThresholds,
    train_bars: int,
    test_bars: int,
    metric: str,
    ump_block: UmpBlocker | None = None,
) -> _FoldStats:
    """Walk the rolling IS/OOS windows and collect per-fold metrics."""
    stats = _FoldStats()
    start = 0
    while start + train_bars + test_bars <= len(bars):
        is_end = start + train_bars
        oos_end = is_end + test_bars
        in_sample = list(bars[start:is_end])
        oos = list(bars[is_end:oos_end])
        history = list(bars[:oos_end])

        grid_oos: list[float] = []
        best_params, best_is = None, float("-inf")
        for params in param_grid:
            is_score = _metric(in_sample, list(signals(in_sample, dict(params))),
                               metric)
            if is_score > best_is:
                best_is, best_params = is_score, params
            full = list(signals(history, dict(params)))
            grid_oos.append(_oos_metric(history, len(oos), full, metric))
        if best_params is None:
            break

        full = list(signals(history, dict(best_params)))
        oos_score = _oos_metric(history, len(oos), full, metric)
        if ump_block is not None:
            stats.oos_referee_scores.append(
                _oos_metric(history, len(oos), _apply_blocker(full, ump_block),
                            metric))
        oos_cost = _oos_metric(history, len(oos), full, metric,
                               cost_rate=th.cost_rate)
        nav_full = signals_to_nav(history, full)
        oos_nav = nav_full[len(nav_full) - len(oos):]
        base_value = float(oos_nav[0]["value"]) or 1.0
        stats.stitched_returns.extend(_returns_of([
            {"date": row["date"], "value": float(row["value"]) / base_value}
            for row in oos_nav
        ]))

        stats.is_scores.append(best_is)
        stats.oos_scores.append(oos_score)
        stats.oos_cost_scores.append(oos_cost)
        mean_grid = sum(grid_oos) / len(grid_oos)
        var = sum((v - mean_grid) ** 2 for v in grid_oos) / len(grid_oos)
        stats.dispersion.append(math.sqrt(var) / (abs(mean_grid) + 1e-9))
        stats.folds += 1
        start += test_bars
    return stats


def _validation_checks(
    *,
    th: ValidationThresholds,
    metric: str,
    mean_oos: float,
    degradation: float,
    dsr: float,
    dispersion_mean: float,
    resilience: float,
    capacity: float | None,
) -> list[ValidationCheck]:
    """Turn the aggregate metrics into the six gate checks."""
    checks = [
        ValidationCheck(
            "oos_sharpe", mean_oos >= th.min_oos_sharpe, round(mean_oos, 4),
            th.min_oos_sharpe, f"样本外{metric}均值"),
        ValidationCheck(
            "is_oos_degradation", degradation <= th.max_is_oos_degradation,
            round(degradation, 4), th.max_is_oos_degradation,
            "样本内→外相对衰减"),
        ValidationCheck(
            "dsr_probability", dsr >= th.min_dsr_probability, round(dsr, 4),
            th.min_dsr_probability, "多重检验校正后的显著性"),
        ValidationCheck(
            "param_dispersion", dispersion_mean <= th.max_param_dispersion,
            round(dispersion_mean, 4), th.max_param_dispersion,
            "参数网格内绩效离散度"),
        ValidationCheck(
            "cost_resilience", resilience >= th.min_cost_resilience,
            round(resilience, 4), th.min_cost_resilience,
            f"加 {th.cost_rate:.4%} 单边成本后的绩效保留比例"),
    ]
    if capacity is None:
        checks.append(ValidationCheck(
            "capacity", True, None, th.min_capacity, "缺少量价数据，跳过"))
    else:
        checks.append(ValidationCheck(
            "capacity", capacity >= th.min_capacity, round(capacity, 2),
            th.min_capacity, "一阶容量估算"))
    return checks


def validate_strategy(
    bars: Sequence[dict[str, Any]],
    *,
    signals: SignalFnOrDecorated,
    param_grid: Sequence[Mapping[str, Any]],
    thresholds: ValidationThresholds | None = None,
    train_bars: int = 250,
    test_bars: int = 60,
    metric: str = "sharpe",
    ump_block: UmpBlocker | None = None,
) -> ValidationReport:
    """滚动样本外验证并输出门禁结论。

    传 ``ump_block``（裁判拦截器）时追加第 7 项 ``referee_benefit``：
    用同一套滚动窗口比较「挂裁判 / 不挂裁判」的样本外绩效，低于
    ``ValidationThresholds.min_referee_benefit`` 即判不通过。
    """
    th = thresholds or ValidationThresholds()
    if not param_grid:
        raise ConfigurationError("param_grid 不能为空")
    if len(bars) < train_bars + test_bars:
        raise ConfigurationError(
            f"bar 数 {len(bars)} 不足以切出一个窗口（需 {train_bars + test_bars}）"
        )

    stats = _rolling_folds(
        bars, signals=signals, param_grid=param_grid, th=th,
        train_bars=train_bars, test_bars=test_bars, metric=metric,
        ump_block=ump_block,
    )
    if stats.folds == 0:
        raise ConfigurationError("无法切出任何滚动窗口")

    mean_is = sum(stats.is_scores) / stats.folds
    mean_oos = sum(stats.oos_scores) / stats.folds
    mean_cost = sum(stats.oos_cost_scores) / stats.folds
    degradation = (
        max(0.0, (mean_is - mean_oos) / abs(mean_is)) if abs(mean_is) > 1e-9
        else 0.0
    )
    dsr = deflated_sharpe_probability(
        stats.stitched_returns, n_trials=max(1, len(param_grid) * stats.folds))
    dispersion_mean = sum(stats.dispersion) / stats.folds
    resilience = mean_cost / mean_oos if mean_oos > 1e-9 else 0.0
    capacity = _capacity_estimate(bars, th.participation)

    checks = _validation_checks(
        th=th, metric=metric, mean_oos=mean_oos, degradation=degradation,
        dsr=dsr, dispersion_mean=dispersion_mean, resilience=resilience,
        capacity=capacity,
    )
    if ump_block is not None:
        mean_referee = sum(stats.oos_referee_scores) / stats.folds
        benefit = mean_referee - mean_oos
        checks.append(ValidationCheck(
            "referee_benefit", benefit >= th.min_referee_benefit,
            round(benefit, 4), th.min_referee_benefit,
            f"挂裁判后的样本外{metric}提升（{round(mean_oos, 4)} → "
            f"{round(mean_referee, 4)}）",
        ))
    return ValidationReport(checks=tuple(checks), folds=stats.folds, metric=metric,
                            n_trials=max(1, len(param_grid) * stats.folds))
