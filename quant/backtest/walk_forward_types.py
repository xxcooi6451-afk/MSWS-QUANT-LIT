"""Data structures and window generation for walk-forward analysis."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

__all__ = [
    "WFWindow",
    "WFFoldResult",
    "WFResult",
    "generate_windows",
]

from quant.backtest.walk_forward_utils import (
    _add_days,
    _add_months,
    _sim_analysis_to_dict,
    _sim_result_to_dict,
    _to_date,
)


@dataclass(frozen=True)
class WFWindow:
    """A single in-sample/out-of-sample window."""

    index: int
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    best_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for key, value in result.items():
            if isinstance(value, date):
                result[key] = value.isoformat()
        return result


@dataclass
class WFFoldResult:
    """Results for one walk-forward window."""

    window: WFWindow
    is_metrics: dict[str, Any]
    oos_metrics: dict[str, Any]
    is_run: dict[str, Any]
    oos_run: dict[str, Any]
    oos_full_nav: list[dict[str, Any]] = field(default_factory=list)
    similarity_analysis: object = field(default=None)

    @property
    def is_degradation(self) -> float:
        """Return 1 - OOS Sharpe / IS Sharpe; positive values indicate decay."""
        is_sharpe = self.is_metrics.get("sharpe", 0.0)
        oos_sharpe = self.oos_metrics.get("sharpe", 0.0)
        if is_sharpe <= 0:
            return 0.0
        return float(1.0 - (oos_sharpe / is_sharpe))


@dataclass
class WFResult:
    """Complete walk-forward output."""

    config: dict[str, Any]
    folds: list[WFFoldResult]
    oos_equity: list[dict[str, Any]]
    oos_metrics: dict[str, Any]
    aggregated_metrics: dict[str, Any]
    deflated_sharpe: float
    n_windows: int
    warnings: list[str] = field(default_factory=list)
    similarity: object = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": {
                key: value.isoformat() if isinstance(value, date) else value
                for key, value in self.config.items()
            },
            "folds": [
                {
                    "window": fold.window.to_dict(),
                    "is_metrics": fold.is_metrics,
                    "oos_metrics": fold.oos_metrics,
                    "degradation": fold.is_degradation,
                    "is_run": fold.is_run,
                    "oos_run": fold.oos_run,
                    "similarity_analysis": _sim_result_to_dict(
                        fold.similarity_analysis),
                }
                for fold in self.folds
            ],
            "oos_equity": self.oos_equity,
            "oos_metrics": self.oos_metrics,
            "aggregated_metrics": self.aggregated_metrics,
            "deflated_sharpe": round(self.deflated_sharpe, 4),
            "n_windows": self.n_windows,
            "warnings": self.warnings,
            "similarity": _sim_analysis_to_dict(self.similarity),
        }


def generate_windows(
    start: str | date,
    end: str | date,
    train_months: int = 24,
    test_months: int = 6,
    step_months: int = 3,
) -> list[WFWindow]:
    """Generate chronological walk-forward windows bounded by start and end."""
    start_date = _to_date(start)
    end_date = _to_date(end)
    if train_months <= 0 or test_months <= 0:
        raise ValueError("train_months 和 test_months 必须 > 0")
    if step_months <= 0:
        raise ValueError("step_months 必须 > 0")
    if step_months < test_months:
        import warnings
        warnings.warn(
            f"step_months ({step_months}) < test_months ({test_months})；"
            f"OOS 窗口将重叠，_stitch_oos_equity 会重复计算收益",
            UserWarning,
            stacklevel=2,
        )
    if start_date >= end_date:
        raise ValueError("start 必须早于 end")

    windows: list[WFWindow] = []
    index = 0
    cursor = start_date
    while True:
        train_start = cursor
        train_end = _add_months(cursor, train_months)
        test_start = _add_days(train_end, 1)
        test_end = _add_months(test_start, test_months)
        if test_end > end_date:
            test_end = end_date
        if test_start > end_date or test_end <= test_start:
            break
        windows.append(WFWindow(
            index=index,
            train_start=train_start,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
        ))
        index += 1
        cursor = _add_months(cursor, step_months)
        if cursor >= end_date:
            break
    return windows
