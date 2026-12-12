"""Daily risk report (plan 6.3: 风控指标进日报).

Aggregates the metrics an operator needs every day:

* VaR / CVaR at the requested confidence levels (via :class:`VaREngine`);
* annualised volatility and max drawdown of the portfolio return series;
* current weights / turnover when provided;
* limit breaches (e.g. VaR above the desk limit) as an explicit list.

The report can be exported as JSON + Markdown so it can be attached to a daily
job or rendered in the dashboard.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quant.risk.var_engine import VaREngine

TRADING_DAYS = 252


@dataclass
class RiskDailyReport:
    """One day's risk snapshot."""

    as_of: str
    portfolio_value: float
    var: dict[str, float] = field(default_factory=dict)
    cvar: dict[str, float] = field(default_factory=dict)
    annualized_volatility: float = 0.0
    max_drawdown: float = 0.0
    weights: dict[str, float] = field(default_factory=dict)
    turnover: float | None = None
    breaches: list[str] = field(default_factory=list)
    observations: int = 0

    @property
    def worst_var(self) -> float:
        return max(self.var.values()) if self.var else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of": self.as_of,
            "portfolio_value": round(self.portfolio_value, 2),
            "var": {key: round(value, 6) for key, value in self.var.items()},
            "cvar": {key: round(value, 6) for key, value in self.cvar.items()},
            "annualized_volatility": round(self.annualized_volatility, 6),
            "max_drawdown": round(self.max_drawdown, 6),
            "weights": {k: round(v, 6) for k, v in self.weights.items()},
            "turnover": None if self.turnover is None else round(self.turnover, 6),
            "breaches": list(self.breaches),
            "observations": self.observations,
        }


def _max_drawdown(returns: pd.Series) -> float:
    if returns.empty:
        return 0.0
    equity = (1.0 + returns.fillna(0.0)).cumprod()
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    return float(drawdown.min())


def build_daily_risk_report(
    returns: pd.Series,
    *,
    weights: Mapping[str, float] | None = None,
    portfolio_value: float = 1_000_000.0,
    confidence_levels: Sequence[float] = (0.95, 0.99),
    var_limit: float | None = None,
    turnover: float | None = None,
    as_of: str | None = None,
) -> RiskDailyReport:
    """Compute the daily risk snapshot from a portfolio return series."""
    series = pd.Series(returns, dtype=float).dropna()
    if series.empty:
        raise ValueError("returns must contain at least one observation")

    engine = VaREngine(series, position_weights=dict(weights or {}))
    report = RiskDailyReport(
        as_of=as_of or datetime.now().date().isoformat(),
        portfolio_value=float(portfolio_value),
        weights={str(k): float(v) for k, v in (weights or {}).items()},
        turnover=turnover,
        observations=int(series.size),
    )

    for level in confidence_levels:
        result = engine.compute_var(
            confidence_level=float(level), portfolio_value=report.portfolio_value
        )
        key = f"{float(level):.2f}"
        report.var[key] = float(result.var)
        report.cvar[key] = float(result.cvar)

    report.annualized_volatility = float(
        series.std(ddof=1) * np.sqrt(TRADING_DAYS)
    ) if series.size > 1 else 0.0
    report.max_drawdown = _max_drawdown(series)

    if var_limit is not None and report.worst_var > float(var_limit):
        report.breaches.append(
            f"VaR {report.worst_var:.4f} exceeds limit {float(var_limit):.4f}"
        )
    return report


def write_daily_risk_report(
    report: RiskDailyReport,
    path: Path | str,
    *,
    also_markdown: bool = True,
) -> list[Path]:
    """Export the report as JSON (+ Markdown)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = report.to_dict()
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    written = [target]

    if also_markdown:
        lines = [
            "# 每日风控日报",
            "",
            f"- 日期：{payload['as_of']}",
            f"- 组合市值：{payload['portfolio_value']:.2f}",
            f"- 样本数：{payload['observations']}",
            f"- 年化波动：{payload['annualized_volatility']:.4%}",
            f"- 最大回撤：{payload['max_drawdown']:.4%}",
            "",
            "## VaR / CVaR",
            "",
            "| 置信度 | VaR | CVaR |",
            "| --- | --- | --- |",
        ]
        lines.extend(
            f"| {key} | {payload['var'][key]:.4%} | {payload['cvar'][key]:.4%} |"
            for key in sorted(payload["var"])
        )
        if payload["weights"]:
            lines += ["", "## 持仓权重", ""]
            lines += [
                f"- `{symbol}`：{weight:.2%}"
                for symbol, weight in sorted(payload["weights"].items())
            ]
        if payload["turnover"] is not None:
            lines += ["", f"- 换手：{payload['turnover']:.2%}"]
        lines += ["", "## 限额警示", ""]
        lines += [f"- {breach}" for breach in payload["breaches"]] or ["- 无"]
        markdown_path = target.with_suffix(".md")
        markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written.append(markdown_path)

    return written


__all__ = [
    "TRADING_DAYS",
    "RiskDailyReport",
    "build_daily_risk_report",
    "write_daily_risk_report",
]
