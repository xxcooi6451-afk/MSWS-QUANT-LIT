"""W3.4 业绩归因（Brinson-Fachler 三因子模型）。

背景：
  P0 回测只输出总收益 / Sharpe / MaxDD，
  无法回答「收益来自资产配置、行业选择还是运气」。

目标：
  实现 **Brinson-Fachler (1985)** 模型 — 行业归因事实标准。

三因子分解（行业 i）：
  Allocation   = (w_p_i - w_b_i) × (r_b_i - r_b)
  Selection    = (r_p_i - r_b_i) × w_b_i
  Interaction  = (w_p_i - w_b_i) × (r_p_i - r_b_i)
  ────────────────────────────
  ActiveReturn = Allocation + Selection + Interaction

约束（K7 G7 立法）：
  quant/backtest 内禁止网络/DB/snapshot 操作；
  本模块纯数学计算，零外部依赖（除 stdlib）。
"""
from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)


# ── 数据结构 ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AttributionFactor:
    """单行业单日的归因因子。"""
    sector: str
    weight_portfolio: float     # 组合权重
    weight_benchmark: float     # 基准权重
    return_portfolio: float     # 组合收益率（小数）
    return_benchmark: float     # 基准收益率（小数）
    return_benchmark_total: float  # 基准总收益（小数）
    allocation: float
    selection: float
    interaction: float

    @property
    def active(self) -> float:
        return self.allocation + self.selection + self.interaction


@dataclass(frozen=True)
class DailyAttribution:
    """单日归因（聚合所有行业）。"""
    date: str
    portfolio_return: float
    benchmark_return: float
    active_return: float
    allocation: float
    selection: float
    interaction: float
    factors: tuple[AttributionFactor, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "date": self.date,
            "portfolio_return": round(self.portfolio_return, 6),
            "benchmark_return": round(self.benchmark_return, 6),
            "active_return": round(self.active_return, 6),
            "allocation": round(self.allocation, 6),
            "selection": round(self.selection, 6),
            "interaction": round(self.interaction, 6),
        }


@dataclass(frozen=True)
class AttributionResult:
    """完整归因结果。

    包含：
      - per_day: 每日三因子
      - cumulative: 累计三因子（区间合计）
      - sector_summary: 每行业累计贡献
      - active_return: 区间总超额
    """
    start_date: str
    end_date: str
    per_day: tuple[DailyAttribution, ...]
    sector_summary: dict[str, dict[str, float]]
    cumulative_allocation: float
    cumulative_selection: float
    cumulative_interaction: float
    cumulative_active: float
    portfolio_cumulative_return: float
    benchmark_cumulative_return: float
    info_ratio: float = 0.0       # 年化信息比率
    tracking_error: float = 0.0   # 年化跟踪误差

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "cumulative": {
                "allocation": round(self.cumulative_allocation, 6),
                "selection": round(self.cumulative_selection, 6),
                "interaction": round(self.cumulative_interaction, 6),
                "active": round(self.cumulative_active, 6),
                "portfolio_return": round(self.portfolio_cumulative_return, 6),
                "benchmark_return": round(self.benchmark_cumulative_return, 6),
            },
            "info_ratio": round(self.info_ratio, 4),
            "tracking_error": round(self.tracking_error, 6),
            "sector_summary": {
                k: {
                    "allocation": round(v["allocation"], 6),
                    "selection": round(v["selection"], 6),
                    "interaction": round(v["interaction"], 6),
                    "total": round(v["total"], 6),
                    "avg_weight": round(v["weight_avg"], 6),
                }
                for k, v in self.sector_summary.items()
            },
            "per_day": [d.to_dict() for d in self.per_day],
        }


# ── 校验工具 ───────────────────────────────────────────────────────────────

def _normalize_weights(weights: Mapping[str, float]) -> dict[str, float]:
    """归一化权重（容差 1e-6），剔除非正权重。"""
    out: dict[str, float] = {k: max(0.0, float(v)) for k, v in weights.items()}
    total = sum(out.values())
    if total <= 0:
        return out  # 全空，调用方处理
    if abs(total - 1.0) > 1e-3:
        out = {k: v / total for k, v in out.items()}
    return out


def _empty_attribution_result() -> AttributionResult:
    """Build the zero-result returned when no dates are common to all inputs."""
    return AttributionResult(
        start_date="", end_date="",
        per_day=(), sector_summary={},
        cumulative_allocation=0, cumulative_selection=0,
        cumulative_interaction=0, cumulative_active=0,
        portfolio_cumulative_return=0, benchmark_cumulative_return=0,
    )


def _aligned_attribution_dates(
    portfolio_weights: Mapping[str, Mapping[str, float]],
    benchmark_weights: Mapping[str, Mapping[str, float]],
    portfolio_returns: Mapping[str, Mapping[str, float]],
    benchmark_returns: Mapping[str, Mapping[str, float]],
) -> list[str]:
    """Return dates present in every input, in ascending order."""
    common_dates = (
        set(portfolio_weights) & set(benchmark_weights)
        & set(portfolio_returns) & set(benchmark_returns)
    )
    return sorted(common_dates)


def _weighted_return(
    weights: Mapping[str, float], returns: Mapping[str, float]
) -> float:
    """Compute a portfolio return from overlapping weights and sector returns."""
    sectors = set(weights) | set(returns)
    return sum(weights.get(s, 0) * returns.get(s, 0) for s in sectors)


def _sector_factor(
    sector: str,
    portfolio_weights: Mapping[str, float],
    benchmark_weights: Mapping[str, float],
    portfolio_returns: Mapping[str, float],
    benchmark_returns: Mapping[str, float],
    benchmark_total_return: float,
) -> AttributionFactor:
    """Compute one sector's Brinson-Fachler factor for one day."""
    w_p = portfolio_weights.get(sector, 0.0)
    w_b = benchmark_weights.get(sector, 0.0)
    r_p = portfolio_returns.get(sector, 0.0)
    r_b_sector = benchmark_returns.get(sector, 0.0)

    return AttributionFactor(
        sector=sector,
        weight_portfolio=w_p,
        weight_benchmark=w_b,
        return_portfolio=r_p,
        return_benchmark=r_b_sector,
        return_benchmark_total=benchmark_total_return,
        allocation=(w_p - w_b) * (r_b_sector - benchmark_total_return),
        selection=w_b * (r_p - r_b_sector),
        interaction=(w_p - w_b) * (r_p - r_b_sector),
    )


def _record_sector_contribution(
    sector_summary: dict[str, dict[str, float]], factor: AttributionFactor
) -> None:
    """Accumulate a sector's daily factors into the interval summary."""
    summary = sector_summary.setdefault(factor.sector, {
        "allocation": 0.0, "selection": 0.0, "interaction": 0.0,
        "total": 0.0, "weight_avg": 0.0, "days": 0,
    })
    summary["allocation"] += factor.allocation
    summary["selection"] += factor.selection
    summary["interaction"] += factor.interaction
    summary["total"] += factor.active
    summary["weight_avg"] += factor.weight_portfolio
    summary["days"] += 1


def _daily_attribution(
    date: str,
    portfolio_weights: Mapping[str, Mapping[str, float]],
    benchmark_weights: Mapping[str, Mapping[str, float]],
    portfolio_returns: Mapping[str, Mapping[str, float]],
    benchmark_returns: Mapping[str, Mapping[str, float]],
    sector_summary: dict[str, dict[str, float]],
) -> DailyAttribution:
    """Compute one day's factors and update the interval sector summary."""
    wp = _normalize_weights(portfolio_weights[date])
    wb = _normalize_weights(benchmark_weights[date])
    rp = portfolio_returns.get(date, {}) or {}
    rb = benchmark_returns.get(date, {}) or {}
    benchmark_return = _weighted_return(wb, rb)

    allocation = selection = interaction = 0.0
    factors: list[AttributionFactor] = []
    for sector in set(wp) | set(wb):
        factor = _sector_factor(
            sector, wp, wb, rp, rb, benchmark_return
        )
        factors.append(factor)
        _record_sector_contribution(sector_summary, factor)
        allocation += factor.allocation
        selection += factor.selection
        interaction += factor.interaction

    return DailyAttribution(
        date=date,
        portfolio_return=_weighted_return(wp, rp),
        benchmark_return=benchmark_return,
        active_return=allocation + selection + interaction,
        allocation=allocation,
        selection=selection,
        interaction=interaction,
        factors=tuple(factors),
    )


def _finalize_sector_summary(
    sector_summary: dict[str, dict[str, float]],
) -> None:
    """Convert accumulated sector weights to interval averages in place."""
    for summary in sector_summary.values():
        if summary["days"] > 0:
            summary["weight_avg"] /= summary["days"]


def _annualized_risk_metrics(active_series: Sequence[float]) -> tuple[float, float]:
    """Compute annualized information ratio and tracking error."""
    n = len(active_series)
    if n < 2:
        return 0.0, 0.0

    mean_active = sum(active_series) / n
    variance = sum(
        (value - mean_active) ** 2 for value in active_series
    ) / (n - 1)
    std_active = math.sqrt(max(variance, 0))
    if std_active <= 1e-9:
        return 0.0, std_active * math.sqrt(252)
    return mean_active / std_active * math.sqrt(252), std_active * math.sqrt(252)


def _build_attribution_result(
    dates: Sequence[str],
    per_day: tuple[DailyAttribution, ...],
    sector_summary: dict[str, dict[str, float]],
) -> AttributionResult:
    """Aggregate daily attribution records into the final result."""
    cumulative_allocation = sum(day.allocation for day in per_day)
    cumulative_selection = sum(day.selection for day in per_day)
    cumulative_interaction = sum(day.interaction for day in per_day)
    portfolio_value = benchmark_value = 1.0
    for day in per_day:
        portfolio_value *= 1 + day.portfolio_return
        benchmark_value *= 1 + day.benchmark_return

    info_ratio, tracking_error = _annualized_risk_metrics(
        [day.active_return for day in per_day]
    )
    return AttributionResult(
        start_date=dates[0], end_date=dates[-1],
        per_day=per_day,
        sector_summary=sector_summary,
        cumulative_allocation=cumulative_allocation,
        cumulative_selection=cumulative_selection,
        cumulative_interaction=cumulative_interaction,
        cumulative_active=cumulative_allocation + cumulative_selection + cumulative_interaction,
        portfolio_cumulative_return=portfolio_value - 1.0,
        benchmark_cumulative_return=benchmark_value - 1.0,
        info_ratio=info_ratio,
        tracking_error=tracking_error,
    )


# ── 核心计算 ───────────────────────────────────────────────────────────────

class AttributionEngine:
    """Brinson-Fachler 三因子归因引擎。

    输入格式：
      portfolio_weights: {date: {sector_code: weight}}  （每日组合权重）
      benchmark_weights: {date: {sector_code: weight}}   （每日基准权重）
      sector_returns:    {date: {sector_code: return}}   （每日各行业组合/基准收益率）

    计算粒度：日频
    """

    @staticmethod
    def compute_brinson(
        portfolio_weights: Mapping[str, Mapping[str, float]],
        benchmark_weights: Mapping[str, Mapping[str, float]],
        sector_returns_portfolio: Mapping[str, Mapping[str, float]],
        sector_returns_benchmark: Mapping[str, Mapping[str, float]],
    ) -> AttributionResult:
        """计算 Brinson-Fachler 三因子归因。

        Args:
            portfolio_weights: 每日组合权重 {date: {sector: weight}}
            benchmark_weights: 每日基准权重 {date: {sector: weight}}
            sector_returns_portfolio: 每日组合内各行业收益率 {date: {sector: ret}}
                通常 = 组合在该行业的实际收益率
            sector_returns_benchmark: 每日基准内各行业收益率 {date: {sector: ret}}

        Returns:
            AttributionResult
        """
        dates = _aligned_attribution_dates(
            portfolio_weights,
            benchmark_weights,
            sector_returns_portfolio,
            sector_returns_benchmark,
        )
        if not dates:
            return _empty_attribution_result()

        sector_summary: dict[str, dict[str, float]] = {}
        per_day = tuple(
            _daily_attribution(
                date,
                portfolio_weights,
                benchmark_weights,
                sector_returns_portfolio,
                sector_returns_benchmark,
                sector_summary,
            )
            for date in dates
        )
        _finalize_sector_summary(sector_summary)
        return _build_attribution_result(dates, per_day, sector_summary)

    # ── 单日便利函数 ─────────────────────────────────────────────────────

    @staticmethod
    def compute_daily(
        portfolio_weights: Mapping[str, float],
        benchmark_weights: Mapping[str, float],
        portfolio_returns: Mapping[str, float],
        benchmark_returns: Mapping[str, float],
    ) -> AttributionFactor:
        """单日单点归因（返回每行业因子聚合前的明细）。

        Args:
            portfolio_weights: {sector: weight} 组合
            benchmark_weights: {sector: weight} 基准
            portfolio_returns: {sector: return} 组合内各行业收益
            benchmark_returns: {sector: return} 基准内各行业收益

        Returns:
            AttributionFactor (sector='__ALL__' 表示聚合)
        """
        wp = _normalize_weights(portfolio_weights)
        wb = _normalize_weights(benchmark_weights)
        sectors = set(wp) | set(wb)

        r_b = sum(wb.get(s, 0) * benchmark_returns.get(s, 0) for s in sectors)
        alloc = sel = inter = 0.0
        for s in sectors:
            alloc += (wp.get(s, 0) - wb.get(s, 0)) * (benchmark_returns.get(s, 0) - r_b)
            sel += wb.get(s, 0) * (portfolio_returns.get(s, 0) - benchmark_returns.get(s, 0))
            inter += (wp.get(s, 0) - wb.get(s, 0)) * (portfolio_returns.get(s, 0) - benchmark_returns.get(s, 0))
        return AttributionFactor(
            sector="__ALL__",
            weight_portfolio=1.0, weight_benchmark=1.0,
            return_portfolio=0.0, return_benchmark=r_b,
            return_benchmark_total=r_b,
            allocation=alloc, selection=sel, interaction=inter,
        )


# ── 从回测持仓推导权重的辅助函数 ────────────────────────────────────────────

def holdings_to_weights(
    holdings: Sequence[Mapping[str, Any]],
    total_value: float,
    sector_map: Mapping[str, str],
) -> dict[str, float]:
    """从持仓列表推导行业权重。

    Args:
        holdings: [{"code": str, "shares": int, "price": float}, ...]
        total_value: 组合总市值
        sector_map: {code: sector_code} 行业映射表（外部注入）

    Returns:
        {sector_code: weight}

    Notes:
        若 total_value <= 0 或 holdings 为空，返回 {cash: 1.0}（全现金）。
    """
    if total_value <= 0 or not holdings:
        return {"CASH": 1.0}
    weights: dict[str, float] = {}
    for h in holdings:
        code = h.get("code")
        if not code:
            continue
        sector = sector_map.get(code, "UNKNOWN")
        market_value = float(h.get("shares", 0)) * float(h.get("price", 0))
        weights[sector] = weights.get(sector, 0.0) + market_value / total_value
    return weights


def _series_daily_returns(series: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Convert a NAV-like [{date, value}, ...] series into daily returns."""
    out: dict[str, float] = {}
    previous: float | None = None
    for row in series:
        date = row.get("date")
        if not date:
            continue
        value = float(row.get("value") or 0.0)
        if previous is None or previous == 0:
            out[str(date)] = 0.0
        else:
            out[str(date)] = value / previous - 1.0
        previous = value
    return out


def _sector_weights_complete(sector: Mapping[str, Any]) -> bool:
    """True when a run already carries all four Brinson input maps."""
    keys = (
        "portfolio",
        "benchmark",
        "sector_returns_portfolio",
        "sector_returns_benchmark",
    )
    return all(isinstance(sector.get(k), Mapping) and bool(sector.get(k)) for k in keys)


def build_brinson_inputs_from_run(
    record: Mapping[str, Any],
    *,
    sector_map: Mapping[str, str] | None = None,
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
] | None:
    """Build Brinson inputs from a saved backtest run.

    Prefer embedded ``sector_weights`` when complete; otherwise rebuild daily
    weights from ``nav`` + ``trades`` and benchmark returns from ``bench``
    (falling back to a flat zero benchmark if the series is missing).

    Returns:
        (portfolio_weights, benchmark_weights, sector_returns_p, sector_returns_b)
        or ``None`` when NAV is too short to attribute.
    """
    sector = record.get("sector_weights") or {}
    if _sector_weights_complete(sector):
        return (
            dict(sector["portfolio"]),
            dict(sector["benchmark"]),
            dict(sector["sector_returns_portfolio"]),
            dict(sector["sector_returns_benchmark"]),
        )

    nav = list(record.get("nav") or [])
    if len(nav) < 2:
        return None

    trades = list(record.get("trades") or [])
    symbol = str(record.get("symbol") or "STOCK")
    mapping = dict(sector_map or {})
    equity_sector = mapping.get(symbol, symbol)

    daily_deltas: dict[str, dict[str, Any]] = {}
    for trade in trades:
        date = trade.get("date")
        if not date:
            continue
        delta = daily_deltas.setdefault(str(date), {"cash_delta": 0.0, "shares_delta": {}})
        code = str(trade.get("code") or symbol)
        shares_delta = float(trade.get("shares") or 0)
        price = float(trade.get("price") or 0)
        fee = float(trade.get("fee") or 0)
        if trade.get("side") == "buy":
            delta["cash_delta"] -= price * shares_delta + fee
            delta["shares_delta"][code] = delta["shares_delta"].get(code, 0.0) + shares_delta
        elif trade.get("side") == "sell":
            delta["cash_delta"] += price * shares_delta - fee
            delta["shares_delta"][code] = delta["shares_delta"].get(code, 0.0) - shares_delta

    holdings: dict[str, float] = {}
    cash = float(nav[0].get("value") or 0.0)
    portfolio_weights: dict[str, dict[str, float]] = {}
    for row in nav:
        date = str(row["date"])
        if date in daily_deltas:
            cash += daily_deltas[date]["cash_delta"]
            for code, delta_shares in daily_deltas[date]["shares_delta"].items():
                holdings[code] = holdings.get(code, 0.0) + delta_shares
                if abs(holdings[code]) < 1e-12:
                    del holdings[code]
        total_value = float(row.get("value") or 0.0)
        if total_value <= 0:
            portfolio_weights[date] = {"CASH": 1.0}
            continue
        weights: dict[str, float] = {}
        if holdings:
            stock_weight = max(0.0, min(1.0, 1.0 - cash / total_value))
            # Single-name runs collapse all holdings into one equity sector.
            sector_name: str | None = equity_sector
            if len(holdings) == 1:
                only = next(iter(holdings))
                sector_name = mapping.get(only, only)
            elif sector_map:
                # Multi-name with map: split equally by count as a fallback
                # (prices not persisted on every bar); still better than UNKNOWN.
                per = stock_weight / len(holdings)
                for code in holdings:
                    sec = mapping.get(code, code)
                    weights[sec] = weights.get(sec, 0.0) + per
                sector_name = None
            if sector_name is not None:
                weights[sector_name] = stock_weight
        cash_w = max(0.0, cash / total_value) if cash > 0 else 0.0
        if cash_w > 0:
            weights["CASH"] = cash_w
        if not weights:
            weights = {"CASH": 1.0}
        portfolio_weights[date] = weights

    port_rets = _series_daily_returns(nav)
    bench_series = list(record.get("bench") or [])
    bench_rets = _series_daily_returns(bench_series) if len(bench_series) >= 2 else {}

    benchmark_weights = {
        date: {equity_sector: 1.0} for date in portfolio_weights
    }
    sector_returns_p: dict[str, dict[str, float]] = {}
    sector_returns_b: dict[str, dict[str, float]] = {}
    for date, weights in portfolio_weights.items():
        port_r = port_rets.get(date, 0.0)
        sector_returns_p[date] = {
            sector: (0.0 if sector == "CASH" else port_r) for sector in weights
        }
        sector_returns_b[date] = {equity_sector: bench_rets.get(date, 0.0)}

    return portfolio_weights, benchmark_weights, sector_returns_p, sector_returns_b


def attribution(runs_dir: str, run_id: str) -> dict[str, Any]:
    """加载回测 run 并计算 Brinson 三因子归因。

    Prefer embedded ``sector_weights``; otherwise rebuild from ``nav`` /
    ``trades`` / ``bench``. Missing NAV still returns a zero attribution so
    the UI panel stays usable.

    Raises:
        FileNotFoundError: run 记录不存在。
    """
    import json
    from pathlib import Path

    path = Path(runs_dir) / f"{run_id}.json"
    if not path.exists():
        raise FileNotFoundError(str(path))
    with open(path, encoding="utf-8") as fh:
        record = json.load(fh)

    inputs = build_brinson_inputs_from_run(record)
    if inputs is None:
        return {
            "id": record.get("id", run_id),
            "attribution": _empty_attribution_result().to_dict(),
            "warning": "insufficient_nav",
        }
    result = AttributionEngine.compute_brinson(*inputs)
    return {
        "id": record.get("id", run_id),
        "symbol": record.get("symbol"),
        "attribution": result.to_dict(),
    }
