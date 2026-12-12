"""quant/backtest/performance.py

P0-M1 / MIG-M1：统一绩效计算层。

设计原则：
  - P0：metrics 完全委托 core.metrics（唯一真相源）
  - P1+：扩展指标（Sortino/Calmar/信息比率）在此模块叠加
  - BacktestService 永远只调 PerformanceEngine.compute()
"""
import math
import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PerformanceMetrics:
    """统一绩效指标（与 core.metrics 字段完全对齐）。"""
    total_return: float     # %，总收益率
    annual_return: float   # %，年化收益率
    max_drawdown: float    # %，最大回撤
    sharpe: float          # 无量纲，年化夏普
    win_rate: float        # %，胜率
    days: int              # 回测天数
    final_value: float     # 最终净值
    benchmark_return: float | None = None  # %，基准收益率


class PerformanceEngine:
    """统一绩效计算引擎（P0 委托 core.metrics，P1+ 扩展）。"""

    @staticmethod
    def compute(nav: list[dict[str, Any]], bench_nav: list[dict[str, Any]] | None = None) -> PerformanceMetrics:
        """计算绩效指标。

        Args:
            nav: 净值曲线，[{"date": "...", "value": float}]
            bench_nav: 基准净值曲线（可选）

        Returns:
            PerformanceMetrics
        """
        start = time.perf_counter()
        status = "success"
        try:
            return _compute_core_metrics(nav, bench_nav)
        except BaseException:
            status = "failed"
            raise
        finally:
            try:  # monitoring must never break metric computation
                from quant.common.monitoring import record_backtest

                record_backtest(
                    "performance", status, time.perf_counter() - start
                )
            except Exception:
                pass

    @staticmethod
    def sharpe_from_returns(
        returns: list[float],
        periods_per_year: int = 252,
        risk_free_rate: float = 0.0,
        ddof: int = 1,
    ) -> float:
        """收益序列的年化夏普（全仓唯一实现入口，铁律 5）。

        Args:
            returns: 收益序列（任意可迭代 float；NaN/Inf 会被剔除）
            periods_per_year: 年化期数（A 股日频 252；不年化传 1）
            risk_free_rate: 年化无风险利率
            ddof: 标准差自由度（1=样本，0=总体）
        """
        vals = [
            float(v) for v in returns
            if v is not None and math.isfinite(float(v))
        ]
        n = len(vals)
        denom = n - ddof
        if n < 2 or denom <= 0:
            return 0.0
        mean = sum(vals) / n
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / denom)
        if sd <= 0:
            return 0.0
        return (mean * periods_per_year - risk_free_rate) / (
            sd * math.sqrt(periods_per_year)
        )

    @staticmethod
    def sortino_from_returns(
        returns: list[float],
        periods_per_year: int = 252,
        risk_free_rate: float = 0.0,
        ddof: int = 1,
    ) -> float:
        """下行风险调整收益（Sortino，全仓唯一实现入口）。"""
        vals = [
            float(v) for v in returns
            if v is not None and math.isfinite(float(v))
        ]
        if len(vals) < 2:
            return 0.0
        downside = [v for v in vals if v < 0]
        denom = len(downside) - ddof
        if denom <= 0:
            return 0.0
        mean = sum(vals) / len(vals)
        d_mean = sum(downside) / len(downside)
        d_sd = math.sqrt(sum((v - d_mean) ** 2 for v in downside) / denom)
        if d_sd <= 0:
            return 0.0
        return (mean * periods_per_year - risk_free_rate) / (
            d_sd * math.sqrt(periods_per_year)
        )


def _compute_core_metrics(nav: list[dict[str, Any]], bench_nav: list[dict[str, Any]] | None) -> PerformanceMetrics:
    """core.metrics 的精确重实现（P0 真相源）。

    算法完全对齐 deploy/core.py::metrics()。
    """
    vals = [n["value"] for n in nav]
    if len(vals) < 2:
        return PerformanceMetrics(
            total_return=0.0, annual_return=0.0,
            max_drawdown=0.0, sharpe=0.0,
            win_rate=0.0, days=len(vals), final_value=vals[-1] if vals else 0.0,
        )

    rets = [vals[i] / vals[i - 1] - 1 for i in range(1, len(vals))]
    total = vals[-1] / vals[0] - 1
    years = len(vals) / 244.0
    ann = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else -1
    mean = sum(rets) / len(rets)
    sd = math.sqrt(
        sum((r - mean) ** 2 for r in rets) / len(rets)
    ) if rets else 0
    sharpe = (mean * 244 - 0.02) / (sd * math.sqrt(244)) if sd > 0 else 0
    peak, mdd = vals[0], 0.0
    for v in vals:
        peak = max(peak, v)
        mdd = max(mdd, (peak - v) / peak)
    wins = sum(1 for r in rets if r > 0)
    total_return_pct = round(total * 100, 2)
    annual_return_pct = round(ann * 100, 2)
    max_drawdown_pct = round(mdd * 100, 2)
    sharpe_rounded = round(sharpe, 2)
    win_rate_pct = round(wins / len(rets) * 100, 1)
    final_value = round(vals[-1], 2)

    bench_return = None
    if bench_nav:
        b = [n["value"] for n in bench_nav]
        bench_return = round((b[-1] / b[0] - 1) * 100, 2)

    return PerformanceMetrics(
        total_return=total_return_pct,
        annual_return=annual_return_pct,
        max_drawdown=max_drawdown_pct,
        sharpe=sharpe_rounded,
        win_rate=win_rate_pct,
        days=len(vals),
        final_value=final_value,
        benchmark_return=bench_return,
    )
