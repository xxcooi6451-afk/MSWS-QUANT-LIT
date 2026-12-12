"""quant/backtest/runrecord.py

P0-05 / MIG-M1：单次回测的可复现记录（IFC §3.13）。

BacktestRunRecord = 纯数据对象（payload 不在内）
BacktestRunContext = BacktestRunRecord + 完整上下文（scenario + meta）
  → 用于 reproduce 和 evaluate

reproduce() 和 evaluate_run() 封装在此，run_service.py 仅负责编排。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ..lineage import RunLineage
    from ..policies import CostPolicy, ExecutionPolicy

# ── Dataclass ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class BacktestRunRecord:
    """单次回测元数据（F13：三 hash + seed + engine，缺一不可）。

    字段集：run_id / strategy_id / strategy_version / snapshot_id /
    universe_version / experiment_id / hypothesis_id / parameter_hash /
    config_hash / environment_hash / engine_version / code_commit /
    execution_timing / random_seed / python_version / timezone /
    start_time / end_time / status。

    三 hash（parameter/config/environment）任一为空调用方立即收到
    ConfigurationError —— G9 铁律：无三 hash 的 RunRecord 不允许存在。
    """

    run_id: str
    lineage: RunLineage | None = None
    strategy_id: str = ""
    strategy_version: str = ""
    snapshot_id: str = ""
    universe_version: str = ""
    experiment_id: str = ""
    hypothesis_id: str = ""
    parameter_hash: str = ""
    config_hash: str = ""
    environment_hash: str = ""
    engine_version: str = "next_open"
    code_commit: str = ""
    execution_timing: str = "next_open"
    random_seed: int = 0
    python_version: str = ""
    timezone: str = ""
    start_time: str = ""
    end_time: str = ""
    status: str = "COMPLETED"  # COMPLETED / FAILED / RUNNING
    integrity_status: str = "PENDING"  # PENDING / VERIFIED / FAILED / UNKNOWN
    integrity_score: float = 0.0

    def __post_init__(self) -> None:
        from ..exceptions import ConfigurationError

        missing = [
            name
            for name in ("parameter_hash", "config_hash", "environment_hash")
            if not getattr(self, name)
        ]
        if missing:
            raise ConfigurationError(
                "BacktestRunRecord 三 hash 缺一不可，缺失: {}".format(",".join(missing))
            )

    def metadata(self) -> dict[str, Any]:
        """F15 Level-1 比较字段集（metadata 身份）。"""
        from dataclasses import asdict

        d = asdict(self)
        d.pop("lineage", None)
        return d


@dataclass
class BacktestRunContext:
    """BacktestRunRecord + 完整运行上下文（用于 reproduce）。"""

    run_id: str
    lineage: RunLineage
    scenario: dict[str, Any]  # 同 run_service.submit_run() 的 scenario
    meta: dict[str, Any]  # 同 submit_run() 的 meta
    bars: list[dict[str, Any]]  # 原始 bar 列表（用于 reproduce 重跑）
    signals: list[int]  # 信号序列
    trades: list[dict[str, Any]]  # 成交列表
    equity_curve: list[dict[str, Any]]  # 净值曲线
    metrics: dict[str, Any]  # 绩效指标
    cost_policy: CostPolicy
    execution_policy: ExecutionPolicy
    integrity_status: str = "PENDING"
    integrity_score: float = 0.0
    status: str = "COMPLETED"
    engine_version: str = "next_open"
    execution_timing: str = "next_open"


# ── Reproducibility ────────────────────────────────────────────────────────────

TOL = 1e-6


def reproduce(ctx: BacktestRunContext) -> list[str]:
    """重跑并比对中间状态。

    Args:
        ctx: 原始运行上下文

    Returns:
        差异列表（空 = 完全一致）
    """
    from ..engine_v2 import run_next_open

    # 使用原始 scenario 重跑
    bars = ctx.bars
    cost = ctx.cost_policy
    exe = ctx.execution_policy

    # signals 用原始 scenario 中的 params 重新生成
    scenario = ctx.scenario
    if scenario.get("params"):
        closes = [b["close"] for b in bars]
        from deploy.core import signals_ma

        signals = signals_ma(
            closes,
            scenario["params"].get("short", 5),
            scenario["params"].get("long", 20),
        )
    else:
        signals = ctx.signals

    fresh_nav, fresh_trades = run_next_open(
        bars, signals, cost, exe, scenario.get("cash", 100000)
    )

    errs = _diff_trades(ctx.trades, fresh_trades)
    errs += _diff_equity(ctx.equity_curve, fresh_nav)
    return errs


def _diff_trades(golden: list[dict[str, Any]], fresh: list[dict[str, Any]]) -> list[str]:
    errs: list[str] = []
    if len(golden) != len(fresh):
        errs.append(f"trades count: {len(golden)} vs {len(fresh)}")
        return errs
    for i, (a, b) in enumerate(zip(golden, fresh, strict=False)):
        errs.extend(
            f"trade[{i}].{k}: {a.get(k)!r} vs {b.get(k)!r}"
            for k in (
                "date",
                "side",
                "shares",
                "signal_time",
                "submitted_time",
                "fill_time",
            )
            if a.get(k) != b.get(k)
        )
        errs.extend(
            f"trade[{i}].{k}: {a.get(k)!r} vs {b.get(k)!r}"
            for k in ("price", "fee")
            if abs(a.get(k, 0) - b.get(k, 0)) > TOL
        )
    return errs


def _diff_equity(golden: list[dict[str, Any]], fresh: list[dict[str, Any]]) -> list[str]:
    errs: list[str] = []
    if len(golden) != len(fresh):
        errs.append(f"equity length: {len(golden)} vs {len(fresh)}")
        return errs
    for i, (a, b) in enumerate(zip(golden, fresh, strict=False)):
        if a["date"] != b["date"] or abs(a["value"] - b["value"]) > TOL:
            errs.append(f"equity[{i}]: {a!r} vs {b!r}")
            return errs
    return errs
