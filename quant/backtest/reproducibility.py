"""quant/backtest/reproducibility.py

F15：ReproducibilityEngine —— 三级比较复现校验。

    class ReproducibilityEngine:
        def reproduce(self, run_id: str) -> ReproducibilityResult: ...

三级比较（任一 mismatch → NOT_REPRODUCIBLE，由 Integrity Gate 消费为 FAIL）：
  Level 1 metadata：snapshot_id / universe_version / 三 hash /
                    random_seed / engine_version
  Level 2 events  ：signals / orders / fills
  Level 3 results ：trades / equity_curve / metrics

UNKNOWN：原始运行产物缺失，或 suppressed marker 已过期（stale）——
此时不能下任何可复现性结论。

Engine 不直接接触网络 / 磁盘 / DB；运行产物从注入的 store（映射）读取，
重跑通过注入的 rerun 回调完成（G10：engine 只做比较与裁决）。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final, cast

from ..exceptions import ConfigurationError
from .runrecord import TOL, BacktestRunRecord, _diff_equity, _diff_trades

REPRODUCIBLE: Final[str] = "REPRODUCIBLE"
NOT_REPRODUCIBLE: Final[str] = "NOT_REPRODUCIBLE"
UNKNOWN: Final[str] = "UNKNOWN"

L1_FIELDS: Final[tuple[str, ...]] = (
    "snapshot_id", "universe_version",
    "parameter_hash", "config_hash", "environment_hash",
    "random_seed", "engine_version",
)

ARTIFACT_KEYS: Final[tuple[str, ...]] = (
    "signals", "orders", "fills", "trades", "equity_curve", "metrics")


@dataclass(frozen=True)
class ReproducibilityResult:
    """复现裁决结果。"""
    run_id: str
    status: str                    # REPRODUCIBLE / NOT_REPRODUCIBLE / UNKNOWN
    failed_level: str = ""         # "metadata" / "events" / "results"（NOT_REPRODUCIBLE 时）
    diffs: tuple[str, ...] = ()
    reason: str = ""               # UNKNOWN 原因说明

    @property
    def ok(self) -> bool:
        return self.status == REPRODUCIBLE


def _diff_metadata(stored: BacktestRunRecord, fresh: BacktestRunRecord) -> list[str]:
    errs: list[str] = []
    a, b = stored.metadata(), fresh.metadata()
    for k in L1_FIELDS:
        if a.get(k) != b.get(k):
            errs.append(f"metadata.{k}: {a.get(k)!r} vs {b.get(k)!r}")
    return errs


def _diff_events(stored: Mapping[str, Any], fresh: Mapping[str, Any]) -> list[str]:
    errs: list[str] = []
    for k in ("signals", "orders", "fills"):
        old, new = stored.get(k) or [], fresh.get(k) or []
        if list(old) != list(new):
            errs.append("events.%s differ: %d vs %d" % (k, len(list(old)), len(list(new))))
    return errs


def _diff_metrics(stored: dict[str, Any], fresh: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    stored, fresh = stored or {}, fresh or {}
    if set(stored) != set(fresh):
        errs.append(f"metrics keys: {sorted(stored)!r} vs {sorted(fresh)!r}")
        return errs
    for k in stored:
        va, vb = stored[k], fresh[k]
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            if abs(va - vb) > TOL:
                errs.append(f"metrics.{k}: {va!r} vs {vb!r}")
        elif va != vb:
            errs.append(f"metrics.{k}: {va!r} vs {vb!r}")
    return errs


def _diff_results(stored: Mapping[str, Any], fresh: Mapping[str, Any]) -> list[str]:
    trades_stored = cast(list[dict[str, Any]], stored.get("trades") or [])
    trades_fresh = cast(list[dict[str, Any]], fresh.get("trades") or [])
    equity_stored = cast(list[dict[str, Any]], stored.get("equity_curve") or [])
    equity_fresh = cast(list[dict[str, Any]], fresh.get("equity_curve") or [])
    metrics_stored = cast(dict[str, Any], stored.get("metrics") or {})
    metrics_fresh = cast(dict[str, Any], fresh.get("metrics") or {})

    errs: list[str] = []
    errs.extend(_diff_trades(trades_stored, trades_fresh))
    errs.extend(_diff_equity(equity_stored, equity_fresh))
    errs.extend(_diff_metrics(metrics_stored, metrics_fresh))
    return errs


class ReproducibilityEngine:
    """run_id → 原始产物 → 重跑产物 → 三级比较 → 裁决。

    Args:
        runs:   run_id -> {"record": BacktestRunRecord, "signals": ...,
                           "orders": ..., "fills": ..., "trades": ...,
                           "equity_curve": ..., "metrics": ...,
                           "suppressed": {"stale": bool} 可选}
        rerun:  rerun(run: Mapping) -> {"record": BacktestRunRecord, ...同上}
                用原始参数重跑同一次实验，返回新鲜产物。
    """

    def __init__(self, runs: Mapping[str, Mapping[str, Any]],
                 rerun: Callable[[Mapping[str, Any]], Mapping[str, Any]]):
        if runs is None or rerun is None:
            raise ConfigurationError("ReproducibilityEngine 需要 runs store 与 rerun 回调")
        self._runs = runs
        self._rerun = rerun

    def reproduce(self, run_id: str) -> ReproducibilityResult:
        stored = self._runs.get(run_id)
        if stored is None:
            return ReproducibilityResult(run_id=run_id, status=UNKNOWN,
                                         reason="run 不存在，无法裁决")
        sup = stored.get("suppressed") or {}
        if sup.get("stale"):
            return ReproducibilityResult(run_id=run_id, status=UNKNOWN,
                                         reason="suppressed marker 已过期（stale），需人工复核")
        record = stored.get("record")
        if not isinstance(record, BacktestRunRecord):
            return ReproducibilityResult(run_id=run_id, status=UNKNOWN,
                                         reason="缺少原始 BacktestRunRecord")
        if any(stored.get(k) is None for k in ARTIFACT_KEYS):
            return ReproducibilityResult(run_id=run_id, status=UNKNOWN,
                                         reason="原始产物不完整（signals/orders/fills/trades/equity/metrics）")

        fresh = self._rerun(stored)
        fresh_record = fresh.get("record")
        if not isinstance(fresh_record, BacktestRunRecord):
            return ReproducibilityResult(run_id=run_id, status=UNKNOWN,
                                         reason="重跑未产出 BacktestRunRecord")

        diffs = _diff_metadata(record, fresh_record)
        if diffs:
            return ReproducibilityResult(run_id=run_id, status=NOT_REPRODUCIBLE,
                                         failed_level="metadata", diffs=tuple(diffs))
        diffs = _diff_events(stored, fresh)
        if diffs:
            return ReproducibilityResult(run_id=run_id, status=NOT_REPRODUCIBLE,
                                         failed_level="events", diffs=tuple(diffs))
        diffs = _diff_results(stored, fresh)
        if diffs:
            return ReproducibilityResult(run_id=run_id, status=NOT_REPRODUCIBLE,
                                         failed_level="results", diffs=tuple(diffs))
        return ReproducibilityResult(run_id=run_id, status=REPRODUCIBLE)
