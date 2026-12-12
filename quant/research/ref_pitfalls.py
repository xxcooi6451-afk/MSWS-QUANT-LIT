"""Curated pitfalls absorbed from lightgbm_quant_2026 reference package.

Maps high-value failure modes to in-repo guards so CI / reviews can check
coverage without depending on the ``参考文献`` tree.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class RefPitfall:
    id: int
    category: str
    title: str
    severity: str  # high | medium | low
    guard: str | None  # in-repo module/symbol when covered
    note: str = ""


# Subset of the reference "100 pitfalls" that are actionable for this system.
# Full narrative list stays under 参考文献/; this is the machine-checkable core.
PITFALLS: Final[tuple[RefPitfall, ...]] = (
    RefPitfall(3, "data", "财务发布日≠报表截止日 → 未来函数", "high",
               "quant.data.pit / SnapshotLoader", "PIT 对齐"),
    RefPitfall(4, "data", "退市股消失 → 幸存者偏差", "high",
               "quant.universe.SurvivorshipViolation", ""),
    RefPitfall(7, "data", "涨停无法买入但回测买入", "high",
               "quant.policies.PriceLimitPolicy", ""),
    RefPitfall(8, "data", "用未来指数成分回测", "high",
               "quant.data.snapshot / PIT universe", ""),
    RefPitfall(9, "data", "科创/创业20%、ST 5% 涨跌幅未区分", "high",
               "quant.policies.limit_pct_for_symbol", ""),
    RefPitfall(19, "data", "复权口径混用", "high",
               "quant.backtest.data_provenance / IntegrityGate", ""),
    RefPitfall(33, "feature", "标准化用了未来均值方差", "high",
               "quant.factors.preprocess", "仅用历史窗口"),
    RefPitfall(41, "model", "随机划分训练/测试泄露", "high",
               "quant.factors.mining.purged_cv", ""),
    RefPitfall(46, "model", "无 Embargo → 验证 AUC 虚高", "high",
               "quant.factors.mining.purged_cv", ""),
    RefPitfall(44, "model", "num_leaves 过大严重过拟合", "medium",
               "quant.ml.lgbm_ashare.ASHARE_LGBM_DEFAULTS", "默认 31"),
    RefPitfall(61, "backtest", "收盘价成交 vs 实盘次日开盘", "high",
               "engine_version=next_open", ""),
    RefPitfall(64, "backtest", "涨跌停日仍成交", "high",
               "quant.policies.PriceLimitPolicy", ""),
    RefPitfall(66, "backtest", "买入低流动性股票", "medium",
               "quant.selection.tradability", "min_amount"),
    RefPitfall(71, "backtest", "全历史调参无真正 OOS", "high",
               "quant.backtest.walk_forward / strategy_validation", ""),
    RefPitfall(72, "backtest", "参数最优点附近过拟合", "high",
               "strategy_validation.param_dispersion", ""),
    RefPitfall(80, "backtest", "夏普>3 几乎必过拟合", "medium",
               "deflated_sharpe / DSR gate", ""),
    RefPitfall(91, "live", "实盘与回测数据源不一致", "high",
               "quant.backtest.data_provenance", ""),
    RefPitfall(96, "live", "密钥提交到 Git", "high",
               "tests/contracts/test_security_baseline", ""),
)


def by_category() -> dict[str, list[RefPitfall]]:
    out: dict[str, list[RefPitfall]] = {}
    for p in PITFALLS:
        out.setdefault(p.category, []).append(p)
    return out


def unguarded(*, severity: str | None = "high") -> list[RefPitfall]:
    """Pitfalls still lacking an explicit guard mapping."""
    rows = [p for p in PITFALLS if not p.guard]
    if severity:
        rows = [p for p in rows if p.severity == severity]
    return rows


def coverage_report() -> dict[str, object]:
    total = len(PITFALLS)
    guarded = sum(1 for p in PITFALLS if p.guard)
    return {
        "total_curated": total,
        "guarded": guarded,
        "coverage_pct": round(100.0 * guarded / total, 1) if total else 0.0,
        "unguarded_high": [p.id for p in unguarded(severity="high")],
        "categories": {k: len(v) for k, v in by_category().items()},
    }


__all__ = [
    "PITFALLS",
    "RefPitfall",
    "by_category",
    "coverage_report",
    "unguarded",
]
