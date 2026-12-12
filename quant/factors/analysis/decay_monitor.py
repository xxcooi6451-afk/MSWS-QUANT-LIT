"""Factor Decay Monitor with Auto-Retirement.

实时监控因子 IC 衰减，基于半衰期/IR/换手率阈值自动淘汰失效因子，
并生成重新挖掘/补仓信号。复用 quant.factors.analysis.alpha_decay 与
quant.factors_zoo.evaluation.decay 的核心算法。
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from quant.common.monitoring import (
    DATA_FRESHNESS_SECONDS,
    record_data_quality,
)
from quant.factors.analysis.alpha_decay import AlphaDecayAnalyzer, DecayResult
from quant.factors_zoo.evaluation.decay import DecayAnalysis, analyze_decay

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetirementRule:
    """单条淘汰规则，任一触发即退役。"""

    min_half_life_days: float = 5.0  # 半衰期 < 5 天
    min_ir: float = 0.5  # 信息比率 < 0.5
    max_turnover_daily: float = 1.5  # 日换手率 > 150%
    min_ic_1d: float = 0.01  # 1天 IC < 1%
    max_consecutive_failures: int = 3  # 连续 N 次监测失效
    min_ic_peak: float = 0.02  # 峰值 IC < 2%


@dataclass
class FactorHealth:
    """单因子健康度快照。"""

    factor_name: str
    timestamp: datetime
    decay: DecayResult
    decay_analysis: DecayAnalysis
    retired: bool = False
    retirement_reason: str = ""
    consecutive_failures: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class DecayMonitor:
    """因子衰减监控器。

    流程：
    1. 定期（或增量）从 FactorPanel + 价格面板获取 factor_values/forward_returns
    2. 跑 AlphaDecayAnalyzer / analyze_decay 得到 DecayResult + DecayAnalysis
    3. 对比 RetirementRule，标记需退役因子
    4. 持久化 FactorHealth 快照，输出淘汰/补仓信号
    5. 推送 Prometheus 指标（可选）
    """

    def __init__(
        self,
        factor_panel_provider: Callable[[], dict[str, pd.DataFrame]],
        price_panel_provider: Callable[[], pd.DataFrame],
        universe_provider: Callable[[], list[str]],
        rules: RetirementRule | None = None,
        snapshot_dir: str | Path = "data/factor_health",
        monitoring_interval_hours: int = 4,
        horizons: list[int] = None,
    ):
        self.factor_panel_provider = factor_panel_provider
        self.price_panel_provider = price_panel_provider
        self.universe_provider = universe_provider
        self.rules = rules or RetirementRule()
        self.snapshot_dir = Path(snapshot_dir)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.monitoring_interval_hours = monitoring_interval_hours
        self.horizons = horizons or [1, 3, 5, 10, 20, 60]

        self._health_history: dict[str, list[FactorHealth]] = {}
        self._last_run: datetime | None = None
        self._analyzer: AlphaDecayAnalyzer | None = None

    # ── Public API ──────────────────────────────────────────────────────────

    def run_once(
        self, factor_names: list[str] | None = None
    ) -> dict[str, FactorHealth]:
        """执行一轮监控，返回各因子健康度。"""
        start = time.perf_counter()
        universe = self.universe_provider()
        factor_names = factor_names or universe

        # 1. 拉取面板数据
        factor_panel = self.factor_panel_provider()
        price_panel = self.price_panel_provider()

        # 2. 构建 AlphaDecayAnalyzer 所需的 factor_values / forward_returns
        factor_values, forward_returns = self._build_analyzer_inputs(
            factor_panel, price_panel, factor_names
        )

        # 3. 逐因子分析
        health_map = {}
        for name in factor_names:
            try:
                health = self._analyze_factor(name, factor_values, forward_returns)
                health_map[name] = health
                self._append_history(name, health)
            except Exception as e:
                logger.warning(f"[{name}] 衰减分析失败: {e}")
                record_data_quality("factor_decay", "analysis_failed", 1)

        # 4. 持久化快照
        self._persist_snapshot(health_map)

        # 5. 记录指标
        duration = time.perf_counter() - start
        DATA_FRESHNESS_SECONDS.labels(dataset="factor_decay_monitor").set(duration)
        self._last_run = datetime.now()

        logger.info(f"DecayMonitor 完成: {len(health_map)} 因子, 耗时 {duration:.2f}s")
        return health_map

    def get_retirement_signals(self) -> list[dict[str, Any]]:
        """获取本轮需退役因子的信号（供上游调度/通知消费）。"""
        if not self._health_history:
            return []
        latest = {name: hist[-1] for name, hist in self._health_history.items()}
        signals = []
        for name, health in latest.items():
            if health.retired:
                signals.append(
                    {
                        "factor": name,
                        "action": "retire",
                        "reason": health.retirement_reason,
                        "half_life": health.decay.half_life,
                        "ir": health.decay.ir_by_horizon.get(
                            health.decay.optimal_horizon, 0
                        ),
                        "turnover_daily": health.decay.turnover_at_optimal,
                        "timestamp": health.timestamp.isoformat(),
                    }
                )
            elif health.consecutive_failures >= self.rules.max_consecutive_failures:
                signals.append(
                    {
                        "factor": name,
                        "action": "warn",
                        "reason": f"连续 {health.consecutive_failures} 次监测失效",
                        "timestamp": health.timestamp.isoformat(),
                    }
                )
        return signals

    def get_replenishment_signals(self, top_n: int = 5) -> list[dict[str, Any]]:
        """基于 IR/半衰期排序，推荐补仓/重新挖掘的因子候选。"""
        if not self._health_history:
            return []
        latest = {name: hist[-1] for name, hist in self._health_history.items()}
        active = [h for h in latest.values() if not h.retired]
        active.sort(
            key=lambda h: (
                h.decay.ir_by_horizon.get(h.decay.optimal_horizon, 0),
                h.decay.half_life or 0,
            ),
            reverse=True,
        )
        return [
            {
                "factor": h.factor_name,
                "ir": h.decay.ir_by_horizon.get(h.decay.optimal_horizon, 0),
                "half_life": h.decay.half_life,
                "optimal_horizon": h.decay.optimal_horizon,
                "turnover_daily": h.decay.turnover_at_optimal,
            }
            for h in active[:top_n]
        ]

    def export_health_report(self, path: str | Path) -> None:
        """导出全量健康度报告（JSON）。"""
        data = {
            "generated_at": datetime.now().isoformat(),
            "rules": self.rules.__dict__,
            "factors": {
                name: [self._health_to_dict(h) for h in hist]
                for name, hist in self._health_history.items()
            },
        }
        Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))

    # ── Internal ────────────────────────────────────────────────────────────

    def _build_analyzer_inputs(
        self,
        factor_panel: dict[str, pd.DataFrame],
        price_panel: pd.DataFrame,
        factor_names: list[str],
    ) -> tuple[dict[int, pd.DataFrame], dict[int, pd.DataFrame]]:
        """将 factor_panel/price_panel 转为 AlphaDecayAnalyzer 需要的格式。"""
        del factor_names
        factor_values = {}
        forward_returns = {}

        common_dates = price_panel.index
        common_symbols = price_panel.columns

        for h in self.horizons:
            # Factor values at horizon h. The panel may contain
            # horizon-specific keys.
            factor_key = (
                f"horizon_{h}"
                if f"horizon_{h}" in factor_panel
                else list(factor_panel.keys())[0]
            )
            fv = factor_panel[factor_key]
            fv = fv.loc[
                fv.index.intersection(common_dates),
                fv.columns.intersection(common_symbols),
            ]
            factor_values[h] = fv

            # Forward returns
            fr = price_panel.pct_change(h).shift(-h)
            fr = fr.loc[
                fr.index.intersection(common_dates),
                fr.columns.intersection(common_symbols),
            ]
            forward_returns[h] = fr

        return factor_values, forward_returns

    def _analyze_factor(
        self,
        name: str,
        factor_values: dict[int, pd.DataFrame],
        forward_returns: dict[int, pd.DataFrame],
    ) -> FactorHealth:
        """单因子双引擎分析：AlphaDecayAnalyzer + analyze_decay。"""
        # 1) AlphaDecayAnalyzer (richer output: IR, optimal horizon, turnover)
        if self._analyzer is None:
            self._analyzer = AlphaDecayAnalyzer(
                factor_values, forward_returns, self.horizons
            )
        decay = self._analyzer.analyze(name)

        # 2) analyze_decay (half-life via 50% peak IC)
        # Need a factor_panel-like DataFrame for analyze_decay
        # Use horizon=1 factor as proxy
        factor_1d = factor_values.get(1) or list(factor_values.values())[0]
        decay_analysis = analyze_decay(
            factor_panel=factor_1d,
            price_panel=self.price_panel_provider(),
            factor_name=name,
            holding_periods=tuple(self.horizons),
        )

        # 3) 判定退役
        retired, reason = self._check_retirement(decay, decay_analysis)

        # 4) 连续失败计数
        prev = self._health_history.get(name, [])
        consecutive_failures = 0
        if (
            retired
            or decay.half_life is None
            or decay.half_life < self.rules.min_half_life_days
        ):
            consecutive_failures = (prev[-1].consecutive_failures + 1) if prev else 1
        else:
            consecutive_failures = 0

        return FactorHealth(
            factor_name=name,
            timestamp=datetime.now(),
            decay=decay,
            decay_analysis=decay_analysis,
            retired=retired,
            retirement_reason=reason,
            consecutive_failures=consecutive_failures,
            metadata={
                "ic_by_horizon": decay.ic_by_horizon,
                "ir_by_horizon": decay.ir_by_horizon,
            },
        )

    def _check_retirement(
        self,
        decay: DecayResult,
        decay_analysis: DecayAnalysis,
    ) -> tuple[bool, str]:
        """应用退役规则，返回 (是否退役, 原因字符串)。"""
        reasons = []

        # 半衰期
        if (
            decay.half_life is not None
            and decay.half_life < self.rules.min_half_life_days
        ):
            reasons.append(
                f"half_life={decay.half_life:.1f}d < {self.rules.min_half_life_days}d"
            )

        # IR（取最优 horizon 的 IR）
        optimal_h = decay.optimal_horizon
        ir = decay.ir_by_horizon.get(optimal_h, 0)
        if ir < self.rules.min_ir:
            reasons.append(f"IR({optimal_h}d)={ir:.3f} < {self.rules.min_ir}")

        # 换手率
        if decay.turnover_at_optimal > self.rules.max_turnover_daily:
            reasons.append(
                f"turnover={decay.turnover_at_optimal:.2f} > "
                f"{self.rules.max_turnover_daily}"
            )

        # 1天 IC
        ic_1d = decay.ic_by_horizon.get(1, 0)
        if abs(ic_1d) < self.rules.min_ic_1d:
            reasons.append(f"IC_1d={ic_1d:.4f} < {self.rules.min_ic_1d}")

        # 峰值 IC
        if abs(decay_analysis.peak_ic) < self.rules.min_ic_peak:
            reasons.append(
                f"peak_IC={decay_analysis.peak_ic:.4f} < {self.rules.min_ic_peak}"
            )

        retired = len(reasons) > 0
        reason_str = "; ".join(reasons) if reasons else "healthy"
        return retired, reason_str

    def _append_history(self, name: str, health: FactorHealth) -> None:
        if name not in self._health_history:
            self._health_history[name] = []
        self._health_history[name].append(health)

    def _persist_snapshot(self, health_map: dict[str, FactorHealth]) -> None:
        """每轮写入一行 JSONL，便于增量回放。"""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.snapshot_dir / f"factor_health_{ts}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            for health in health_map.values():
                f.write(
                    json.dumps(self._health_to_dict(health), ensure_ascii=False) + "\n"
                )

    def _health_to_dict(self, h: FactorHealth) -> dict[str, Any]:
        return {
            "factor_name": h.factor_name,
            "timestamp": h.timestamp.isoformat(),
            "retired": h.retired,
            "retirement_reason": h.retirement_reason,
            "consecutive_failures": h.consecutive_failures,
            "half_life": h.decay.half_life,
            "decay_model": h.decay.decay_model,
            "optimal_horizon": h.decay.optimal_horizon,
            "turnover_at_optimal": h.decay.turnover_at_optimal,
            "ic_by_horizon": h.decay.ic_by_horizon,
            "ir_by_horizon": h.decay.ir_by_horizon,
            "peak_ic": h.decay_analysis.peak_ic,
            "peak_period": h.decay_analysis.peak_period,
            "half_life_days": h.decay_analysis.half_life_days,
        }

    @classmethod
    def load_history(cls, snapshot_dir: str | Path) -> dict[str, list[FactorHealth]]:
        """从 JSONL 目录加载历史健康度（用于冷启动）。"""
        history: dict[str, list[FactorHealth]] = {}
        for path in Path(snapshot_dir).glob("*.jsonl"):
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    health = cls._dict_to_health(d)
                    history.setdefault(health.factor_name, []).append(health)
        return history

    @staticmethod
    def _dict_to_health(d: dict[str, Any]) -> FactorHealth:
        # 简化重建，仅保留关键字段
        return FactorHealth(
            factor_name=d["factor_name"],
            timestamp=datetime.fromisoformat(d["timestamp"]),
            decay=None,  # type: ignore
            decay_analysis=None,  # type: ignore
            retired=d.get("retired", False),
            retirement_reason=d.get("retirement_reason", ""),
            consecutive_failures=d.get("consecutive_failures", 0),
            metadata={},
        )


# ── CLI / 定时任务入口 ────────────────────────────────────────────────────


def create_decay_monitor_from_config(config: dict[str, Any]) -> DecayMonitor:
    """从配置字典构建 DecayMonitor（供 Airflow/Prefect/Dramatiq 调用）。"""
    return DecayMonitor(
        factor_panel_provider=config["factor_panel_provider"],
        price_panel_provider=config["price_panel_provider"],
        universe_provider=config["universe_provider"],
        rules=RetirementRule(**config.get("rules", {})),
        snapshot_dir=config.get("snapshot_dir", "data/factor_health"),
        monitoring_interval_hours=config.get("monitoring_interval_hours", 4),
        horizons=config.get("horizons", [1, 3, 5, 10, 20, 60]),
    )


__all__ = [
    "RetirementRule",
    "FactorHealth",
    "DecayMonitor",
    "create_decay_monitor_from_config",
]
