"""Bridge: convert research reports into executable backtest configurations.

Exports holding_horizon / invalidation / benchmark alongside strategy mapping.
回测台审计升级：短持有窗禁 dual_ma、因子过滤层、可执行 kill、三腿验收元数据。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from quant.backtest.strategies.registry import STRATEGIES

if TYPE_CHECKING:
    from .engine import ResearchReport

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BacktestConfig:
    """A backtest configuration extracted from a research report."""

    symbol: str
    strategy_type: str
    strategy_params: dict[str, Any] = field(default_factory=dict)
    factor_weights: dict[str, float] = field(default_factory=dict)
    risk_constraints: dict[str, Any] = field(default_factory=dict)
    source_report_symbol: str = ""
    holding_horizon: int = 0
    entry_condition: str = ""
    invalidation: str = ""
    benchmark: str = ""
    case_type: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> list[str]:
        """Return a list of validation errors (empty means valid)."""
        errors: list[str] = []
        if not self.symbol:
            errors.append("missing symbol")
        if self.strategy_type not in STRATEGIES:
            errors.append("missing strategy_type")
            return errors
        if self.strategy_params.get("cash", 0) <= 0:
            errors.append("cash must be positive")
        for name, weight in self.factor_weights.items():
            if not 0.0 <= weight <= 1.0:
                errors.append(f"factor weight out of range: {name}")
        max_position = self.risk_constraints.get("max_position_pct")
        if max_position is not None and not 0.0 < max_position <= 1.0:
            errors.append("max_position_pct must be in (0, 1]")
        stop_loss = self.risk_constraints.get("stop_loss_pct")
        if stop_loss is not None and not 0.0 <= stop_loss <= 1.0:
            errors.append("stop_loss_pct must be in [0, 1]")
        return errors

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "strategy_type": self.strategy_type,
            "strategy_params": self.strategy_params,
            "factor_weights": self.factor_weights,
            "risk_constraints": self.risk_constraints,
            "holding_horizon": self.holding_horizon,
            "entry_condition": self.entry_condition,
            "invalidation": self.invalidation,
            "benchmark": self.benchmark,
            "case_type": self.case_type,
            "meta": dict(self.meta or {}),
        }


def _short_horizon_max() -> int:
    try:
        from quant.agent.research_data import load_playbook

        return int(load_playbook().get("short_horizon_max_days") or 2)
    except Exception:
        return 2


def _short_breakout_params() -> dict[str, Any]:
    try:
        from quant.agent.research_data import load_playbook

        raw = load_playbook().get("short_breakout_params") or {}
        if isinstance(raw, dict) and raw:
            return {
                "lookback_high": int(raw.get("lookback_high", 5)),
                "lookback_low": int(raw.get("lookback_low", 3)),
                "volume_mult": float(raw.get("volume_mult", 1.2)),
                "cash": float(raw.get("cash", 100000)),
            }
    except Exception:
        pass
    return {"lookback_high": 5, "lookback_low": 3, "volume_mult": 1.2, "cash": 100000}


def _kill_rules_for(case_type: str) -> list[dict[str, Any]]:
    try:
        from quant.agent.research_data import load_case_identity

        raw = (load_case_identity().get("kill_rules") or {}).get(case_type) or []
        return [dict(x) for x in raw if isinstance(x, dict)]
    except Exception:
        return []


def _acceptance_legs(case_type: str) -> dict[str, str]:
    try:
        from quant.agent.research_data import load_case_identity

        legs = load_case_identity().get("acceptance_legs") or {}
        raw = legs.get(case_type) or legs.get("default") or {}
        return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
    except Exception:
        return {"price_path": "backtest"}


def _report_context(report: ResearchReport) -> dict[str, Any]:
    case = dict(report.case or {})
    synthesis = dict(report.synthesis or {})
    hyp = dict(report.hypothesis or synthesis.get("hypothesis") or {})
    envelope = dict(synthesis.get("position_envelope") or {})
    playbook = dict(
        report.strategy_playbook or synthesis.get("strategy_playbook") or {}
    )
    horizon = int(
        playbook.get("holding_horizon_days")
        or hyp.get("horizon_days")
        or case.get("holding_horizon_days")
        or envelope.get("holding_horizon_days")
        or 5
    )
    return {
        "case": case,
        "case_type": str(case.get("case_type") or ""),
        "hyp": hyp,
        "envelope": envelope,
        "playbook": playbook,
        "conflicts": list(synthesis.get("conflicts") or []),
        "horizon": horizon,
    }


def _bind_risk(
    playbook: dict[str, Any],
    conflicts: list[Any],
    risk: dict[str, Any],
) -> dict[str, Any]:
    if playbook.get("max_position_pct") is not None:
        risk["max_position_pct"] = float(playbook["max_position_pct"])
        risk["tradeable"] = bool(playbook.get("tradeable"))
        risk["action"] = playbook.get("action")
    # 冲突绑定：未收口则禁止 executable
    if conflicts and playbook.get("action") not in ("veto", "watch"):
        risk["action"] = "watch"
        risk["tradeable"] = False
        risk["conflict_bound"] = True
    if playbook.get("action") in ("watch", "veto"):
        risk["tradeable"] = bool(playbook.get("tradeable"))
        risk["action"] = playbook.get("action")
    return risk


def _config_meta(
    *,
    case_type: str,
    horizon: int,
    conflicts: list[Any],
    risk: dict[str, Any],
    scale: dict[str, Any],
    gate_flags: dict[str, Any],
    factor_meta: dict[str, dict[str, str]],
) -> dict[str, Any]:
    bt_question = str(
        scale.get("bt_question")
        or (
            "gap_limit_fail_rate"
            if scale.get("envelope_floor_hit")
            else "strategy_path_pnl"
        )
    )
    legs = _acceptance_legs(case_type)
    if horizon <= _short_horizon_max():
        legs = dict(legs)
        legs.setdefault("t1_auction", "auction_replay")
        if case_type == "theme_beta":
            legs.setdefault("theme_eligibility", "verify_board")
            legs["price_shell"] = "backtest"
    return {
        "upgrades_applied": sorted({
            "horizon_engine_gate",
            "factor_filter_only",
            "kill_executable",
            "theme_three_legs" if case_type == "theme_beta" else "",
            "t1_replay_track" if horizon <= _short_horizon_max() else "",
            "conflict_bind" if conflicts or risk.get("conflict_bound") else "",
            "envelope_floor" if scale.get("envelope_floor_hit") else "",
        } - {""}),
        "horizon_engine_gate": gate_flags,
        "factor_meta": factor_meta,
        "kill_rules": _kill_rules_for(case_type),
        "acceptance_legs": legs,
        "bt_question": bt_question,
        "primary_acceptance": (
            "t1_replay" if horizon <= _short_horizon_max() else "daily_bar"
        ),
        "conflicts_n": len(conflicts),
    }


class ResearchToBacktestBridge:
    """Extracts executable backtest configs from analyst reports."""

    SIGNAL_TO_STRATEGY: dict[str, str] = {
        "short_term_uptrend": "dual_ma",
        "short_term_downtrend": "dual_ma",
        "near_high": "breakout",
        "near_low": "boll_squeeze",
    }

    FUNDAMENTAL_TO_FACTOR: dict[str, str] = {
        "undervalued_low_pe": "pe_ratio",
        "strong_profitability": "roe",
        "high_growth": "revenue_growth",
    }

    def generate_config(self, report: ResearchReport) -> BacktestConfig:
        """Generate one backtest config from a research report."""
        context = _report_context(report)
        strategy = self._extract_strategy(
            report, case_type=context["case_type"],
        )
        strategy, params, gate_flags = self._apply_horizon_engine_gate(
            strategy,
            horizon=context["horizon"],
            case_type=context["case_type"],
        )
        if report.status != "ready" or not strategy:
            return self._not_ready_config(
                report, context, strategy=strategy, gate_flags=gate_flags,
            )
        return self._ready_config(
            report,
            context=context,
            strategy=strategy,
            params=params,
            gate_flags=gate_flags,
        )

    def _not_ready_config(
        self,
        report: ResearchReport,
        context: dict[str, Any],
        *,
        strategy: str,
        gate_flags: dict[str, Any],
    ) -> BacktestConfig:
        case = context["case"]
        hyp = context["hyp"]
        envelope = context["envelope"]
        upgrades = ["horizon_engine_gate"] if gate_flags else []
        return BacktestConfig(
            symbol=report.symbol,
            strategy_type="",
            source_report_symbol=report.symbol,
            case_type=context["case_type"],
            holding_horizon=(
                context["horizon"] if strategy or context["horizon"] else int(
                    hyp.get("horizon_days")
                    or case.get("holding_horizon_days")
                    or envelope.get("holding_horizon_days")
                    or 0
                )
            ),
            invalidation=str(
                hyp.get("kill")
                or case.get("kill_criteria")
                or envelope.get("kill_criteria")
                or ""
            ),
            benchmark=self._benchmark(case),
            entry_condition="",
            meta={"upgrades_applied": upgrades},
        )

    def _entry_invalidation(
        self,
        context: dict[str, Any],
        strategy: str,
        gate_flags: dict[str, Any],
    ) -> tuple[str, str]:
        case = context["case"]
        hyp = context["hyp"]
        playbook = context["playbook"]
        invalidation = str(
            playbook.get("kill_criteria")
            or hyp.get("kill")
            or case.get("kill_criteria")
            or context["envelope"].get("kill_criteria")
            or ""
        )
        entry_rules = playbook.get("entry_rules") or []
        entry = (
            "；".join(str(x) for x in entry_rules[:3])
            if entry_rules
            else self._entry_condition(context["case_type"], strategy, gate_flags)
        )
        return entry, invalidation

    def _ready_config(
        self,
        report: ResearchReport,
        *,
        context: dict[str, Any],
        strategy: str,
        params: dict[str, Any],
        gate_flags: dict[str, Any],
    ) -> BacktestConfig:
        case_type = context["case_type"]
        playbook = context["playbook"]
        factors, factor_meta = self._extract_factors(report)
        risk = self._extract_risk(report, envelope=context["envelope"])
        risk = _bind_risk(playbook, context["conflicts"], risk)
        entry, invalidation = self._entry_invalidation(
            context, strategy, gate_flags,
        )
        scale = dict(playbook.get("research_scale") or {})
        meta = _config_meta(
            case_type=case_type,
            horizon=context["horizon"],
            conflicts=context["conflicts"],
            risk=risk,
            scale=scale,
            gate_flags=gate_flags,
            factor_meta=factor_meta,
        )
        if playbook.get("action") == "veto" or risk.get("action") == "veto":
            return BacktestConfig(
                symbol=report.symbol,
                strategy_type="",
                source_report_symbol=report.symbol,
                case_type=case_type,
                holding_horizon=context["horizon"],
                entry_condition=entry,
                invalidation=invalidation,
                benchmark=self._benchmark(context["case"]),
                risk_constraints=risk,
                meta=meta,
            )
        # watch / 信封过小：仍可导出短窗引擎供「风控问题」，但标记不可下单
        if risk.get("action") == "watch" or scale.get("envelope_floor_hit"):
            risk["tradeable"] = False
            meta["observe_only"] = True
            if meta["bt_question"] == "strategy_path_pnl":
                meta["bt_question"] = "gap_limit_fail_rate"

        config = BacktestConfig(
            symbol=report.symbol,
            strategy_type=strategy,
            strategy_params=params or self._default_params(strategy),
            factor_weights=factors,
            risk_constraints=risk,
            source_report_symbol=report.symbol,
            holding_horizon=context["horizon"],
            entry_condition=entry,
            invalidation=invalidation,
            benchmark=self._benchmark(context["case"]),
            case_type=case_type,
            meta=meta,
        )

        errors = config.validate()
        if errors:
            logger.warning("[bridge] config validation: %s", errors)

        return config

    def _apply_horizon_engine_gate(
        self,
        strategy: str,
        *,
        horizon: int,
        case_type: str,
    ) -> tuple[str, dict[str, Any], dict[str, Any]]:
        """horizon≤2 禁止 dual_ma，改短窗突破表达隔日/开盘带。"""
        flags: dict[str, Any] = {}
        if not strategy:
            return "", {}, flags
        short_max = _short_horizon_max()
        if horizon and horizon <= short_max and strategy == "dual_ma":
            flags = {
                "triggered": True,
                "from": "dual_ma",
                "to": "breakout",
                "reason": f"holding_horizon={horizon}≤{short_max} 禁均线波段尺子",
            }
            return "breakout", _short_breakout_params(), flags
        if (
            horizon
            and horizon <= short_max
            and strategy == "breakout"
            and case_type in ("theme_beta", "event", "")
        ):
            # 已是突破：压到短窗参数，对齐 T+1
            flags = {
                "triggered": True,
                "from": "breakout",
                "to": "breakout",
                "reason": f"short-window params for horizon={horizon}",
            }
            return "breakout", _short_breakout_params(), flags
        return strategy, self._default_params(strategy), flags

    def _extract_strategy(self, report: ResearchReport, *, case_type: str) -> str:
        """Map case_type first; fall back to market signals."""
        if case_type == "event":
            return "breakout"
        if case_type == "mean_revert":
            return "boll_squeeze"
        if case_type == "risk_off":
            return ""
        for analyst in report.analyst_reports:
            if analyst.role != "market":
                continue
            for signal in analyst.signals:
                if signal in self.SIGNAL_TO_STRATEGY:
                    return self.SIGNAL_TO_STRATEGY[signal]
        if case_type in ("trend", "theme_beta"):
            return "dual_ma"
        return ""

    def _extract_factors(
        self, report: ResearchReport,
    ) -> tuple[dict[str, float], dict[str, dict[str, str]]]:
        weights: dict[str, float] = {}
        meta: dict[str, dict[str, str]] = {}
        for analyst in report.analyst_reports:
            if analyst.role != "fundamentals":
                continue
            if "valuation_degraded" in (analyst.signals or []):
                return {}, {}
            for signal in analyst.signals:
                factor = self.FUNDAMENTAL_TO_FACTOR.get(signal)
                if factor:
                    weights[factor] = 0.5
                    meta[factor] = {"layer": "filter", "source_signal": signal}
        return weights, meta

    def _extract_risk(
        self,
        report: ResearchReport,
        *,
        envelope: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        envelope = dict(envelope or {})
        for analyst in report.analyst_reports:
            if analyst.role != "risk":
                continue
            max_pos = analyst.data.get("suggested_max_position_pct", 0.10)
            if envelope.get("max_position_pct") is not None:
                max_pos = min(float(max_pos), float(envelope["max_position_pct"]))
            return {
                "max_position_pct": max_pos,
                "stop_loss_pct": analyst.data.get("suggested_stop_loss_pct", 0.05),
                "annual_volatility": analyst.data.get("annual_volatility", 0.0),
                "max_drawdown": analyst.data.get("max_drawdown", 0.0),
                "holding_horizon_days": analyst.data.get("holding_horizon_days"),
                "kill_criteria": analyst.data.get("kill_criteria"),
            }
        out = {"max_position_pct": 0.10, "stop_loss_pct": 0.05}
        if envelope.get("max_position_pct") is not None:
            out["max_position_pct"] = float(envelope["max_position_pct"])
        return out

    @staticmethod
    def _benchmark(case: dict[str, Any]) -> str:
        if case.get("theme_label"):
            return f"theme:{case.get('theme_label')}"
        return "market"

    @staticmethod
    def _entry_condition(
        case_type: str, strategy: str, gate_flags: dict[str, Any] | None = None,
    ) -> str:
        if gate_flags and gate_flags.get("triggered"):
            return "短窗突破/开盘带确认（持有窗≤2，不用双均线）"
        if case_type == "event":
            return "催化剂窗口内且未触发 kill"
        if case_type == "theme_beta":
            return "题材生命周期非退潮且结构角色允许"
        if strategy == "dual_ma":
            return "短均线上穿/位于长均线上方"
        if strategy == "breakout":
            return "突破近高且量能确认"
        if strategy == "boll_squeeze":
            return "布林收口后向价值区间回归"
        return strategy

    @staticmethod
    def _default_params(strategy: str) -> dict[str, Any]:
        defaults: dict[str, dict[str, Any]] = {
            "dual_ma": {"short": 5, "long": 20, "cash": 100000},
            "breakout": {
                "lookback_high": 20,
                "lookback_low": 10,
                "volume_mult": 1.5,
                "cash": 100000,
            },
            "boll_squeeze": {"period": 20, "k": 2.0, "cash": 100000},
        }
        return defaults.get(strategy, {"cash": 100000})
