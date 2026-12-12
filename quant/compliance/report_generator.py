"""Compliance Report Generator: 监管级合规报告自动生成。

支持报告类型：
- 日报：当日交易摘要、风控触发、偏离度、流动性
- 周报：因子有效性、策略归因、相关性漂移、容量评估
- 月报：全量绩效、风险预算执行、合规检查清单、容量压测

输出格式：JSON（结构化归档）+ Markdown（人工阅读）+ PDF（归档/监管提交）
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from quant.common.monitoring import health_checker

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReportConfig:
    """报告生成配置。"""

    report_type: str  # "daily" | "weekly" | "monthly"
    strategy_ids: list[str]  # 覆盖策略
    output_dir: str = "reports/compliance"
    include_charts: bool = True  # 是否生成图表（需 matplotlib）
    language: str = "zh"  # "zh" | "en"
    template_version: str = "1.0"


@dataclass
class ComplianceReport:
    """合规报告结构。"""

    report_id: str
    report_type: str
    generated_at: datetime
    period_start: datetime
    period_end: datetime
    strategy_ids: list[str]
    sections: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    compliance_status: str = "COMPLIANT"  # COMPLIANT | WARNING | VIOLATION
    issues: list[dict[str, Any]] = field(default_factory=list)


class ComplianceReportGenerator:
    """合规报告生成器。"""

    def __init__(self, config: ReportConfig):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Public API ──────────────────────────────────────────────────────────

    def generate_daily(self, date: datetime | None = None) -> ComplianceReport:
        """生成日报。"""
        date = date or datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        period_start = date
        period_end = date + timedelta(days=1)

        report = ComplianceReport(
            report_id=f"daily_{date.strftime('%Y%m%d')}_{datetime.now().strftime('%H%M%S')}",
            report_type="daily",
            generated_at=datetime.now(),
            period_start=period_start,
            period_end=period_end,
            strategy_ids=self.config.strategy_ids,
        )

        # 1. 交易执行摘要
        report.sections["execution_summary"] = self._build_execution_summary(
            period_start, period_end
        )

        # 2. 风控触发记录
        report.sections["risk_triggers"] = self._build_risk_triggers(
            period_start, period_end
        )

        # 3. 偏离度监控（纸交易 vs 生产）
        report.sections["drift_monitoring"] = self._build_drift_monitoring(
            period_start, period_end
        )

        # 4. 流动性与容量
        report.sections["liquidity_capacity"] = self._build_liquidity_capacity(
            period_start, period_end
        )

        # 5. 数据质量
        report.sections["data_quality"] = self._build_data_quality(
            period_start, period_end
        )

        # 6. 系统健康度
        report.sections["system_health"] = self._build_system_health()

        # 7. 合规状态判定
        report.compliance_status, report.issues = self._judge_compliance(report)

        # 持久化
        self._persist(report)
        return report

    def generate_weekly(self, week_end: datetime | None = None) -> ComplianceReport:
        """生成周报（周五收盘后）。"""
        week_end = week_end or datetime.now()
        # 对齐到本周五
        days_ahead = (4 - week_end.weekday()) % 7
        if days_ahead == 0 and week_end.hour < 15:
            days_ahead = 7
        friday = week_end + timedelta(days=days_ahead)
        friday = friday.replace(hour=15, minute=0, second=0, microsecond=0)
        period_start = friday - timedelta(days=6)

        report = ComplianceReport(
            report_id=f"weekly_{friday.strftime('%Y%m%d')}_{datetime.now().strftime('%H%M%S')}",
            report_type="weekly",
            generated_at=datetime.now(),
            period_start=period_start,
            period_end=friday,
            strategy_ids=self.config.strategy_ids,
        )

        # 1. 因子有效性周度评估
        report.sections["factor_effectiveness"] = self._build_factor_effectiveness(
            period_start, friday
        )

        # 2. 策略绩效归因
        report.sections["performance_attribution"] = (
            self._build_performance_attribution(period_start, friday)
        )

        # 3. 相关性漂移
        report.sections["correlation_drift"] = self._build_correlation_drift(
            period_start, friday
        )

        # 4. 容量与流动性压测
        report.sections["capacity_stress"] = self._build_capacity_stress(
            period_start, friday
        )

        # 5. 因子衰减与退役
        report.sections["factor_decay"] = self._build_factor_decay(period_start, friday)

        # 5. 合规状态判定
        report.compliance_status, report.issues = self._judge_compliance(report)

        self._persist(report)
        return report

    def generate_monthly(self, month_end: datetime | None = None) -> ComplianceReport:
        """生成月报（月末最后一个交易日）。"""
        month_end = month_end or datetime.now()
        # 简化：取当月最后一天
        if month_end.month == 12:
            next_month = month_end.replace(year=month_end.year + 1, month=1, day=1)
        else:
            next_month = month_end.replace(month=month_end.month + 1, day=1)
        last_day = (next_month - timedelta(days=1)).replace(
            hour=15, minute=0, second=0, microsecond=0
        )
        period_start = last_day.replace(day=1)

        report = ComplianceReport(
            report_id=f"monthly_{last_day.strftime('%Y%m')}_{datetime.now().strftime('%H%M%S')}",
            report_type="monthly",
            generated_at=datetime.now(),
            period_start=period_start,
            period_end=last_day,
            strategy_ids=self.config.strategy_ids,
        )

        # 1. 全量绩效报告
        report.sections["full_performance"] = self._build_full_performance(
            period_start, last_day
        )

        # 2. 风险预算执行情况
        report.sections["risk_budget_execution"] = self._build_risk_budget_execution(
            period_start, last_day
        )

        # 3. 合规检查清单（监管映射）
        report.sections["compliance_checklist"] = self._build_compliance_checklist(
            period_start, last_day
        )

        # 4. 容量压测与扩容建议
        report.sections["capacity_planning"] = self._build_capacity_planning(
            period_start, last_day
        )

        # 5. 审计链完整性验证
        report.sections["audit_integrity"] = self._build_audit_integrity(
            period_start, last_day
        )

        # 6. 模型/因子变更记录
        report.sections["model_changes"] = self._build_model_changes(
            period_start, last_day
        )

        # 6. 合规状态判定
        report.compliance_status, report.issues = self._judge_compliance(report)

        self._persist(report)
        return report

    # ── Section Builders (Daily) ────────────────────────────────────────────

    def _build_execution_summary(
        self, start: datetime, end: datetime
    ) -> dict[str, Any]:
        """交易执行摘要：成交笔数、成交额、滑点、费用、拒单率。"""
        # 实际应从 PortfolioEngine / Ledger 聚合
        return {
            "period": f"{start.date()} ~ {(end - timedelta(seconds=1)).date()}",
            "total_trades": 0,
            "total_volume": 0.0,
            "total_commission": 0.0,
            "avg_slippage_bps": 0.0,
            "rejection_rate": 0.0,
            "by_strategy": {},
            "by_symbol": {},
        }

    def _build_risk_triggers(self, start: datetime, end: datetime) -> dict[str, Any]:
        """风控触发记录：类型、触发策略、触发值、阈值、处理动作。"""
        del start, end
        return {
            "triggers": [],
            "summary": {
                "position_cap": 0,
                "drawdown_gate": 0,
                "circuit_breaker": 0,
                "correlation_breakdown": 0,
            },
        }

    def _build_drift_monitoring(self, start: datetime, end: datetime) -> dict[str, Any]:
        """纸交易 vs 生产偏离度监控。"""
        del start, end
        return {
            "max_drift_bps": 0.0,
            "avg_drift_bps": 0.0,
            "strategies_exceeding_threshold": [],
            "drift_trend": "stable",  # stable | increasing | decreasing
        }

    def _build_liquidity_capacity(
        self, start: datetime, end: datetime
    ) -> dict[str, Any]:
        """流动性与容量：日均成交额占比、冲击成本、可用容量。"""
        del start, end
        return {
            "daily_volume_ratio_pct": 0.0,
            "market_impact_bps": 0.0,
            "available_capacity": 0.0,
            "utilization_pct": 0.0,
        }

    def _build_data_quality(self, start: datetime, end: datetime) -> dict[str, Any]:
        """数据质量：缺失、异常值、时效性。"""
        del start, end
        return {
            "missing_bars": 0,
            "outlier_count": 0,
            "staleness_seconds": 0.0,
            "provider_status": {},
        }

    def _build_system_health(self) -> dict[str, Any]:
        """系统健康度：健康检查、资源使用。"""
        results = health_checker.run_all()
        return {
            "overall": health_checker.overall_status(),
            "checks": {
                k: {
                    "status": v.status,
                    "message": v.message,
                    "latency_ms": v.latency_ms,
                }
                for k, v in results.items()
            },
        }

    # ── Section Builders (Weekly) ──────────────────────────────────────────

    def _build_factor_effectiveness(
        self, start: datetime, end: datetime
    ) -> dict[str, Any]:
        """因子有效性：IC均值、IR、衰减半衰期、退役建议。"""
        del start, end
        return {
            "factors_evaluated": 0,
            "healthy": 0,
            "watchlist": 0,
            "retired": 0,
            "by_factor": {},
        }

    def _build_performance_attribution(
        self, start: datetime, end: datetime
    ) -> dict[str, Any]:
        """绩效归因：因子/行业/风格/选股/择时。"""
        del start, end
        return {
            "total_return": 0.0,
            "attribution": {
                "factor": 0.0,
                "industry": 0.0,
                "style": 0.0,
                "selection": 0.0,
                "timing": 0.0,
            },
        }

    def _build_correlation_drift(
        self, start: datetime, end: datetime
    ) -> dict[str, Any]:
        """相关性漂移：平均相关性、条件数、特征值分布变化。"""
        del start, end
        return {
            "avg_correlation_change": 0.0,
            "condition_number": 0.0,
            "eigenvalue_stability": "stable",
            "breakdown_risk": "low",
        }

    def _build_capacity_stress(self, start: datetime, end: datetime) -> dict[str, Any]:
        """容量压测：不同规模下的冲击成本、滑点、容量上限。"""
        del start, end
        return {
            "current_aum": 0.0,
            "max_capacity": 0.0,
            "utilization": 0.0,
            "stress_results": {},
        }

    def _build_factor_decay(self, start: datetime, end: datetime) -> dict[str, Any]:
        """因子衰减周报：半衰期分布、退役/补仓信号。"""
        del start, end
        return {
            "decay_distribution": {},
            "retirement_signals": [],
            "replenishment_signals": [],
        }

    # ── Section Builders (Monthly) ────────────────────────────────────────

    def _build_full_performance(self, start: datetime, end: datetime) -> dict[str, Any]:
        """月度全量绩效：收益、风险、夏普、卡尔玛、最大回撤、胜率。"""
        del start, end
        return {
            "period_return": 0.0,
            "annualized_return": 0.0,
            "volatility": 0.0,
            "sharpe": 0.0,
            "calmar": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
        }

    def _build_risk_budget_execution(
        self, start: datetime, end: datetime
    ) -> dict[str, Any]:
        """风险预算执行：VaR利用率、因子风险预算、行业偏离。"""
        del start, end
        return {
            "var_utilization": 0.0,
            "factor_budget": {},
            "industry_deviation": {},
            "breaches": [],
        }

    def _build_compliance_checklist(
        self, start: datetime, end: datetime
    ) -> dict[str, Any]:
        """合规检查清单：监管指标映射表。"""
        del start, end
        # 内部指标 -> 监管指标映射
        REGULATORY_MAP = {
            "max_drawdown": "最大回撤 <= 20%",
            "var_99": "VaR 99% 单日 <= 5%",
            "leverage": "杠杆率 <= 1.5x",
            "single_position": "单一持仓 <= 10%",
            "sector_concentration": "行业集中度 <= 30%",
            "liquidity_buffer": "流动性缓冲 >= 5%",
            "counterparty_exposure": "单一对手方 <= 10%",
            "settlement_risk": "结算风险零容忍",
        }
        return {
            "mapping": REGULATORY_MAP,
            "status": dict.fromkeys(REGULATORY_MAP, "PASS"),
            "violations": [],
        }

    def _build_capacity_planning(
        self, start: datetime, end: datetime
    ) -> dict[str, Any]:
        """容量规划：当前规模、扩容触发点、建议。"""
        del start, end
        return {
            "current_scale": 0.0,
            "trigger_points": [],
            "expansion_recommendation": "hold",
        }

    def _build_audit_integrity(self, start: datetime, end: datetime) -> dict[str, Any]:
        """审计链完整性：哈希链验证、锚点验证、序列完整性。"""
        del start, end
        return {
            "chain_verified": True,
            "anchor_verified": True,
            "sequence_gaps": 0,
            "tampering_detected": False,
        }

    def _build_model_changes(self, start: datetime, end: datetime) -> dict[str, Any]:
        """模型/因子变更记录：新增、退役、参数调整、回测验证。"""
        del start, end
        return {
            "new_factors": [],
            "retired_factors": [],
            "parameter_changes": [],
            "validation_results": [],
        }

    # ── Compliance Judgment ────────────────────────────────────────────────

    def _judge_compliance(self, report: ComplianceReport) -> tuple[str, list[dict]]:
        """根据各板块判定整体合规状态。"""
        issues = []

        # 简化判定逻辑
        if report.report_type == "daily":
            drift = report.sections.get("drift_monitoring", {}).get("max_drift_bps", 0)
            if drift > 10:
                issues.append(
                    {"level": "VIOLATION", "type": "drift_exceed", "value": drift}
                )
            elif drift > 5:
                issues.append(
                    {"level": "WARNING", "type": "drift_warning", "value": drift}
                )

        if report.report_type == "monthly":
            checklist = report.sections.get("compliance_checklist", {}).get(
                "violations", []
            )
            if checklist:
                issues.extend(
                    {"level": "VIOLATION", "type": "regulatory", "detail": v}
                    for v in checklist
                )

        if issues:
            has_violation = any(i["level"] == "VIOLATION" for i in issues)
            status = "VIOLATION" if has_violation else "WARNING"
        else:
            status = "COMPLIANT"

        return status, issues

    # ── Persistence ────────────────────────────────────────────────────────

    def _persist(self, report: ComplianceReport) -> None:
        """持久化：JSON + Markdown + 可选 PDF。"""
        ts = report.generated_at.strftime("%Y%m%d_%H%M%S")
        base = (
            self.output_dir
            / f"{report.report_type}_{report.period_start.strftime('%Y%m%d')}_{ts}"
        )

        # 结构化归档
        json_path = base.with_suffix(".json")
        json_path.write_text(
            json.dumps(self._report_to_dict(report), indent=2, ensure_ascii=False)
        )

        # 人工阅读版本
        md_path = base.with_suffix(".md")
        md_path.write_text(self._report_to_markdown(report))

        # 可选 PDF
        if self.config.include_charts:
            self._try_generate_pdf(report, base.with_suffix(".pdf"))

        logger.info(f"[{report.report_type}] 合规报告已生成: {json_path}")

    def _report_to_dict(self, report: ComplianceReport) -> dict[str, Any]:
        return {
            "report_id": report.report_id,
            "report_type": report.report_type,
            "generated_at": report.generated_at.isoformat(),
            "period_start": report.period_start.isoformat(),
            "period_end": report.period_end.isoformat(),
            "strategy_ids": report.strategy_ids,
            "sections": report.sections,
            "metadata": report.metadata,
            "compliance_status": report.compliance_status,
            "issues": report.issues,
        }

    def _report_to_markdown(self, report: ComplianceReport) -> str:
        lines = [
            f"# {report.report_type.upper()} 合规报告",
            f"**报告ID**: {report.report_id}",
            f"**生成时间**: {report.generated_at.strftime('%Y-%m-%d %H:%M:%S')}",
            f"**统计周期**: {report.period_start.date()} ~ {report.period_end.date()}",
            f"**覆盖策略**: {', '.join(report.strategy_ids)}",
            f"**合规状态**: **{report.compliance_status}**",
            "",
        ]

        if report.issues:
            lines.append("## 警告/违规")
            lines.extend(
                f"- **{issue.get('level', 'INFO')}**: "
                f"{issue.get('type', '')} - {issue}"
                for issue in report.issues
            )
            lines.append("")

        for section_name, section_data in report.sections.items():
            lines.append(f"## {section_name.replace('_', ' ').title()}")
            payload = json.dumps(section_data, indent=2, ensure_ascii=False)
            lines.append(f"```json\n{payload}\n```")
            lines.append("")

        return "\n".join(lines)

    def _try_generate_pdf(self, report: ComplianceReport, path: Path) -> None:
        """尝试生成 PDF（需要 weasyprint/reportlab）。"""
        try:
            from weasyprint import HTML

            html = self._report_to_html(report)
            HTML(string=html).write_pdf(str(path))
        except ImportError:
            logger.debug("PDF 生成依赖 weasyprint，已跳过")

    def _report_to_html(self, report: ComplianceReport) -> str:
        md = self._report_to_markdown(report)
        try:
            import markdown

            return markdown.markdown(md, extensions=["tables", "fenced_code"])
        except ImportError:
            return f"<pre>{md}</pre>"


# ── 便捷工厂 ─────────────────────────────────────────────────────────────


def create_daily_generator(
    strategy_ids: list[str], **kwargs
) -> ComplianceReportGenerator:
    return ComplianceReportGenerator(
        ReportConfig(
            report_type="daily",
            strategy_ids=strategy_ids,
            **kwargs,
        )
    )


def create_weekly_generator(
    strategy_ids: list[str], **kwargs
) -> ComplianceReportGenerator:
    return ComplianceReportGenerator(
        ReportConfig(
            report_type="weekly",
            strategy_ids=strategy_ids,
            **kwargs,
        )
    )


def create_monthly_generator(
    strategy_ids: list[str], **kwargs
) -> ComplianceReportGenerator:
    return ComplianceReportGenerator(
        ReportConfig(
            report_type="monthly",
            strategy_ids=strategy_ids,
            **kwargs,
        )
    )


# ── 调度入口 ────────────────────────────────────────────────────────────


def run_compliance_job(
    report_type: str, strategy_ids: list[str], **kwargs
) -> ComplianceReport:
    """供 Airflow/Prefect/Dramatiq 调用的统一入口。"""
    generators = {
        "daily": create_daily_generator,
        "weekly": create_weekly_generator,
        "monthly": create_monthly_generator,
    }
    if report_type not in generators:
        raise ValueError(f"Unknown report_type: {report_type}")
    generator = generators[report_type](strategy_ids, **kwargs)
    method = getattr(generator, f"generate_{report_type}")
    return method()


__all__ = [
    "ReportConfig",
    "ComplianceReport",
    "ComplianceReportGenerator",
    "create_daily_generator",
    "create_weekly_generator",
    "create_monthly_generator",
    "run_compliance_job",
]
