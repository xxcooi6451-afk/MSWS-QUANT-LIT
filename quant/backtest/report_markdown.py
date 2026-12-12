"""Markdown rendering layer for Brinson attribution reports."""
from __future__ import annotations

import base64
import datetime
from typing import Any

from quant.backtest.report_common import (
    _CHARTS_AVAILABLE,
    _extract_chart_data,
    _fmt_num,
    _fmt_pct,
    _result_to_dict,
    _safe_text,
    chart_cumulative_attribution,
    chart_return_timeline,
    chart_waterfall_attribution,
)

_PNG_DATA_PREFIX = "data:" + "image/png;base64,"


def _markdown_header(attr: dict[str, Any], symbol: str, run_id: str, strategy: str) -> list[str]:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return [
        "# 📊 Brinson-Fachler 业绩归因报告",
        "",
        f"**标的**: `{symbol}`  ·  **策略**: {strategy}  ·  **Run**: `{run_id}`",
        f"**区间**: {attr.get('start_safe', '?')} ~ {attr.get('end_safe', '?')}",
        f"**生成时间**: {now}",
        "",
        "---",
        "",
    ]


def _markdown_summary(cum: dict[str, Any]) -> list[str]:
    return [
        "## 📈 累计收益",
        "",
        "| 指标 | 值 |",
        "|------|-----|",
        f"| 组合累计收益 | {_fmt_pct(cum.get('portfolio_return', 0))} |",
        f"| 基准累计收益 | {_fmt_pct(cum.get('benchmark_return', 0))} |",
        f"| 总超额 (Active) | {_fmt_pct(cum.get('active', 0))} |",
        "",
        "---",
        "",
        "## 🔬 Brinson 三因子",
        "",
        "| 因子 | 贡献 |",
        "|------|------|",
        f"| 配置效应 (Allocation) | {_fmt_pct(cum.get('allocation', 0))} |",
        f"| 选择效应 (Selection) | {_fmt_pct(cum.get('selection', 0))} |",
        f"| 交叉效应 (Interaction) | {_fmt_pct(cum.get('interaction', 0))} |",
        f"| **合计 Active** | **{_fmt_pct(cum.get('active', 0))}** |",
        "",
    ]


def _markdown_risk(attr: dict[str, Any]) -> list[str]:
    ir = attr.get("info_ratio", 0)
    te = attr.get("tracking_error", 0)
    return [
        "---",
        "",
        "## 📐 风险指标",
        "",
        "| 指标 | 值 | 说明 |",
        "|------|-----|------|",
        f"| 年化信息比率 (IR) | {_fmt_num(ir, 3)} | IR>0.5 良好，>1 优秀 |",
        f"| 年化跟踪误差 | {_fmt_pct(te)} | 组合与基准偏离度 |",
        "",
    ]


def _markdown_image(png: bytes, alt: str) -> str:
    if not png:
        return ""
    encoded = base64.b64encode(png).decode("ascii")
    return f'<img src="{_PNG_DATA_PREFIX}{encoded}" alt="{alt}" width="700" />'


def _markdown_charts(attr: dict[str, Any]) -> list[str]:
    if not (_CHARTS_AVAILABLE and chart_cumulative_attribution is not None):
        return []

    chart_data = _extract_chart_data(attr)
    dates = chart_data["dates"]
    if len(dates) < 2:
        return []

    lines = ["---", "", "## 🖼️ 可视化图表", ""]
    lines.append(_markdown_image(
        chart_cumulative_attribution(
            dates,
            chart_data["daily_alloc"],
            chart_data["daily_sel"],
            chart_data["daily_int"],
            output_format="png",
        ),
        "累计归因曲线",
    ))
    lines.append(_markdown_image(
        chart_return_timeline(
            dates,
            chart_data["portfolio_series"],
            chart_data["benchmark_series"],
            chart_data["daily_active"],
            output_format="png",
        ),
        "组合 vs 基准收益",
    ))

    sectors = chart_data["sectors"]
    if sectors:
        lines.append(_markdown_image(
            chart_waterfall_attribution(
                sectors,
                chart_data["sec_alloc"],
                chart_data["sec_sel"],
                chart_data["sec_int"],
                output_format="png",
            ),
            "行业归因瀑布",
        ))
    lines.append("")
    return lines


def _markdown_sector_summary(attr: dict[str, Any]) -> list[str]:
    sector_summary = attr.get("sector_summary", {})
    if not sector_summary:
        return []

    lines = [
        "---",
        "",
        "## 🏭 行业贡献",
        "",
        "| 行业 | 配置 | 选择 | 交叉 | 合计 | 平均权重 |",
        "|------|------|------|------|------|----------|",
    ]
    for sector, values in sorted(
        sector_summary.items(),
        key=lambda kv: -abs(kv[1].get("total", 0)),
    ):
        lines.append(
            f"| {_safe_text(sector, max_len=40)} "
            f"| {_fmt_pct(values.get('allocation', 0))} "
            f"| {_fmt_pct(values.get('selection', 0))} "
            f"| {_fmt_pct(values.get('interaction', 0))} "
            f"| **{_fmt_pct(values.get('total', 0))}** "
            f"| {_fmt_pct(values.get('avg_weight', 0))} |"
        )
    lines.append("")
    return lines


def _markdown_daily(attr: dict[str, Any], include_daily: bool) -> list[str]:
    per_day = attr.get("per_day", [])
    if not include_daily or not per_day:
        return []

    lines = [
        "---",
        "",
        f"## 📅 每日归因明细（共 {len(per_day)} 天）",
        "",
        "| 日期 | 配置 | 选择 | 交叉 | 主动收益 |",
        "|------|------|------|------|----------|",
    ]
    lines.extend([
        (
            f"| {_safe_text(day.get('date', ''), max_len=20)} "
            f"| {_fmt_pct(day.get('allocation', 0))} "
            f"| {_fmt_pct(day.get('selection', 0))} "
            f"| {_fmt_pct(day.get('interaction', 0))} "
            f"| {_fmt_pct(day.get('active_return', 0))} |"
        )
        for day in per_day
    ])
    lines.append("")
    return lines


def generate_markdown(result: dict[str, Any] | object,
                      *,
                      symbol: str = "?",
                      run_id: str = "?",
                      strategy: str = "?",
                      include_daily: bool = False,
                      enable_chart: bool = True) -> str:
    """Generate a Brinson attribution report as Markdown."""
    attr = _result_to_dict(result)
    attr["start_safe"] = _safe_text(attr.get("start_date", "?"), max_len=20)
    attr["end_safe"] = _safe_text(attr.get("end_date", "?"), max_len=20)

    lines = _markdown_header(
        attr,
        _safe_text(symbol, max_len=80),
        _safe_text(run_id, max_len=80),
        _safe_text(strategy, max_len=80),
    )
    lines.extend(_markdown_summary(attr.get("cumulative", {})))
    lines.extend(_markdown_risk(attr))
    if enable_chart:
        lines.extend(_markdown_charts(attr))
    lines.extend(_markdown_sector_summary(attr))
    lines.extend(_markdown_daily(attr, include_daily))
    lines.extend([
        "---",
        "*由 Vibe Trading 量化回测系统自动生成 "
        f"· {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
    ])
    return "\n".join(lines)
