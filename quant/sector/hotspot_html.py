"""HTML rendering helpers for the N-pattern hotspot report."""
from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any

_MAX_INPUT_LENGTH = 1024


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _safe_str(value: Any, default: str = "", max_len: int = _MAX_INPUT_LENGTH) -> str:
    if value is None:
        return default
    text = str(value)
    return text if len(text) <= max_len else text[:max_len] + "..."


def _fmt_pct(value: Any, default: str = "0.00") -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return f"{value:.2f}"


def _fmt_optional_pct(value: Any, digits: int = 2) -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return "—"
    return f"{value:.{digits}f}%"


def _fmt_inflow(value: float) -> str:
    if not math.isfinite(value):
        return "-"
    if abs(value) >= 1e8:
        return f"{value / 1e8:.2f}亿"
    if abs(value) >= 1e4:
        return f"{value / 1e4:.0f}万"
    return f"{value:.0f}"


def _escape(value: Any) -> str:
    return html.escape(_safe_str(value), quote=True)


def _inflow_bar(inflow: float, max_inflow: float) -> tuple[float, str]:
    if max_inflow <= 0:
        return 0.0, "#3fb950"
    ratio = abs(inflow) / abs(max_inflow)
    if not math.isfinite(ratio):
        ratio = 0
    percent = min(ratio * 100, 100)
    color = "#3fb950" if inflow > 0 else "#f85149"
    return percent, color


def _render_style() -> list[str]:
    return [
        "<style>",
        "  * { margin:0; padding:0; box-sizing:border-box; }",
        "  body { font-family:'PingFang SC','Microsoft YaHei',sans-serif; background:#0d1117; color:#e6edf3; }",
        "  .header { background:linear-gradient(135deg,#1a1a2e,#16213e); padding:24px 32px; border-bottom:1px solid #21262d; }",
        "  .header h1 { color:#58a6ff; font-size:22px; }",
        "  .header p { color:#8b949e; margin-top:6px; font-size:13px; }",
        "  .container { padding:24px 32px; max-width:1400px; margin:0 auto; }",
        "  .section { margin-bottom:40px; }",
        "  .section-title { font-size:16px; color:#8b949e; margin-bottom:16px; padding-bottom:8px; border-bottom:1px solid #21262d; display:flex; align-items:center; gap:8px; }",
        "  .badge { background:#1f6feb; color:#fff; padding:2px 8px; border-radius:10px; font-size:11px; }",
        "  .grid-3 { display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }",
        "  .card { background:#161b22; border:1px solid #21262d; border-radius:8px; padding:16px; }",
        "  .card-title { font-size:13px; color:#8b949e; margin-bottom:4px; }",
        "  .card-value { font-size:24px; font-weight:700; color:#e6edf3; }",
        "  .card-sub { font-size:12px; color:#8b949e; margin-top:4px; }",
        "  table { width:100%; border-collapse:collapse; }",
        "  th { text-align:left; padding:10px 12px; font-size:12px; color:#8b949e; border-bottom:1px solid #21262d; background:#161b22; white-space:nowrap; }",
        "  td { padding:10px 12px; font-size:13px; border-bottom:1px solid #21262d; }",
        "  tr:hover { background:#1f2430; }",
        "  .rank { color:#f0883e; font-weight:700; width:36px; }",
        "  .rank-1 { color:#ffd700; }",
        "  .rank-2 { color:#c0c0c0; }",
        "  .rank-3 { color:#cd7f32; }",
        "  .bar-cell { position:relative; }",
        "  .bar-fill { height:6px; border-radius:3px; margin-top:4px; }",
        "  .bar-label { font-size:11px; color:#8b949e; margin-top:2px; }",
        "  .inflow-positive { color:#3fb950; }",
        "  .inflow-negative { color:#f85149; }",
        "  .breakout-badge { background:#27ae60; color:#fff; padding:2px 6px; border-radius:4px; font-size:11px; }",
        "  .lead-stock { color:#58a6ff; font-size:12px; }",
        "  .concept-tag { display:inline-block; background:#21262d; border:1px solid #30363d; padding:2px 8px; border-radius:4px; font-size:11px; color:#8b949e; margin:2px; }",
        "</style>",
    ]


def _render_header(result: Any, cfg: dict[str, Any]) -> list[str]:
    safe_date = _escape(result.analysis_date)
    safe_pullback = _escape(_fmt_pct(cfg.get("pullback_min", 2.0)))
    safe_breakout = _escape(_fmt_pct(cfg.get("breakout_min", 1.0)))
    total_breakouts = len(result.all_breakouts)
    unique_sectors = len({item.bk_code for item in result.all_breakouts})
    return [
        "<div class=\"header\">",
        "  <h1>🔥 热点板块分析报告</h1>",
        f"  <p>分析日期: {safe_date} | N形突破参数: 回撤≥{safe_pullback}% 突破≥{safe_breakout}% | 共检测到 {total_breakouts} 个突破信号，覆盖 {unique_sectors} 个板块</p>",
        "</div>",
        "<div class=\"container\">",
    ]


def _render_summary(result: Any, unique_sectors: int) -> list[str]:
    return [
        "<div class=\"section\">",
        "  <div class=\"section-title\">📊 分析摘要</div>",
        "  <div class=\"grid-3\">",
        f"    <div class=\"card\"><div class=\"card-title\">N形突破板块数</div><div class=\"card-value\">{len(result.hotspots)}</div><div class=\"card-sub\">覆盖 {unique_sectors} 个唯一板块</div></div>",
        f"    <div class=\"card\"><div class=\"card-title\">概念领头羊数</div><div class=\"card-value\">{len(result.concept_leaders)}</div><div class=\"card-sub\">按资金净流入排序</div></div>",
        f"    <div class=\"card\"><div class=\"card-title\">稀缺领头羊数</div><div class=\"card-value\">{len(result.rare_leaders)}</div><div class=\"card-sub\">突破得分 × 独特性</div></div>",
        "  </div>",
        "</div>",
    ]


def _render_hotspot_table(result: Any, max_inflow: float) -> list[str]:
    parts = [
        "<div class=\"section\">",
        "<div class=\"section-title\">🏆 热点行业排名 <span class=\"badge\">N形突破 × 资金净流入</span></div>",
        "<table><thead><tr>",
    ]
    headers = ("#", "板块", "N形突破次数", "平均突破幅度", "3日后续均收益",
                "胜率(3日)", "净流入", "资金占比", "领头个股", "领头涨幅")
    parts.extend(f"<th>{header}</th>" for header in headers)
    parts.append("</tr></thead><tbody>")

    for hotspot in result.hotspots:
        inflow_class = "inflow-positive" if hotspot.net_inflow > 0 else "inflow-negative"
        rank_class = "rank-1" if hotspot.rank == 1 else "rank-2" if hotspot.rank == 2 else "rank-3" if hotspot.rank == 3 else ""
        bar_percent, bar_color = _inflow_bar(hotspot.net_inflow, max_inflow)
        hit_rate_pct = (
            hotspot.hit_rate * 100 if hotspot.hit_rate is not None else None
        )
        safe_name = _escape(hotspot.name)
        safe_code = _escape(hotspot.bk_code)
        safe_lead = _escape(hotspot.lead_stock)
        safe_bar = _fmt_pct(bar_percent, "0")

        parts.extend([
            "<tr>",
            f"  <td class=\"rank {rank_class}\">{int(hotspot.rank)}</td>",
            f"  <td><strong>{safe_name}</strong><br><span style=\"color:#8b949e;font-size:11px\">{safe_code}</span></td>",
            f"  <td><span class=\"breakout-badge\">{int(hotspot.breakout_count)}</span></td>",
            f"  <td>{_fmt_pct(hotspot.avg_breakout_pct)}%</td>",
            f"  <td>{_fmt_optional_pct(hotspot.avg_forward_3d)}</td>",
            f"  <td>{_fmt_optional_pct(hit_rate_pct, 0)}</td>",
            f"  <td class=\"{inflow_class}\">{_fmt_inflow(hotspot.net_inflow)}</td>",
            f"  <td class=\"bar-cell\"><div class=\"bar-fill\" style=\"width:{safe_bar}%;background:{bar_color}\"></div><div class=\"bar-label\">{_fmt_pct(abs(hotspot.inflow_ratio))}%</div></td>",
            f"  <td class=\"lead-stock\">{safe_lead}</td>",
            f"  <td>{_fmt_pct(hotspot.lead_pct)}%</td>",
            "</tr>",
        ])
    parts.append("</tbody></table></div>")
    return parts


def _render_concept_table(result: Any) -> list[str]:
    parts = [
        "<div class=\"section\">",
        "<div class=\"section-title\">💰 概念资金领头羊 <span class=\"badge\">按净流入排序</span></div>",
        "<table><thead><tr>",
    ]
    headers = ("排名", "概念名称", "净流入", "流入占比", "Top1个股", "净流入",
                "Top2个股", "净流入", "Top3个股", "净流入")
    parts.extend(f"<th>{header}</th>" for header in headers)
    parts.append("</tr></thead><tbody>")

    for leader in result.concept_leaders:
        inflow_class = "inflow-positive" if leader.net_inflow > 0 else "inflow-negative"
        rank_class = "rank-1" if leader.rank_by_inflow == 1 else "rank-2" if leader.rank_by_inflow == 2 else "rank-3" if leader.rank_by_inflow == 3 else ""
        stocks = list(leader.top_stocks[:3])
        while len(stocks) < 3:
            stocks.append({"name": "-", "net_inflow": 0})

        stock_cells: list[str] = []
        for stock in stocks:
            if not isinstance(stock, dict):
                stock = {"name": "-", "net_inflow": 0}
            stock_class = "inflow-positive" if _safe_float(stock.get("net_inflow", 0)) > 0 else "inflow-negative"
            stock_cells.append(_escape(stock.get("name", "-")))
            stock_cells.append(_fmt_inflow(_safe_float(stock.get("net_inflow", 0))))
            stock_cells.append(stock_class)

        parts.extend([
            "<tr>",
            f"  <td class=\"rank {rank_class}\">{int(leader.rank_by_inflow)}</td>",
            f"  <td><strong>{_escape(leader.concept_name)}</strong></td>",
            f"  <td class=\"{inflow_class}\">{_fmt_inflow(leader.net_inflow)}</td>",
            f"  <td>{_fmt_pct(leader.inflow_ratio)}%</td>",
            f"  <td class=\"lead-stock\">{stock_cells[0]}</td>",
            f"  <td class=\"{stock_cells[2]}\">{stock_cells[1]}</td>",
            f"  <td class=\"lead-stock\">{stock_cells[3]}</td>",
            f"  <td class=\"{stock_cells[5]}\">{stock_cells[4]}</td>",
            f"  <td class=\"lead-stock\">{stock_cells[6]}</td>",
            f"  <td class=\"{stock_cells[8]}\">{stock_cells[7]}</td>",
            "</tr>",
        ])
    parts.append("</tbody></table></div>")
    return parts


def _render_rare_table(result: Any) -> list[str]:
    parts = [
        "<div class=\"section\">",
        "<div class=\"section-title\">⭐ 稀缺领头羊 <span class=\"badge\">热点板块 + 突破 + 低重合 + 高流入</span></div>",
        "<table><thead><tr>",
    ]
    headers = ("排名", "板块", "所属概念", "突破得分", "净流入", "资金占比",
                "领头个股", "个股涨幅", "独特性")
    parts.extend(f"<th>{header}</th>" for header in headers)
    parts.append("</tr></thead><tbody>")

    for index, leader in enumerate(result.rare_leaders, 1):
        inflow_class = "inflow-positive" if leader.net_inflow > 0 else "inflow-negative"
        rank_class = "rank-1" if index == 1 else "rank-2" if index == 2 else "rank-3" if index == 3 else ""
        uniqueness = leader.uniqueness_score if math.isfinite(leader.uniqueness_score) else 0.0
        uniqueness_bar = uniqueness * 100

        parts.extend([
            "<tr>",
            f"  <td class=\"rank {rank_class}\">{index}</td>",
            f"  <td><strong>{_escape(leader.name)}</strong></td>",
            f"  <td><span class=\"concept-tag\">{_escape(leader.concept)}</span></td>",
            f"  <td><strong>{_fmt_pct(leader.breakout_score, '0.0')}</strong></td>",
            f"  <td class=\"{inflow_class}\">{_fmt_inflow(leader.net_inflow)}</td>",
            f"  <td>{_fmt_pct(leader.inflow_ratio)}%</td>",
            f"  <td class=\"lead-stock\">{_escape(leader.lead_stock)}</td>",
            f"  <td>{_fmt_pct(leader.lead_pct)}%</td>",
            f"  <td class=\"bar-cell\"><div class=\"bar-fill\" style=\"width:{uniqueness_bar:.0f}%;background:#9b59b6\"></div><div class=\"bar-label\">{_fmt_pct(uniqueness)}</div></td>",
            "</tr>",
        ])
    parts.append("</tbody></table></div>")
    return parts


def _render_breakout_table(result: Any, total_breakouts: int) -> list[str]:
    parts = [
        "<div class=\"section\">",
        f"<div class=\"section-title\">📋 N形突破明细 <span class=\"badge\">全部 {total_breakouts} 条（最近200条）</span></div>",
        "<table><thead><tr>",
    ]
    headers = ("日期", "板块", "板块名", "回撤深度", "突破幅度", "后1日", "后3日", "后5日", "净流入")
    parts.extend(f"<th>{header}</th>" for header in headers)
    parts.append("</tr></thead><tbody>")

    for breakout in sorted(result.all_breakouts, key=lambda item: item.date, reverse=True)[:200]:
        inflow_class = "inflow-positive" if breakout.net_inflow > 0 else "inflow-negative"
        parts.extend([
            "<tr>",
            f"  <td>{_escape(breakout.date)}</td>",
            f"  <td>{_escape(breakout.bk_code)}</td>",
            f"  <td>{_escape(breakout.name)}</td>",
            f"  <td>{_fmt_pct(breakout.pullback_depth)}%</td>",
            f"  <td><strong style=\"color:#3fb950\">{_fmt_pct(breakout.breakout_pct)}%</strong></td>",
            f"  <td>{_fmt_optional_pct(breakout.forward_1d)}</td>",
            f"  <td>{_fmt_optional_pct(breakout.forward_3d)}</td>",
            f"  <td>{_fmt_optional_pct(breakout.forward_5d)}</td>",
            f"  <td class=\"{inflow_class}\">{_fmt_inflow(breakout.net_inflow)}</td>",
            "</tr>",
        ])
    parts.append("</tbody></table></div></div></body></html>")
    return parts


def render_hotspot_html(result: Any, output_path: Path | str) -> Path:
    """Render a complete hotspot report and write it to ``output_path``."""
    path = Path(output_path)
    cfg = result.config or {
        "lookback": 20,
        "pullback_min": 2.0,
        "breakout_min": 1.0,
    }
    total_breakouts = len(result.all_breakouts)
    unique_sectors = len({item.bk_code for item in result.all_breakouts})
    max_inflow = max(
        (abs(item.net_inflow) for item in result.hotspots if math.isfinite(item.net_inflow)),
        default=1.0,
    )
    max_inflow = max(max_inflow, 1.0)

    parts = [
        "<!DOCTYPE html>",
        "<html lang=\"zh-CN\">",
        "<head>",
        "<meta charset=\"UTF-8\">",
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">",
        f"<title>热点板块分析 {_escape(result.analysis_date)}</title>",
        *_render_style(),
        "</head>",
        "<body>",
        *_render_header(result, cfg),
        *_render_summary(result, unique_sectors),
        *_render_hotspot_table(result, max_inflow),
        *_render_concept_table(result),
        *_render_rare_table(result),
        *_render_breakout_table(result, total_breakouts),
    ]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(parts), encoding="utf-8", errors="replace")
    return path


__all__ = ["render_hotspot_html"]
