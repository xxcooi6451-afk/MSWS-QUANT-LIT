"""quant/backtest/unified_dashboard.py

统一 HTML 看板：串联 Walk-Forward + 多因子归因 + 策略对比三个子系统。

设计原则：
  - 单文件 HTML，CSS/JS 全部 inline（除可选 Chart.js CDN）
  - 不联网（缺 CDN 时降级为静态 SVG 曲线）
  - 各 Tab 缺数据时显示占位符，不抛错
  - HTML 安全：所有变量经 html.escape 处理（防 XSS）
  - 复用 wf_report.py / mfa_report.py 的子函数逻辑（不修改原模块）

依赖（可选，缺失时降级）：
  - quant.backtest.wf_report.render_wf_html（WF 子报告）
  - quant.backtest.mfa_report.render_mfa_html（MFA 子报告）
  - quant.backtest.report_interactive.generate_interactive_html（交互图表）
  - quant.backtest.report_charts（SVG 降级）
"""
from __future__ import annotations

import html as _html
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from quant.backtest.kline_similarity import KLineSimilarityAnalysis

log = logging.getLogger(__name__)

# ── 颜色主题 ─────────────────────────────────────────────────────────────────
_C = {
    "primary":     "#2a3580",
    "secondary":   "#4a58a0",
    "accent":      "#1a9c5a",
    "accent_warm": "#f0a030",
    "negative":    "#d94040",
    "neutral":     "#6c7a8c",
    "bg":          "#f0f2f8",
    "white":       "#ffffff",
    "border":      "#dde3f0",
}


# ── HTML 安全 ─────────────────────────────────────────────────────────────────

def _esc(s: Any) -> str:
    """HTML 转义，None → 空字符串。"""
    if s is None:
        return ""
    return _html.escape(str(s), quote=True)


def _esc_json(obj: Any) -> str:
    """将对象 JSON 序列化后做 HTML 安全转义。"""
    return _html.escape(json.dumps(obj, ensure_ascii=False, default=str))


# ── 数值格式化 ───────────────────────────────────────────────────────────────

def _fmt_pct(v: float | None, decimals: int = 2) -> str:
    if v is None:
        return "N/A"
    sign = "+" if v >= 0 else ""
    return f"{sign}{v * 100:.{decimals}f}%"


def _fmt_val(v: float | None, decimals: int = 2) -> str:
    if v is None:
        return "N/A"
    return f"{float(v):.{decimals}f}"


# ── SVG 净值曲线（内联，不依赖外部资源）─────────────────────────────────────



@dataclass(frozen=True)
class _EquityScale:
    ax_x: int
    ax_y: int
    ax_w: int
    ax_h: int
    y_min: float
    y_max: float
    count: int

    def x(self, index: float) -> float:
        if self.count <= 1:
            return self.ax_x + self.ax_w / 2
        return self.ax_x + index / (self.count - 1) * self.ax_w

    def y(self, value: float) -> float:
        return (
            self.ax_y
            + self.ax_h
            - (value - self.y_min) / (self.y_max - self.y_min) * self.ax_h
        )


def _equity_axes(width: int, height: int) -> tuple[int, int, int, int]:
    pad_left, pad_right, pad_top, pad_bottom = 60, 20, 30, 40
    return (
        pad_left,
        pad_top,
        width - pad_left - pad_right,
        height - pad_top - pad_bottom,
    )


def _normalize_equity_series(
    nav: list[dict[str, Any]], bench: list[dict[str, Any]] | None
) -> tuple[list[float], list[float] | None]:
    base = nav[0].get("value") or 1.0
    norm = [e.get("value", 1.0) / base for e in nav]
    bench_norm = None
    if bench:
        bench_base = bench[0].get("value") or 1.0
        bench_norm = [e.get("value", 1.0) / bench_base for e in bench]
        count = min(len(norm), len(bench_norm))
        norm = norm[:count]
        bench_norm = bench_norm[:count]
    return norm, bench_norm


def _equity_value_range(
    norm: list[float], bench_norm: list[float] | None
) -> tuple[float, float]:
    all_values = norm + (bench_norm or [])
    y_min = min(all_values) * 0.98
    y_max = max(all_values) * 1.02
    if y_max <= y_min:
        return 0.0, 2.0
    return y_min, y_max


def _equity_points(values: list[float], scale: _EquityScale) -> str:
    return " ".join(
        f"{scale.x(float(index)):.1f},{scale.y(value):.1f}"
        for index, value in enumerate(values)
    )


def _equity_y_ticks(scale: _EquityScale) -> list[str]:
    ticks = []
    for i in range(6):
        value = scale.y_min + (scale.y_max - scale.y_min) * i / 5
        y = scale.y(value)
        ticks.append(
            f'<text x="{scale.ax_x - 6}" y="{y:.1f}" text-anchor="end" '
            f'dominant-baseline="middle" font-size="10" '
            f'fill="{_C["neutral"]}">{value:.2f}</text>'
        )
    return ticks


def _equity_x_ticks(nav: list[dict[str, Any]], scale: _EquityScale) -> list[str]:
    ticks = []
    step = max(1, scale.count // 8)
    for i in range(0, scale.count, step):
        x = scale.x(float(i))
        date = str(nav[i].get("date", ""))[:7]
        ticks.append(
            f'<text x="{x:.1f}" y="{scale.ax_y + scale.ax_h + 14}" text-anchor="middle" '
            f'font-size="10" fill="{_C["neutral"]}">{_esc(date)}</text>'
        )
    return ticks


def _equity_grid_lines(scale: _EquityScale) -> str:
    return "".join(
        f'<line x1="{scale.ax_x}" y1="{scale.y(scale.y_min + (scale.y_max - scale.y_min) * i / 5):.1f}" '
        f'x2="{scale.ax_x + scale.ax_w}" y2="{scale.y(scale.y_min + (scale.y_max - scale.y_min) * i / 5):.1f}" class="grid" />'
        for i in range(6)
    )


def _equity_bench_line(bench_points: str) -> str:
    if not bench_points:
        return ""
    return (
        f'<polyline points="{bench_points}" fill="none" '
        f'stroke="{_C["neutral"]}" stroke-width="1.5" stroke-dasharray="6,3" />'
    )


def _equity_area_polygon(points: str, scale: _EquityScale) -> str:
    last_x = scale.x(float(scale.count - 1))
    return (
        f'<polygon points="{scale.x(0):.1f},{scale.y(1.0):.1f} {points} '
        f'{last_x:.1f},{scale.y(1.0):.1f}" fill="{_C["accent"]}" opacity="0.08" />'
    )


def _equity_baseline_line(scale: _EquityScale) -> str:
    return (
        f'<line x1="{scale.ax_x}" y1="{scale.y(1.0):.1f}" x2="{scale.ax_x + scale.ax_w}" '
        f'y2="{scale.y(1.0):.1f}" stroke="{_C["neutral"]}" stroke-width="1" stroke-dasharray="4,2" opacity="0.6" />'
    )


def _render_equity_svg(
    width: int,
    height: int,
    scale: _EquityScale,
    points: str,
    bench_line: str,
    y_ticks: list[str],
    x_ticks: list[str],
) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">
  <defs>
    <style>
      .grid {{ stroke:#e8ecf4; stroke-width:1; }}
      .legend-text {{ font-family:sans-serif; font-size:11px; fill:#1a1a2e; }}
    </style>
  </defs>
  <rect x="{scale.ax_x}" y="{scale.ax_y}" width="{scale.ax_w}" height="{scale.ax_h}" fill="#ffffff" />
  {_equity_grid_lines(scale)}
  {_equity_area_polygon(points, scale)}
  {bench_line}
  <polyline points="{points}" fill="none" stroke="{_C["primary"]}" stroke-width="2" />
  {_equity_baseline_line(scale)}
  {''.join(y_ticks)}
  {''.join(x_ticks)}
  <text x="12" y="{scale.ax_y + scale.ax_h / 2}" text-anchor="middle" transform="rotate(-90,12,{scale.ax_y + scale.ax_h / 2})" font-size="12" fill="{_C["primary"]}" font-weight="bold">净值</text>
  <rect x="{scale.ax_x + scale.ax_w - 110}" y="{scale.ax_y + 5}" width="12" height="3" fill="{_C["primary"]}" />
  <text x="{scale.ax_x + scale.ax_w - 96}" y="{scale.ax_y + 11}" class="legend-text">组合</text>
  <rect x="{scale.ax_x + scale.ax_w - 60}" y="{scale.ax_y + 5}" width="12" height="3" fill="{_C["neutral"]}" stroke-dasharray="3,2" />
  <text x="{scale.ax_x + scale.ax_w - 46}" y="{scale.ax_y + 11}" class="legend-text">基准</text>
</svg>"""


def _equity_svg(
    nav: list[dict[str, Any]],
    bench: list[dict[str, Any]] | None = None,
    width: int = 700,
    height: int = 240,
) -> str:
    """生成 NAV 净值曲线 SVG。"""
    if not nav:
        return f'<p style="color:{_C["neutral"]};padding:20px">暂无净值数据</p>'

    ax_x, ax_y, ax_w, ax_h = _equity_axes(width, height)
    norm, bench_norm = _normalize_equity_series(nav, bench)
    y_min, y_max = _equity_value_range(norm, bench_norm)
    scale = _EquityScale(ax_x, ax_y, ax_w, ax_h, y_min, y_max, len(norm))

    points = _equity_points(norm, scale)
    bench_points = _equity_points(bench_norm, scale) if bench_norm else ""
    return _render_equity_svg(
        width,
        height,
        scale,
        points,
        _equity_bench_line(bench_points),
        _equity_y_ticks(scale),
        _equity_x_ticks(nav, scale),
    )


# ── Chart.js 净值曲线 JSON ───────────────────────────────────────────────────

def _nav_to_chart_json(
    strategy_runs: list[dict[str, Any]],
) -> str:
    """生成 Chart.js 净值曲线 JSON 数据，供 <script> 内联使用。

    strategy_runs[i] = {name, metrics, nav, bench}
    """
    datasets = []
    colors = [
        ("#2a3580", "rgba(42,53,128,0.15)"),
        ("#1a9c5a", "rgba(26,156,90,0.15)"),
        ("#f0a030", "rgba(240,160,48,0.15)"),
        ("#d94040", "rgba(217,64,64,0.15)"),
        ("#6c7a8c", "rgba(108,122,140,0.15)"),
    ]

    all_labels: list[str] = []
    for i, run in enumerate(strategy_runs):
        nav = run.get("nav") or []
        bench = run.get("bench") or []
        if not nav:
            continue

        base = nav[0].get("value") or 1.0
        norm = [e.get("value", 1.0) / base - 1 for e in nav]
        labels = [str(e.get("date", ""))[:10] for e in nav]

        if len(labels) > len(all_labels):
            all_labels = labels

        color_f, color_a = colors[i % len(colors)]
        datasets.append({
            "label": _esc(run.get("name", f"策略{i+1}")),
            "data": norm,
            "borderColor": color_f,
            "backgroundColor": color_a,
            "fill": True,
            "tension": 0.3,
            "pointRadius": 0,
            "borderWidth": 2,
        })

        # 基准曲线（如果有）
        if bench:
            bench_base = bench[0].get("value") or 1.0
            bench_norm = [e.get("value", 1.0) / bench_base - 1 for e in bench]
            datasets.append({
                "label": _esc(f"{run.get('name','策略'+str(i+1))} 基准"),
                "data": bench_norm,
                "borderColor": _C["neutral"],
                "backgroundColor": "transparent",
                "fill": False,
                "tension": 0.3,
                "pointRadius": 0,
                "borderWidth": 1.5,
                "borderDash": [6, 3],
            })

    return json.dumps({"labels": all_labels, "datasets": datasets}, ensure_ascii=False)


# ── WF 模块内容 ──────────────────────────────────────────────────────────────

def _wf_metrics(wf_result: Any) -> dict[str, Any]:
    """Extract metrics from walk-forward result."""
    dsr = float(wf_result.deflated_sharpe) if wf_result.deflated_sharpe is not None else 0.0
    oos_metrics = wf_result.oos_metrics or {}
    oos_return = oos_metrics.get("annual_return", 0) or 0
    oos_sharpe = oos_metrics.get("sharpe", 0) or 0
    oos_drawdown = oos_metrics.get("max_drawdown", 0) or 0

    return {
        "dsr": dsr,
        "oos_return": oos_return,
        "oos_sharpe": oos_sharpe,
        "oos_drawdown": oos_drawdown,
        "dsr_class": "up" if dsr > 1.0 else ("down" if dsr < -1.0 else ""),
        "oos_return_class": "up" if oos_return > 0 else "down",
        "oos_sharpe_class": "up" if oos_sharpe > 0 else "down",
    }


def _wf_summary_cards(metrics: dict[str, Any]) -> str:
    return f"""
  <div class="wf-summary-cards">
    <div class="card">
      <div class="card-label">Deflated Sharpe Score</div>
      <div class="card-value {metrics['dsr_class']}>{metrics['dsr']:.4f}</div>
    </div>
    <div class="card">
      <div class="card-label">OOS 年化收益</div>
      <div class="card-value {metrics['oos_return_class']}">{_fmt_pct(metrics['oos_return'])}</div>
    </div>
    <div class="card">
      <div class="card-label">OOS 夏普</div>
      <div class="card-value {metrics['oos_sharpe_class']}">{_fmt_val(metrics['oos_sharpe'], 3)}</div>
    </div>
    <div class="card">
      <div class="card-label">OOS 最大回撤</div>
      <div class="card-value down">{_fmt_pct(metrics['oos_drawdown'])}</div>
    </div>
  </div>"""


def _wf_config_html(wf_result: Any, metrics: dict[str, Any]) -> str:
    config = wf_result.config or {}
    items = [
        ("训练窗口", f"{config.get('train_months', 24)} 月"),
        ("测试窗口", f"{config.get('test_months', 6)} 月"),
        ("步长", f"{config.get('step_months', 3)} 月"),
        ("窗口数", str(wf_result.n_windows)),
        ("策略代码", _esc(config.get("code", "?"))),
        ("DSR Score", f"{metrics['dsr']:.4f}"),
    ]
    return ''.join(
        f'<span class="meta-item"><strong>{_esc(key)}</strong>: {_esc(value)}</span>'
        for key, value in items
    )


def _wf_fold_rows(folds: list[Any]) -> str:
    rows = ""
    for fold in folds:
        window = fold.window
        degradation = getattr(fold, "is_degradation", 0)
        degradation_class = "up" if degradation < 0 else "down"
        rows += f"""<tr>
  <td>{window.index}</td>
  <td>{window.train_start}</td>
  <td>{window.train_end}</td>
  <td>{window.test_start}</td>
  <td>{window.test_end}</td>
  <td class="up">{_fmt_val(fold.is_metrics.get('sharpe'), 3)}</td>
  <td class="down">{_fmt_val(fold.oos_metrics.get('sharpe'), 3)}</td>
  <td class="up">{_fmt_pct(fold.is_metrics.get('total_return'))}</td>
  <td class="down">{_fmt_pct(fold.oos_metrics.get('total_return'))}</td>
  <td class="{degradation_class}">{degradation:.2%}</td>
</tr>"""
    return rows


def _wf_fold_table(folds: list[Any]) -> str:
    return f"""<h3 class="section-title">窗口详情（IS vs OOS）</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>#</th><th>训练起</th><th>训练止</th>
          <th>测试起</th><th>测试止</th>
          <th>IS Sharpe</th><th>OOS Sharpe</th>
          <th>IS 收益</th><th>OOS 收益</th><th>退化比</th>
        </tr>
      </thead>
      <tbody>{_wf_fold_rows(folds)}</tbody>
    </table>
  </div>"""


def _wf_dsr_badge(dsr: float) -> str:
    badge_class = "dsr-red" if dsr > 1 else ("dsr-green" if dsr < -1 else "dsr-yellow")
    interpretation = (
        "显著（DSR > 1，过拟合风险低）" if dsr > 1
        else "失效（DSR < -1，策略逻辑可能已失效）" if dsr < -1
        else "边界（-1 ≤ DSR ≤ 1，建议扩大样本）"
    )
    return (
        f'<div class="dsr-badge {badge_class}">'
        f'<strong>DSR 解读：</strong> {interpretation}'
        f'&nbsp;|&nbsp; DSR Score = {dsr:.4f}'
        '</div>'
    )


def _wf_section(
    config_html: str,
    cards_html: str,
    dsr_badge: str,
    svg: str,
    fold_table: str,
) -> str:
    return f"""
<div class="wf-section">
  <div class="wf-header">
    <div class="wf-meta">{config_html}</div>
  </div>

  {cards_html}
  {dsr_badge}

  <h3 class="section-title">OOS 净值曲线</h3>
  <div class="chart-wrap">{svg}</div>
  {fold_table}
</div>"""


def _render_wf_content(wf_result: Any) -> str:
    """渲染 Walk-Forward 模块内容（inline SVG + 指标卡）。"""
    if wf_result is None:
        return (
            '<div class="placeholder">'
            '<span class="ph-icon">📊</span>'
            '<p>未提供 Walk-Forward 数据</p>'
            '<p class="ph-sub">请在调用 render_unified_dashboard 时传入 wf_result 参数</p>'
            '</div>'
        )

    try:
        metrics = _wf_metrics(wf_result)
        return _wf_section(
            _wf_config_html(wf_result, metrics),
            _wf_summary_cards(metrics),
            _wf_dsr_badge(metrics["dsr"]),
            _equity_svg(wf_result.oos_equity or []),
            _wf_fold_table(wf_result.folds or []),
        )
    except Exception as e:
        log.warning("[unified-dashboard] WF rendering failed: %s", e)
        return (
            '<div class="placeholder">'
            '<p>Walk-Forward 数据渲染失败（数据格式异常）</p></div>'
        )


# ── MFA 模块内容 ─────────────────────────────────────────────────────────────

def _mfa_metrics(mfa_result: Any) -> dict[str, Any]:
    """提取多因子归因展示所需的指标。"""
    alpha = getattr(mfa_result, "cumulative_alpha", 0) or 0
    active = getattr(mfa_result, "cumulative_total_active", 0) or 0
    contribs = getattr(mfa_result, "cumulative_factor_contrib", {}) or {}
    factor_names = list(getattr(mfa_result, "factor_names", []) or [])

    total_factor = sum(contribs.values())
    if abs(active) > 1e-12:
        coverage = abs(total_factor) / abs(active)
    else:
        coverage = 1.0 if abs(total_factor) < 1e-12 else 0.0

    sorted_contribs = sorted(
        contribs.items(), key=lambda kv: abs(kv[1]), reverse=True
    )
    total_abs = sum(abs(value) for value in contribs.values()) or 1.0
    top_contrib = sorted_contribs[0][1] * 100 if sorted_contribs else 0.0
    top_label = sorted_contribs[0][0] if sorted_contribs else "N/A"

    return {
        "alpha": alpha,
        "active": active,
        "coverage": coverage,
        "factor_names": factor_names,
        "sorted_contribs": sorted_contribs,
        "total_abs": total_abs,
        "top_contrib": top_contrib,
        "top_label": top_label,
        "start_date": getattr(mfa_result, "start_date", "?"),
        "end_date": getattr(mfa_result, "end_date", "?"),
        "n_days": getattr(mfa_result, "n_days", 0),
    }


def _mfa_regression_info(reg: Any) -> str:
    """渲染回归统计信息；缺失字段逐项降级。"""
    if reg is None:
        return ""

    r_squared = getattr(reg, "r_squared", None)
    adj_r_squared = getattr(reg, "adj_r_squared", None)
    alpha_t = getattr(reg, "alpha_t", None)
    items = []
    if r_squared is not None:
        items.append(
            '<div class="reg-item"><span class="reg-label">R²</span>'
            f'<span class="reg-val">{r_squared:.4f}</span></div>'
        )
    if adj_r_squared is not None:
        items.append(
            '<div class="reg-item"><span class="reg-label">Adj R²</span>'
            f'<span class="reg-val">{adj_r_squared:.4f}</span></div>'
        )
    if alpha_t is not None:
        items.append(
            '<div class="reg-item"><span class="reg-label">α t-stat</span>'
            f'<span class="reg-val">{alpha_t:.3f}</span></div>'
        )
    if not items:
        return ""
    return f'<div class="reg-info">{"".join(items)}</div>'


def _mfa_factor_rows(sorted_contribs: list[tuple[str, float]], total_abs: float) -> str:
    """渲染因子累计贡献明细表。"""
    rows = ""
    for factor_name, contribution in sorted_contribs:
        sign_class = "pos" if contribution >= 0 else "neg"
        sign_symbol = "+" if contribution >= 0 else ""
        percentage = (
            abs(contribution) / total_abs * 100 if total_abs > 0 else 0
        )
        interpretation = (
            "正向贡献" if contribution > 0
            else "负向拖累" if contribution < 0
            else "无显著贡献"
        )
        rows += f"""<tr>
  <td class="factor-name">{_esc(factor_name)}</td>
  <td class="factor-val {sign_class}">{sign_symbol}{contribution*100:.4f}%</td>
  <td class="factor-pct">{percentage:.1f}%</td>
  <td class="factor-interp">{interpretation}</td>
</tr>"""
    return rows


def _mfa_cards(metrics: dict[str, Any]) -> str:
    """渲染多因子归因指标卡。"""
    alpha = metrics["alpha"]
    active = metrics["active"]
    return f"""<div class="mfa-cards">
    <div class="card alpha">
      <div class="card-label">累计 Alpha</div>
      <div class="card-value {'up' if alpha >= 0 else 'down'}">
        {"+" if alpha >= 0 else ""}{alpha*100:.4f}%
      </div>
      <div class="card-sub">选股超额收益</div>
    </div>
    <div class="card">
      <div class="card-label">Top 因子贡献</div>
      <div class="card-value neutral">{metrics['top_contrib']:+.4f}%</div>
      <div class="card-sub">{_esc(metrics['top_label'])}</div>
    </div>
    <div class="card">
      <div class="card-label">因子覆盖率</div>
      <div class="card-value neutral">{metrics['coverage']*100:.2f}%</div>
      <div class="card-sub">|Σ因子| / |超额|</div>
    </div>
    <div class="card">
      <div class="card-label">总超额收益</div>
      <div class="card-value neutral">{"+" if active >= 0 else ""}{active*100:.4f}%</div>
      <div class="card-sub">组合 − 基准</div>
    </div>
  </div>"""


def _mfa_interpretation(metrics: dict[str, Any]) -> str:
    """渲染结构化归因解读段落，保留原看板的多行格式。"""
    alpha = metrics["alpha"]
    coverage = metrics["coverage"]
    sorted_contribs = metrics["sorted_contribs"]

    if alpha > 0:
        alpha_text = "组合产生了正向 alpha（"
    elif alpha < 0:
        alpha_text = "组合存在负向 alpha（"
    else:
        alpha_text = "组合在本期未表现出显著 alpha，"

    magnitude_text = f"{abs(alpha)*100:.2f}%），" if alpha != 0 else ""
    coverage_text = (
        "因子覆盖率为 " + f"{coverage*100:.1f}%" if coverage else ""
    )
    drivers_text = (
        "主要驱动因子："
        + "；".join(
            f"{factor_name}（{contribution*100:+.2f}%）"
            for factor_name, contribution in sorted_contribs[:3]
        )
        if sorted_contribs else ""
    )

    return (
        f"{alpha_text}\n      {magnitude_text}\n      "
        f"{coverage_text}。\n      {drivers_text}。"
    )


def _mfa_section(metrics: dict[str, Any], reg_info: str, factor_rows: str) -> str:
    """组装 MFA 看板内容。"""
    return f"""
<div class="mfa-section">
  <div class="mfa-meta">
    区间：{_esc(str(metrics['start_date']))} → {_esc(str(metrics['end_date']))}
    &nbsp;|&nbsp; 交易日数：{metrics['n_days']}
    &nbsp;|&nbsp; 因子数：{len(metrics['factor_names'])}
  </div>

  {_mfa_cards(metrics)}

  {reg_info}

  <h3 class="section-title">因子累计贡献明细</h3>
  <div class="table-wrap">
    <table>
      <thead>
        <tr><th>因子</th><th>累计贡献</th><th>占比</th><th>解读</th></tr>
      </thead>
      <tbody>{factor_rows}</tbody>
    </table>
  </div>

  <div class="interpretation">
    <div class="interp-title">归因解读</div>
    <p>
      {_mfa_interpretation(metrics)}
    </p>
  </div>
</div>"""


def _render_mfa_content(mfa_result: Any) -> str:
    """渲染多因子归因模块内容。"""
    if mfa_result is None:
        return (
            '<div class="placeholder">'
            '<span class="ph-icon">🔬</span>'
            '<p>未提供多因子归因数据</p>'
            '<p class="ph-sub">请在调用 render_unified_dashboard 时传入 mfa_result 参数</p>'
            '</div>'
        )

    try:
        metrics = _mfa_metrics(mfa_result)
        reg_info = _mfa_regression_info(getattr(mfa_result, "regression", None))
        factor_rows = _mfa_factor_rows(
            metrics["sorted_contribs"], metrics["total_abs"]
        )
        return _mfa_section(metrics, reg_info, factor_rows)
    except Exception as e:
        log.warning("[unified-dashboard] MFA rendering failed: %s", e)
        return (
            '<div class="placeholder">'
            '<p>多因子归因数据渲染失败（数据格式异常）</p></div>'
        )


# ── 策略对比模块内容 ─────────────────────────────────────────────────────────

def _render_strategy_content(strategy_runs: list[dict[str, Any]] | None) -> str:
    """渲染策略对比 Tab 内容（表格 + Chart.js 净值曲线）。"""
    if not strategy_runs:
        return (
            '<div class="placeholder">'
            '<span class="ph-icon">⚖️</span>'
            '<p>未提供策略对比数据</p>'
            '<p class="ph-sub">请传入 strategy_runs 参数，格式：[{name, metrics, nav, bench}, ...]</p>'
            '</div>'
        )

    try:
        # 表格
        rows = []
        for i, run in enumerate(strategy_runs):
            metrics = run.get("metrics") or {}
            name = _esc(run.get("name", f"策略{i+1}"))
            sharpe = metrics.get("sharpe")
            annual_ret = metrics.get("annual_return")
            max_dd = metrics.get("max_drawdown")
            total_ret = metrics.get("total_return")
            win_rate = metrics.get("win_rate")
            final_val = metrics.get("final_value")
            rows.append(f"""<tr>
  <td class="strategy-name">{name}</td>
  <td class="{'up' if (sharpe or 0) > 0 else 'down'}">{_fmt_val(sharpe, 3)}</td>
  <td class="{'up' if (annual_ret or 0) > 0 else 'down'}">{_fmt_pct(annual_ret)}</td>
  <td class="down">{_fmt_pct(max_dd)}</td>
  <td class="{'up' if (total_ret or 0) > 0 else 'down'}">{_fmt_pct(total_ret)}</td>
  <td>{_fmt_val(win_rate, 1)}%</td>
  <td>{_fmt_val(final_val, 2)}</td>
</tr>""")

        table_html = f"""
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>策略名称</th>
          <th>Sharpe</th>
          <th>年化收益</th>
          <th>最大回撤</th>
          <th>累计收益</th>
          <th>胜率</th>
          <th>最终净值</th>
        </tr>
      </thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
  </div>"""

        # Chart.js JSON
        chart_json = _nav_to_chart_json(strategy_runs)

        chart_html = f"""
  <h3 class="section-title">净值曲线</h3>
  <div class="chart-container">
    <canvas id="strategy-chart"></canvas>
  </div>
  <script>
  // Strategy comparison nav data
  var _strategyChartData = {chart_json};
  </script>"""

    except Exception as e:
        log.warning("[unified-dashboard] Strategy rendering failed: %s", e)
        return (
            '<div class="placeholder">'
            '<p>策略对比数据渲染失败（数据格式异常）</p></div>'
        )
    else:
        return f"""
<div class="strategy-section">
  <h3 class="section-title">绩效对比表</h3>
  {table_html}
  {chart_html}
</div>"""


# ── 综合摘要内容 ──────────────────────────────────────────────────────────────

def _render_summary_content(
    wf_result: Any, mfa_result: Any, strategy_runs: list[dict[str, Any]] | None
) -> str:
    """渲染综合摘要 Tab：关键指标卡。"""
    cards = []

    # WF OOS Sharpe
    if wf_result is not None:
        oos_sh = (wf_result.oos_metrics or {}).get("sharpe") or 0
        dsr = wf_result.deflated_sharpe or 0
        cards.append(
            f'<div class="summary-card wf-card">'
            f'<div class="sc-label">Walk-Forward OOS Sharpe</div>'
            f'<div class="sc-value {"up" if oos_sh > 0 else "down"}">{_fmt_val(oos_sh, 3)}</div>'
            f'<div class="sc-sub">DSR: {_fmt_val(dsr, 3)}</div>'
            f'</div>'
        )

    # MFA Alpha
    if mfa_result is not None:
        alpha = getattr(mfa_result, "cumulative_alpha", 0) or 0
        coverage = 0.0
        contribs = getattr(mfa_result, "cumulative_factor_contrib", {}) or {}
        active = getattr(mfa_result, "cumulative_total_active", 0) or 0
        if abs(active) > 1e-12:
            coverage = abs(sum(contribs.values())) / abs(active)
        cards.append(
            f'<div class="summary-card mfa-card">'
            f'<div class="sc-label">累计 Alpha</div>'
            f'<div class="sc-value {"up" if alpha >= 0 else "down"}">{"+" if alpha >= 0 else ""}{alpha*100:.4f}%</div>'
            f'<div class="sc-sub">因子覆盖率: {coverage*100:.1f}%</div>'
            f'</div>'
        )

    # Top 策略
    if strategy_runs:
        best = max(
            strategy_runs,
            key=lambda r: (r.get("metrics") or {}).get("sharpe") or 0,
            default=None,
        )
        if best:
            m = best.get("metrics") or {}
            cards.append(
                f'<div class="summary-card strategy-card">'
                f'<div class="sc-label">Top 策略</div>'
                f'<div class="sc-value up">{_esc(best.get("name","?"))}</div>'
                f'<div class="sc-sub">'
                f'Sharpe {_fmt_val(m.get("sharpe"), 3)} | '
                f'年化 {_fmt_pct(m.get("annual_return"))} | '
                f'MDD {_fmt_pct(m.get("max_drawdown"))}'
                f'</div>'
                f'</div>'
            )

    if not cards:
        return (
            '<div class="placeholder">'
            '<span class="ph-icon">📋</span>'
            '<p>无数据可展示</p>'
            '<p class="ph-sub">请传入至少一个模块的数据</p></div>'
        )

    return f'<div class="summary-grid">{"".join(cards)}</div>'


# ── K 线相似性模块内容 ───────────────────────────────────────────────────────

def _similarity_summary_cards(stats: Any) -> str:
    prob_cls = "up" if stats.prob_positive >= 0.5 else "down"
    mean_cls = "up" if stats.mean >= 0 else "down"
    return f"""
  <div class="wf-summary-cards">
    <div class="card">
      <div class="card-label">样本数</div>
      <div class="card-value neutral">{stats.n_samples}</div>
    </div>
    <div class="card">
      <div class="card-label">平均累计收益</div>
      <div class="card-value {mean_cls}">{_fmt_pct(stats.mean)}</div>
    </div>
    <div class="card">
      <div class="card-label">收益标准差</div>
      <div class="card-value neutral">{_fmt_pct(stats.std)}</div>
    </div>
    <div class="card">
      <div class="card-label">正收益概率</div>
      <div class="card-value {prob_cls}">{_fmt_pct(stats.prob_positive)}</div>
    </div>
  </div>"""


def _similarity_config_html(config: dict[str, Any], results: list[Any]) -> str:
    config_items = [
        ("window", str(config.get("window", 20))),
        ("horizon", str(config.get("horizon", 10))),
        ("metric", _esc(config.get("metric", "dtw"))),
        ("top_k", str(config.get("top_k", 5))),
        ("normalize", _esc(config.get("normalize", "zscore"))),
        ("分析窗口", str(len(results))),
    ]
    return (
        '<div class="wf-meta">'
        + "".join(
            f'<span class="meta-item"><strong>{_esc(key)}</strong>: {value}</span>'
            for key, value in config_items
        )
        + '</div>'
    )


def _similarity_charts(similarity_analysis: KLineSimilarityAnalysis) -> str:
    try:
        import tempfile

        from quant.backtest.kline_similarity import render_similarity_dashboard
        with tempfile.TemporaryDirectory() as tmpdir:
            viz_files = render_similarity_dashboard(
                similarity_analysis, Path(tmpdir), None
            )
            heatmap = _img_base64(viz_files.get("similarity_heatmap.png"))
            overlay = _img_base64(viz_files.get("similarity_overlay.png"))

        charts_html = ""
        if heatmap:
            charts_html += (
                '<h3 class="section-title">相似度热力图</h3>'
                '<div class="chart-wrap">'
                f'<img src="{heatmap}" alt="Similarity Heatmap" style="max-width:100%" />'
                '</div>'
            )
        if overlay:
            charts_html += (
                '<h3 class="section-title">候选片段叠加图</h3>'
                '<div class="chart-wrap">'
                f'<img src="{overlay}" alt="Overlay Chart" style="max-width:100%" />'
                '</div>'
            )
    except Exception as e:
        log.warning("[unified-dashboard] similarity charts failed: %s", e)
        return '<p style="color:#6c7a8c">图表渲染失败（数据不足或渲染错误）</p>'
    else:
        return charts_html


def _similarity_common_dates(dates: list[str]) -> str:
    if not dates:
        return ""
    tags = "".join(
        f'<span class="date-tag">{_esc(date[:10])}</span>' for date in dates[:10]
    )
    return (
        '<h3 class="section-title">高频匹配历史日期</h3>'
        f'<div class="date-tags">{tags}</div>'
    )


def _similarity_table_rows(results: list[Any]) -> list[str]:
    rows = []
    for result in results:
        for rank, match in enumerate(result.top_matches[:3], 1):
            sim_cls = "up" if match.similarity >= 0.5 else ("down" if match.similarity < 0.3 else "")
            ret_cls = "up" if match.forward_cumulative >= 0 else "down"
            rows.append(f"""<tr>
  <td>{result.window_index}</td>
  <td>{_esc(result.window_label)}</td>
  <td>{rank}</td>
  <td>{_esc(match.start_date[:10])}</td>
  <td>{_esc(match.end_date[:10])}</td>
  <td class="{sim_cls}">{match.similarity:.4f}</td>
  <td class="{ret_cls}">{_fmt_pct(match.forward_cumulative)}</td>
  <td>{len(match.forward_returns)} 天</td>
</tr>""")
    return rows


def _similarity_table(results: list[Any]) -> str:
    rows = _similarity_table_rows(results)
    if not rows:
        return ""
    return (
        '<h3 class="section-title">窗口明细（Top-3 匹配）</h3>'
        '<div class="table-wrap">'
        '<table>'
        '<thead><tr>'
        '<th>窗口#</th><th>窗口标签</th><th>排名</th>'
        '<th>匹配起始</th><th>匹配终止</th>'
        '<th>相似度</th><th>累计收益</th><th>持有期</th>'
        '</tr></thead>'
        '<tbody>' + "".join(rows) + '</tbody>'
        '</table>'
        '</div>'
    )


def _similarity_section(
    config_html: str,
    cards_html: str,
    charts_html: str,
    common_dates_html: str,
    table_html: str,
) -> str:
    return f"""
<div class="wf-section">
  {config_html}
  {cards_html}
  {charts_html}
  {common_dates_html}
  {table_html}
</div>"""


def _render_similarity_content(similarity_analysis: KLineSimilarityAnalysis | None) -> str:
    """渲染 K 线相似性 Tab 内容。"""
    if similarity_analysis is None:
        return (
            '<div class="placeholder">'
            '<span class="ph-icon">📊</span>'
            '<p>未提供 K 线相似性数据</p>'
            '<p class="ph-sub">请在调用 render_unified_dashboard 时传入 similarity_analysis 参数</p>'
            '</div>'
        )

    try:
        stats = similarity_analysis.aggregate_stats
        results = similarity_analysis.results
        config = similarity_analysis.config
        return _similarity_section(
            _similarity_config_html(config, results),
            _similarity_summary_cards(stats),
            _similarity_charts(similarity_analysis),
            _similarity_common_dates(similarity_analysis.most_common_match_dates),
            _similarity_table(results),
        )
    except Exception as e:
        log.warning("[unified-dashboard] similarity rendering failed: %s", e)
        return (
            '<div class="placeholder">'
            '<p>K 线相似性数据渲染失败（数据格式异常）</p></div>'
        )


def _img_base64(path: Path | None) -> str:
    """将 PNG 文件转为 base64 data URI。"""
    if path is None or not path.exists():
        return ""
    try:
        import base64 as _b64
        data = path.read_bytes()
    except Exception:
        return ""
    else:
        b64 = _b64.b64encode(data).decode("ascii")
        return f"data:image/png;base64,{b64}"


# ── HTML 模板 ────────────────────────────────────────────────────────────────

_CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:"WenQuanYi Micro Hei","Microsoft YaHei","PingFang SC",sans-serif;
     font-size:13px;color:#1a1a2e;background:#f0f2f8;padding:0}
.unified{max-width:1200px;margin:0 auto;background:#fff;
  border-radius:0 0 12px 12px;box-shadow:0 4px 24px rgba(42,53,128,.08)}
.unified-header{background:linear-gradient(135deg,#1a2035 0%,#2a3580 100%);
  color:#fff;padding:24px 32px;border-radius:12px 12px 0 0}
.unified-header h1{font-size:20px;font-weight:700;margin-bottom:8px}
.header-badges{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.badge{font-size:11px;padding:3px 10px;border-radius:12px;background:rgba(255,255,255,.15);
  border:1px solid rgba(255,255,255,.25);color:#e0e8ff}
.badge.active{background:rgba(26,156,90,.3);border-color:#1a9c5a;color:#a0ffcc}
.badge.inactive{background:rgba(108,122,140,.3);border-color:#6c7a8c;color:#c8d0e8}

/* Tab bar */
.tab-bar{display:flex;background:#f0f4ff;border-bottom:2px solid #dde3f0}
.tab-btn{flex:1;padding:12px 16px;text-align:center;cursor:pointer;font-size:13px;
  font-weight:600;color:#6c7a8c;background:transparent;border:none;border-bottom:3px solid transparent;
  transition:all .2s}
.tab-btn:hover{color:#2a3580;background:#fff}
.tab-btn.active{color:#2a3580;border-bottom-color:#2a3580;background:#fff}

/* Tab content */
.tab-content{padding:24px 28px;display:none}
.tab-content.active{display:block}

/* Summary cards */
.summary-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}
.summary-card,.card{background:#f8f9ff;border:1px solid #dde3f0;border-radius:8px;
  padding:14px;text-align:center}
.sc-label,.card-label{font-size:11px;color:#6c7a8c;margin-bottom:6px}
.sc-value,.card-value{font-size:22px;font-weight:700;color:#1a1a2e}
.sc-sub,.card-sub{font-size:11px;color:#6c7a8c;margin-top:4px}

/* Section layout */
.section-title{font-size:14px;font-weight:700;color:#2a3580;
  border-left:3px solid #2a3580;padding-left:10px;margin:20px 0 12px}
.chart-wrap{background:#fff;border:1px solid #eef0f8;border-radius:8px;
  padding:12px;text-align:center;overflow-x:auto}
.chart-container{position:relative;height:300px;background:#fff;
  border:1px solid #eef0f8;border-radius:8px;padding:12px;margin-bottom:16px}

/* WF */
.wf-meta{display:flex;flex-wrap:wrap;gap:8px;font-size:12px}
.meta-item{background:rgba(42,53,128,.08);padding:4px 10px;border-radius:4px}
.wf-summary-cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:16px 0}
.dsr-badge{border-radius:8px;padding:10px 16px;margin-bottom:16px;font-size:13px}
.dsr-red{background:#fff0f0;border:2px solid #d94040;color:#8b0000}
.dsr-yellow{background:#fffbf0;border:2px solid #f0a030;color:#8b5e00}
.dsr-green{background:#f0fff4;border:2px solid #1a9c5a;color:#006400}

/* MFA */
.mfa-meta{font-size:12px;color:#6c7a8c;margin-bottom:16px}
.mfa-cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:16px}
.card.alpha{border-left:4px solid #1a9c5a}
.card-value.up{color:#1a9c5a}.card-value.down{color:#d94040}
.card-value.neutral{color:#1a1a2e}
.reg-info{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:12px}
.reg-item{background:#f0f4ff;border-radius:4px;padding:4px 8px;font-size:11px}
.reg-label{color:#6c7a8c;margin-right:4px}
.reg-val{font-weight:600;color:#1a1a2e}
.interpretation{background:#f8f9ff;border-left:4px solid #4a58a0;border-radius:4px;
  padding:14px;line-height:1.8;margin-top:16px}
.interp-title{font-weight:600;color:#2a3580;margin-bottom:6px}

/* Table */
.table-wrap{overflow-x:auto;border:1px solid #eef0f8;border-radius:8px}
table{width:100%;border-collapse:collapse;font-size:12px}
th{background:#f0f4ff;color:#555;font-weight:600;padding:9px 10px;
  text-align:center;border-bottom:2px solid #dde3f0;white-space:nowrap}
td{padding:8px 10px;text-align:center;border-bottom:1px solid #f0f4ff}
tr:last-child td{border-bottom:none}
tr:hover td{background:#fafbff}
.up{color:#1a9c5a;font-weight:600}
.down{color:#d94040;font-weight:600}
.factor-name{font-weight:500;text-align:left}
.factor-interp{color:#6c7a8c;font-size:11px}
.strategy-name{font-weight:600;text-align:left}

/* Placeholder */
.placeholder{text-align:center;padding:60px 20px;color:#6c7a8c}
.ph-icon{font-size:48px;display:block;margin-bottom:16px;opacity:.5}
.ph-sub{font-size:12px;margin-top:8px;opacity:.7}
.date-tags{display:flex;flex-wrap:wrap;gap:6px}
.date-tag{background:#f0f4ff;border:1px solid #dde3f0;border-radius:20px;
  padding:4px 12px;font-size:12px;color:#2a3580}
.neutral{color:#1a1a2e}

.footer{text-align:center;color:#aaa;font-size:11px;padding:14px;
  border-top:1px solid #eee}
@media(max-width:768px){
  .wf-summary-cards,.mfa-cards{grid-template-columns:repeat(2,1fr)}
  .summary-grid{grid-template-columns:1fr}
  .tab-bar{flex-wrap:wrap}
  .tab-btn{flex:none;width:50%}
}
"""


def _html_head(title: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_esc(title)}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
{_CSS}
</style>
</head>"""


def _dashboard_header(
    title: str,
    timestamp: str,
    has_wf: bool,
    has_mfa: bool,
    has_strategies: bool,
    has_similarity: bool,
) -> str:
    return f"""<body>
<div class="unified">
  <div class="unified-header">
    <h1>{_esc(title)}</h1>
    <div class="header-badges">
      <span class="badge {'active' if has_wf else 'inactive'}">Walk-Forward</span>
      <span class="badge {'active' if has_mfa else 'inactive'}">多因子归因</span>
      <span class="badge {'active' if has_strategies else 'inactive'}">策略对比</span>
      <span class="badge {'active' if has_similarity else 'inactive'}">K 线相似性</span>
      <span class="badge">生成: {_esc(timestamp)}</span>
    </div>
  </div>"""


def _dashboard_tab_bar() -> str:
    return """<div class="tab-bar">
    <button class="tab-btn active" onclick="showTab('wf')">Walk-Forward</button>
    <button class="tab-btn" onclick="showTab('mfa')">多因子归因</button>
    <button class="tab-btn" onclick="showTab('strategy')">策略对比</button>
    <button class="tab-btn" onclick="showTab('similarity')">K 线相似性</button>
    <button class="tab-btn" onclick="showTab('summary')">综合摘要</button>
  </div>"""


def _dashboard_tab_content(
    wf_content: str,
    mfa_content: str,
    strategy_content: str,
    similarity_content: str,
    summary_content: str,
) -> str:
    return f"""  <div id="tab-wf" class="tab-content active">{wf_content}</div>
  <div id="tab-mfa" class="tab-content">{mfa_content}</div>
  <div id="tab-strategy" class="tab-content">{strategy_content}</div>
  <div id="tab-similarity" class="tab-content">{similarity_content}</div>
  <div id="tab-summary" class="tab-content">{summary_content}</div>"""


def _dashboard_footer(timestamp: str) -> str:
    return f"""  <div class="footer">
    由 Vibe Trading 量化回测系统生成 · {_esc(timestamp)}<br>
    数据源：BacktestService · Walk-Forward Engine · MultiFactor Attribution
  </div>
</div>"""


def _dashboard_script() -> str:
    return """<script>
// ── Tab 切换 ────────────────────────────────────────────────────────────
function showTab(name) {
  document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  document.querySelector('.tab-btn[onclick="showTab(\\'' + name + '\\')"]').classList.add('active');
}

// ── Chart.js 净值曲线（策略对比）────────────────────────────────────────
if (typeof _strategyChartData !== 'undefined' && _strategyChartData) {
  document.addEventListener('DOMContentLoaded', function() {
    var ctx = document.getElementById('strategy-chart');
    if (ctx && ctx.getContext) {
      new Chart(ctx.getContext('2d'), {
        type: 'line',
        data: _strategyChartData,
        options: {
          responsive: true,
          maintainAspectRatio: false,
          interaction: { mode: 'index', intersect: false },
          scales: {
            x: { ticks: { maxTicksLimit: 12, maxRotation: 45 } },
            y: {
              ticks: { callback: function(v) { return (v * 100).toFixed(1) + '%'; } },
            },
          },
          plugins: {
            legend: { position: 'bottom' },
            tooltip: {
              callbacks: {
                label: function(ctx) {
                  return ctx.dataset.label + ': ' + (ctx.raw * 100).toFixed(2) + '%';
                }
              }
            }
          }
        }
      });
    }
  });
}
</script>
</body>
</html>"""


def _build_html(
    title: str,
    timestamp: str,
    has_wf: bool,
    has_mfa: bool,
    has_strategies: bool,
    has_similarity: bool,
    wf_content: str,
    mfa_content: str,
    strategy_content: str,
    similarity_content: str,
    summary_content: str,
) -> str:
    """构建完整 HTML 页面（所有 CSS/JS inline）。"""
    return "\n".join((
        _html_head(title),
        _dashboard_header(
            title, timestamp, has_wf, has_mfa, has_strategies, has_similarity
        ),
        _dashboard_tab_bar(),
        _dashboard_tab_content(
            wf_content,
            mfa_content,
            strategy_content,
            similarity_content,
            summary_content,
        ),
        _dashboard_footer(timestamp),
        _dashboard_script(),
    ))


# ── 主入口 ────────────────────────────────────────────────────────────────

def render_unified_dashboard(
    *,
    wf_result: Any = None,
    mfa_result: Any = None,
    strategy_runs: list[dict[str, Any]] | None = None,
    output_path: Path | str,
    title: str = "量化回测统一看板",
    # 新增
    similarity_analysis: KLineSimilarityAnalysis | None = None,
) -> Path:
    """产出单文件 HTML 看板，串联 WF + MFA + 策略对比 + K 线相似性。

    Args:
        wf_result: Walk-Forward 结果（WFResult 实例）
        mfa_result: 多因子归因结果（MultiFactorAttributionResult 实例）
        strategy_runs: 策略对比列表，每个 dict 含：
            - name: 策略名称
            - metrics: {sharpe, annual_return, max_drawdown, total_return, win_rate, final_value}
            - nav: [{date, value}, ...] 净值曲线
            - bench: [{date, value}, ...] 基准曲线（可选）
        output_path: 输出 HTML 文件路径
        title: 看板标题
        similarity_analysis: K 线相似性分析结果（KLineSimilarityAnalysis 实例）

    Returns:
        output_path（已写入文件）
    """
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    has_wf = wf_result is not None
    has_mfa = mfa_result is not None
    has_strategies = bool(strategy_runs)
    has_similarity = similarity_analysis is not None

    wf_content = _render_wf_content(wf_result)
    mfa_content = _render_mfa_content(mfa_result)
    strategy_content = _render_strategy_content(strategy_runs)
    similarity_content = _render_similarity_content(similarity_analysis)
    summary_content = _render_summary_content(wf_result, mfa_result, strategy_runs)

    html = _build_html(
        title=title,
        timestamp=ts,
        has_wf=has_wf,
        has_mfa=has_mfa,
        has_strategies=has_strategies,
        has_similarity=has_similarity,
        wf_content=wf_content,
        mfa_content=mfa_content,
        strategy_content=strategy_content,
        similarity_content=similarity_content,
        summary_content=summary_content,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    log.info("[unified-dashboard] Written %s (%d bytes)", output_path, len(html))
    return output_path
