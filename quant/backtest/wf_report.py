"""quant/backtest/wf_report.py

W5 Walk-Forward HTML 报告生成器。

提供纯函数 render_wf_html(result: WFResult, output_path: Path) -> Path，
生成单文件 HTML 报告：

  - 头部：配置摘要（训练/测试/步长、参数网格、策略代码）
  - OOS 净值曲线（内联 SVG）
  - 表格：每窗口 IS vs OOS 指标对比
  - DSR 解读框（颜色编码）

设计原则：
  - 不依赖 Jinja2 模板文件（字符串拼接 + str.replace）
  - 图表用内联 SVG（无网络依赖）
  - 颜色编码 DSR：红色=显著（>1），黄色=边界（-1~1），绿色=失效（<-1）
  - 输出路径可用 fs 写入
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from quant.backtest.walk_forward import WFResult

# ── 颜色主题（与 report_interactive.py / report_charts.py 一致）─────────────
_C = {
    "primary":       "#2a3580",
    "secondary":     "#4a58a0",
    "accent":        "#1a9c5a",
    "accent_warm":   "#f0a030",
    "negative":      "#d94040",
    "neutral":       "#6c7a8c",
    "bg":           "#f0f2f8",
    "bg2":          "#f8f9ff",
    "white":         "#ffffff",
    "border":        "#dde3f0",
    "is_color":      "#1a9c5a",
    "oos_color":     "#d94040",
}


# ── 工具 ──────────────────────────────────────────────────────────────────

def _sanitize(s: Any) -> str:
    if s is None:
        return ""
    s = str(s)
    s = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", s)
    result: str = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    result = result.replace('"', "&quot;")
    return result


def _fmt_pct(v: float | None) -> str:
    v = float(v) if v is not None else 0.0
    s = "+" if v >= 0 else ""
    return f"{s}{v * 100:.2f}%"


def _fmt_val(v: float | None, decimals: int = 2) -> str:
    return f"{float(v or 0.0):.{decimals}f}"


# ── 内联 SVG 净值曲线 ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class _WFScale:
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


def _wf_equity_axes(width: int, height: int) -> tuple[int, int, int, int]:
    pad_left, pad_right, pad_top, pad_bottom = 60, 20, 35, 45
    return (
        pad_left,
        pad_top,
        width - pad_left - pad_right,
        height - pad_top - pad_bottom,
    )


def _wf_normalized_equity(oos_equity: list[dict[str, float]]) -> list[float]:
    base = oos_equity[0]["value"] or 1.0
    return [entry["value"] / base for entry in oos_equity]


def _wf_equity_bounds(norm: list[float]) -> tuple[float, float]:
    y_min = min(norm) * 0.98
    y_max = max(norm) * 1.02
    if y_max <= y_min:
        return 0.0, 2.0
    return y_min, y_max


def _wf_is_interval(
    fold: Any, oos_equity: list[dict[str, float]]
) -> tuple[int, int] | None:
    start = str(fold.window.train_start)
    end = str(fold.window.train_end)
    start_index = next(
        (index for index, entry in enumerate(oos_equity)
         if str(entry["date"])[:10] >= start),
        None,
    )
    end_index = next(
        (len(oos_equity) - 1 - index
         for index, entry in enumerate(reversed(oos_equity))
         if str(entry["date"])[:10] <= end),
        None,
    )

    if start_index is None:
        return None
    if end_index is None:
        end_index = len(oos_equity) - 1
    if end_index <= start_index:
        return None
    return start_index, end_index


def _wf_is_background(folds: list[Any], oos_equity: list[dict[str, float]], scale: _WFScale) -> str:
    background = ""
    for fold in folds:
        interval = _wf_is_interval(fold, oos_equity)
        if interval is None:
            continue
        x1 = scale.x(float(interval[0]))
        x2 = scale.x(float(interval[1]))
        background += (
            f'<rect x="{x1:.1f}" y="{scale.ax_y}" width="{x2 - x1:.1f}" height="{scale.ax_h}" '
            f'fill="#1a9c5a" opacity="0.08" />'
        )
    return background


def _wf_equity_points(norm: list[float], scale: _WFScale) -> str:
    return " ".join(
        f"{scale.x(float(index)):.1f},{scale.y(value):.1f}"
        for index, value in enumerate(norm)
    )


def _wf_equity_y_ticks(scale: _WFScale) -> list[str]:
    ticks = []
    for index in range(6):
        value = scale.y_min + (scale.y_max - scale.y_min) * index / 5
        y = scale.y(value)
        ticks.append(
            f'<text x="{scale.ax_x - 6}" y="{y:.1f}" text-anchor="end" '
            f'dominant-baseline="middle" font-size="10" '
            f'fill="#6c7a8c">{value:.2f}</text>'
        )
    return ticks


def _wf_equity_x_ticks(oos_equity: list[dict[str, float]], scale: _WFScale) -> list[str]:
    ticks: list[str] = []
    step = max(1, scale.count // 8)
    for index in range(0, scale.count, step):
        x = scale.x(float(index))
        date = str(oos_equity[index]["date"])[:7]
        ticks.append(
            f'<text x="{x:.1f}" y="{scale.ax_y + scale.ax_h + 14}" text-anchor="middle" '
            f'font-size="10" fill="#6c7a8c">{_sanitize(date)}</text>'
        )
    return ticks


def _wf_equity_grid_lines(scale: _WFScale) -> str:
    return "".join(
        f'<line x1="{scale.ax_x}" y1="{scale.y(scale.y_min + (scale.y_max - scale.y_min) * i / 5):.1f}" '
        f'x2="{scale.ax_x + scale.ax_w}" y2="{scale.y(scale.y_min + (scale.y_max - scale.y_min) * i / 5):.1f}" class="grid" />'
        for i in range(6)
    )


def _wf_equity_area_points(points: str, scale: _WFScale) -> str:
    last_x = scale.x(float(scale.count - 1))
    return (
        f"{scale.x(0):.1f},{scale.y(1.0):.1f} "
        + points
        + f" {last_x:.1f},{scale.y(1.0):.1f}"
    )


def _wf_render_equity_svg(
    width: int,
    height: int,
    scale: _WFScale,
    is_background: str,
    points: str,
    area_points: str,
    y_ticks: list[str],
    x_ticks: list[str],
) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">
  <defs>
    <style>
      .axis-label {{ font-family:sans-serif; font-size:10px; fill:#6c7a8c; }}
      .axis-title {{ font-family:sans-serif; font-size:12px; fill:#1a1a2e; font-weight:bold; }}
      .legend-text {{ font-family:sans-serif; font-size:11px; fill:#1a1a2e; }}
      .grid {{ stroke:#e8ecf4; stroke-width:1; }}
    </style>
  </defs>
  <!-- 背景 -->
  <rect x="{scale.ax_x}" y="{scale.ax_y}" width="{scale.ax_w}" height="{scale.ax_h}" fill="#ffffff" />
  <!-- IS 区间背景 -->
  {is_background}
  <!-- 网格 -->
  {_wf_equity_grid_lines(scale)}
  <!-- 面积 -->
  <polygon points="{area_points}" fill="#d94040" opacity="0.08" />
  <!-- OOS 曲线 -->
  <polyline points="{points}" fill="none" stroke="#d94040" stroke-width="2" />
  <!-- 基准线 1.0 -->
  <line x1="{scale.ax_x}" y1="{scale.y(1.0):.1f}" x2="{scale.ax_x + scale.ax_w}" y2="{scale.y(1.0):.1f}"
        stroke="#6c7a8c" stroke-width="1" stroke-dasharray="4,2" opacity="0.6" />
  <!-- Y 轴标签 -->
  {''.join(y_ticks)}
  <!-- X 轴标签 -->
  {''.join(x_ticks)}
  <!-- 轴标题 -->
  <text x="12" y="{scale.ax_y + scale.ax_h / 2}" text-anchor="middle"
        transform="rotate(-90, 12, {scale.ax_y + scale.ax_h / 2})" class="axis-title">净值</text>
  <!-- 图例 -->
  <rect x="{scale.ax_x + scale.ax_w - 100}" y="{scale.ax_y + 5}" width="12" height="3" fill="#d94040" />
  <text x="{scale.ax_x + scale.ax_w - 86}" y="{scale.ax_y + 11}" class="legend-text">OOS</text>
  <rect x="{scale.ax_x + scale.ax_w - 55}" y="{scale.ax_y + 5}" width="12" height="3" fill="#1a9c5a" opacity="0.4" />
  <text x="{scale.ax_x + scale.ax_w - 41}" y="{scale.ax_y + 11}" class="legend-text">IS 区间</text>
</svg>"""


def _equity_svg(result: WFResult, width: int = 700, height: int = 260) -> str:
    """生成 OOS 净值曲线 SVG（内联，不依赖外部资源）。"""
    oos_equity = result.oos_equity
    if not oos_equity:
        return f'<p style="color:{_C["neutral"]}">无 OOS 数据</p>'

    ax_x, ax_y, ax_w, ax_h = _wf_equity_axes(width, height)
    norm = _wf_normalized_equity(oos_equity)
    y_min, y_max = _wf_equity_bounds(norm)
    scale = _WFScale(ax_x, ax_y, ax_w, ax_h, y_min, y_max, len(norm))
    points = _wf_equity_points(norm, scale)
    return _wf_render_equity_svg(
        width,
        height,
        scale,
        _wf_is_background(result.folds, oos_equity, scale),
        points,
        _wf_equity_area_points(points, scale),
        _wf_equity_y_ticks(scale),
        _wf_equity_x_ticks(oos_equity, scale),
    )


# ── DSR 颜色框 ────────────────────────────────────────────────────────────

def _dsr_box(dsr: float) -> str:
    """DSR 解读框（颜色编码）。"""
    if dsr > 1.0:
        cls = "dsr-red"
        label = "显著（DSR &gt; 1）"
        desc = "策略通过多重检验修正，过拟合风险低，实盘可信度高"
    elif dsr > -1.0:
        cls = "dsr-yellow"
        label = "边界（-1 ≤ DSR ≤ 1）"
        desc = "策略处于临界状态，建议扩大样本或收紧参数空间后再验证"
    else:
        cls = "dsr-green"
        label = "失效（DSR &lt; -1）"
        desc = "策略在 OOS 期表现显著弱于基准，策略逻辑可能已失效"

    result: str = f"""<div class="{cls}">
  <strong>DSR 解读：{label}</strong>
  <div>Deflated Sharpe Score（z 分数） = {dsr:.4f}</div>
  <div class="dsr-desc">{desc}</div>
</div>"""
    return result


# ── 窗口表格 ──────────────────────────────────────────────────────────────

def _window_table(result: WFResult) -> str:
    """生成每窗口 IS vs OOS 指标对比表格。"""
    rows = []
    for f in result.folds:
        w = f.window
        degr = f.is_degradation
        degr_cls = "up" if degr < 0 else "down"
        rows.append(f"""<tr>
  <td>{w.index}</td>
  <td>{w.train_start}</td>
  <td>{w.train_end}</td>
  <td>{w.test_start}</td>
  <td>{w.test_end}</td>
  <td class="up">{_fmt_val(f.is_metrics.get('sharpe', 0), 3)}</td>
  <td class="down">{_fmt_val(f.oos_metrics.get('sharpe', 0), 3)}</td>
  <td class="up">{_fmt_pct(f.is_metrics.get('total_return', 0))}</td>
  <td class="down">{_fmt_pct(f.oos_metrics.get('total_return', 0))}</td>
  <td class="{degr_cls}">{degr:.2%}</td>
</tr>""")

    return "\n".join(rows)


# ── 配置摘要 ──────────────────────────────────────────────────────────────

def _config_summary(result: WFResult) -> str:
    """生成配置摘要行。"""
    cfg = result.config
    items = [
        ("训练窗口", f"{cfg.get('train_months', 24)} 月"),
        ("测试窗口", f"{cfg.get('test_months', 6)} 月"),
        ("步长", f"{cfg.get('step_months', 3)} 月"),
        ("窗口数", str(result.n_windows)),
        ("策略代码", _sanitize(cfg.get("code", "?"))),
        ("策略类型", _sanitize(cfg.get("type", "ma_cross"))),
        ("参数网格", _sanitize(json.dumps(cfg.get("param_grid") or {}, ensure_ascii=False))),
        ("Deflated Sharpe Score", f"{result.deflated_sharpe:.4f}"),
        ("OOS 年化收益", _fmt_pct(result.oos_metrics.get("annual_return", 0))),
        ("OOS 夏普", _fmt_val(result.oos_metrics.get("sharpe", 0), 3)),
    ]
    return "\n".join(
        f'<span class="meta-item"><strong>{k}</strong>: {v}</span>'
        for k, v in items
    )


# ── HTML 模板（字符串拼接，无 Jinja2 模板文件）─────────────────────────────

_CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:"Microsoft YaHei","PingFang SC",sans-serif;
     font-size:13px;color:#1a1a2e;background:#f0f2f8;padding:20px}
.container{max-width:1100px;margin:0 auto;background:#fff;
  border-radius:0 0 12px 12px;box-shadow:0 4px 24px rgba(42,53,128,.08)}
.header{background:linear-gradient(135deg,#1a2035 0%,#2a3580 100%);
  color:#fff;padding:24px 32px;border-radius:12px 12px 0 0}
.header h1{font-size:20px;font-weight:700;margin-bottom:8px}
.meta-row{display:flex;flex-wrap:wrap;gap:8px;font-size:12px}
.meta-item{background:rgba(255,255,255,.12);padding:4px 10px;
  border-radius:4px;color:#e0e8ff}
.section{padding:20px 28px;border-bottom:1px solid #eef0f8}
.section h2{font-size:14px;font-weight:700;color:#2a3580;
  border-left:3px solid #2a3580;padding-left:10px;margin-bottom:14px}
.summary-cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:16px}
.card{background:#f8f9ff;border:1px solid #dde3f0;border-radius:8px;
  padding:12px;text-align:center}
.card-label{font-size:11px;color:#6c7a8c;margin-bottom:4px}
.card-value{font-size:20px;font-weight:700}
.card-value.up{color:#1a9c5a}.card-value.down{color:#d94040}
.chart-wrap{background:#fff;border:1px solid #eef0f8;border-radius:8px;
  padding:12px;text-align:center;overflow-x:auto}
/* DSR 框 */
.dsr-red{background:#fff0f0;border:2px solid #d94040;border-radius:8px;
  padding:12px 16px;margin-bottom:16px;color:#8b0000}
.dsr-yellow{background:#fffbf0;border:2px solid #f0a030;border-radius:8px;
  padding:12px 16px;margin-bottom:16px;color:#8b5e00}
.dsr-green{background:#f0fff4;border:2px solid #1a9c5a;border-radius:8px;
  padding:12px 16px;margin-bottom:16px;color:#006400}
.dsr-desc{font-size:12px;margin-top:4px;opacity:.85}
/* 表格 */
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:12px}
th{background:#f0f4ff;color:#555;font-weight:600;padding:9px 10px;
  text-align:center;border-bottom:2px solid #dde3f0;white-space:nowrap}
td{padding:8px 10px;text-align:center;border-bottom:1px solid #f0f4ff}
tr:hover td{background:#fafbff}
.up{color:#1a9c5a;font-weight:600}
.down{color:#d94040;font-weight:600}
.footer{text-align:center;color:#aaa;font-size:11px;padding:14px;
  border-top:1px solid #eee}
.footer a{color:#4a58a0;text-decoration:none}
@media(max-width:768px){
  .summary-cards{grid-template-columns:repeat(2,1fr)}
  .meta-row{flex-direction:column}
}
"""

_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Walk-Forward 报告</title>
<style>
{CSS}
</style>
</head>
<body>
<div class="container">

  <div class="header">
    <h1>Walk-Forward 回测报告</h1>
    <div class="meta-row">
      {CONFIG_SUMMARY}
    </div>
  </div>

  <div class="section">
    <h2>绩效概览</h2>
    <div class="summary-cards">
      <div class="card">
        <div class="card-label">Deflated Sharpe Score</div>
        <div class="card-value {DSR_CLS}">{DSR}</div>
      </div>
      <div class="card">
        <div class="card-label">OOS 年化收益</div>
        <div class="card-value {OOS_RET_CLS}">{OOS_RET}</div>
      </div>
      <div class="card">
        <div class="card-label">OOS 夏普</div>
        <div class="card-value {OOS_SH_CLS}">{OOS_SH}</div>
      </div>
      <div class="card">
        <div class="card-label">OOS 最大回撤</div>
        <div class="card-value down">{OOS_DD}</div>
      </div>
    </div>
    {DSR_BOX}
  </div>

  <div class="section">
    <h2>OOS 净值曲线</h2>
    <div class="chart-wrap">
      {EQUITY_SVG}
    </div>
  </div>

  <div class="section">
    <h2>窗口详情（IS vs OOS）</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>训练起</th>
            <th>训练止</th>
            <th>测试起</th>
            <th>测试止</th>
            <th>IS Sharpe</th>
            <th>OOS Sharpe</th>
            <th>IS 收益</th>
            <th>OOS 收益</th>
            <th>退化比</th>
          </tr>
        </thead>
        <tbody>
          {WINDOW_TABLE}
        </tbody>
      </table>
    </div>
  </div>

  {AGG_TABLE}

  <div class="footer">
    由 Vibe Trading 量化回测系统生成 · {TIMESTAMP}
  </div>
</div>
</body>
</html>"""


# ── 聚合指标表格 ──────────────────────────────────────────────────────────

def _agg_table(result: WFResult) -> str:
    """生成聚合统计表格。"""
    agg = result.aggregated_metrics
    is_s = agg.get("is_sharpe", {})
    oos_s = agg.get("oos_sharpe", {})
    degr = agg.get("degradation", {})

    rows = [
        ("IS Sharpe 均值", _fmt_val(is_s.get("mean", 0), 3)),
        ("IS Sharpe 中位数", _fmt_val(is_s.get("median", 0), 3)),
        ("IS Sharpe 标准差", _fmt_val(is_s.get("std", 0), 3)),
        ("IS Sharpe 范围", f"[{_fmt_val(is_s.get('min',0),2)}, {_fmt_val(is_s.get('max',0),2)}]"),
        ("OOS Sharpe 均值", _fmt_val(oos_s.get("mean", 0), 3)),
        ("OOS Sharpe 中位数", _fmt_val(oos_s.get("median", 0), 3)),
        ("OOS Sharpe 标准差", _fmt_val(oos_s.get("std", 0), 3)),
        ("OOS Sharpe 范围", f"[{_fmt_val(oos_s.get('min',0),2)}, {_fmt_val(oos_s.get('max',0),2)}]"),
        ("退化比均值", _fmt_val(degr.get("mean", 0), 3)),
        ("退化比中位数", _fmt_val(degr.get("median", 0), 3)),
        ("退化比最大值", _fmt_val(degr.get("max", 0), 3)),
        ("有效窗口数", str(result.n_windows)),
    ]

    cells = "\n".join(
        f"<tr><th>{k}</th><td>{v}</td></tr>"
        for k, v in rows
    )
    return f"""<div class="section">
  <h2>聚合统计</h2>
  <div class="table-wrap">
    <table style="width:auto">
      {cells}
    </table>
  </div>
</div>"""


# ── 主入口 ────────────────────────────────────────────────────────────────

def render_wf_html(result: WFResult, output_path: Path) -> Path:
    """生成 Walk-Forward HTML 报告，写入 output_path。

    Args:
        result: WFResult 实例
        output_path: 输出 HTML 路径

    Returns:
        output_path
    """
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    oos_ret = result.oos_metrics.get("annual_return", 0) or 0
    oos_sh = result.oos_metrics.get("sharpe", 0) or 0
    oos_dd = result.oos_metrics.get("max_drawdown", 0) or 0
    dsr = result.deflated_sharpe

    dsr_cls = "up" if dsr > 1.0 else ("down" if dsr < -1.0 else "")
    oos_ret_cls = "up" if oos_ret > 0 else "down"
    oos_sh_cls = "up" if oos_sh > 0 else "down"

    html = _HTML
    html = html.replace("{CSS}", _CSS)
    html = html.replace("{CONFIG_SUMMARY}", _config_summary(result))
    html = html.replace("{DSR}", _fmt_val(dsr, 4))
    html = html.replace("{DSR_CLS}", dsr_cls)
    html = html.replace("{OOS_RET}", _fmt_pct(oos_ret))
    html = html.replace("{OOS_RET_CLS}", oos_ret_cls)
    html = html.replace("{OOS_SH}", _fmt_val(oos_sh, 3))
    html = html.replace("{OOS_SH_CLS}", oos_sh_cls)
    html = html.replace("{OOS_DD}", _fmt_pct(oos_dd))
    html = html.replace("{DSR_BOX}", _dsr_box(dsr))
    html = html.replace("{EQUITY_SVG}", _equity_svg(result))
    html = html.replace("{WINDOW_TABLE}", _window_table(result))
    html = html.replace("{AGG_TABLE}", _agg_table(result))
    html = html.replace("{TIMESTAMP}", ts)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")

    return output_path
