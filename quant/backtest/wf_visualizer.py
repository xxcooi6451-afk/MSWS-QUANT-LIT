"""quant/backtest/wf_visualizer.py

W5 Walk-Forward 可视化函数。

提供纯函数 render_wf_dashboard(result: WFResult, output_dir: Path) -> Path，
输出 4 个文件（全部基于纯 SVG / JSON，不联网）：

  1. wf_equity.png     — 拼接 OOS 净值曲线（含 IS 段叠加）
  2. wf_is_vs_oos.png  — 柱状图：IS vs OOS Sharpe
  3. wf_degradation.png — 退化比热力图
  4. wf_summary.json    — 摘要指标

设计原则：
  - 零网络依赖（纯 SVG + JSON）
  - 复用 quant/backtest/report_charts.py 的主题色和工具函数
  - 异常捕获：任何图表失败跳过该图表，不阻断其他输出
  - SVG 防注入：所有显示文本经 _sanitize_text 处理
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, SupportsFloat, Any

if TYPE_CHECKING:
    from quant.backtest.walk_forward import WFFoldResult, WFResult

log = logging.getLogger(__name__)

# ── 主题色（与 report_charts.py 保持一致）─────────────────────────────────
_THEME = {
    "primary":       "#2a3580",
    "secondary":     "#4a58a0",
    "accent":        "#1a9c5a",
    "accent_warm":   "#f0a030",
    "negative":      "#d94040",
    "neutral":       "#6c7a8c",
    "bg":            "#f8f9fa",
    "text":          "#1a1a2e",
    "grid":          "#e8ecf4",
    "white":         "#ffffff",
    "is_color":      "#1a9c5a",   # IS = 绿色
    "oos_color":     "#d94040",   # OOS = 红色
    "is_fill":       "#1a9c5a33",
    "oos_fill":      "#d9404033",
}

# 图表尺寸硬上限
_MAX_WIDTH = 800
_MAX_HEIGHT = 400

_EquityPoint = dict[str, object]


# ── 工具函数 ────────────────────────────────────────────────────────────────

def _sanitize_text(s: object) -> str:
    """安全化 SVG 文本（防注入）。"""
    if s is None:
        return ""
    s = str(s)
    s = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", s)
    return s.replace("<", "&#x2039;").replace(">", "&#x203a;").replace("&", "&#x2040;")


def _fmt_pct(v: float) -> str:
    s = "+" if v >= 0 else ""
    return f"{s}{v * 100:.2f}%"


def _fmt_val(v: float, decimals: int = 2) -> str:
    return f"{v:.{decimals}f}"


# ── SVG 基础 ────────────────────────────────────────────────────────────────

def _svg_header(w: int, h: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {w} {h}" width="{w}" height="{h}">\n'
        f'<defs>\n'
        f'  <style>\n'
        f'    .axis-label {{ font-family:sans-serif; font-size:11px; fill:{_THEME["neutral"]}; }}\n'
        f'    .axis-title {{ font-family:sans-serif; font-size:12px; fill:{_THEME["text"]}; font-weight:bold; }}\n'
        f'    .legend-text {{ font-family:sans-serif; font-size:11px; fill:{_THEME["text"]}; }}\n'
        f'    .grid-line {{ stroke:{_THEME["grid"]}; stroke-width:1; }}\n'
        f'  </style>\n'
        f'</defs>\n'
    )


def _svg_footer() -> str:
    return "</svg>\n"


def _draw_gridlines(
    ax_x: float, ax_y: float, ax_w: float, ax_h: float,
    x_min: float, x_max: float, y_min: float, y_max: float,
    n_horiz: int = 5, n_vert: int = 6,
) -> str:
    """绘制背景网格线。"""
    lines = []
    # 水平线
    for i in range(n_horiz + 1):
        y = ax_y + ax_h * i / n_horiz
        val = y_max - (y_max - y_min) * i / n_horiz
        lines.append(
            f'<line x1="{ax_x}" y1="{y:.1f}" x2="{ax_x + ax_w}" y2="{y:.1f}" '
            f'class="grid-line" />'
        )
        # Y 轴标签
        lines.append(
            f'<text x="{ax_x - 5}" y="{y:.1f}" text-anchor="end" '
            f'dominant-baseline="middle" class="axis-label">'
            f"{_fmt_val(val)}"
            f'</text>'
        )
    # 垂直线
    for i in range(n_vert + 1):
        x = ax_x + ax_w * i / n_vert
        val = x_min + (x_max - x_min) * i / n_vert
        lines.append(
            f'<line x1="{x:.1f}" y1="{ax_y}" x2="{x:.1f}" y2="{ax_y + ax_h}" '
            f'class="grid-line" />'
        )
    return "\n".join(lines)


# ── 1. 净值曲线图 ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _EquityLayout:
    ax_x: float
    ax_y: float
    ax_w: float
    ax_h: float


@dataclass(frozen=True)
class _EquityScale:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    layout: _EquityLayout

    def x(self, index: float) -> float:
        return self.layout.ax_x + (
            (index - self.x_min)
            / (self.x_max - self.x_min + 1e-9)
            * self.layout.ax_w
        )

    def y(self, value: float) -> float:
        return self.layout.ax_y + self.layout.ax_h - (
            (value - self.y_min)
            / (self.y_max - self.y_min + 1e-9)
            * self.layout.ax_h
        )


def _equity_layout(w: int, h: int) -> _EquityLayout:
    return _EquityLayout(
        ax_x=60,
        ax_y=40,
        ax_w=w - 60 - 20,
        ax_h=h - 40 - 50,
    )


def _equity_series(result: WFResult) -> tuple[list[float], list[str]]:
    base = result.oos_equity[0]["value"]
    norm = [entry["value"] / base for entry in result.oos_equity]
    dates = [str(entry["date"]) for entry in result.oos_equity]
    return norm, dates


def _equity_scale(norm: list[float], layout: _EquityLayout) -> _EquityScale:
    return _EquityScale(
        x_min=0.0,
        x_max=float(max(len(norm) - 1, 0)),
        y_min=min(norm) * 0.98 if norm else 0.0,
        y_max=max(norm) * 1.02 if norm else 2.0,
        layout=layout,
    )


def _render_equity_background(scale: _EquityScale) -> str:
    layout = scale.layout
    return (
        f'<rect x="{layout.ax_x}" y="{layout.ax_y}" width="{layout.ax_w}" '
        f'height="{layout.ax_h}" fill="{_THEME["white"]}" />\n'
        + _draw_gridlines(
            layout.ax_x, layout.ax_y, layout.ax_w, layout.ax_h,
            scale.x_min, scale.x_max, scale.y_min, scale.y_max,
        )
        + "\n"
    )


def _is_overlay_indices(
    fold: WFFoldResult, oos_equity: list[_EquityPoint]
) -> tuple[int | None, int | None]:
    start: int | None = None
    end: int | None = None
    train_start = str(fold.window.train_start)
    train_end = str(fold.window.train_end)

    for index, entry in enumerate(oos_equity):
        day = str(entry["date"])[:10]
        if start is None and day >= train_start:
            start = index
        if start is not None and day > train_end:
            end = index
            break
    return start, end


def _render_is_overlays(
    result: WFResult, oos_equity: list[_EquityPoint], scale: _EquityScale
) -> str:
    svg = ""
    layout = scale.layout
    for fold in result.folds:
        start, end = _is_overlay_indices(fold, oos_equity)
        if start is None:
            continue
        if end is None:
            end = len(oos_equity) - 1
        if end <= start:
            continue
        x1, x2 = scale.x(start), scale.x(end)
        svg += (
            f'<rect x="{x1:.1f}" y="{layout.ax_y}" width="{x2 - x1:.1f}" '
            f'height="{layout.ax_h}" fill="{_THEME["is_fill"]}" />\n'
        )
    return svg


def _equity_points(norm: list[float], scale: _EquityScale) -> str:
    return " ".join(
        f"{scale.x(index):.1f},{scale.y(value):.1f}"
        for index, value in enumerate(norm)
    )


def _render_equity_curve(norm: list[float], scale: _EquityScale) -> str:
    points = _equity_points(norm, scale)
    return (
        f'<polyline points="{points}" fill="none" '
        f'stroke="{_THEME["oos_color"]}" stroke-width="2" />\n'
    )


def _render_equity_area(norm: list[float], scale: _EquityScale) -> str:
    points = _equity_points(norm, scale)
    first = f"{scale.x(0):.1f},{scale.y(1.0):.1f}"
    last = f"{scale.x(len(norm) - 1):.1f},{scale.y(1.0):.1f}"
    return (
        f'<polygon points="{first} {points} {last}" '
        f'fill="{_THEME["oos_fill"]}" stroke="none" />\n'
    )


def _render_equity_x_labels(dates: list[str], scale: _EquityScale) -> str:
    svg = ""
    layout = scale.layout
    n = len(dates)
    step = max(1, n // 8)
    for index in range(0, n, step):
        x = scale.x(index)
        label = dates[index][:7]
        svg += (
            f'<text x="{x:.1f}" y="{layout.ax_y + layout.ax_h + 15}" '
            f'text-anchor="middle" class="axis-label">{_sanitize_text(label)}</text>\n'
        )
    return svg


def _render_equity_metadata(w: int, scale: _EquityScale) -> str:
    layout = scale.layout
    legend_x = layout.ax_x + layout.ax_w - 120
    legend_y = layout.ax_y + 10
    return (
        f'<text x="15" y="{layout.ax_y + layout.ax_h / 2}" text-anchor="middle" '
        f'transform="rotate(-90, 15, {layout.ax_y + layout.ax_h / 2})" '
        f'class="axis-title">净值</text>\n'
        f'<text x="{w / 2}" y="20" text-anchor="middle" '
        f'class="axis-title">OOS 净值曲线（拼接）</text>\n'
        f'<rect x="{legend_x}" y="{legend_y}" width="12" height="3" '
        f'fill="{_THEME["oos_color"]}" />\n'
        f'<text x="{legend_x + 16}" y="{legend_y + 5}" class="legend-text">OOS</text>\n'
        f'<rect x="{legend_x + 50}" y="{legend_y}" width="12" height="3" '
        f'fill="{_THEME["is_color"]}" opacity="0.5" />\n'
        f'<text x="{legend_x + 66}" y="{legend_y + 5}" class="legend-text">IS 区间</text>\n'
    )


def _render_equity_svg(result: WFResult, w: int = _MAX_WIDTH, h: int = 320) -> str:
    """拼接 OOS 净值曲线 + IS 段叠加。"""
    svg = _svg_header(w, h)
    if not result.oos_equity:
        return svg + _svg_footer()

    layout = _equity_layout(w, h)
    norm, dates = _equity_series(result)
    scale = _equity_scale(norm, layout)

    svg += _render_equity_background(scale)
    svg += _render_is_overlays(result, result.oos_equity, scale)
    svg += _render_equity_curve(norm, scale)
    svg += _render_equity_area(norm, scale)
    svg += _render_equity_x_labels(dates, scale)
    svg += _render_equity_metadata(w, scale)
    return svg + _svg_footer()


# ── 2. IS vs OOS 柱状图 ────────────────────────────────────────────────────
@dataclass(frozen=True)
class _IsOosBarLayout:
    w: int
    h: int
    ax_x: int
    ax_y: int
    ax_w: int
    ax_h: int
    count: int
    bar_gap: float
    bar_w: float
    y_min: float
    y_max: float


def _is_oos_sharpes(result: WFResult) -> tuple[list[float], list[float]]:
    is_sharpes = [f.is_metrics.get("sharpe", 0) for f in result.folds]
    oos_sharpes = [f.oos_metrics.get("sharpe", 0) for f in result.folds]
    return is_sharpes, oos_sharpes


def _is_oos_value_bounds(is_sharpes: list[float], oos_sharpes: list[float]) -> tuple[float, float]:
    y_min = min(min(is_sharpes), min(oos_sharpes)) * 1.1 - 0.1
    y_max = max(max(is_sharpes), max(oos_sharpes)) * 1.1 + 0.1
    if y_max <= y_min:
        return -1, 1
    return y_min, y_max


def _is_oos_bar_layout(result: WFResult, w: int, h: int) -> _IsOosBarLayout:
    is_sharpes, oos_sharpes = _is_oos_sharpes(result)
    y_min, y_max = _is_oos_value_bounds(is_sharpes, oos_sharpes)
    bar_gap = (w - 60 - 20) / len(result.folds)
    return _IsOosBarLayout(
        w=w,
        h=h,
        ax_x=60,
        ax_y=40,
        ax_w=w - 60 - 20,
        ax_h=h - 40 - 50,
        count=len(result.folds),
        bar_gap=bar_gap,
        bar_w=bar_gap * 0.35,
        y_min=y_min,
        y_max=y_max,
    )


def _is_oos_px_bar(layout: _IsOosBarLayout, index: int, offset: float) -> float:
    return layout.ax_x + index * layout.bar_gap + layout.bar_gap / 2 + offset


def _is_oos_py(layout: _IsOosBarLayout, value: float) -> float:
    span = layout.y_max - layout.y_min + 1e-9
    return layout.ax_y + layout.ax_h - (value - layout.y_min) / span * layout.ax_h


def _render_is_oos_background_and_grid(layout: _IsOosBarLayout) -> str:
    svg = f'<rect x="{layout.ax_x}" y="{layout.ax_y}" width="{layout.ax_w}" height="{layout.ax_h}" fill="{_THEME["white"]}" />\n'
    for i in range(6):
        y = layout.ax_y + layout.ax_h * i / 5
        value = layout.y_max - (layout.y_max - layout.y_min) * i / 5
        svg += f'<line x1="{layout.ax_x}" y1="{y:.1f}" x2="{layout.ax_x + layout.ax_w}" y2="{y:.1f}" class="grid-line" />\n'
        svg += (
            f'<text x="{layout.ax_x - 5}" y="{y:.1f}" text-anchor="end" '
            f'dominant-baseline="middle" class="axis-label">{_fmt_val(value, 1)}</text>\n'
        )
    return svg


def _render_is_oos_zero_line(layout: _IsOosBarLayout) -> str:
    if layout.y_min >= 0 or layout.y_max <= 0:
        return ""
    zero_y = _is_oos_py(layout, 0)
    return (
        f'<line x1="{layout.ax_x}" y1="{zero_y:.1f}" x2="{layout.ax_x + layout.ax_w}" '
        f'y2="{zero_y:.1f}" stroke="{_THEME["text"]}" stroke-width="1" />\n'
    )


def _render_is_oos_bars(
    layout: _IsOosBarLayout, sharpes: list[float], color: str, x_offset: float
) -> str:
    svg = ""
    for index, value in enumerate(sharpes):
        x = _is_oos_px_bar(layout, index, x_offset)
        y1 = _is_oos_py(layout, 0) if layout.y_min < 0 else _is_oos_py(layout, value)
        y2 = _is_oos_py(layout, value) if layout.y_min < 0 else _is_oos_py(layout, 0)
        height = abs(y2 - y1)
        svg += (
            f'<rect x="{x:.1f}" y="{min(y1, y2):.1f}" width="{layout.bar_w:.1f}" '
            f'height="{height:.1f}" fill="{color}" opacity="0.8" rx="2" />\n'
        )
    return svg


def _render_is_oos_x_labels(layout: _IsOosBarLayout) -> str:
    svg = ""
    for index in range(layout.count):
        x = _is_oos_px_bar(layout, index, 0)
        svg += (
            f'<text x="{x:.1f}" y="{layout.ax_y + layout.ax_h + 15}" text-anchor="middle" '
            f'class="axis-label">W{index}</text>\n'
        )
    return svg


def _render_is_oos_title(layout: _IsOosBarLayout) -> str:
    return (
        f'<text x="{layout.w / 2}" y="20" text-anchor="middle" class="axis-title">'
        f'IS vs OOS Sharpe（按窗口）</text>\n'
    )


def _render_is_oos_legend(layout: _IsOosBarLayout) -> str:
    lx = layout.ax_x + layout.ax_w - 160
    ly = layout.ax_y + 5
    return (
        f'<rect x="{lx}" y="{ly}" width="12" height="10" fill="{_THEME["is_color"]}" opacity="0.8" rx="2"/>\n'
        f'<text x="{lx + 16}" y="{ly + 8}" class="legend-text">IS</text>\n'
        f'<rect x="{lx + 50}" y="{ly}" width="12" height="10" fill="{_THEME["oos_color"]}" opacity="0.8" rx="2"/>\n'
        f'<text x="{lx + 66}" y="{ly + 8}" class="legend-text">OOS</text>\n'
    )


def _render_is_oos_bar_svg(result: WFResult, w: int = _MAX_WIDTH, h: int = 300) -> str:
    """X 轴 = 窗口号，Y 轴 = Sharpe，蓝柱 = IS，橙柱 = OOS。"""
    svg = _svg_header(w, h)
    if not result.folds:
        return svg + _svg_footer()

    layout = _is_oos_bar_layout(result, w, h)
    is_sharpes, oos_sharpes = _is_oos_sharpes(result)
    svg += _render_is_oos_background_and_grid(layout)
    svg += _render_is_oos_zero_line(layout)
    svg += _render_is_oos_bars(layout, is_sharpes, _THEME["is_color"], -layout.bar_w / 2)
    svg += _render_is_oos_bars(layout, oos_sharpes, _THEME["oos_color"], layout.bar_w / 2)
    svg += _render_is_oos_x_labels(layout)
    svg += _render_is_oos_title(layout)
    svg += _render_is_oos_legend(layout)
    return svg + _svg_footer()


# ── 3. 退化比热力图 ─────────────────────────────────────────────────────────

_DEGRADATION_INDICATORS = ["sharpe", "total_return", "win_rate"]
_DEGRADATION_LABELS = {
    "sharpe": "Sharpe",
    "total_return": "收益率",
    "win_rate": "胜率",
}


def _metric_value(metrics: object, key: str, default: float = 0.0) -> float:
    if not isinstance(metrics, dict):
        return default
    value = metrics.get(key, default)
    return default if value is None else float(value)


def _degradation_value(fold: WFFoldResult, indicator: str) -> float:
    is_value = _metric_value(fold.is_metrics, indicator)
    oos_value = _metric_value(fold.oos_metrics, indicator)
    if is_value <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - oos_value / is_value))


def _degradation_matrix(result: WFResult) -> list[list[float]]:
    return [
        [_degradation_value(fold, indicator) for fold in result.folds]
        for indicator in _DEGRADATION_INDICATORS
    ]


def _degradation_color(value: float) -> str:
    red = int(26 + value * (217 - 26))
    green = int(156 - value * 156)
    blue = int(90 - value * 90)
    return f"#{red:02x}{green:02x}{blue:02x}"


def _degradation_layout(w: int, h: int) -> tuple[int, int, int, int]:
    pad_left, pad_right, pad_top, pad_bottom = 90, 20, 40, 50
    return (
        pad_left,
        pad_top,
        w - pad_left - pad_right,
        h - pad_top - pad_bottom,
    )


def _render_degradation_cells(
    data: list[list[float]], ax_x: int, ax_y: int, cell_w: float, cell_h: float
) -> str:
    svg = ""
    for row, values in enumerate(data):
        for col, value in enumerate(values):
            x = ax_x + col * cell_w
            y = ax_y + row * cell_h
            color = _degradation_color(value)
            svg += (
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" '
                f'fill="{color}" stroke="{_THEME["grid"]}" stroke-width="0.5" />\n'
            )
            if cell_w > 30 and cell_h > 15:
                svg += (
                    f'<text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2:.1f}" '
                    f'text-anchor="middle" dominant-baseline="middle" '
                    f'font-family="sans-serif" font-size="10" '
                    f'fill="#1a1a2e">{value:.2f}</text>\n'
                )
    return svg


def _render_degradation_y_labels(
    ax_x: int, ax_y: int, cell_h: float
) -> str:
    svg = ""
    for row, indicator in enumerate(_DEGRADATION_INDICATORS):
        y = ax_y + row * cell_h + cell_h / 2
        svg += (
            f'<text x="{ax_x - 8}" y="{y:.1f}" text-anchor="end" '
            f'dominant-baseline="middle" class="axis-label">'
            f"{_sanitize_text(_DEGRADATION_LABELS[indicator])}"
            f'</text>\n'
        )
    return svg


def _render_degradation_x_labels(
    count: int, ax_x: int, ax_y: int, ax_h: int, cell_w: float
) -> str:
    svg = ""
    for col in range(count):
        x = ax_x + col * cell_w + cell_w / 2
        svg += (
            f'<text x="{x:.1f}" y="{ax_y + ax_h + 15}" text-anchor="middle" '
            f'class="axis-label">W{col}</text>\n'
        )
    return svg


def _render_degradation_title(w: int) -> str:
    return (
        f'<text x="{w / 2}" y="20" text-anchor="middle" class="axis-title">'
        f'IS→OOS 退化比热力图</text>\n'
    )


def _render_degradation_legend(
    ax_x: int, ax_y: int, ax_w: int, ax_h: int
) -> str:
    svg = ""
    legend_x = ax_x + ax_w - 130
    legend_y = ax_y + ax_h + 25
    for index in range(11):
        color = _degradation_color(index / 10)
        svg += (
            f'<rect x="{legend_x + index * 10}" y="{legend_y}" width="10" height="8" '
            f'fill="{color}" stroke="{_THEME["grid"]}" stroke-width="0.5"/>'
            f'</rect>\n'
        )
    svg += (
        f'<text x="{legend_x}" y="{legend_y + 18}" class="axis-label">0</text>\n'
        f'<text x="{legend_x + 100}" y="{legend_y + 18}" text-anchor="end" class="axis-label">1</text>\n'
    )
    return svg


def _render_degradation_heatmap(
    result: WFResult, w: int = _MAX_WIDTH, h: int = 280
) -> str:
    """热力图：X 轴 = 窗口号，Y 轴 = Sharpe / Return / WinRate 退化比。

    颜色：绿 = 0（无退化），红 = 1+（完全退化）
    """
    svg = _svg_header(w, h)
    if not result.folds:
        return svg + _svg_footer()

    ax_x, ax_y, ax_w, ax_h = _degradation_layout(w, h)
    data = _degradation_matrix(result)
    cell_w = ax_w / len(result.folds)
    cell_h = ax_h / len(_DEGRADATION_INDICATORS)

    svg += _render_degradation_cells(data, ax_x, ax_y, cell_w, cell_h)
    svg += _render_degradation_y_labels(ax_x, ax_y, cell_h)
    svg += _render_degradation_x_labels(
        len(result.folds), ax_x, ax_y, ax_h, cell_w
    )
    svg += _render_degradation_title(w)
    svg += _render_degradation_legend(ax_x, ax_y, ax_w, ax_h)
    return svg + _svg_footer()


# ── 主入口 ────────────────────────────────────────────────────────────────

def render_wf_dashboard(result: WFResult, output_dir: Path) -> Path:
    """生成 Walk-Forward 完整看板，输出 4 个文件到 output_dir。

    Args:
        result: WFResult 实例
        output_dir: 输出目录

    Returns:
        output_dir（便于链式调用）

    产出文件：
        wf_equity.png       — OOS 净值曲线 SVG（另存为 .png 扩展名，内容仍是 SVG）
        wf_is_vs_oos.png    — IS vs OOS 柱状图
        wf_degradation.png  — 退化比热力图
        wf_summary.json     — 摘要指标
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 净值曲线
    try:
        svg_equity = _render_equity_svg(result)
        (output_dir / "wf_equity.png").write_bytes(svg_equity.encode("utf-8"))
        log.info("[WF Viz] wf_equity.png saved")
    except Exception as e:
        log.warning("[WF Viz] equity chart failed: %s", e)

    # 2. IS vs OOS 柱状图
    try:
        svg_bar = _render_is_oos_bar_svg(result)
        (output_dir / "wf_is_vs_oos.png").write_bytes(svg_bar.encode("utf-8"))
        log.info("[WF Viz] wf_is_vs_oos.png saved")
    except Exception as e:
        log.warning("[WF Viz] IS/OOS bar chart failed: %s", e)

    # 3. 退化比热力图
    try:
        svg_hm = _render_degradation_heatmap(result)
        (output_dir / "wf_degradation.png").write_bytes(svg_hm.encode("utf-8"))
        log.info("[WF Viz] wf_degradation.png saved")
    except Exception as e:
        log.warning("[WF Viz] degradation heatmap failed: %s", e)

    # 4. wf_summary.json
    try:
        summary = _build_summary(result)
        (output_dir / "wf_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log.info("[WF Viz] wf_summary.json saved")
    except Exception as e:
        log.warning("[WF Viz] summary JSON failed: %s", e)

    return output_dir


def _build_summary(result: WFResult) -> dict[str, object]:
    """构建摘要 dict。"""
    agg = result.aggregated_metrics
    dsr = result.deflated_sharpe

    def _fmt(value: Any) -> float:
        if value is None:
            return 0.0
        try:
            return round(float(value), 4)
        except (TypeError, ValueError):
            return 0.0

    return {
        "n_windows": result.n_windows,
        "deflated_sharpe": _fmt(dsr),
        "dsr_interpretation": _dsr_interpretation(dsr),
        "oos_metrics": {
            "total_return": _fmt(result.oos_metrics.get("total_return")),
            "annual_return": _fmt(result.oos_metrics.get("annual_return")),
            "max_drawdown": _fmt(result.oos_metrics.get("max_drawdown")),
            "sharpe": _fmt(result.oos_metrics.get("sharpe")),
            "win_rate": _fmt(result.oos_metrics.get("win_rate")),
        },
        "aggregated": {
            "is_sharpe_mean": _fmt(agg.get("is_sharpe", {}).get("mean")),
            "oos_sharpe_mean": _fmt(agg.get("oos_sharpe", {}).get("mean")),
            "is_sharpe_std": _fmt(agg.get("is_sharpe", {}).get("std")),
            "oos_sharpe_std": _fmt(agg.get("oos_sharpe", {}).get("std")),
            "degradation_mean": _fmt(agg.get("degradation", {}).get("mean")),
            "degradation_median": _fmt(agg.get("degradation", {}).get("median")),
        },
        "windows": [
            {
                "index": f.window.index,
                "train": f"{f.window.train_start} ~ {f.window.train_end}",
                "test":  f"{f.window.test_start} ~ {f.window.test_end}",
                "is_sharpe":  _fmt(f.is_metrics.get("sharpe")),
                "oos_sharpe": _fmt(f.oos_metrics.get("sharpe")),
                "is_return":  _fmt(f.is_metrics.get("total_return")),
                "oos_return": _fmt(f.oos_metrics.get("total_return")),
                "degradation": round(f.is_degradation, 4),
            }
            for f in result.folds
        ],
        "warnings": result.warnings,
    }


def render_wf_factor_search(result: WFResult, output_dir: Path) -> Path:
    """生成 Walk-Forward 因子挖掘可视化，输出 3 个文件到 output_dir。

    Args:
        result: WFResult 实例（需含 best_params['factor_weights'] 和 ['selected_factors']）
        output_dir: 输出目录

    Returns:
        output_dir（便于链式调用）

    产出文件：
        wf_factors_selected.png     — 每窗口入选因子数柱状图
        wf_factor_icir.png         — 每个因子跨窗口 ICIR 热力图
        wf_factor_selection.json   — 每窗口入选因子明细
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 入选因子数柱状图
    try:
        svg_bar = _render_factor_count_svg(result)
        (output_dir / "wf_factors_selected.png").write_bytes(svg_bar.encode("utf-8"))
        log.info("[WF Viz] wf_factors_selected.png saved")
    except Exception as e:
        log.warning("[WF Viz] factor count chart failed: %s", e)

    # 2. ICIR 热力图
    try:
        svg_hm = _render_factor_icir_heatmap(result)
        (output_dir / "wf_factor_icir.png").write_bytes(svg_hm.encode("utf-8"))
        log.info("[WF Viz] wf_factor_icir.png saved")
    except Exception as e:
        log.warning("[WF Viz] factor ICIR heatmap failed: %s", e)

    # 3. JSON 明细
    try:
        selection_data = _build_factor_selection(result)
        (output_dir / "wf_factor_selection.json").write_text(
            json.dumps(selection_data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        log.info("[WF Viz] wf_factor_selection.json saved")
    except Exception as e:
        log.warning("[WF Viz] factor selection JSON failed: %s", e)

    return output_dir


def _render_factor_count_svg(result: WFResult, w: int = _MAX_WIDTH, h: int = 280) -> str:
    """每窗口入选因子数柱状图。"""
    PAD_LEFT = 60
    PAD_RIGHT = 20
    PAD_TOP = 40
    PAD_BOTTOM = 50
    ax_x = PAD_LEFT
    ax_y = PAD_TOP
    ax_w = w - PAD_LEFT - PAD_RIGHT
    ax_h = h - PAD_TOP - PAD_BOTTOM

    svg = _svg_header(w, h)
    n = len(result.folds)
    if n == 0:
        return svg + _svg_footer()

    counts = [
        len(f.window.best_params.get("selected_factors", []))
        for f in result.folds
    ]

    y_max = max(counts) + 1 if counts else 5
    y_min = 0
    bar_gap = ax_w / n
    bar_w = min(bar_gap * 0.6, 40)

    def px_bar(i: int) -> float:
        return ax_x + i * bar_gap + (bar_gap - bar_w) / 2

    def py_count(c: float) -> float:
        return ax_y + ax_h - (c - y_min) / (y_max - y_min + 1e-9) * ax_h

    # 背景
    svg += f'<rect x="{ax_x}" y="{ax_y}" width="{ax_w}" height="{ax_h}" fill="{_THEME["white"]}" />\n'

    # 网格 + Y 轴标签
    for i in range(6):
        y = ax_y + ax_h * i / 5
        val = y_max - (y_max - y_min) * i / 5
        svg += f'<line x1="{ax_x}" y1="{y:.1f}" x2="{ax_x + ax_w}" y2="{y:.1f}" class="grid-line" />\n'
        svg += (
            f'<text x="{ax_x - 5}" y="{y:.1f}" text-anchor="end" '
            f'dominant-baseline="middle" class="axis-label">{int(val)}</text>\n'
        )

    # 零线
    zero_y = py_count(0)
    svg += f'<line x1="{ax_x}" y1="{zero_y:.1f}" x2="{ax_x + ax_w}" y2="{zero_y:.1f}" stroke="{_THEME["text"]}" stroke-width="1" />\n'

    # 柱（accent 色）
    for i, c in enumerate(counts):
        x = px_bar(i)
        bh = zero_y - py_count(c)
        svg += (
            f'<rect x="{x:.1f}" y="{py_count(c):.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
            f'fill="{_THEME["accent"]}" opacity="0.8" rx="3" />\n'
        )
        if c > 0:
            svg += (
                f'<text x="{x + bar_w / 2:.1f}" y="{py_count(c) - 5:.1f}" '
                f'text-anchor="middle" class="legend-text" '
                f'fill="{_THEME["accent"]}" font-weight="bold">{c}</text>\n'
            )

    # X 轴标签
    for i in range(n):
        x = ax_x + i * bar_gap + bar_gap / 2
        svg += (
            f'<text x="{x:.1f}" y="{ax_y + ax_h + 15}" text-anchor="middle" '
            f'class="axis-label">W{i}</text>\n'
        )

    # 标题
    svg += (
        f'<text x="{w / 2}" y="20" text-anchor="middle" class="axis-title">'
        f'每窗口入选因子数</text>\n'
    )

    svg += _svg_footer()
    return svg


def _factor_icir_values(result: WFResult) -> dict[str, list[float]]:
    values: dict[str, list[float]] = {}
    window_count = len(result.folds)
    for fold in result.folds:
        weights = fold.window.best_params.get("factor_weights", {})
        for name in weights:
            values.setdefault(name, [0.0] * window_count)
        for name, weight in weights.items():
            values[name][fold.window.index] = abs(weight)
    return values


def _factor_icir_layout(w: int, h: int) -> tuple[int, int, int, int]:
    pad_left, pad_right, pad_top, pad_bottom = 100, 20, 50, 50
    return (
        pad_left,
        pad_top,
        w - pad_left - pad_right,
        h - pad_top - pad_bottom,
    )


def _factor_icir_color(value: float) -> str:
    if value == 0.0:
        return _THEME["grid"]
    intensity = min(1.0, value * 2)
    red = int(26 + (1 - intensity) * (180 - 26))
    green = int(156 + intensity * 30)
    blue = int(90 + (1 - intensity) * 30)
    return f"#{red:02x}{green:02x}{blue:02x}"


def _render_factor_icir_cells(
    values: dict[str, list[float]],
    factor_names: list[str],
    ax_x: int,
    ax_y: int,
    cell_w: float,
    cell_h: float,
) -> str:
    svg = ""
    for row, factor_name in enumerate(factor_names):
        for col, value in enumerate(values[factor_name]):
            x = ax_x + col * cell_w
            y = ax_y + row * cell_h
            color = _factor_icir_color(value)
            svg += (
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" '
                f'fill="{color}" stroke="{_THEME["grid"]}" stroke-width="0.5" />\n'
            )
            if cell_w > 25 and cell_h > 12:
                text = f"{value:.2f}" if value > 0 else "-"
                svg += (
                    f'<text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2:.1f}" '
                    f'text-anchor="middle" dominant-baseline="middle" '
                    f'font-family="sans-serif" font-size="9" '
                    f'fill="#1a1a2e">{text}</text>\n'
                )
    return svg


def _render_factor_icir_y_labels(
    factor_names: list[str], ax_x: int, ax_y: int, cell_h: float
) -> str:
    svg = ""
    for row, factor_name in enumerate(factor_names):
        y = ax_y + row * cell_h + cell_h / 2
        svg += (
            f'<text x="{ax_x - 8}" y="{y:.1f}" text-anchor="end" '
            f'dominant-baseline="middle" class="axis-label">'
            f"{_sanitize_text(factor_name)}"
            f'</text>\n'
        )
    return svg


def _render_factor_icir_x_labels(
    count: int, ax_x: int, ax_y: int, ax_h: int, cell_w: float
) -> str:
    svg = ""
    for col in range(count):
        x = ax_x + col * cell_w + cell_w / 2
        svg += (
            f'<text x="{x:.1f}" y="{ax_y + ax_h + 15}" text-anchor="middle" '
            f'class="axis-label">W{col}</text>\n'
        )
    return svg


def _render_factor_icir_title(w: int) -> str:
    return (
        f'<text x="{w / 2}" y="20" text-anchor="middle" class="axis-title">'
        f'因子 ICIR 热力图（|权重|）</text>\n'
    )


def _render_factor_icir_legend(
    ax_x: int, ax_y: int, ax_w: int, ax_h: int
) -> str:
    svg = ""
    legend_x = ax_x + ax_w - 100
    legend_y = ax_y + ax_h + 25
    for index in range(11):
        color = _factor_icir_color(index / 10)
        svg += (
            f'<rect x="{legend_x + index * 9}" y="{legend_y}" width="9" height="8" '
            f'fill="{color}" stroke="{_THEME["grid"]}" stroke-width="0.5"/>'
            f'</rect>\n'
        )
    svg += (
        f'<text x="{legend_x}" y="{legend_y + 18}" class="axis-label">0</text>\n'
        f'<text x="{legend_x + 90}" y="{legend_y + 18}" text-anchor="end" class="axis-label">1</text>\n'
    )
    return svg


def _render_factor_icir_heatmap(result: WFResult, w: int = _MAX_WIDTH, h: int = 300) -> str:
    """每个因子跨窗口 ICIR 热力图。

    X 轴 = 窗口号，Y 轴 = 因子名，颜色 = ICIR 绝对值（越绿越强）。
    """
    svg = _svg_header(w, h)
    if not result.folds:
        return svg + _svg_footer()

    values = _factor_icir_values(result)
    if not values:
        return svg + _svg_footer()

    factor_names = sorted(values)
    ax_x, ax_y, ax_w, ax_h = _factor_icir_layout(w, h)
    cell_w = ax_w / len(result.folds)
    cell_h = ax_h / len(factor_names)

    svg += _render_factor_icir_cells(
        values, factor_names, ax_x, ax_y, cell_w, cell_h
    )
    svg += _render_factor_icir_y_labels(factor_names, ax_x, ax_y, cell_h)
    svg += _render_factor_icir_x_labels(
        len(result.folds), ax_x, ax_y, ax_h, cell_w
    )
    svg += _render_factor_icir_title(w)
    svg += _render_factor_icir_legend(ax_x, ax_y, ax_w, ax_h)
    return svg + _svg_footer()


def _build_factor_selection(result: WFResult) -> dict[str, object]:
    """构建因子选择明细 JSON。"""
    windows_data: list[dict[str, object]] = []
    for f in result.folds:
        bp = f.window.best_params
        fw = bp.get("factor_weights", {})
        sf = bp.get("selected_factors", [])
        selected_factors = [str(name) for name in sf]
        factor_weights = {
            str(name): round(float(weight), 6) for name, weight in fw.items()
        }
        windows_data.append({
            "window_index": f.window.index,
            "train": f"{f.window.train_start} ~ {f.window.train_end}",
            "test": f"{f.window.test_start} ~ {f.window.test_end}",
            "selected_factors": selected_factors,
            "factor_weights": factor_weights,
            "n_factors": len(sf),
        })

    # 跨窗口因子频率
    factor_count: dict[str, int] = {}
    for record in windows_data:
        selected = record["selected_factors"]
        if not isinstance(selected, list):
            continue
        for name in selected:
            factor_count[str(name)] = factor_count.get(str(name), 0) + 1

    return {
        "n_windows": len(windows_data),
        "factor_frequency": factor_count,
        "windows": windows_data,
    }


def _dsr_interpretation(dsr: float) -> str:
    """DSR 解读。"""
    if dsr > 1.0:
        return "显著（DSR > 1，过显著性检验）"
    if dsr > 0.5:
        return "边界（0.5 < DSR < 1，轻微过拟合风险）"
    if dsr > 0:
        return "弱（0 < DSR < 0.5，可信度不足）"
    if dsr > -1.0:
        return "边界负（-1 < DSR < 0，失效边缘）"
    return "显著负（DSR < -1，策略失效）"
