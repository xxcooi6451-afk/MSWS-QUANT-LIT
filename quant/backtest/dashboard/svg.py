"""SVG equity curve rendering (zero external dependencies)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .theme import _C, _esc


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
    nav: list[dict[str, Any]],
    bench: list[dict[str, Any]] | None,
    width: int = 800,
    height: int = 300,
) -> str:
    norm, bench_norm = _normalize_equity_series(nav, bench)
    y_min, y_max = _equity_value_range(norm, bench_norm)
    ax_x, ax_y, ax_w, ax_h = _equity_axes(width, height)
    scale = _EquityScale(ax_x, ax_y, ax_w, ax_h, y_min, y_max, len(norm))

    nav_points = _equity_points(norm, scale)
    bench_points = _equity_points(bench_norm, scale) if bench_norm else ""

    svg_parts = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">',
        f'<style>.grid {{ stroke: {_C["border"]}; stroke-width: 0.5; }}</style>',
        _equity_grid_lines(scale),
        _equity_baseline_line(scale),
        _equity_area_polygon(nav_points, scale),
        f'<polyline points="{nav_points}" fill="none" stroke="{_C["accent"]}" stroke-width="2" />',
        _equity_bench_line(bench_points),
        *_equity_y_ticks(scale),
        *_equity_x_ticks(nav, scale),
        '</svg>',
    ]
    return "\n".join(svg_parts)


def _nav_to_chart_json(nav: list[dict[str, Any]]) -> str:
    import json
    data = [{"x": e.get("date", ""), "y": e.get("value", 1.0)} for e in nav]
    return json.dumps(data)


__all__ = [
    "_EquityScale", "_render_equity_svg", "_nav_to_chart_json",
]
