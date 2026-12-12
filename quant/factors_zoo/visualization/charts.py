""" "Factor visualization charts (Canvas-based, zero external dependencies).

Reference: alphalens tear sheet charts, Qlib visualization.
All charts rendered with pure Canvas 2D API. No external dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class ChartCanvas:
    """Canvas-based chart renderer with no external dependencies.

    All drawing done via Canvas 2D API. No external libraries required.
    """

    def __init__(self, canvas: Any):
        self.canvas = canvas
        self.ctx = canvas.getContext("2d")
        self.width = canvas.width
        self.height = canvas.height

    def clear(self) -> None:
        self.ctx.clearRect(0, 0, self.width, self.height)

    def draw_axes(
        self,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        padding: float = 40,
    ) -> None:
        """Draw axes with grid and labels."""
        del x_min, x_max, y_min, y_max, padding
        ctx = self.ctx
        w = self.width - 2 * 40
        h = self.height - 2 * 40

        ctx.strokeStyle = "#e0e0e0"
        ctx.lineWidth = 1

        ctx.beginPath()
        ctx.moveTo(40, 40)
        ctx.lineTo(self.width - 40, 40)
        ctx.stroke()

        ctx.beginPath()
        ctx.moveTo(40, 40)
        ctx.lineTo(40, self.height - 40)
        ctx.stroke()

        for i in range(1, 6):
            y = 40 + (i / 5) * h
            ctx.beginPath()
            ctx.moveTo(40, y)
            ctx.lineTo(self.width - 40, y)
            ctx.stroke()

            x = 40 + (i / 5) * w
            ctx.beginPath()
            ctx.moveTo(x, 40)
            ctx.lineTo(x, self.height - 40)
            ctx.stroke()

    def _map_x(self, v: float) -> float:
        return 40 + ((v - self.x_min) / (self.x_max - self.x_min)) * (self.width - 80)

    def _map_y(self, v: float) -> float:
        return (
            40
            + (self.height - 80)
            - ((v - self.y_min) / (self.y_max - self.y_min)) * (self.height - 80)
        )

    def draw_text(
        self,
        x: float,
        y: float,
        text: str,
        font: str = "12px sans-serif",
        color: str = "#333",
        align: str = "left",
    ) -> None:
        self.ctx.font = font
        self.ctx.fillStyle = color
        self.ctx.textAlign = align
        self.ctx.fillText(text, x, y)

    def draw_bar(
        self, x: float, y: float, width: float, height: float, color: str = "#4f7cff"
    ) -> None:
        self.ctx.fillStyle = color
        self.ctx.fillRect(x, y, width, height)

    def draw_rect(
        self, x: float, y: float, width: float, height: float, color: str = "#e0e0e0"
    ) -> None:
        self.ctx.strokeStyle = color
        self.ctx.lineWidth = 1
        self.ctx.strokeRect(x, y, width, height)

    def plot_line(
        self,
        x_values: list[float],
        y_values: list[float],
        color: str = "#4f7cff",
        line_width: float = 2,
    ) -> None:
        if len(x_values) != len(y_values) or len(x_values) < 2:
            return

        ctx = self.ctx
        ctx.strokeStyle = color
        ctx.lineWidth = line_width
        ctx.lineCap = "round"
        ctx.lineJoin = "round"

        self.x_min = min(x_values)
        self.x_max = max(x_values)
        self.y_min = min(y_values)
        self.y_max = max(y_values)

        ctx.beginPath()
        for i, (x, y) in enumerate(zip(x_values, y_values, strict=False)):
            if i == 0:
                ctx.moveTo(self._map_x(x), self._map_y(y))
            else:
                ctx.lineTo(self._map_x(x), self._map_y(y))
        ctx.stroke()


@dataclass
class TearSheetData:
    factor_name: str
    ic_analysis: Any
    quantile_returns: dict[int, dict]
    quantile_cumulative: dict[int, list[float]]
    quantile_dates: list[str]
    turnover_analysis: dict
    autocorrelation: Any
    correlation_matrix: list[list[float]] | None = None
    factor_names: list[str] | None = None
    top_bottom_spread: dict | None = None
    risk_exposure: dict | None = None


def plot_ic_time_series(
    canvas: Any,
    dates: list[str],
    ic_values: list[float],
    rolling_ic: list[float] | None = None,
    title: str = "IC Time Series",
) -> None:
    del dates
    chart = ChartCanvas(canvas)
    chart.clear()

    if not ic_values:
        return

    x_vals = list(range(len(ic_values)))
    y_vals = ic_values

    chart.x_min = min(x_vals)
    chart.x_max = max(x_vals)
    chart.y_min = min(y_vals)
    chart.y_max = max(y_vals)

    chart.draw_axes(chart.x_min, chart.x_max, chart.y_min, chart.y_max)

    chart.ctx.strokeStyle = "#4f7cff"
    chart.ctx.lineWidth = 1.5
    chart.ctx.beginPath()
    for i, (x, y) in enumerate(zip(x_vals, y_vals, strict=False)):
        px = chart._map_x(x)
        py = chart._map_y(y)
        if i == 0:
            chart.ctx.moveTo(px, py)
        else:
            chart.ctx.lineTo(px, py)
    chart.ctx.stroke()

    if rolling_ic:
        chart.ctx.strokeStyle = "#ff6b6b"
        chart.ctx.lineWidth = 2
        chart.ctx.setLineDash([5, 5])
        chart.ctx.beginPath()
        valid_rolling = [(i, v) for i, v in enumerate(rolling_ic) if v is not None]
        for i, (x, y) in enumerate(valid_rolling):
            px = chart._map_x(x)
            py = chart._map_y(y)
            if i == 0:
                chart.ctx.moveTo(px, py)
            else:
                chart.ctx.lineTo(px, py)
        chart.ctx.stroke()
        chart.ctx.setLineDash([])

    chart.ctx.strokeStyle = "#999"
    chart.ctx.lineWidth = 1
    chart.ctx.setLineDash([3, 3])
    chart.ctx.beginPath()
    chart.ctx.moveTo(chart._map_x(chart.x_min), chart._map_y(0))
    chart.ctx.lineTo(chart._map_x(chart.x_max), chart._map_y(0))
    chart.ctx.stroke()
    chart.ctx.setLineDash([])

    chart.draw_text(
        chart.width / 2, 25, title, "bold 14px sans-serif", "#333", "center"
    )

    chart.draw_text(50, chart.height - 20, "IC", "11px sans-serif", "#4f7cff")
    if rolling_ic:
        chart.draw_text(
            120, chart.height - 20, "Rolling IC (252d)", "11px sans-serif", "#ff6b6b"
        )


def plot_ic_distribution(
    canvas: Any,
    ic_values: list[float],
    title: str = "IC Distribution",
) -> None:
    chart = ChartCanvas(canvas)
    chart.clear()

    if not ic_values:
        return

    bins = 20
    hist, bin_edges = np.histogram(ic_values, bins=bins)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    max_count = max(hist) if len(hist) > 0 else 1

    chart.x_min = bin_edges[0]
    chart.x_max = bin_edges[-1]
    chart.y_min = 0
    chart.y_max = max_count * 1.2

    chart.draw_axes(chart.x_min, chart.x_max, chart.y_min, chart.y_max)

    bar_width = (
        (bin_edges[1] - bin_edges[0])
        * (chart.width - 80)
        / (chart.x_max - chart.x_min)
        * 0.9
    )
    for center, count in zip(bin_centers, hist, strict=False):
        if count > 0:
            x = chart._map_x(center) - bar_width / 2
            y = chart._map_y(count)
            h = chart.height - 40 - chart._map_y(count)
            color = "#4f7cff" if center >= 0 else "#ff6b6b"
            chart.draw_bar(x, y, bar_width, h, color)

    chart.ctx.strokeStyle = "#999"
    chart.ctx.lineWidth = 1
    chart.ctx.beginPath()
    chart.ctx.moveTo(chart._map_x(0), 40)
    chart.ctx.lineTo(chart._map_x(0), chart.height - 40)
    chart.ctx.stroke()

    chart.draw_text(
        chart.width / 2, 25, title, "bold 14px sans-serif", "#333", "center"
    )


def plot_quantile_returns(
    canvas: Any,
    quantile_results: dict[int, dict],
    title: str = "Quantile Returns",
) -> None:
    chart = ChartCanvas(canvas)
    chart.clear()

    if not quantile_results:
        return

    quantiles = sorted(quantile_results.keys())
    means = [quantile_results[q].get("mean_return", 0) for q in quantiles]
    stds = [quantile_results[q].get("std_return", 0) for q in quantiles]

    chart.x_min = -0.5
    chart.x_max = len(quantiles) - 0.5
    chart.y_min = (
        min([m - s for m, s in zip(means, stds, strict=False)]) if means else 0
    )
    chart.y_max = (
        max([m + s for m, s in zip(means, stds, strict=False)]) if means else 1
    )
    if chart.y_min == chart.y_max:
        chart.y_max = chart.y_min + 1

    chart.draw_axes(chart.x_min, chart.x_max, chart.y_min, chart.y_max)

    bar_width = 0.6
    for i, (q, mean, std) in enumerate(zip(quantiles, means, stds, strict=False)):
        x = chart._map_x(i)
        y = chart._map_y(mean)
        h = (
            chart._map_y(0) - chart._map_y(mean)
            if mean >= 0
            else chart._map_y(mean) - chart._map_y(0)
        )
        bar_x = x - bar_width * (chart.width - 80) / (chart.x_max - chart.x_min) / 2
        color = "#4f7cff" if mean >= 0 else "#ff6b6b"
        chart.draw_bar(
            bar_x,
            min(y, chart._map_y(0)),
            bar_width * (chart.width - 80) / (chart.x_max - chart.x_min),
            abs(h),
            color,
        )

        if std > 0:
            err_top = chart._map_y(mean + std)
            err_bot = chart._map_y(mean - std)
            chart.ctx.strokeStyle = "#666"
            chart.ctx.lineWidth = 1
            chart.ctx.beginPath()
            chart.ctx.moveTo(x, err_top)
            chart.ctx.lineTo(x, err_bot)
            chart.ctx.stroke()
            cap_w = 5
            chart.ctx.moveTo(x - cap_w, err_top)
            chart.ctx.lineTo(x + cap_w, err_top)
            chart.ctx.moveTo(x - cap_w, err_bot)
            chart.ctx.lineTo(x + cap_w, err_bot)
            chart.ctx.stroke()

        chart.draw_text(
            x, chart.height - 20, f"Q{q + 1}", "11px sans-serif", "#333", "center"
        )

    chart.ctx.strokeStyle = "#999"
    chart.ctx.lineWidth = 1
    chart.ctx.beginPath()
    chart.ctx.moveTo(chart._map_x(chart.x_min), chart._map_y(0))
    chart.ctx.lineTo(chart._map_x(chart.x_max), chart._map_y(0))
    chart.ctx.stroke()

    chart.draw_text(
        chart.width / 2, 25, title, "bold 14px sans-serif", "#333", "center"
    )


def plot_quantile_cumulative(
    canvas: Any,
    dates: list[str],
    cumulative_returns: dict[int, list[float]],
    title: str = "Cumulative Returns by Quantile",
) -> None:
    chart = ChartCanvas(canvas)
    chart.clear()

    if not cumulative_returns or not dates:
        return

    x_vals = list(range(len(dates)))
    quantiles = sorted(cumulative_returns.keys())
    colors = [
        "#4f7cff",
        "#ff6b6b",
        "#4ecdc4",
        "#ffe66d",
        "#95e1d3",
        "#f38181",
        "#aa96da",
        "#fcbad3",
    ]

    all_values = []
    for q in quantiles:
        all_values.extend(cumulative_returns[q])

    if not all_values:
        return

    chart.x_min = 0
    chart.x_max = len(dates) - 1
    chart.y_min = min(all_values)
    chart.y_max = max(all_values)
    if chart.y_min == chart.y_max:
        chart.y_min -= 0.1
        chart.y_max += 0.1

    chart.draw_axes(chart.x_min, chart.x_max, chart.y_min, chart.y_max)

    for idx, q in enumerate(quantiles):
        values = cumulative_returns[q]
        if len(values) != len(x_vals):
            continue

        color = colors[idx % len(colors)]
        chart.ctx.strokeStyle = color
        chart.ctx.lineWidth = 2
        chart.ctx.beginPath()
        for i, (x, y) in enumerate(zip(x_vals, values, strict=False)):
            px = chart._map_x(x)
            py = chart._map_y(y)
            if i == 0:
                chart.ctx.moveTo(px, py)
            else:
                chart.ctx.lineTo(px, py)
        chart.ctx.stroke()

    chart.ctx.strokeStyle = "#999"
    chart.ctx.lineWidth = 1
    chart.ctx.setLineDash([3, 3])
    zy = chart._map_y(0)
    chart.ctx.beginPath()
    chart.ctx.moveTo(chart._map_x(chart.x_min), zy)
    chart.ctx.lineTo(chart._map_x(chart.x_max), zy)
    chart.ctx.stroke()
    chart.ctx.setLineDash([])

    for idx, q in enumerate(quantiles):
        color = colors[idx % len(colors)]
        chart.draw_text(
            50 + idx * 100, chart.height - 20, f"Q{q + 1}", "11px sans-serif", color
        )

    chart.draw_text(
        chart.width / 2, 25, title, "bold 14px sans-serif", "#333", "center"
    )


def _draw_half_life_marker(chart: ChartCanvas, value: float, label: str) -> None:
    chart.ctx.strokeStyle = "#ff6b6b"
    chart.ctx.lineWidth = 2
    chart.ctx.setLineDash([5, 5])
    chart.ctx.beginPath()
    chart.ctx.moveTo(chart._map_x(value), 40)
    chart.ctx.lineTo(chart._map_x(value), chart.height - 40)
    chart.ctx.stroke()
    chart.ctx.setLineDash([])
    chart.draw_text(
        chart._map_x(value) + 5,
        60,
        f"Half-life: {label}",
        "11px sans-serif",
        "#ff6b6b",
    )


def plot_ic_decay(
    canvas: Any,
    decay_analysis: Any,
    title: str = "Factor IC Decay",
) -> None:
    chart = ChartCanvas(canvas)
    chart.clear()

    if not hasattr(decay_analysis, "periods") or not decay_analysis.periods:
        return

    x_vals = decay_analysis.periods
    ic_means = decay_analysis.ic_means
    ic_stds = (
        decay_analysis.ic_stds
        if hasattr(decay_analysis, "ic_stds")
        else [0] * len(x_vals)
    )

    if not x_vals or not ic_means:
        return

    chart.x_min = min(x_vals)
    chart.x_max = max(x_vals)
    chart.y_min = min([m - s for m, s in zip(ic_means, ic_stds, strict=False)])
    chart.y_max = max([m + s for m, s in zip(ic_means, ic_stds, strict=False)])

    chart.draw_axes(chart.x_min, chart.x_max, chart.y_min, chart.y_max)

    chart.ctx.strokeStyle = "#4f7cff"
    chart.ctx.lineWidth = 2
    chart.ctx.beginPath()
    for i, (x, y) in enumerate(zip(x_vals, ic_means, strict=False)):
        px = chart._map_x(x)
        py = chart._map_y(y)
        if i == 0:
            chart.ctx.moveTo(px, py)
        else:
            chart.ctx.lineTo(px, py)
    chart.ctx.stroke()

    chart.ctx.fillStyle = "rgba(79, 124, 255, 0.2)"
    chart.ctx.beginPath()
    for i, (x, mean, std) in enumerate(zip(x_vals, ic_means, ic_stds, strict=False)):
        px = chart._map_x(x)
        py_top = chart._map_y(mean + std)
        if i == 0:
            chart.ctx.moveTo(px, py_top)
        else:
            chart.ctx.lineTo(px, py_top)
    for _i, (x, mean, std) in enumerate(
        reversed(list(zip(x_vals, ic_means, ic_stds, strict=False)))
    ):
        px = chart._map_x(x)
        py = chart._map_y(mean - std)
        chart.ctx.lineTo(px, py)
    chart.ctx.closePath()
    chart.ctx.fill()

    half_life = getattr(decay_analysis, "half_life", None)
    if half_life and half_life in x_vals:
        _draw_half_life_marker(chart, half_life, f"{half_life}d")

    chart.draw_text(
        chart.width / 2, 25, title, "bold 14px sans-serif", "#333", "center"
    )


def plot_correlation_heatmap(
    canvas: Any,
    correlation_matrix: list[list[float]],
    factor_names: list[str],
    title: str = "Factor Correlation Heatmap",
) -> None:
    chart = ChartCanvas(canvas)
    chart.clear()

    if not correlation_matrix or not factor_names:
        return

    n = len(correlation_matrix)
    cell_size = min((chart.width - 100) / n, (chart.height - 100) / n)

    for i in range(n):
        for j in range(n):
            val = correlation_matrix[i][j]
            intensity = abs(val)
            if val >= 0:
                r, g, b = 255 - int(155 * intensity), 255 - int(155 * intensity), 255
            else:
                r, g, b = 255, 255 - int(155 * intensity), 255 - int(155 * intensity)
            color = f"rgb({r}, {g}, {b})"

            x = 50 + j * cell_size
            y = 50 + i * cell_size
            chart.draw_bar(x, y, cell_size, cell_size, color)

            chart.draw_text(
                x + cell_size / 2,
                y + cell_size / 2 + 4,
                f"{val:.2f}",
                "10px sans-serif",
                "#333",
                "center",
            )

    for i, name in enumerate(factor_names):
        chart.draw_text(
            45,
            50 + i * cell_size + cell_size / 2 + 4,
            name,
            "10px sans-serif",
            "#333",
            "right",
        )
        chart.draw_text(
            50 + i * cell_size + cell_size / 2,
            45,
            name,
            "10px sans-serif",
            "#333",
            "center",
        )

    chart.draw_text(
        chart.width / 2, 25, title, "bold 14px sans-serif", "#333", "center"
    )


def plot_quantile_turnover(
    canvas: Any,
    turnover_analysis: dict,
    title: str = "Quantile Turnover",
) -> None:
    chart = ChartCanvas(canvas)
    chart.clear()

    q_turnover = turnover_analysis.get("quantile_turnover", {})
    if not q_turnover:
        return

    quantiles = sorted(q_turnover.keys())
    values = [q_turnover[q] for q in quantiles]

    chart.x_min = -0.5
    chart.x_max = len(quantiles) - 0.5
    chart.y_min = 0
    chart.y_max = max(values) * 1.2 if values else 1

    chart.draw_axes(chart.x_min, chart.x_max, chart.y_min, chart.y_max)

    bar_width = 0.6
    for i, (q, val) in enumerate(zip(quantiles, values, strict=False)):
        x = chart._map_x(i)
        y = chart._map_y(val)
        h = chart._map_y(0) - y
        bar_x = x - bar_width * (chart.width - 80) / (chart.x_max - chart.x_min) / 2
        chart.draw_bar(
            bar_x,
            y,
            bar_width * (chart.width - 80) / (chart.x_max - chart.x_min),
            h,
            "#4ecdc4",
        )
        chart.draw_text(
            x, chart.height - 20, f"Q{q + 1}", "11px sans-serif", "#333", "center"
        )

    mean_t = turnover_analysis.get("mean_turnover", 0)
    chart.ctx.strokeStyle = "#ff6b6b"
    chart.ctx.lineWidth = 2
    chart.ctx.setLineDash([5, 5])
    chart.ctx.beginPath()
    chart.ctx.moveTo(chart._map_x(chart.x_min), chart._map_y(mean_t))
    chart.ctx.lineTo(chart._map_x(chart.x_max), chart._map_y(mean_t))
    chart.ctx.stroke()
    chart.ctx.setLineDash([])
    chart.draw_text(
        chart.width - 50,
        chart._map_y(mean_t) - 10,
        f"Mean: {mean_t:.2%}",
        "10px sans-serif",
        "#ff6b6b",
        "right",
    )

    chart.draw_text(
        chart.width / 2, 25, title, "bold 14px sans-serif", "#333", "center"
    )


def plot_top_bottom_spread(
    canvas: Any,
    dates: list[str],
    spread_data: dict,
    title: str = "Top-Bottom Spread",
) -> None:
    chart = ChartCanvas(canvas)
    chart.clear()

    if not dates or "spread_returns" not in spread_data:
        return

    spread = spread_data["spread_returns"]
    x_vals = list(range(len(dates)))

    chart.x_min = 0
    chart.x_max = len(dates) - 1
    chart.y_min = min(spread)
    chart.y_max = max(spread)

    chart.draw_axes(chart.x_min, chart.x_max, chart.y_min, chart.y_max)

    cum_spread = np.cumsum(spread)
    chart.ctx.strokeStyle = "#4f7cff"
    chart.ctx.lineWidth = 2
    chart.ctx.beginPath()
    for i, (x, y) in enumerate(zip(x_vals, cum_spread, strict=False)):
        px = chart._map_x(x)
        py = chart._map_y(y)
        if i == 0:
            chart.ctx.moveTo(px, py)
        else:
            chart.ctx.lineTo(px, py)
    chart.ctx.stroke()

    chart.ctx.strokeStyle = "#999"
    chart.ctx.lineWidth = 1
    chart.ctx.setLineDash([3, 3])
    chart.ctx.beginPath()
    chart.ctx.moveTo(chart._map_x(chart.x_min), chart._map_y(0))
    chart.ctx.lineTo(chart._map_x(chart.x_max), chart._map_y(0))
    chart.ctx.stroke()
    chart.ctx.setLineDash([])

    chart.draw_text(
        chart.width / 2, 25, title, "bold 14px sans-serif", "#333", "center"
    )


def plot_autocorrelation(
    canvas: Any,
    autocorr_result: Any,
    title: str = "Factor Autocorrelation",
) -> None:
    chart = ChartCanvas(canvas)
    chart.clear()

    if not hasattr(autocorr_result, "lags") or not autocorr_result.lags:
        return

    lags = autocorr_result.lags
    acorr = autocorr_result.autocorrelations
    rank_acorr = (
        autocorr_result.rank_autocorrelations
        if hasattr(autocorr_result, "rank_autocorrelations")
        else []
    )

    chart.x_min = min(lags) - 0.5
    chart.x_max = max(lags) + 0.5
    all_vals = acorr + rank_acorr
    chart.y_min = min(all_vals) - 0.1
    chart.y_max = max(all_vals) + 0.1

    chart.draw_axes(chart.x_min, chart.x_max, chart.y_min, chart.y_max)

    bar_width = 0.35
    for _i, (lag, val) in enumerate(zip(lags, acorr, strict=False)):
        x = chart._map_x(lag)
        y = chart._map_y(val)
        h = chart._map_y(0) - y if val >= 0 else chart._map_y(val) - chart._map_y(0)
        bar_x = x - bar_width * (chart.width - 80) / (chart.x_max - chart.x_min) / 2
        color = "#4f7cff" if val >= 0 else "#ff6b6b"
        chart.draw_bar(
            bar_x,
            min(y, chart._map_y(0)),
            bar_width * (chart.width - 80) / (chart.x_max - chart.x_min),
            abs(h),
            color,
        )

    if rank_acorr:
        chart.ctx.strokeStyle = "#4ecdc4"
        chart.ctx.lineWidth = 2
        chart.ctx.beginPath()
        for i, (lag, val) in enumerate(zip(lags, rank_acorr, strict=False)):
            px = chart._map_x(lag)
            py = chart._map_y(val)
            if i == 0:
                chart.ctx.moveTo(px, py)
            else:
                chart.ctx.lineTo(px, py)
        chart.ctx.stroke()

    chart.ctx.strokeStyle = "#999"
    chart.ctx.lineWidth = 1
    chart.ctx.beginPath()
    chart.ctx.moveTo(chart._map_x(chart.x_min), chart._map_y(0))
    chart.ctx.lineTo(chart._map_x(chart.x_max), chart._map_y(0))
    chart.ctx.stroke()

    if hasattr(autocorr_result, "half_life_lag") and autocorr_result.half_life_lag:
        hl = autocorr_result.half_life_lag
        _draw_half_life_marker(chart, hl, str(hl))

    chart.draw_text(50, chart.height - 20, "Pearson ACF", "11px sans-serif", "#4f7cff")
    if rank_acorr:
        chart.draw_text(
            180, chart.height - 20, "Rank ACF", "11px sans-serif", "#4ecdc4"
        )

    chart.draw_text(
        chart.width / 2, 25, title, "bold 14px sans-serif", "#333", "center"
    )


def plot_rolling_ic(
    canvas: Any,
    dates: list[str],
    rolling_ic: list[float | None],
    title: str = "Rolling IC (252-day)",
) -> None:
    del dates
    chart = ChartCanvas(canvas)
    chart.clear()

    valid_data = [(i, v) for i, v in enumerate(rolling_ic) if v is not None]
    if not valid_data:
        return

    x_vals = [d[0] for d in valid_data]
    y_vals = [d[1] for d in valid_data]

    chart.x_min = min(x_vals)
    chart.x_max = max(x_vals)
    chart.y_min = min(y_vals)
    chart.y_max = max(y_vals)

    chart.draw_axes(chart.x_min, chart.x_max, chart.y_min, chart.y_max)

    chart.ctx.strokeStyle = "#4f7cff"
    chart.ctx.lineWidth = 1.5
    chart.ctx.beginPath()
    for i, (x, y) in enumerate(zip(x_vals, y_vals, strict=False)):
        px = chart._map_x(x)
        py = chart._map_y(y)
        if i == 0:
            chart.ctx.moveTo(px, py)
        else:
            chart.ctx.lineTo(px, py)
    chart.ctx.stroke()

    chart.ctx.strokeStyle = "#999"
    chart.ctx.lineWidth = 1
    chart.ctx.setLineDash([3, 3])
    chart.ctx.beginPath()
    chart.ctx.moveTo(chart._map_x(chart.x_min), chart._map_y(0))
    chart.ctx.lineTo(chart._map_x(chart.x_max), chart._map_y(0))
    chart.ctx.stroke()
    chart.ctx.setLineDash([])

    chart.draw_text(
        chart.width / 2, 25, title, "bold 14px sans-serif", "#333", "center"
    )


def plot_sharpe_by_quantile(
    canvas: Any,
    quantile_results: dict[int, dict],
    title: str = "Sharpe Ratio by Quantile",
) -> None:
    chart = ChartCanvas(canvas)
    chart.clear()

    if not quantile_results:
        return

    quantiles = sorted(quantile_results.keys())
    sharpes = [quantile_results[q].get("sharpe", 0) for q in quantiles]

    chart.x_min = -0.5
    chart.x_max = len(quantiles) - 0.5
    chart.y_min = min(sharpes) * 1.2
    chart.y_max = max(sharpes) * 1.2
    if chart.y_min == chart.y_max:
        chart.y_max = chart.y_min + 1

    chart.draw_axes(chart.x_min, chart.x_max, chart.y_min, chart.y_max)

    bar_width = 0.6
    for i, (q, s) in enumerate(zip(quantiles, sharpes, strict=False)):
        x = chart._map_x(i)
        y = chart._map_y(s)
        h = chart._map_y(0) - y if s >= 0 else chart._map_y(s) - chart._map_y(0)
        bar_x = x - bar_width * (chart.width - 80) / (chart.x_max - chart.x_min) / 2
        color = "#4f7cff" if s >= 0 else "#ff6b6b"
        chart.draw_bar(
            bar_x,
            min(y, chart._map_y(0)),
            bar_width * (chart.width - 80) / (chart.x_max - chart.x_min),
            abs(h),
            color,
        )
        chart.draw_text(
            x, chart.height - 20, f"Q{q + 1}", "11px sans-serif", "#333", "center"
        )

    chart.ctx.strokeStyle = "#999"
    chart.ctx.lineWidth = 1
    chart.ctx.beginPath()
    chart.ctx.moveTo(chart._map_x(chart.x_min), chart._map_y(0))
    chart.ctx.lineTo(chart._map_x(chart.x_max), chart._map_y(0))
    chart.ctx.stroke()

    chart.draw_text(
        chart.width / 2, 25, title, "bold 14px sans-serif", "#333", "center"
    )


def plot_cost_adjusted_returns(
    canvas: Any,
    quantile_results: dict[int, dict],
    title: str = "Cost-Adjusted Returns",
) -> None:
    chart = ChartCanvas(canvas)
    chart.clear()

    if not quantile_results:
        return

    quantiles = sorted(quantile_results.keys())
    gross = [quantile_results[q].get("mean_return", 0) for q in quantiles]
    net = [quantile_results[q].get("net_return", q) for q in quantiles]

    chart.x_min = -0.5
    chart.x_max = len(quantiles) - 0.5
    all_vals = gross + net
    chart.y_min = min(all_vals) * 1.2
    chart.y_max = max(all_vals) * 1.2
    if chart.y_min == chart.y_max:
        chart.y_max = chart.y_min + 1

    chart.draw_axes(chart.x_min, chart.x_max, chart.y_min, chart.y_max)

    bar_width = 0.3
    for i, (q, g, n) in enumerate(zip(quantiles, gross, net, strict=False)):
        x = chart._map_x(i)

        gy = chart._map_y(g)
        gh = chart._map_y(0) - gy if g >= 0 else chart._map_y(g) - chart._map_y(0)
        bar_x = x - 0.35 * (chart.width - 80) / (chart.x_max - chart.x_min)
        chart.draw_bar(
            bar_x,
            min(gy, chart._map_y(0)),
            bar_width * (chart.width - 80) / (chart.x_max - chart.x_min),
            abs(gh),
            "#4f7cff",
        )

        ny = chart._map_y(n)
        nh = chart._map_y(0) - ny if n >= 0 else chart._map_y(n) - chart._map_y(0)
        bar_x2 = x + 0.05 * (chart.width - 80) / (chart.x_max - chart.x_min)
        chart.draw_bar(
            bar_x2,
            min(ny, chart._map_y(0)),
            bar_width * (chart.width - 80) / (chart.x_max - chart.x_min),
            abs(nh),
            "#4ecdc4",
        )

        chart.draw_text(
            x, chart.height - 20, f"Q{q + 1}", "11px sans-serif", "#333", "center"
        )

    chart.ctx.strokeStyle = "#999"
    chart.ctx.lineWidth = 1
    chart.ctx.beginPath()
    chart.ctx.moveTo(chart._map_x(chart.x_min), chart._map_y(0))
    chart.ctx.lineTo(chart._map_x(chart.x_max), chart._map_y(0))
    chart.ctx.stroke()

    chart.draw_text(50, chart.height - 20, "Gross", "11px sans-serif", "#4f7cff")
    chart.draw_text(120, chart.height - 20, "Net", "11px sans-serif", "#4ecdc4")

    chart.draw_text(
        chart.width / 2, 25, title, "bold 14px sans-serif", "#333", "center"
    )


def plot_summary_table(
    canvas: Any,
    ic_analysis: Any,
    title: str = "Summary Statistics",
) -> None:
    chart = ChartCanvas(canvas)
    chart.clear()

    if not hasattr(ic_analysis, "summary_table"):
        return

    summary = ic_analysis.summary_table

    rows = [
        ("Factor Name", summary.get("factor_name", "")),
        ("Best Holding Period", f"{summary.get('best_holding_period', 1)} days"),
        ("Best ICIR", f"{summary.get('best_icir', 0):.4f}"),
        ("Best Annualized IR", f"{summary.get('best_annualized_ir', 0):.4f}"),
        ("Half-Life", f"{summary.get('half_life_days', 'N/A')} days"),
        ("Any Significant", "Yes" if summary.get("any_significant", False) else "No"),
        ("Periods Analyzed", str(summary.get("periods_analyzed", 0))),
        ("Total Observations", str(summary.get("total_observations", 0))),
    ]

    start_x = 50
    start_y = 50
    col_width = 250
    row_height = 30

    chart.ctx.font = "12px sans-serif"

    for i, (key, value) in enumerate(rows):
        y = start_y + i * row_height
        if i % 2 == 0:
            chart.ctx.fillStyle = "#f5f5f5"
        else:
            chart.ctx.fillStyle = "#fff"
        chart.ctx.fillRect(start_x, y - 20, col_width * 2, row_height)

        chart.ctx.fillStyle = "#333"
        chart.ctx.textAlign = "left"
        chart.ctx.fillText(key, start_x + 10, y)
        chart.ctx.fillText(str(value), start_x + col_width + 10, y)

    chart.draw_text(
        chart.width / 2, 25, title, "bold 14px sans-serif", "#333", "center"
    )


def _svg_line_chart(
    series: dict[str, list[float]],
    *,
    title: str,
    width: int = 560,
    height: int = 180,
    zero_line: bool = False,
) -> str:
    """Render a dependency-free inline SVG line chart."""
    values = [
        value for points in series.values() for value in points if value is not None
    ]
    if not values:
        return f'<p class="empty">no data: {title}</p>'

    low, high = min(values), max(values)
    if zero_line:
        low, high = min(low, 0.0), max(high, 0.0)
    span = (high - low) or 1.0
    padding = 24

    def to_points(points: list[float]) -> str:
        if not points:
            return ""
        step = (width - 2 * padding) / max(len(points) - 1, 1)
        coords = []
        for index, value in enumerate(points):
            x = padding + index * step
            y = height - padding - ((value - low) / span) * (height - 2 * padding)
            coords.append(f"{x:.1f},{y:.1f}")
        return " ".join(coords)

    palette = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2"]
    parts = [
        f'<figure class="chart"><figcaption>{title}</figcaption>',
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
        'role="img" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#fff"/>',
    ]
    if zero_line and low <= 0 <= high:
        zero_y = height - padding - ((0 - low) / span) * (height - 2 * padding)
        parts.append(
            f'<line x1="{padding}" y1="{zero_y:.1f}" x2="{width - padding}" '
            f'y2="{zero_y:.1f}" stroke="#e2e8f0" stroke-dasharray="4 4"/>'
        )
    for index, (name, points) in enumerate(series.items()):
        color = palette[index % len(palette)]
        points_str = to_points(points)
        if points_str:
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" '
                f'points="{points_str}"/>'
            )
        parts.append(
            f'<text x="{padding}" y="{14 + 12 * index}" fill="{color}" '
            f'font-size="11">{name}</text>'
        )
    parts.append(
        f'<text x="{padding}" y="{height - 6}" fill="#94a3b8" font-size="10">'
        f"min {low:.4f}</text>"
    )
    parts.append(
        f'<text x="{width - padding}" y="{height - 6}" fill="#94a3b8" '
        f'font-size="10" text-anchor="end">max {high:.4f}</text>'
    )
    parts += ["</svg>", "</figure>"]
    return "".join(parts)


def _quantile_daily_returns(
    factor_panel: pd.DataFrame,
    forward_returns: pd.DataFrame,
    quantiles: int = 5,
) -> pd.DataFrame:
    """Per-date mean forward return of each factor quantile (index=date)."""
    common_dates = factor_panel.index.intersection(forward_returns.index)
    common_symbols = factor_panel.columns.intersection(forward_returns.columns)
    rows: dict[Any, pd.Series] = {}
    for date in common_dates:
        aligned = pd.concat(
            [
                factor_panel.loc[date, common_symbols],
                forward_returns.loc[date, common_symbols],
            ],
            axis=1,
            join="inner",
        ).dropna()
        if len(aligned) < quantiles:
            continue
        aligned.columns = ["factor", "return"]
        aligned["quantile"] = pd.qcut(
            aligned["factor"], q=quantiles, labels=False, duplicates="drop"
        )
        rows[date] = aligned.groupby("quantile")["return"].mean()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).T.sort_index()


def _render_tear_sheet_html(
    factor_name: str,
    charts: dict,
    summary: dict,
    *,
    metadata: dict,
) -> str:
    """Self-contained HTML tear sheet (inline SVG, no external assets)."""
    quantile_cumulative = charts.get("quantile_cumulative", {}).get("cumulative", {})
    spread = charts.get("top_bottom_spread", {})
    rolling = charts.get("rolling_ic", {})
    ic_series = charts.get("ic_time_series", {})

    sections = [
        _svg_line_chart(
            {"IC": ic_series.get("ic_values", [])}, title="IC 序列", zero_line=True
        ),
        _svg_line_chart(
            {"rolling IC": rolling.get("rolling_ic", [])},
            title="滚动 IC",
            zero_line=True,
        ),
        _svg_line_chart(
            {f"Q{q}": values for q, values in sorted(quantile_cumulative.items())},
            title="分组累计收益（等权持有）",
            zero_line=True,
        ),
        _svg_line_chart(
            {"top - bottom": spread.get("spread", [])},
            title="多空净值（Top-Bottom）",
            zero_line=True,
        ),
    ]

    summary_rows = "".join(
        f"<tr><th>{key}</th><td>{value}</td></tr>" for key, value in summary.items()
    )
    metadata_rows = "".join(
        f"<tr><th>{key}</th><td>{value}</td></tr>" for key, value in metadata.items()
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<title>Factor Tear Sheet · {factor_name}</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:24px;color:#0f172a}}
h1{{font-size:20px;margin:0 0 4px}} .meta{{color:#64748b;font-size:12px;margin-bottom:16px}}
table{{border-collapse:collapse;font-size:13px;margin:12px 0 24px;min-width:320px}}
th,td{{border-bottom:1px solid #e2e8f0;padding:6px 10px;text-align:left}}
th{{color:#475569;font-weight:600;width:220px}}
.chart{{margin:0 0 20px}} figcaption{{font-size:13px;font-weight:600;margin-bottom:6px}}
.empty{{color:#94a3b8;font-size:13px}}
</style></head><body>
<h1>Factor Tear Sheet · {factor_name}</h1>
<p class="meta">生成时间 {metadata.get("generated_at", "")} ·
 {metadata.get("n_dates", 0)} 个交易日 · {metadata.get("n_symbols", 0)} 个标的</p>
<h2 style="font-size:15px">摘要指标</h2><table>{summary_rows}</table>
<h2 style="font-size:15px">运行信息</h2><table>{metadata_rows}</table>
{"".join(sections)}
</body></html>
"""


def _quantile_curves(
    quantile_daily: pd.DataFrame,
) -> tuple[list[str], dict[int, list[float]], list[float]]:
    """Cumulative quantile NAV curves plus the long-short spread curve."""
    dates = [str(date) for date in quantile_daily.index]
    cumulative: dict[int, list[float]] = {}
    for column in quantile_daily.columns:
        series = quantile_daily[column].fillna(0.0)
        cumulative[int(column)] = [float(value) for value in (1.0 + series).cumprod()]
    spread: list[float] = []
    if len(quantile_daily.columns) >= 2:
        top = quantile_daily[quantile_daily.columns[-1]].fillna(0.0)
        bottom = quantile_daily[quantile_daily.columns[0]].fillna(0.0)
        spread = [float(value) for value in (1.0 + (top - bottom)).cumprod()]
    return dates, cumulative, spread


def _rolling_ic_series(ic_values: list[float]) -> tuple[int, list[float]]:
    """Rolling mean of the IC series using a length-adaptive window."""
    window = max(2, min(20, (len(ic_values) // 5) or 2))
    rolling = (
        [
            float(value)
            for value in pd.Series(ic_values, dtype=float)
            .rolling(window)
            .mean()
            .fillna(0.0)
        ]
        if ic_values
        else []
    )
    return window, rolling


def _build_tear_sheet_charts(
    ic_analysis: Any,
    ic_values: list[float],
    ic_dates: list[str],
    rolling_ic: list[float],
    quantile_results: Any,
    quantile_dates: list[str],
    quantile_cumulative: dict[int, list[float]],
    spread_values: list[float],
    autocorr: Any,
    turnover: Any,
) -> dict:
    """Assemble the per-chart payload consumed by the tear-sheet renderer."""
    return {
        "ic_time_series": {
            "dates": ic_dates,
            "ic_values": ic_values,
            "rolling_ic": rolling_ic,
        },
        "ic_distribution": {
            "ic_values": ic_values,
        },
        "ic_vs_period": {
            "periods": [r.holding_period for r in ic_analysis.results],
            "ic_means": [r.ic_mean for r in ic_analysis.results],
            "ic_stds": [r.ic_std for r in ic_analysis.results],
            "half_life": ic_analysis.half_life_days,
        },
        "quantile_returns": {
            "quantiles": quantile_results,
        },
        "quantile_cumulative": {
            "dates": quantile_dates,
            "cumulative": quantile_cumulative,
        },
        "quantile_distribution": {
            "quantiles": quantile_results,
        },
        "quantile_turnover": {
            "turnover": turnover,
        },
        "top_bottom_spread": {
            "dates": quantile_dates,
            "spread": spread_values,
        },
        "autocorrelation": {
            "lags": autocorr.lags,
            "autocorrelations": autocorr.autocorrelations,
            "rank_autocorrelations": autocorr.rank_autocorrelations,
            "half_life": autocorr.half_life_lag,
        },
        "rolling_ic": {
            "dates": ic_dates,
            "rolling_ic": rolling_ic,
        },
        "sharpe_by_quantile": {
            "quantiles": quantile_results,
        },
        "cost_adjusted": {
            "quantiles": quantile_results,
        },
        "correlation_heatmap": {
            "matrix": [],
            "names": [],
        },
        "risk_exposure": {},
        "summary_table": {
            "summary": ic_analysis.summary_table,
        },
    }


def _write_tear_sheet_html(output_dir: str, factor_name: str, html: str) -> str | None:
    """Persist the rendered tear sheet and return its path (None when unsaved)."""
    if not output_dir:
        return None
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = str(factor_name).replace("/", "_").replace("\\", "_")
    target = target_dir / f"factor_tear_sheet_{safe_name}.html"
    target.write_text(html, encoding="utf-8")
    return str(target)


def generate_factor_tear_sheet(
    factor_name: str,
    factor_panel: pd.DataFrame,
    price_panel: pd.DataFrame,
    output_dir: str,
) -> dict:
    """Compute every tear-sheet chart, render the HTML and persist it."""
    from quant.factors_zoo.evaluation import (
        compute_factor_autocorrelation,
        compute_ic_analysis,
        compute_turnover_analysis,
        factor_quantile_returns,
    )
    from quant.factors_zoo.evaluation.decay import analyze_decay

    ic_analysis = compute_ic_analysis(factor_panel, price_panel, factor_name)
    forward_returns = price_panel.pct_change(1).shift(-1)
    quantile_results = factor_quantile_returns(factor_panel, forward_returns)
    decay = analyze_decay(factor_panel, price_panel)
    autocorr = compute_factor_autocorrelation(factor_panel)
    turnover = compute_turnover_analysis(factor_panel)

    # Per-date quantile returns power the cumulative curves and long-short NAV.
    quantile_daily = _quantile_daily_returns(factor_panel, forward_returns)
    quantile_dates, quantile_cumulative, spread_values = _quantile_curves(
        quantile_daily
    )

    ic_values = (
        [float(value) for value in ic_analysis.results[0].ic_series]
        if ic_analysis.results
        else []
    )
    ic_dates = [str(date) for date in factor_panel.index[: len(ic_values)]]
    rolling_window, rolling_ic = _rolling_ic_series(ic_values)

    charts = _build_tear_sheet_charts(
        ic_analysis,
        ic_values,
        ic_dates,
        rolling_ic,
        quantile_results,
        quantile_dates,
        quantile_cumulative,
        spread_values,
        autocorr,
        turnover,
    )
    charts_data: dict = {"factor_name": factor_name, "charts": charts}

    metadata = {
        "factor_name": factor_name,
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "n_dates": int(len(quantile_daily)),
        "n_symbols": int(factor_panel.shape[1]),
        "rolling_window": rolling_window,
        "decay_half_life": getattr(decay, "half_life_days", None),
    }
    charts_data["metadata"] = metadata

    html = _render_tear_sheet_html(
        factor_name,
        charts,
        ic_analysis.summary_table,
        metadata=metadata,
    )
    charts_data["html"] = html

    html_path = _write_tear_sheet_html(output_dir, factor_name, html)
    metadata["html_path"] = html_path
    charts_data["html_path"] = html_path

    return charts_data
