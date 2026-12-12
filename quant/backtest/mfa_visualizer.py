"""W6 多因子归因可视化（SVG/PNG + JSON 摘要）。

使用 report_charts.py 的主题色，输出 3 个文件：
  - mfa_factor_contrib.png  水平柱状图（每个因子累计贡献 %）
  - mfa_cumulative.png      累计曲线（X=日期，Y=累计 alpha，每条线=一个因子）
  - mfa_summary.json         摘要

全部走 matplotlib（Svg/PNG），零网络依赖。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from quant.backtest.multi_factor_model import MultiFactorAttributionResult

log = logging.getLogger(__name__)

# ── 主题色（复用 report_charts.py）────────────────────────────────────────

from typing import Any, Mapping

# ── 主题色（复用 report_charts.py）────────────────────────────────────────
_THEME: Mapping[str, Any] | None = None
_plt: Any = None
_ticker: Any = None
_MPL_OK = False

try:
    from quant.backtest.report_charts import (
        _THEME as _THEME_IMPORTED,
        _configure_matplotlib,
        _plt as _PLT_IMPORTED,
        _ticker as _TICKER_IMPORTED,
    )
    _THEME = _THEME_IMPORTED
    _plt = _PLT_IMPORTED
    _ticker = _TICKER_IMPORTED
    _MPL_OK = True
except ImportError:
    pass


# ── 1. 因子累计贡献柱状图 ─────────────────────────────────────────────────

def _chart_factor_contrib(
    result: MultiFactorAttributionResult,
    output_format: str = "png",
) -> bytes:
    """水平柱状图：每个因子累计贡献百分比。"""
    if not _MPL_OK:
        return b""

    try:
        _configure_matplotlib()
        plt = _plt

        factors = list(result.factor_names)
        contributions = [result.cumulative_factor_contrib[f] for f in factors]

        # 转换为 %（乘 100）
        contribs_pct = [c * 100 for c in contributions]
        colors = []
        for c in contributions:
            if _THEME:
                colors.append(_THEME["accent"] if c >= 0 else _THEME["negative"])
            else:
                colors.append("#1a9c5a" if c >= 0 else "#d94040")

        fig, ax = plt.subplots(
            figsize=(max(6.0, len(factors) * 0.8 + 2), max(3.0, len(factors) * 0.5 + 1)),
            layout="constrained",
        )
        ax.set_facecolor("#ffffff")

        y_pos = range(len(factors))
        bars = ax.barh(
            y_pos,
            contribs_pct,
            color=colors,
            alpha=0.85,
            edgecolor="none",
        )

        # 数值标签
        for bar, val in zip(bars, contribs_pct, strict=False):
            x = bar.get_width()
            label = f"{val:+.2f}%"
            ha = "left" if x >= 0 else "right"
            offset = 0.1 if x >= 0 else -0.1
            ax.text(
                x + offset,
                bar.get_y() + bar.get_height() / 2,
                label,
                va="center",
                ha=ha,
                fontsize=8,
                color="#1a1a2e",
            )

        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(factors, fontsize=9)
        ax.axvline(0, color="#1a1a2e", linewidth=0.8)
        ax.set_xlabel("累计贡献 (%)", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if _ticker:
            ax.xaxis.set_major_formatter(_ticker.PercentFormatter(decimals=1))

        fig.patch.set_facecolor("#f8f9fa")
        buf = _save_fig(fig, output_format)
        plt.close(fig)
    except Exception as e:
        log.warning("[mfa-vis] 因子贡献柱状图生成失败: %s", e)
        return b""
    else:
        return buf


# ── 2. 累计曲线图 ────────────────────────────────────────────────────────

def _downsample_cumulative_indices(series_count: int) -> list[int]:
    """保留最多 800 个采样点，并始终包含末点。"""
    step = max(1, series_count // 800)
    indices = list(range(0, series_count, step))
    if indices[-1] != series_count - 1:
        indices.append(series_count - 1)
    return indices


def _cumulative_chart_palette(factor_count: int) -> list[str] | None:
    if not _THEME:
        return None
    palette = ["#2a3580", "#4a58a0", "#6b7fc0", "#1a9c5a", "#2ab87a", "#d94040", "#e86060", "#f0a030", "#8b5cf6", "#06b6d4"]
    return (palette * 10)[:factor_count]


def _prepare_cumulative_chart_data(
    result: MultiFactorAttributionResult,
) -> tuple[list[str], list[int], list[str], list[str] | None] | None:
    factor_names = list(result.factor_names)
    factor_count = len(factor_names)
    series_count = len(result.cumulative_factor_series)
    if series_count < 2 or factor_count == 0:
        return None

    sample_indices = _downsample_cumulative_indices(series_count)
    date_labels = [f"D{index + 1}" for index in sample_indices]
    colors = _cumulative_chart_palette(factor_count)
    return factor_names, sample_indices, date_labels, colors


def _create_cumulative_axes(plt: Any) -> tuple[Any, Any]:
    fig, ax = plt.subplots(
        figsize=(10, 4),
        layout="constrained",
    )
    ax.set_facecolor("#ffffff")
    return fig, ax


def _plot_cumulative_factor_lines(
    ax: Any,
    factor_names: list[str],
    cumulative_series: tuple[tuple[float, ...], ...],
    sample_indices: list[int],
    date_labels: list[str],
    colors: list[str] | None,
) -> None:
    point_count = len(date_labels)
    for factor_index, factor_name in enumerate(factor_names):
        series = [
            cumulative_series[sample_index][factor_index] * 100
            for sample_index in sample_indices
        ]
        color = colors[factor_index] if colors else f"C{factor_index}"
        ax.plot(
            range(point_count),
            series,
            label=factor_name[:12],
            color=color,
            linewidth=1.5,
            alpha=0.85,
        )


def _plot_total_cumulative_line(
    ax: Any,
    factor_names: list[str],
    cumulative_series: tuple[tuple[float, ...], ...],
    sample_indices: list[int],
    date_labels: list[str],
    cumulative_alpha: float,
) -> None:
    if cumulative_alpha == 0:
        return

    factor_count = len(factor_names)
    total_line = [
        (
            sum(cumulative_series[sample_index][:factor_count])
            + cumulative_alpha
        )
        * 100
        for sample_index in sample_indices
    ]
    ax.plot(
        range(len(date_labels)),
        total_line,
        color="#1a1a2e",
        linewidth=2.0,
        linestyle="--",
        label="Total + Alpha",
        zorder=10,
    )


def _style_cumulative_axes(
    ax: Any,
    date_labels: list[str],
    factor_count: int,
) -> None:
    tick_step = max(1, len(date_labels) // 8)
    tick_locations = list(range(0, len(date_labels), tick_step))
    tick_labels = [date_labels[index] for index in tick_locations]
    ax.set_xticks(tick_locations)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("日期", fontsize=9)
    ax.set_ylabel("累计收益率 (%)", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        fontsize=8,
        framealpha=0.8,
        loc="upper left",
        ncol=min(factor_count + 1, 4),
    )
    ax.axhline(0, color="#e8ecf4", linewidth=0.8, zorder=0)


def _save_cumulative_chart(fig: Any, plt: Any, output_format: str) -> bytes:
    fig.patch.set_facecolor("#f8f9fa")
    output = _save_fig(fig, output_format)
    plt.close(fig)
    return output


def _render_cumulative_chart(
    result: MultiFactorAttributionResult,
    output_format: str,
) -> bytes:
    _configure_matplotlib()
    plt = _plt
    prepared = _prepare_cumulative_chart_data(result)
    if prepared is None:
        return b""

    factor_names, sample_indices, date_labels, colors = prepared
    fig, ax = _create_cumulative_axes(plt)
    _plot_cumulative_factor_lines(
        ax, factor_names, result.cumulative_factor_series, sample_indices, date_labels, colors
    )
    _plot_total_cumulative_line(
        ax,
        factor_names,
        result.cumulative_factor_series,
        sample_indices,
        date_labels,
        result.cumulative_alpha,
    )
    _style_cumulative_axes(ax, date_labels, len(factor_names))
    return _save_cumulative_chart(fig, plt, output_format)


def _chart_cumulative(
    result: MultiFactorAttributionResult,
    output_format: str = "png",
) -> bytes:
    """累计曲线：X=日期，Y=累计 alpha，每条线=一个因子。"""
    if not _MPL_OK:
        return b""

    try:
        return _render_cumulative_chart(result, output_format)
    except Exception as e:
        log.warning("[mfa-vis] 累计曲线图生成失败: %s", e)
        return b""


# ── 3. JSON 摘要 ─────────────────────────────────────────────────────────

def _write_summary_json(
    result: MultiFactorAttributionResult,
    output_path: Path,
    factor_data_source: str | None = None,
) -> None:
    """写入 mfa_summary.json。"""
    result.total_return_decomposition()
    total_active = result.cumulative_total_active
    factor_sum = sum(result.cumulative_factor_contrib.values())

    summary = {
        "module": "multi_factor_attribution",
        "start_date": result.start_date,
        "factor_data_source": factor_data_source or "unknown",
        "end_date": result.end_date,
        "n_days": result.n_days,
        "factor_count": len(result.factor_names),
        "factor_names": list(result.factor_names),
        "cumulative_factor_contrib": {
            k: round(v, 8) for k, v in result.cumulative_factor_contrib.items()
        },
        "cumulative_alpha": round(result.cumulative_alpha, 8),
        "cumulative_total_active": round(result.cumulative_total_active, 8),
        "factor_sum": round(factor_sum, 8),
        "coverage": (
            round(abs(factor_sum) / abs(total_active), 6)
            if abs(total_active) > 1e-12
            else (1.0 if abs(factor_sum) < 1e-12 else 0.0)
        ),
        "regression": None,
    }

    if result.regression is not None:
        reg = result.regression
        summary["regression"] = {
            "r_squared": round(reg.r_squared, 6),
            "adj_r_squared": round(reg.adj_r_squared, 6),
            "alpha": round(reg.alpha, 8),
            "alpha_t": round(reg.alpha_t, 4),
            "betas": {
                f: round(b, 6)
                for f, b in zip(reg.factor_names, reg.betas, strict=False)
            },
            "t_stats": {
                f: round(t, 4)
                for f, t in zip(reg.factor_names, reg.t_stats, strict=False)
            },
            "p_values": {
                f: round(p, 6)
                for f, p in zip(reg.factor_names, reg.p_values, strict=False)
            },
            "n_obs": reg.n_obs,
            "n_factors": reg.n_factors,
        }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


# ── 工具函数 ──────────────────────────────────────────────────────────────

def _save_fig(fig: Any, fmt: str) -> bytes:
    """将 matplotlib Figure 保存为 bytes。"""
    import io
    buf = io.BytesIO()
    kwargs = {"format": fmt, "bbox_inches": "tight", "dpi": 150,
              "facecolor": fig.get_facecolor()}
    fig.savefig(buf, metadata={}, **kwargs)
    buf.seek(0)
    return buf.read()


# ── 主入口 ──────────────────────────────────────────────────────────────

def render_mfa_dashboard(
    result: MultiFactorAttributionResult,
    output_dir: Path,
    factor_data_source: str | None = None,
) -> dict[str, Path]:
    """渲染多因子归因可视化仪表板。

    Args:
        result: MultiFactorAttributionResult
        output_dir: 输出目录（会自动创建）

    Returns:
        {"contrib_path": Path, "cumulative_path": Path, "summary_path": Path}

    产出文件：
      - mfa_factor_contrib.png  水平柱状图
      - mfa_cumulative.png      累计曲线
      - mfa_summary.json        结构化摘要
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {}

    # 1. 因子贡献柱状图
    contrib_path = output_dir / "mfa_factor_contrib.png"
    contrib_bytes = _chart_factor_contrib(result, output_format="png")
    if contrib_bytes:
        contrib_path.write_bytes(contrib_bytes)
        paths["contrib_path"] = contrib_path
    else:
        # fallback：生成占位符
        contrib_path.write_bytes(b"")
        paths["contrib_path"] = contrib_path

    # 2. 累计曲线
    cumulative_path = output_dir / "mfa_cumulative.png"
    cumulative_bytes = _chart_cumulative(result, output_format="png")
    if cumulative_bytes:
        cumulative_path.write_bytes(cumulative_bytes)
        paths["cumulative_path"] = cumulative_path
    else:
        cumulative_path.write_bytes(b"")
        paths["cumulative_path"] = cumulative_path

    # 3. JSON 摘要
    summary_path = output_dir / "mfa_summary.json"
    _write_summary_json(result, summary_path, factor_data_source)
    paths["summary_path"] = summary_path

    log.info(
        "[mfa-dashboard] 写入 %s：%s",
        output_dir,
        list(paths.keys()),
    )
    return paths
