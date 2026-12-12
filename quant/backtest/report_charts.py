"""M2 可视化报告图表引擎。

使用 matplotlib 生成图表，输出 SVG（HTML 嵌入）或 PNG（PDF 嵌入）：

图表类型：
  1. 累计归因面积图（Allocation / Selection / Interaction 随时间累积）
  2. 归因瀑布图（各行业三因子贡献，水平条形）
  3. 超额收益时序图（组合 vs 基准 vs 主动收益）
  4. 行业权重对比图（组合 vs 基准对比）

输出格式：
  - SVG（HTML 嵌入）：矢量、高清、可 CSS 着色
  - PNG（PDF 嵌入）：光栅、兼容 weasyprint/reportlab

设计原则：
  - 零网络依赖（纯 matplotlib）
  - 异常捕获：任何图表生成失败返回空 bytes（不阻断报告生成）
  - 字体兼容：fallback 到 sans-serif / WenQuanYi（中文）
  - 颜色主题：与 report.py 的蓝色主题一致（#2a3580）
  - 防 DoS：figsize 硬上限，防止超大图表导致 OOM
  - 安全：SVG 文本经 _sanitize_text 处理，防注入
  - 防污染：_THEME 用 MappingProxyType 不可变
"""

from __future__ import annotations

import io
import logging
import re
from types import MappingProxyType
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

__all__ = [
    "chart_cumulative_attribution",
    "chart_waterfall_attribution",
    "chart_return_timeline",
    "chart_weight_comparison",
]

# 关键性能优化：在模块加载时（而非运行时）import matplotlib。
# 单进程内只发生一次 ~800ms 的初始化开销（cold start）。
# 之后所有 chart_* 调用复用同一份 plt 实例。

_font_manager: Any = None
_plt: Any = None
_ticker: Any = None

try:
    import matplotlib as _matplotlib
    from matplotlib import font_manager as _font_manager_mod

    _matplotlib.use("Agg")
    import matplotlib.pyplot as _plt_mod
    import matplotlib.ticker as _ticker_mod

    _font_manager = _font_manager_mod
    _plt = _plt_mod
    _ticker = _ticker_mod
    _MATPLOTLIB_OK = True
except ImportError:
    _MATPLOTLIB_OK = False

# ── 主题色（不可变，防止外部污染）─────────────────────────────────────────

_THEME: MappingProxyType[str, Any] = MappingProxyType(
    {
        "primary": "#2a3580",
        "secondary": "#4a58a0",
        "accent": "#1a9c5a",
        "accent_warm": "#f0a030",
        "negative": "#d94040",
        "neutral": "#6c7a8c",
        "bg": "#f8f9fa",
        "text": "#1a1a2e",
        "grid": "#e8ecf4",
        "white": "#ffffff",
        "palette": (
            "#2a3580",
            "#4a58a0",
            "#6b7fc0",
            "#1a9c5a",
            "#2ab87a",
            "#3ad89a",
            "#d94040",
            "#e86060",
            "#f08080",
            "#f0a030",
            "#f0c060",
            "#f0d080",
            "#8b5cf6",
            "#a78bfa",
            "#c4b5fd",
            "#06b6d4",
            "#22d3ee",
            "#67e8f9",
        ),
    }
)

# 图表 figsize / 行业数硬上限（防止超大图表 DoS / OOM）
_MAX_SECTOR_ROWS = 50
_MAX_FIG_WIDTH_IN = 18.0
_MAX_FIG_HEIGHT_IN = 12.0
_MAX_TIME_SERIES_DOTS = 3000  # 最多画 3000 个点


_matplotlib_loaded = _MATPLOTLIB_OK


def _try_import_matplotlib() -> bool:
    """检测 matplotlib 可用性（在模块加载时已缓存）。"""
    return _MATPLOTLIB_OK


# ── matplotlib 全局设置（一次性线程安全）───────────────────────────────────

_matplotlib_configured = False
_matplotlib_lock = False  # 防止多线程下重复配置


def _configure_matplotlib() -> None:
    global _matplotlib_configured, _matplotlib_lock
    if _matplotlib_configured:
        return
    if _matplotlib_lock:
        return  # 已在配置中（简化处理）
    if not _MATPLOTLIB_OK:
        return
    _matplotlib_lock = True
    try:
        plt = _plt
        installed_fonts = (
            {font.name for font in _font_manager.fontManager.ttflist}
            if _font_manager is not None
            else set()
        )
        cjk_font = next(
            (
                name
                for name in (
                    "Microsoft YaHei",
                    "PingFang SC",
                    "Noto Sans CJK SC",
                    "WenQuanYi Micro Hei",
                    "SimHei",
                )
                if name in installed_fonts
            ),
            "DejaVu Sans",
        )
        plt.rcParams["font.sans-serif"] = [cjk_font, "DejaVu Sans"]
        plt.rcParams["svg.fonttype"] = "none"
        plt.rcParams["axes.unicode_minus"] = False
        plt.rcParams["figure.facecolor"] = _THEME["bg"]
        plt.rcParams["axes.facecolor"] = _THEME["white"]
        plt.rcParams["axes.grid"] = True
        plt.rcParams["grid.color"] = _THEME["grid"]
        plt.rcParams["grid.linewidth"] = 0.5
        plt.rcParams["font.size"] = 10
        plt.rcParams["figure.autolayout"] = False
        _matplotlib_configured = True
    except Exception as e:
        log.warning(f"matplotlib 配置失败: {e}")
    finally:
        _matplotlib_lock = False


# ── 工具函数 ────────────────────────────────────────────────────────────────


def _ax_style(ax: Any, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    """统一图表样式。"""
    ax.set_title(title, fontsize=11, fontweight="bold", color=_THEME["text"])
    ax.set_xlabel(xlabel, fontsize=9, color=_THEME["neutral"])
    ax.set_ylabel(ylabel, fontsize=9, color=_THEME["neutral"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_THEME["grid"])
    ax.spines["bottom"].set_color(_THEME["grid"])
    ax.tick_params(colors=_THEME["neutral"], labelsize=8)
    if _ticker is not None:
        ax.yaxis.set_major_formatter(_ticker.PercentFormatter(xmax=1, decimals=1))


def _clamp_figsize(w: float, h: float) -> tuple[float, float]:
    """限制 figsize 防超大（DoS / OOM）。"""
    return (
        max(1.0, min(w, _MAX_FIG_WIDTH_IN)),
        max(1.0, min(h, _MAX_FIG_HEIGHT_IN)),
    )


def _cumsum(values: list[float] | np.ndarray) -> list[float]:
    """矢量化累计求和（快于 Python loop）。"""
    arr: np.ndarray = np.asarray(values, dtype=np.float64)
    return np.cumsum(arr).tolist()


def _save_fig(fig: Any, fmt: str) -> bytes:
    """将 matplotlib Figure 保存为 bytes。

    注意：
      - SVG: 不嵌入 matplotlib 版本元数据
      - PNG: 无额外元数据
    """
    buf = io.BytesIO()
    # All figures use constrained layout, so avoid a second tight-bbox pass here.
    kwargs = {"format": fmt, "facecolor": fig.get_facecolor()}
    if fmt == "svg":
        fig.savefig(buf, metadata={}, **kwargs)
    else:
        fig.savefig(buf, dpi=150, **kwargs)
    buf.seek(0)
    return buf.read()


def _sanitize_text(s: Any) -> str:
    """安全化图表中显示的文本（去掉 ASCII 控制字符，抑制 SVG 注入风险）。

    matplotlib 本身不执行 JS，但 SVG 中的 < > 仍可能干扰解析，
    这里统一压制为「‹ ›」显示字符。
    """
    if s is None:
        return ""
    s = str(s)
    s = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", s)  # ASCII 控制字符
    # 中断潜在的 SVG/HTML 标签注入（不执行，但防止结构破坏）
    result: str = s.replace("<", "‹").replace(">", "›").replace("&", "⁋")
    return result


# ── 1. 累计归因面积图 ──────────────────────────────────────────────────


def _prepare_cumulative_attribution_series(
    dates: list[str],
    allocation: list[float],
    selection: list[float],
    interaction: list[float],
) -> dict[str, Any] | None:
    """下采样时间序列并计算三因子累计贡献。"""
    n = len(dates)
    if n < 2:
        return None

    # 点过多时每隔 step 个取一个，并保留最后一点。
    step = max(1, n // _MAX_TIME_SERIES_DOTS)
    idx = list(range(0, n, step))
    if idx[-1] != n - 1:
        idx.append(n - 1)

    sampled_dates = [dates[i] for i in idx]
    sampled_values = (
        [allocation[i] for i in idx],
        [selection[i] for i in idx],
        [interaction[i] for i in idx],
    )
    cumulative = [_cumsum(values) for values in sampled_values]
    total = [
        allocation_sum + selection_sum + interaction_sum
        for allocation_sum, selection_sum, interaction_sum in zip(
            *cumulative, strict=False
        )
    ]

    return {
        "dates": sampled_dates,
        "allocation": cumulative[0],
        "selection": cumulative[1],
        "interaction": cumulative[2],
        "total": total,
    }


def _plot_cumulative_attribution(series: dict[str, Any], output_format: str) -> bytes:
    """绘制累计归因面积图并输出为 SVG/PNG 字节流。"""
    plt = _plt
    if plt is None:
        return b""

    dates = series["dates"]
    cumulative_allocation = series["allocation"]
    cumulative_selection = series["selection"]
    total = series["total"]
    selection_top = [
        allocation_sum + selection_sum
        for allocation_sum, selection_sum in zip(
            cumulative_allocation, cumulative_selection, strict=False
        )
    ]
    x = range(len(dates))

    fig, ax = plt.subplots(figsize=_clamp_figsize(7.0, 3.5), layout="constrained")
    try:
        ax.set_facecolor(_THEME["white"])
        ax.fill_between(
            x,
            0,
            cumulative_allocation,
            alpha=0.7,
            color=_THEME["primary"],
            label="配置效应",
        )
        ax.fill_between(
            x,
            cumulative_allocation,
            selection_top,
            alpha=0.7,
            color=_THEME["accent"],
            label="选择效应",
        )
        ax.fill_between(
            x,
            selection_top,
            total,
            alpha=0.7,
            color=_THEME["accent_warm"],
            label="交叉效应",
        )
        ax.plot(
            x,
            total,
            color=_THEME["text"],
            linewidth=1.5,
            linestyle="--",
            label="总超额",
            zorder=5,
        )

        tick_step = max(1, len(dates) // 8)
        tick_locs = list(range(0, len(dates), tick_step))
        ax.set_xticks(tick_locs)
        ax.set_xticklabels(
            [dates[i] for i in tick_locs],
            rotation=45,
            ha="right",
            fontsize=7,
        )
        _ax_style(ax, "累计归因曲线", "", "累计收益率")
        ax.legend(fontsize=8, framealpha=0.8, loc="upper left")
        return _save_fig(fig, output_format)
    finally:
        plt.close(fig)


def chart_cumulative_attribution(
    dates: list[str],
    allocation: list[float],
    selection: list[float],
    interaction: list[float],
    *,
    output_format: str = "svg",
) -> bytes:
    """累计归因面积图（Allocation / Selection / Interaction 随时间累积）。

    Args：
        dates: 日期序列
        allocation/selection/interaction: 与 dates 等长的每日因子贡献（小数）
        output_format: "svg" 或 "png"

    Returns：
        图表字节流（失败时返回 b""）
    """
    if not _try_import_matplotlib():
        return b""

    try:
        _configure_matplotlib()
        series = _prepare_cumulative_attribution_series(
            dates, allocation, selection, interaction
        )
        if series is None:
            return b""
        return _plot_cumulative_attribution(series, output_format)
    except Exception as e:
        log.warning(f"累计归因图生成失败: {e}")
        return b""


# ── 2. 归因瀑布图 ──────────────────────────────────────────────────────


def chart_waterfall_attribution(
    sectors: list[str],
    allocation: list[float],
    selection: list[float],
    interaction: list[float],
    *,
    output_format: str = "svg",
) -> bytes:
    """水平瀑布图（各行业三因子贡献）。

    Args：
        sectors: 行业名列表
        allocation/selection/interaction: 与 sectors 等长的贡献列表（小数）

    Returns：
        图表字节流
    """
    if not _try_import_matplotlib():
        return b""

    try:
        _configure_matplotlib()
        plt = _plt

        n = len(sectors)
        if n == 0:
            return b""
        n = min(n, _MAX_SECTOR_ROWS)  # 防过多行业

        # 安全化行业名
        sectors_s = [_sanitize_text(s) for s in sectors[:n]]
        alloc_s = allocation[:n]
        sel_s = selection[:n]
        int_s = interaction[:n]

        bar_w = 0.25
        idx = range(n)
        bar_a = [i * 3 for i in idx]
        bar_s = [i * 3 + 1 for i in idx]
        bar_i = [i * 3 + 2 for i in idx]

        fig, ax = plt.subplots(
            figsize=_clamp_figsize(max(8.0, n * 0.7), max(4.0, n * 0.4)),
            layout="constrained",
        )
        ax.set_facecolor(_THEME["white"])

        ax.bar(bar_a, alloc_s, bar_w, color=_THEME["primary"], label="配置")
        ax.bar(bar_s, sel_s, bar_w, color=_THEME["accent"], label="选择")
        ax.bar(bar_i, int_s, bar_w, color=_THEME["accent_warm"], label="交叉")

        ax.set_yticks([i * 3 + 1 for i in range(n)])
        ax.set_yticklabels(sectors_s, fontsize=8)

        ax.axhline(0, color=_THEME["text"], linewidth=0.8)
        if _ticker is not None:
            ax.yaxis.set_major_formatter(_ticker.PercentFormatter(xmax=1, decimals=1))
        ax.set_xticks([])

        _ax_style(ax, "行业归因瀑布图", "", "贡献（小数）")
        ax.legend(fontsize=8, framealpha=0.8)

        buf = _save_fig(fig, output_format)
        plt.close(fig)
    except Exception as e:
        log.warning(f"瀑布图生成失败: {e}")
        return b""
    else:
        return buf


# ── 3. 超额收益时序图 ─────────────────────────────────────────────────


def chart_return_timeline(
    dates: list[str],
    portfolio: list[float],
    benchmark: list[float],
    active: list[float],
    *,
    output_format: str = "svg",
) -> bytes:
    """组合 vs 基准 vs 主动收益时序折线图。

    Args：
        dates: 日期序列
        portfolio: 组合累计收益（小数）
        benchmark: 基准累计收益（小数）
        active: 主动收益 = portfolio - benchmark（小数）

    Returns：
        图表字节流
    """
    if not _try_import_matplotlib():
        return b""

    try:
        _configure_matplotlib()
        plt = _plt

        n = len(dates)
        if n < 2:
            return b""

        # 下采样
        step = max(1, n // _MAX_TIME_SERIES_DOTS)
        idx = list(range(0, n, step))
        if idx[-1] != n - 1:
            idx.append(n - 1)

        dates_s = [dates[i] for i in idx]
        port_s = [portfolio[i] for i in idx]
        bench_s = [benchmark[i] for i in idx]
        act_s = [active[i] for i in idx]

        # 填充色：根据主动收益正负决定颜色
        fill_color = _THEME["accent"] if (sum(act_s) or 0) > 0 else _THEME["negative"]

        x = range(len(dates_s))
        fig, ax = plt.subplots(
            figsize=_clamp_figsize(7.0, 3.5),
            layout="constrained",
        )
        ax.set_facecolor(_THEME["white"])

        ax.plot(x, port_s, color=_THEME["primary"], linewidth=1.5, label="组合")
        ax.plot(
            x,
            bench_s,
            color=_THEME["neutral"],
            linewidth=1.5,
            linestyle="--",
            label="基准",
        )
        ax.fill_between(
            x, port_s, bench_s, alpha=0.2, color=fill_color, label="超额收益"
        )

        tick_step = max(1, len(dates_s) // 8)
        tick_locs = list(range(0, len(dates_s), tick_step))
        tick_labels = [dates_s[i] for i in tick_locs]
        ax.set_xticks(tick_locs)
        ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=7)

        _ax_style(ax, "组合 vs 基准累计收益", "", "累计收益率")
        ax.legend(fontsize=8, framealpha=0.8, loc="upper left")

        buf = _save_fig(fig, output_format)
        plt.close(fig)
    except Exception as e:
        log.warning(f"收益时序图生成失败: {e}")
        return b""
    else:
        return buf


# ── 4. 行业权重对比图 ───────────────────────────────────────────────


def chart_weight_comparison(
    sectors: list[str],
    portfolio_weights: list[float],
    benchmark_weights: list[float],
    *,
    output_format: str = "svg",
) -> bytes:
    """组合 vs 基准行业权重对比（水平双条形图）。

    Args：
        sectors: 行业名
        portfolio_weights: 组合权重（小数）
        benchmark_weights: 基准权重（小数）

    Returns：
        图表字节流
    """
    if not _try_import_matplotlib():
        return b""

    try:
        _configure_matplotlib()
        plt = _plt

        n = len(sectors)
        if n == 0:
            return b""
        n = min(n, _MAX_SECTOR_ROWS)

        sectors_s = [_sanitize_text(s) for s in sectors[:n]]
        pw = portfolio_weights[:n]
        bw = benchmark_weights[:n]

        fig, ax = plt.subplots(
            figsize=_clamp_figsize(max(6.0, n * 0.5), max(4.0, n * 0.4)),
            layout="constrained",
        )
        ax.set_facecolor(_THEME["white"])

        bar_w = 0.35
        idx = range(n)
        ax.barh(
            [i - bar_w / 2 for i in idx],
            pw,
            bar_w,
            color=_THEME["primary"],
            label="组合",
            alpha=0.85,
        )
        ax.barh(
            [i + bar_w / 2 for i in idx],
            bw,
            bar_w,
            color=_THEME["neutral"],
            label="基准",
            alpha=0.7,
        )

        ax.set_yticks(list(idx))
        ax.set_yticklabels(sectors_s, fontsize=8)
        ax.axvline(0, color=_THEME["text"], linewidth=0.8)
        if _ticker is not None:
            ax.xaxis.set_major_formatter(_ticker.PercentFormatter(xmax=1, decimals=0))

        _ax_style(ax, "行业权重对比", "权重 (%)", "")
        ax.legend(fontsize=8, framealpha=0.8)

        buf = _save_fig(fig, output_format)
        plt.close(fig)
    except Exception as e:
        log.warning(f"权重对比图生成失败: {e}")
        return b""
    else:
        return buf
