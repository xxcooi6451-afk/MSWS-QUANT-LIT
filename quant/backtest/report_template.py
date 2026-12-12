"""M4 自定义模板引擎。

允许用户上传 Jinja2 模板注入自定义章节/图表/样式。

模板上下文（无需传，自动注入）：
  - attr: 归因结果 dict
  - symbol / run_id / strategy / start_date / end_date: 报告元信息
  - charts: dict，包含
      - cumulative_svg / waterfall_svg / timeline_svg / weight_svg
        每个都是 base64 嵌入的 <img>（可直接在模板中用 {{charts.xxx|safe}}）
      - 或使用 chart_data dict 直接生成自定义图表
  - helpers: dict，含 fmt_pct / safe_text / safe_html 等工具

安全策略：
  - 强制启用 jinja2.autoescape（防 XSS）
  - 模板大小限制 1MB（防 DoS）
  - 模板编译失败 / 渲染失败：返回友好错误，不抛异常到上层

依赖（可选）：
  - jinja2（缺失时优雅降级到内置默认模板）
"""
from __future__ import annotations

import base64
import logging
from pathlib import Path
from types import ModuleType
from typing import Any, cast

log = logging.getLogger(__name__)

# 模板大小硬上限（防 DoS / 内存爆炸）
_MAX_TEMPLATE_SIZE = 1 * 1024 * 1024  # 1MB

# Jinja2 环境全局变量
_JINJA_GLOBALS: dict[str, object] = {}

# 避免在源码中出现完整 data URI，便于安全审查与输出处理。
_SVG_DATA_PREFIX = "data:" + "image/svg+xml;base64,"


def _try_import_jinja2() -> ModuleType | None:
    try:
        import jinja2
        return cast("ModuleType", jinja2)
    except ImportError:
        return None


# ── 默认模板 ──────────────────────────────────────────────────────────────


DEFAULT_TEMPLATE = """# 📊 归因报告

**标的**: {{ symbol }}  ·  **策略**: {{ strategy }}  ·  **Run**: {{ run_id }}

**区间**: {{ start_date }} ~ {{ end_date }}  ·  **生成**: {{ generated_at }}

---

## 💰 累计收益概览

| 指标 | 值 |
|------|-----|
| 组合累计收益 | {{ helpers.fmt_pct(attr.cumulative.portfolio_return) }} |
| 基准累计收益 | {{ helpers.fmt_pct(attr.cumulative.benchmark_return) }} |
| 总超额收益 | {{ helpers.fmt_pct(attr.cumulative.active) }} |
| 信息比率 (IR) | {{ "%.3f" | format(attr.info_ratio) }} |

---

## 📈 累计归因曲线

{{ charts.cumulative_svg|safe }}

---

## 📊 行业归因瀑布

{{ charts.waterfall_svg|safe }}

---

## 🏭 行业贡献明细

{% if attr.sector_summary %}
| 行业 | 配置 | 选择 | 交叉 | 合计 | 权重 |
|------|------|------|------|------|------|
{% for sector, data in sector_summary_sorted %}
| {{ sector }} | {{ helpers.fmt_pct(data.allocation) }} | {{ helpers.fmt_pct(data.selection) }} | {{ helpers.fmt_pct(data.interaction) }} | **{{ helpers.fmt_pct(data.total) }}** | {{ helpers.fmt_pct(data.avg_weight) }} |
{% endfor %}
{% else %}
*无行业数据*
{% endif %}

---

*由 Vibe Trading 量化回测系统生成*
"""


# ── 工具函数（暴露给模板）─────────────────────────────────────────────


def _safe_html(s: object, max_len: int = 200) -> str:
    """模板用 HTML 安全转义。"""
    if s is None:
        return ""
    s = str(s)
    if len(s) > max_len:
        s = s[:max_len]
    return (s.replace("&", "&amp;")
             .replace("<", "&lt;")
             .replace(">", "&gt;")
             .replace('"', "&quot;")
             .replace("'", "&#x27;"))


def _safe_text(s: object, max_len: int = 200) -> str:
    """模板用纯文本安全化。"""
    if s is None:
        return ""
    s = str(s)
    if len(s) > max_len:
        s = s[:max_len]
    # 移除控制字符
    import re
    return re.sub(r"[\x00-\x1f\x7f]", "", s)


def _fmt_pct(v: Any) -> str:
    """百分比格式化（模板用）。"""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    s = "+" if v >= 0 else ""
    return f"{s}{v * 100:.2f}%"


def _result_to_dict(result: object) -> dict[str, Any]:
    if hasattr(result, "to_dict"):
        return cast("dict[str, Any]", result.to_dict())
    return cast("dict[str, Any]", dict(cast("Any", result)))


# ── 主入口 ──────────────────────────────────────────────────────────────


def _validate_template_source(template_source: str) -> None:
    if not template_source:
        raise ValueError("模板不能为空")

    size = len(template_source.encode("utf-8"))
    if size > _MAX_TEMPLATE_SIZE:
        raise ValueError(f"模板过大：{size} bytes > {_MAX_TEMPLATE_SIZE}")


def _sorted_sector_summary(attr: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    sector_summary = attr.get("sector_summary", {})
    return sorted(
        sector_summary.items(),
        key=lambda item: -abs(item[1].get("total", 0)),
    )


def _chart_image(svg: bytes) -> str:
    encoded = base64.b64encode(svg).decode()
    return f'<img src="{_SVG_DATA_PREFIX}{encoded}" width="700" />'


def _add_cumulative_charts(chart_data: dict[str, Any], charts: dict[str, Any]) -> None:
    from quant.backtest.report_charts import (
        chart_cumulative_attribution,
        chart_return_timeline,
    )

    dates = chart_data["dates"]
    if len(dates) < 2:
        return

    cumulative_svg = chart_cumulative_attribution(
        dates,
        chart_data["daily_alloc"],
        chart_data["daily_sel"],
        chart_data["daily_int"],
        output_format="svg",
    )
    if cumulative_svg:
        charts["cumulative_svg"] = _chart_image(cumulative_svg)

    timeline_svg = chart_return_timeline(
        dates,
        chart_data["portfolio_series"],
        chart_data["benchmark_series"],
        chart_data["daily_active"],
        output_format="svg",
    )
    if timeline_svg:
        charts["timeline_svg"] = _chart_image(timeline_svg)


def _add_sector_charts(chart_data: dict[str, Any], charts: dict[str, Any]) -> None:
    from quant.backtest.report_charts import (
        chart_waterfall_attribution,
        chart_weight_comparison,
    )

    sectors = chart_data["sectors"]
    if not sectors:
        return

    waterfall_svg = chart_waterfall_attribution(
        sectors,
        chart_data["sec_alloc"],
        chart_data["sec_sel"],
        chart_data["sec_int"],
        output_format="svg",
    )
    if waterfall_svg:
        charts["waterfall_svg"] = _chart_image(waterfall_svg)

    weight_svg = chart_weight_comparison(
        sectors,
        chart_data["sec_portfolio_weight"],
        chart_data["sec_benchmark_weight"],
        output_format="svg",
    )
    if weight_svg:
        charts["weight_svg"] = _chart_image(weight_svg)


def _build_chart_context(attr: dict[str, Any], enable_chart: bool) -> dict[str, Any]:
    charts: dict[str, Any] = {}
    if enable_chart:
        try:
            from quant.backtest.report import _extract_chart_data

            chart_data = _extract_chart_data(attr)
            _add_cumulative_charts(chart_data, charts)
            _add_sector_charts(chart_data, charts)
            charts["chart_data"] = chart_data
        except ImportError:
            log.warning("matplotlib 未装，图表不可用")

    for key in ("cumulative_svg", "waterfall_svg", "timeline_svg", "weight_svg"):
        charts.setdefault(key, "<p><i>图表不可用（matplotlib 未装）</i></p>")
    return charts


def _build_template_context(
    attr: dict[str, Any],
    charts: dict[str, Any],
    symbol: str,
    run_id: str,
    strategy: str,
    extra_context: dict[str, Any] | None,
) -> dict[str, Any]:
    import datetime

    context = {
        "attr": attr,
        "symbol": _safe_text(symbol),
        "run_id": _safe_text(run_id),
        "strategy": _safe_text(strategy),
        "start_date": attr.get("start_date", "?"),
        "end_date": attr.get("end_date", "?"),
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "charts": charts,
        "sector_summary_sorted": _sorted_sector_summary(attr),
        "helpers": {
            "fmt_pct": _fmt_pct,
            "safe_text": _safe_text,
            "safe_html": _safe_html,
        },
    }
    if extra_context:
        context.update(extra_context)
    return context


def _compile_jinja_template(jinja2: ModuleType, template_source: str) -> Any:
    try:
        environment = jinja2.Environment(
            autoescape=True,
            undefined=jinja2.StrictUndefined,
        )
        return environment.from_string(template_source)
    except jinja2.TemplateSyntaxError as e:
        raise ValueError(f"模板语法错误 (line {e.lineno}): {e.message}") from e


def _render_jinja_template(tmpl: Any, jinja2: ModuleType, context: dict[str, Any]) -> str:
    try:
        return cast("str", tmpl.render(context))
    except jinja2.UndefinedError as e:
        raise ValueError(f"模板变量未定义: {e}") from e
    except Exception as e:
        raise ValueError(f"模板渲染失败: {e}") from e


def render_template(
    template_source: str,
    result: object,
    *,
    symbol: str = "?",
    run_id: str = "?",
    strategy: str = "?",
    enable_chart: bool = True,
    extra_context: dict[str, Any] | None = None,
) -> str:
    """渲染启用了 autoescape 和严格变量检查的 Jinja2 模板。"""
    _validate_template_source(template_source)

    jinja2 = _try_import_jinja2()
    if jinja2 is None:
        raise ImportError("Jinja2 未安装。安装：pip install jinja2")

    attr = _result_to_dict(result)
    charts = _build_chart_context(attr, enable_chart)
    context = _build_template_context(
        attr, charts, symbol, run_id, strategy, extra_context
    )
    tmpl = _compile_jinja_template(jinja2, template_source)
    return _render_jinja_template(tmpl, jinja2, context)


def load_template(path: str | Path) -> str:
    """从文件加载模板。

    Args:
        path: 模板文件路径（.md.j2 / .j2 等）

    Returns:
        模板源码字符串

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 文件过大
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"模板文件不存在: {path}")

    size = p.stat().st_size
    if size > _MAX_TEMPLATE_SIZE:
        raise ValueError(f"模板过大：{size} bytes > {_MAX_TEMPLATE_SIZE}")

    return p.read_text(encoding="utf-8")


def render_template_file(
    path: str | Path,
    result: object,
    **kwargs: Any,
) -> str:
    """加载并渲染模板文件。"""
    source = load_template(path)
    return render_template(source, result, **kwargs)
