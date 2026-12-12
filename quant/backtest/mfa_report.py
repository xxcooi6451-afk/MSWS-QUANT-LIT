"""W6 多因子归因 HTML 报告。

输出独立的 HTML 文件（无外部依赖，可直接在浏览器打开）：
  - 顶部摘要卡片（累计 alpha / Top3 因子 / 覆盖率）
  - 因子贡献表格（累计贡献 / 占比 / 解读）
  - 累计曲线 SVG（inline）
  - 可读解读文本

使用 SVG 内嵌（走 report_charts.py 的 chart_cumulative_attribution 路径），
字体回退：WenQuanYi / Microsoft YaHei / sans-serif。
"""

from __future__ import annotations

import base64
import html
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from quant.backtest.multi_factor_model import (
        MultiFactorAttributionResult,
        RegressionResult,
    )

log = logging.getLogger(__name__)

try:
    from quant.backtest.report_charts import (
        _configure_matplotlib,
        _plt,
        chart_cumulative_attribution,
    )

    _MPL_OK = _plt is not None
except ImportError:
    _MPL_OK = False


def _generate_cumulative_svg(result: MultiFactorAttributionResult) -> bytes:
    """生成累计曲线 SVG（inline 用）。"""
    if not _MPL_OK:
        return b""

    try:
        _configure_matplotlib()
        factor_names = list(result.factor_names)
        k = len(factor_names)
        series = result.cumulative_factor_series
        if len(series) < 2 or k == 0:
            return b""

        dates = [f"D{i + 1}" for i in range(len(series))]
        alloc = [row[0] * 100 if row else 0.0 for row in series]
        sel = [row[1] * 100 if len(row) > 1 else 0.0 for row in series]
        inter = [sum(row[2:]) * 100 for row in series]

        return chart_cumulative_attribution(dates, alloc, sel, inter, output_format="svg")
    except Exception as exc:
        log.warning("[mfa-html] SVG 生成失败: %s", exc)
        return b""


def _build_interpretation(result: MultiFactorAttributionResult) -> str:
    """基于 alpha 正负 + Top 因子生成可读解读。"""
    alpha = result.cumulative_alpha
    active = result.cumulative_total_active
    contribs = result.cumulative_factor_contrib
    total_factor = sum(contribs.values())
    lines: list[str] = []

    if abs(alpha) < 1e-9:
        lines.append("组合在本期未表现出显著 alpha，整体超额收益由系统性子因子驱动。")
    elif alpha > 0:
        pct = alpha / abs(active) * 100 if abs(active) > 1e-12 else 0.0
        lines.append(
            f"组合产生了正向 alpha（+{alpha * 100:.2f}%，占总超额 {pct:.1f}%）"
            f"，表明选股/择时能力为组合贡献了额外收益。"
        )
    else:
        pct = abs(alpha) / abs(active) * 100 if abs(active) > 1e-12 else 0.0
        lines.append(
            f"组合存在负向 alpha（{alpha * 100:.2f}%，占总超额 {pct:.1f}%）"
            f"，选股能力拖累整体表现。"
        )

    sorted_contribs = sorted(
        contribs.items(), key=lambda item: abs(item[1]), reverse=True
    )
    if sorted_contribs:
        parts = []
        for fname, contribution in sorted_contribs[:3]:
            sign = "正向贡献" if contribution > 0 else "负向拖累"
            parts.append(f"{fname}（{contribution * 100:+.2f}%，{sign}）")
        lines.append("主要驱动因子：" + "；".join(parts) + "。")

    if abs(active) > 1e-12:
        coverage = abs(total_factor) / abs(active)
    else:
        coverage = 1.0 if abs(total_factor) < 1e-12 else 0.0

    if coverage >= 0.95:
        lines.append(
            f"因子覆盖率高达 {coverage * 100:.1f}%，超额收益几乎全部由因子暴露解释。"
        )
    elif coverage >= 0.7:
        lines.append(
            f"因子覆盖率为 {coverage * 100:.1f}%，约 {(1 - coverage) * 100:.1f}%"
            f"的超额收益来自选股 alpha。"
        )
    else:
        lines.append(
            f"因子覆盖率仅 {coverage * 100:.1f}%，组合的超额收益主要由选股 alpha 贡献。"
        )

    return "\n".join(lines)


def _factor_label(name: str) -> str:
    """标准化因子中文标签。"""
    labels = {
        "market": "市场因子",
        "mkt_excess": "市场超额因子",
        "size": "规模因子",
        "smb": "SMB（规模）",
        "value": "价值因子",
        "hml": "HML（价值）",
        "momentum": "动量因子",
        "mom": "动量因子",
        "quality": "质量因子",
        "rmw": "盈利能力因子",
        "cma": "投资风格因子",
        "rf": "无风险利率",
    }
    safe_name = re.sub(r"\s+on\w+\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+)", "", name)
    return labels.get(safe_name.lower(), safe_name)


def _interpret_factor(fname: str, contrib: float, alpha: float) -> str:
    """单因子解读。"""
    if abs(contrib) < 1e-9:
        return "该因子无显著贡献"

    direction = "正向" if contrib > 0 else "负向"
    label = _factor_label(fname)
    if (
        fname.lower() in ("market", "mkt_excess")
        or fname.lower() in ("size", "smb")
        or fname.lower() in ("value", "hml")
        or fname.lower() in ("momentum", "mom")
        or fname.lower() in ("quality", "rmw")
        or fname.lower() == "cma"
    ):
        pass
    else:
        pass

    if contrib > 0:
        return f"组合从{label}获得{direction}贡献，组合在该因子上的暴露带来额外收益。"
    return f"组合受{label}{direction}拖累，该因子暴露对组合造成收益损失。"


@dataclass(frozen=True, slots=True)
class _MfaSummaryMetrics:
    """HTML 摘要区需要的派生指标。"""

    alpha: float
    active: float
    coverage: float
    total_abs: float
    top_contrib: float
    top_label: str
    sorted_contribs: tuple[tuple[str, float], ...]


def _mfa_summary_metrics(result: MultiFactorAttributionResult) -> _MfaSummaryMetrics:
    """从归因结果派生摘要指标，避免模板函数重复计算。"""
    contribs = result.cumulative_factor_contrib
    active = result.cumulative_total_active
    total_factor = sum(contribs.values())
    total_abs = sum(abs(value) for value in contribs.values())

    if abs(active) > 1e-12:
        coverage = abs(total_factor) / abs(active)
    else:
        coverage = 1.0 if abs(total_factor) < 1e-12 else 0.0

    sorted_contribs = tuple(
        sorted(contribs.items(), key=lambda item: abs(item[1]), reverse=True)
    )
    top = sorted_contribs[0] if sorted_contribs else None

    return _MfaSummaryMetrics(
        alpha=result.cumulative_alpha,
        active=active,
        coverage=coverage,
        total_abs=total_abs,
        top_contrib=top[1] * 100 if top is not None else 0.0,
        top_label=_factor_label(top[0]) if top is not None else "N/A",
        sorted_contribs=sorted_contribs,
    )


def _mfa_regression_info(regression: RegressionResult | None) -> str:
    """生成回归统计 HTML；无回归结果时返回空片段。"""
    if regression is None:
        return ""

    return f"""
    <div class="reg-info">
        <div class="reg-item">
            <span class="reg-label">R²</span>
            <span class="reg-val">{regression.r_squared:.4f}</span>
        </div>
        <div class="reg-item">
            <span class="reg-label">Adj R²</span>
            <span class="reg-val">{regression.adj_r_squared:.4f}</span>
        </div>
        <div class="reg-item">
            <span class="reg-label">α t-stat</span>
            <span class="reg-val">{regression.alpha_t:.3f}</span>
        </div>
    </div>
    """


def _mfa_factor_row(
    factor_name: str,
    contribution: float,
    total_abs: float,
    alpha: float,
) -> str:
    """生成一行因子贡献 HTML。"""
    sign_class = "pos" if contribution >= 0 else "neg"
    sign_symbol = "+" if contribution >= 0 else ""
    percentage = abs(contribution) / total_abs * 100 if total_abs > 0 else 0
    label = html.escape(_factor_label(factor_name), quote=True)
    interpretation = html.escape(
        _interpret_factor(factor_name, contribution, alpha), quote=True
    )

    return f"""
    <tr>
        <td class="factor-name">{label}</td>
        <td class="factor-val {sign_class}">{sign_symbol}{contribution * 100:.4f}%</td>
        <td class="factor-pct">{percentage:.1f}%</td>
        <td class="factor-interp">{interpretation}</td>
    </tr>
    """


def _mfa_factor_rows(metrics: _MfaSummaryMetrics) -> str:
    """生成因子贡献表格主体。"""
    return "".join(
        _mfa_factor_row(name, contribution, metrics.total_abs, metrics.alpha)
        for name, contribution in metrics.sorted_contribs
    )


def _mfa_svg_html(svg_bytes: bytes) -> str:
    """生成内嵌 SVG 图片或不可用提示。"""
    if not svg_bytes:
        return '<p style="color:#6c7a8c;">SVG 不可用</p>'

    svg_b64 = base64.b64encode(svg_bytes).decode("ascii")
    return f'<img src="[image omitted]{svg_b64}" alt="累计因子贡献曲线">'


def _mfa_interpretation_html(result: MultiFactorAttributionResult) -> str:
    """生成归因解读段落。"""
    lines = _build_interpretation(result).splitlines()
    return "".join(
        f"<p>{html.escape(line, quote=True)}</p>" for line in lines if line.strip()
    )


_MFA_STYLES = """
  :root {
    --primary: #2a3580;
    --secondary: #4a58a0;
    --accent: #1a9c5a;
    --accent-warm: #f0a030;
    --negative: #d94040;
    --bg: #f8f9fa;
    --text: #1a1a2e;
    --grid: #e8ecf4;
    --white: #ffffff;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "WenQuanYi Micro Hei", "Microsoft YaHei", "PingFang SC", sans-serif;
    background: var(--bg);
    color: var(--text);
    font-size: 14px;
    line-height: 1.6;
  }
  .container { max-width: 1100px; margin: 0 auto; padding: 24px 16px; }
  h1 {
    font-size: 20px; font-weight: 700; color: var(--primary);
    margin-bottom: 20px;
    border-bottom: 2px solid var(--primary);
    padding-bottom: 8px;
  }
  .meta {
    font-size: 12px; color: #6c7a8c; margin-top: -16px; margin-bottom: 16px;
  }
  .cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 12px;
    margin-bottom: 24px;
  }
  .card {
    background: var(--white);
    border-radius: 8px;
    padding: 16px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    border-left: 4px solid var(--primary);
  }
  .card.alpha { border-left-color: var(--alpha-color); }
  .card-label { font-size: 12px; color: #6c7a8c; margin-bottom: 4px; }
  .card-value {
    font-size: 22px; font-weight: 700;
    color: var(--alpha-color);
  }
  .card-value.neutral { color: var(--text); }
  .card-sub { font-size: 11px; color: #6c7a8c; margin-top: 2px; }
  .reg-info {
    display: flex; gap: 12px; flex-wrap: wrap;
    margin-top: 8px;
  }
  .reg-item {
    background: var(--bg); border-radius: 4px; padding: 4px 8px;
    font-size: 11px;
  }
  .reg-label { color: #6c7a8c; margin-right: 4px; }
  .reg-val { font-weight: 600; color: var(--text); }
  .section {
    background: var(--white); border-radius: 8px; padding: 20px;
    margin-bottom: 16px; box-shadow: 0 1px 4px rgba(0,0,0,0.08);
  }
  .section-title {
    font-size: 15px; font-weight: 600; color: var(--primary);
    margin-bottom: 14px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th {
    text-align: left; padding: 8px 10px;
    background: var(--primary); color: white;
    font-weight: 500;
  }
  td { padding: 8px 10px; border-bottom: 1px solid var(--grid); }
  tr:last-child td { border-bottom: none; }
  .pos { color: var(--accent); font-weight: 600; }
  .neg { color: var(--negative); font-weight: 600; }
  .factor-name { font-weight: 500; }
  .factor-interp { color: #6c7a8c; font-size: 12px; max-width: 300px; }
  .svg-container { text-align: center; margin: 16px 0; }
  .svg-container img {
    max-width: 100%; border: 1px solid var(--grid); border-radius: 4px;
  }
  .interpretation {
    background: var(--white);
    border-radius: 8px; padding: 20px; margin-bottom: 16px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08);
    border-left: 4px solid var(--secondary);
    line-height: 1.8;
  }
  .interpretation-title {
    font-size: 14px; font-weight: 600;
    color: var(--primary); margin-bottom: 10px;
  }
  .interpretation p { margin-bottom: 6px; }
  footer {
    text-align: center; color: #6c7a8c; font-size: 11px;
    margin-top: 24px; padding-top: 12px; border-top: 1px solid var(--grid);
  }
"""


def _mfa_html_head(title: str) -> str:
    """生成 HTML head。"""
    escaped_title = html.escape(title, quote=True)
    return f"""<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{escaped_title}</title>
<style>{_MFA_STYLES}</style>
</head>"""


def _mfa_meta_section(result: MultiFactorAttributionResult) -> str:
    """生成报告元信息。"""
    start_date = html.escape(result.start_date, quote=True)
    end_date = html.escape(result.end_date, quote=True)
    return f"""<div class="meta">
    区间：{start_date} → {end_date} &nbsp;|&nbsp;
    交易日数：{result.n_days} &nbsp;|&nbsp;
    因子数：{len(result.factor_names)}
</div>"""


def _mfa_cards_section(metrics: _MfaSummaryMetrics) -> str:
    """生成摘要卡片区。"""
    alpha_sign = "+" if metrics.alpha >= 0 else ""
    active_sign = "+" if metrics.active >= 0 else ""
    alpha_color = "var(--accent)" if metrics.alpha >= 0 else "var(--negative)"
    top_label = html.escape(metrics.top_label, quote=True)

    return f"""<div class="cards" style="--alpha-color: {alpha_color};">
    <div class="card alpha">
      <div class="card-label">累计 Alpha</div>
      <div class="card-value">{alpha_sign}{metrics.alpha * 100:.4f}%</div>
      <div class="card-sub">选股超额收益</div>
    </div>
    <div class="card">
      <div class="card-label">Top 因子贡献</div>
      <div class="card-value neutral">{metrics.top_contrib:+.4f}%</div>
      <div class="card-sub">{top_label}</div>
    </div>
    <div class="card">
      <div class="card-label">因子覆盖率</div>
      <div class="card-value neutral">{metrics.coverage * 100:.2f}%</div>
      <div class="card-sub">|Σ因子| / |超额|</div>
    </div>
    <div class="card">
      <div class="card-label">总超额收益</div>
      <div class="card-value neutral">{active_sign}{metrics.active * 100:.4f}%</div>
      <div class="card-sub">组合 − 基准</div>
    </div>
</div>"""


def _mfa_factor_section(factor_rows: str) -> str:
    """生成因子归因表格。"""
    return f"""<div class="section">
    <div class="section-title">因子累计贡献明细</div>
    <table>
      <thead>
        <tr>
          <th>因子</th>
          <th>累计贡献</th>
          <th>占比</th>
          <th>解读</th>
        </tr>
      </thead>
      <tbody>
        {factor_rows}
      </tbody>
    </table>
</div>"""


def _mfa_svg_section(svg_html: str) -> str:
    """生成累计曲线区。"""
    return f"""<div class="section">
    <div class="section-title">累计因子贡献曲线</div>
    <div class="svg-container">{svg_html}</div>
</div>"""


def _mfa_interpretation_section(result: MultiFactorAttributionResult) -> str:
    """生成解读区。"""
    return f"""<div class="interpretation">
    <div class="interpretation-title">归因解读</div>
    {_mfa_interpretation_html(result)}
</div>"""


def _mfa_footer(
    result: MultiFactorAttributionResult,
    factor_data_source: str | None,
) -> str:
    """生成页脚。"""
    start_date = html.escape(result.start_date, quote=True)
    end_date = html.escape(result.end_date, quote=True)
    source = html.escape(factor_data_source or "unknown", quote=True)
    return f"""<footer>
    由 MultiFactorAttributionPipeline 自动生成 &nbsp;|&nbsp;
    {start_date} ~ {end_date}
    <br>因子数据来源：{source}
</footer>"""


def _mfa_html_body(
    result: MultiFactorAttributionResult,
    metrics: _MfaSummaryMetrics,
    title: str,
    svg_html: str,
    factor_data_source: str | None,
) -> str:
    """组装 HTML body。"""
    return f"""<body>
<div class="container">
  <h1>{html.escape(title, quote=True)}</h1>
  {_mfa_meta_section(result)}
  {_mfa_cards_section(metrics)}
  {_mfa_regression_info(result.regression)}
  {_mfa_factor_section(_mfa_factor_rows(metrics))}
  {_mfa_svg_section(svg_html)}
  {_mfa_interpretation_section(result)}
  {_mfa_footer(result, factor_data_source)}
</div>
</body>"""


def _build_html(
    result: MultiFactorAttributionResult,
    svg_bytes: bytes,
    title: str,
    factor_data_source: str | None = None,
) -> str:
    """构建完整 HTML 页面。"""
    metrics = _mfa_summary_metrics(result)
    return f"""<!DOCTYPE html>
<html lang="zh">
{_mfa_html_head(title)}
{_mfa_html_body(result, metrics, title, _mfa_svg_html(svg_bytes), factor_data_source)}
</html>"""


def render_mfa_html(
    result: MultiFactorAttributionResult,
    output_path: Path,
    *,
    title: str = "因子归因报告",
    factor_data_source: str | None = None,
) -> Path:
    """渲染多因子归因 HTML 报告。

    Args:
        result: MultiFactorAttributionResult
        output_path: 输出 HTML 文件路径（不含 .html 后缀则自动追加）
        title: 报告标题
        factor_data_source: 因子数据来源说明

    Returns:
        输出 HTML 文件的 Path
    """
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".html":
        output_path = output_path.with_suffix(".html")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    svg_bytes = _generate_cumulative_svg(result)
    page_html = _build_html(result, svg_bytes, title, factor_data_source)
    output_path.write_text(page_html, encoding="utf-8")
    log.info("[mfa-html] 写入 %s（%d bytes）", output_path, len(page_html))
    return output_path
