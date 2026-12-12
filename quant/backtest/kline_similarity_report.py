"""quant/backtest/kline_similarity_report.py

K 线相似性 HTML 报告生成器。

提供纯函数 render_kline_similarity_html(
    analysis: KLineSimilarityAnalysis,
    output_path: Path,
    bars: list[dict] | None = None,
) -> Path，
生成单文件 HTML 报告。

结构：
  - 顶部摘要卡：aggregate mean/std/prob_positive
  - 热力图（嵌入 base64 PNG）
  - 叠加图（嵌入 base64 PNG）
  - 窗口明细表格：每窗口 top-3 匹配 date + similarity + forward_return

设计原则：
  - 不依赖 Jinja2 模板文件
  - 图表用 base64 嵌入（无网络依赖）
  - 复用 mfa_report / wf_report 的 HTML 风格
  - HTML 安全：所有变量经 html.escape 处理
"""
from __future__ import annotations

import base64
import html
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from quant.backtest.kline_similarity import KLineSimilarityAnalysis

# ── 颜色主题 ───────────────────────────────────────────────────────────────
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
}


# ── 工具 ───────────────────────────────────────────────────────────────────

def _esc(s: Any) -> str:
    """HTML 转义。"""
    if s is None:
        return ""
    return html.escape(str(s), quote=True)


def _fmt_pct(v: float | None) -> str:
    v = float(v) if v is not None else 0.0
    s = "+" if v >= 0 else ""
    return f"{s}{v * 100:.2f}%"


def _fmt_val(v: float | None, decimals: int = 4) -> str:
    return f"{float(v or 0.0):.{decimals}f}"


# ── base64 PNG 嵌入 ────────────────────────────────────────────────────────

def _img_to_base64(path: Path | None) -> str:
    """将 PNG 文件转为 base64 data URI。"""
    if path is None or not path.exists():
        return ""
    try:
        data = path.read_bytes()
    except Exception:
        return ""
    else:
        b64 = base64.b64encode(data).decode("ascii")
        return f"data:image/png;base64,{b64}"


# ── 摘要卡 ────────────────────────────────────────────────────────────────

def _aggregate_cards(analysis: KLineSimilarityAnalysis) -> str:
    """顶部 aggregate stats 摘要卡。"""
    s = analysis.aggregate_stats
    prob_cls = "up" if s.prob_positive >= 0.5 else "down"
    mean_cls = "up" if s.mean >= 0 else "down"
    return f"""
  <div class="summary-cards">
    <div class="card">
      <div class="card-label">样本数</div>
      <div class="card-value neutral">{s.n_samples}</div>
    </div>
    <div class="card">
      <div class="card-label">平均累计收益</div>
      <div class="card-value {mean_cls}">{_fmt_pct(s.mean)}</div>
    </div>
    <div class="card">
      <div class="card-label">收益标准差</div>
      <div class="card-value neutral">{_fmt_pct(s.std)}</div>
    </div>
    <div class="card">
      <div class="card-label">正收益概率</div>
      <div class="card-value {prob_cls}">{_fmt_pct(s.prob_positive)}</div>
    </div>
    <div class="card">
      <div class="card-label">收益中位数</div>
      <div class="card-value {mean_cls}">{_fmt_pct(s.median)}</div>
    </div>
    <div class="card">
      <div class="card-label">收益范围</div>
      <div class="card-value neutral">{_fmt_pct(s.min)} ~ {_fmt_pct(s.max)}</div>
    </div>
  </div>"""


# ── 热力图 + 叠加图 ──────────────────────────────────────────────────────────

def _charts_section(analysis: KLineSimilarityAnalysis, bars: list[dict[str, Any]] | None) -> str:
    """生成热力图和叠加图 HTML（base64 PNG 嵌入）。"""
    try:
        import base64 as _b64
        import tempfile

        from quant.backtest.kline_similarity import render_similarity_dashboard
        with tempfile.TemporaryDirectory() as tmpdir:
            viz_files = render_similarity_dashboard(
                analysis, Path(tmpdir), bars
            )
            hm_path = viz_files.get("similarity_heatmap.png")
            ov_path = viz_files.get("similarity_overlay.png")

            hm_b64 = ""
            if hm_path and hm_path.exists():
                data = hm_path.read_bytes()
                # 检测 PNG magic bytes
                if data[:4] == b'\x89PNG':
                    hm_b64 = "data:image/png;base64," + _b64.b64encode(data).decode("ascii")

            ov_b64 = ""
            if ov_path and ov_path.exists():
                data = ov_path.read_bytes()
                if data[:4] == b'\x89PNG':
                    ov_b64 = "data:image/png;base64," + _b64.b64encode(data).decode("ascii")
    except Exception:
        hm_b64 = ""
        ov_b64 = ""

    hm_html = ""
    if hm_b64:
        hm_html = (
            '<div class="chart-block">'
            '<h3 class="section-title">相似度热力图</h3>'
            '<div class="chart-wrap">'
            f'<img src="{hm_b64}" alt="Similarity Heatmap" style="max-width:100%" />'
            '</div>'
            '</div>'
        )

    ov_html = ""
    if ov_b64:
        ov_html = (
            '<div class="chart-block">'
            '<h3 class="section-title">候选片段叠加图</h3>'
            '<div class="chart-wrap">'
            f'<img src="{ov_b64}" alt="Overlay Chart" style="max-width:100%" />'
            '</div>'
            '</div>'
        )

    if not hm_html and not ov_html:
        return (
            '<div class="placeholder">'
            '<span class="ph-icon">📊</span>'
            '<p>图表生成失败（matplotlib 未安装或数据不足）</p>'
            '</div>'
        )

    return hm_html + ov_html


# ── 窗口明细表格 ────────────────────────────────────────────────────────────

def _window_table(analysis: KLineSimilarityAnalysis) -> str:
    """生成每窗口 top-3 匹配的明细表格。"""
    rows = []
    for res in analysis.results:
        for rank, match in enumerate(res.top_matches[:3], 1):
            rank_cls = "rank-top" if rank == 1 else ("rank-mid" if rank == 2 else "rank-low")
            sim_cls = "up" if match.similarity >= 0.5 else ("down" if match.similarity < 0.3 else "")
            ret_cls = "up" if match.forward_cumulative >= 0 else "down"
            rows.append(f"""<tr class="{rank_cls}">
  <td>{res.window_index}</td>
  <td>{_esc(res.window_label)}</td>
  <td>{rank}</td>
  <td>{_esc(match.start_date[:10])}</td>
  <td>{_esc(match.end_date[:10])}</td>
  <td class="{sim_cls}">{match.similarity:.4f}</td>
  <td class="{ret_cls}">{_fmt_pct(match.forward_cumulative)}</td>
  <td>{len(match.forward_returns)} 天</td>
</tr>""")

    if not rows:
        return '<p class="no-data">无窗口匹配数据</p>'

    return f"""
  <table>
    <thead>
      <tr>
        <th>窗口#</th>
        <th>窗口标签</th>
        <th>排名</th>
        <th>匹配起始</th>
        <th>匹配终止</th>
        <th>相似度</th>
        <th>累计收益</th>
        <th>持有期</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows)}
    </tbody>
  </table>"""


# ── 高频日期列表 ────────────────────────────────────────────────────────────

def _common_dates(analysis: KLineSimilarityAnalysis) -> str:
    """高频匹配日期。"""
    dates = analysis.most_common_match_dates
    if not dates:
        return ""
    tags = "".join(
        f'<span class="date-tag">{_esc(d[:10])}</span>'
        for d in dates[:10]
    )
    return f"""
  <div class="common-dates">
    <h3 class="section-title">高频匹配历史日期</h3>
    <div class="date-tags">{tags}</div>
  </div>"""


# ── 配置信息 ────────────────────────────────────────────────────────────────

def _config_info(analysis: KLineSimilarityAnalysis) -> str:
    """配置信息行。"""
    cfg = analysis.config
    items = [
        ("window", str(cfg.get("window", 20))),
        ("horizon", str(cfg.get("horizon", 10))),
        ("metric", _esc(cfg.get("metric", "dtw"))),
        ("top_k", str(cfg.get("top_k", 5))),
        ("normalize", _esc(cfg.get("normalize", "zscore"))),
        ("dtw_window", str(cfg.get("dtw_window", "None"))),
        ("min_gap", str(cfg.get("min_gap", 5))),
        ("分析窗口数", str(len(analysis.results))),
        ("总样本数", str(analysis.aggregate_stats.n_samples)),
    ]
    return "\n".join(
        f'<span class="meta-item"><strong>{_esc(k)}</strong>: {v}</span>'
        for k, v in items
    )


# ── CSS ────────────────────────────────────────────────────────────────────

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
.section-title{font-size:14px;font-weight:700;color:#2a3580;
  border-left:3px solid #2a3580;padding-left:10px;margin:16px 0 10px}
.summary-cards{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:16px}
.card{background:#f8f9ff;border:1px solid #dde3f0;border-radius:8px;
  padding:12px;text-align:center}
.card-label{font-size:11px;color:#6c7a8c;margin-bottom:4px}
.card-value{font-size:18px;font-weight:700}
.card-value.up{color:#1a9c5a}.card-value.down{color:#d94040}
.card-value.neutral{color:#1a1a2e}
.chart-block{margin-bottom:16px}
.chart-wrap{background:#fff;border:1px solid #eef0f8;border-radius:8px;
  padding:12px;text-align:center;overflow-x:auto;margin-top:8px}
/* Table */
.table-wrap{overflow-x:auto;border:1px solid #eef0f8;border-radius:8px}
table{width:100%;border-collapse:collapse;font-size:12px}
th{background:#f0f4ff;color:#555;font-weight:600;padding:9px 10px;
  text-align:center;border-bottom:2px solid #dde3f0;white-space:nowrap}
td{padding:8px 10px;text-align:center;border-bottom:1px solid #f0f4ff}
tr:last-child td{border-bottom:none}
tr:hover td{background:#fafbff}
.rank-top td{background:#f0fff4}
.rank-mid td{background:#fffbf0}
.rank-low td{background:#f8f9ff}
.up{color:#1a9c5a;font-weight:600}
.down{color:#d94040;font-weight:600}
.common-dates{margin-top:16px}
.date-tags{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.date-tag{background:#f0f4ff;border:1px solid #dde3f0;border-radius:20px;
  padding:4px 12px;font-size:12px;color:#2a3580}
.no-data{text-align:center;color:#6c7a8c;padding:20px}
.placeholder{text-align:center;padding:40px 20px;color:#6c7a8c}
.ph-icon{font-size:40px;display:block;margin-bottom:12px;opacity:.5}
.footer{text-align:center;color:#aaa;font-size:11px;padding:14px;
  border-top:1px solid #eee}
"""


# ── 主入口 ────────────────────────────────────────────────────────────────

def render_kline_similarity_html(
    analysis: KLineSimilarityAnalysis | None,
    output_path: Path,
    bars: list[dict[str, Any]] | None = None,
) -> Path:
    """生成 K 线相似性 HTML 报告，写入 output_path。

    Args:
        analysis: KLineSimilarityAnalysis 实例
        output_path: 输出 HTML 文件路径
        bars: 可选 K 线数据（用于叠加图渲染）

    Returns:
        output_path
    """
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    has_data = analysis is not None and analysis.results

    content = ""
    if has_data and analysis is not None:
        content = (
            _aggregate_cards(analysis) +
            _charts_section(analysis, bars) +
            f'<div class="section">'
            f'  <h2 class="section-title">窗口明细（Top-3 匹配）</h2>'
            f'  <div class="table-wrap">'
            f'    {_window_table(analysis)}'
            f'  </div>'
            f'</div>' +
            _common_dates(analysis)
        )
    else:
        content = (
            '<div class="placeholder">'
            '<span class="ph-icon">📊</span>'
            '<p>无 K 线相似性分析数据</p>'
            '<p class="ph-sub">请确认 walk_forward 已启用 similarity_search=True</p>'
            '</div>'
        )

    header_meta = ""
    if analysis is not None:
        header_meta = _config_info(analysis)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>K 线相似性分析报告</title>
<style>
{_CSS}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>K 线相似性分析报告</h1>
    <div class="meta-row">
      {header_meta}
    </div>
  </div>

  {content}

  <div class="footer">
    由 Vibe Trading 量化回测系统生成 · {ts}
  </div>
</div>
</body>
</html>"""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
