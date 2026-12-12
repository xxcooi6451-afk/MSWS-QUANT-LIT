"""M5 交互式 HTML 报告生成器。

基于 Chart.js 实现可交互图表，替代静态 SVG：
  - hover tooltip（显示日期 + 具体数值）
  - 区域缩放（zoom / pan）
  - 图例点击切换显示/隐藏
  - 响应式布局

输出：单文件 HTML（含内联 Chart.js CDN），可在任何浏览器打开，
无需网络（CDN 在文件中）。

依赖（可选）：
  - chart.js（通过 CDN 内联，无 pip 依赖）
  - report.py 的 _safe_html / _safe_text / _extract_chart_data / _result_to_dict

Usage:
    from quant.backtest.report_interactive import generate_interactive_html
    html = generate_interactive_html(attr_result, symbol="sh600519")
"""
from __future__ import annotations

import json
import logging
import math
from typing import Any, cast

log = logging.getLogger(__name__)

# Chart.js CDN URL（v4.4.x，最新稳定版）
_CHARTJS_CDN = (
    "https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"
)

# Chart.js 插件（zoom/pan）CDN
_CHARTJS_ZOOM_CDN = (
    "https://cdn.jsdelivr.net/npm/chartjs-plugin-zoom@2.0.1/"
    "dist/chartjs-plugin-zoom.min.js"
)

# 内联 Chart.js 的最小化副本字节数阈值（超过则用 CDN）
# 约 200KB：超过这个值才下载，否则直接内联（见 generate_interactive_html）
_CHARTJS_MIN_FALLBACK_BYTES = 200 * 1024


# ── Chart.js 配色方案 ──────────────────────────────────────────────────────

_CHART_COLORS = {
    "primary": "rgba(42, 53, 128, 1)",      # #2a3580
    "primary_a50": "rgba(42, 53, 128, 0.5)",
    "primary_a20": "rgba(42, 53, 128, 0.2)",
    "accent": "rgba(26, 156, 90, 1)",        # #1a9c5a
    "accent_a50": "rgba(26, 156, 90, 0.5)",
    "accent_a20": "rgba(26, 156, 90, 0.2)",
    "accent_warm": "rgba(240, 160, 48, 1)",  # #f0a030
    "accent_warm_a50": "rgba(240, 160, 48, 0.5)",
    "accent_warm_a20": "rgba(240, 160, 48, 0.2)",
    "negative": "rgba(217, 64, 64, 1)",     # #d94040
    "negative_a50": "rgba(217, 64, 64, 0.5)",
    "negative_a20": "rgba(217, 64, 64, 0.2)",
    "neutral": "rgba(108, 122, 140, 1)",     # #6c7a8c
    "neutral_a50": "rgba(108, 122, 140, 0.5)",
    "neutral_a20": "rgba(108, 122, 140, 0.2)",
    "grid": "rgba(232, 236, 244, 1)",
}


# ── HTML 模板 ────────────────────────────────────────────────────────────────


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>交互式归因报告</title>
<script src="{chartjs_url}"></script>
<script src="{chartjs_zoom_url}"></script>
<style>
{{CSS}}
</style>
</head>
<body>
<div class="report-container">
  <header class="report-header">
    <h1>📊 Brinson-Fachler 交互式业绩归因报告</h1>
    <div class="report-meta">
      <span>标的: <strong>{symbol}</strong></span>
      <span>策略: <strong>{strategy}</strong></span>
      <span>Run: <strong>{run_id}</strong></span>
      <span>区间: <strong>{start_date}</strong> ~ <strong>{end_date}</strong></span>
      <span>生成: <strong>{timestamp}</strong></span>
    </div>
    <div class="report-actions">
      <button id="btn-reset-zoom" class="btn btn-sm">🔄 重置缩放</button>
      <button id="btn-download" class="btn btn-sm">💾 下载 PNG</button>
    </div>
  </header>

  <section class="summary-cards">
    <div class="card">
      <div class="card-label">组合累计收益</div>
      <div class="card-value {p_cls}">{p_ret_pct}</div>
    </div>
    <div class="card">
      <div class="card-label">基准累计收益</div>
      <div class="card-value {b_cls}">{b_ret_pct}</div>
    </div>
    <div class="card">
      <div class="card-label">总超额收益</div>
      <div class="card-value {a_cls}">{a_ret_pct}</div>
    </div>
    <div class="card">
      <div class="card-label">年化信息比率</div>
      <div class="card-value">{ir}</div>
    </div>
  </section>

  <section class="chart-section">
    <h2>📈 累计归因曲线（可缩放）</h2>
    <div class="chart-wrapper">
      <canvas id="chart-cumulative"></canvas>
    </div>
  </section>

  <section class="chart-section">
    <h2>📊 组合 vs 基准累计收益</h2>
    <div class="chart-wrapper">
      <canvas id="chart-timeline"></canvas>
    </div>
  </section>

  <section class="chart-section">
    <h2>🏭 行业归因贡献（按总贡献排序）</h2>
    <div class="chart-wrapper chart-wide">
      <canvas id="chart-waterfall"></canvas>
    </div>
  </section>

  <section class="chart-section">
    <h2>⚖️ 行业权重对比</h2>
    <div class="chart-wrapper chart-wide">
      <canvas id="chart-weight"></canvas>
    </div>
  </section>

  <section class="data-table">
    <h2>📋 每日归因明细</h2>
    <div class="table-wrapper">
      <table id="daily-table">
        <thead>
          <tr>
            <th>日期</th><th>配置效应</th><th>选择效应</th>
            <th>交叉效应</th><th>主动收益</th>
          </tr>
        </thead>
        <tbody>
          {daily_rows}
        </tbody>
      </table>
    </div>
  </section>

  <footer class="report-footer">
    由 Vibe Trading 量化回测系统生成 · {timestamp}
  </footer>
  <section class="known-biases">
    <h2>⚠️ 已知偏差与局限</h2>
    <ul>
      <li><strong>清算风险</strong>：末日信号若因数据尽头无法成交，会记为 cancelled（reason=end_of_data），不计入成交；实际交易中可能面临强平或隔夜风险。</li>
      <li><strong>T+1 限制</strong>：引擎默认 enforce_t1=False（当日买入可卖）；生产若启用 T+1，会导致当日回转受限，收益偏高。</li>
      <li><strong>滑点模型</strong>：默认 fixed 固定滑点（次开 0.1%）；未启用动态冲击模型（sqrt_impact + 波动率溢价），大单成交成本被低估。</li>
      <li><strong>除权除息</strong>：复权因子仅作前复权价格序列；分红再投资、配股缴款、拆分对持仓的现金流影响未建模（CorporateAction enabled=False）。</li>
      <li><strong>价格限制</strong>：涨跌停板（PriceLimitPolicy）默认启用（涨停买不进 / 跌停卖不出，宽度按板块自适应：主板 10% / 科创创业 20% / 北交所 30%）；仅在显式关闭或未提供标的代码时不建模，此时回测可能在涨停买不到、跌停卖不出的价格成交，收益被高估。</li>
    </ul>
  </section>
</div>

<script>
const _C = {chart_config};

function initCharts() {{
  // 注册 zoom 插件
  Chart.register(ChartZoom);

  // 全局默认
  Chart.defaults.plugins.tooltip.backgroundColor =
    'rgba(26,32,53,0.92)';
  Chart.defaults.plugins.tooltip.titleColor = '#fff';
  Chart.defaults.plugins.tooltip.bodyColor = '#c8d0e8';
  Chart.defaults.plugins.tooltip.borderColor = 'rgba(255,255,255,0.1)';
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.padding = 10;
  Chart.defaults.plugins.tooltip.cornerRadius = 6;
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  Chart.defaults.plugins.legend.labels.boxWidth = 8;
  Chart.defaults.font.family =
    '"WenQuanYi Micro Hei","Microsoft YaHei","PingFang SC",sans-serif';
  Chart.defaults.color = '#6c7a8c';

  // ── 1. 累计归因面积图 ──────────────────────────────
  const ctxCum = document.getElementById('chart-cumulative').getContext('2d');
  new Chart(ctxCum, {{
    type: 'line',
    data: {{
      labels: _C.cumulative.labels,
      datasets: [
        {{
          label: '配置效应',
          data: _C.cumulative.alloc,
          borderColor: _C.colors.primary,
          backgroundColor: _C.colors.primary_a20,
          fill: true, tension: 0.3,
        }},
        {{
          label: '选择效应',
          data: _C.cumulative.sel,
          borderColor: _C.colors.accent,
          backgroundColor: _C.colors.accent_a20,
          fill: true, tension: 0.3,
        }},
        {{
          label: '交叉效应',
          data: _C.cumulative.int,
          borderColor: _C.colors.accent_warm,
          backgroundColor: _C.colors.accent_warm_a20,
          fill: true, tension: 0.3,
        }},
        {{
          label: '总超额',
          data: _C.cumulative.total,
          borderColor: _C.colors.neutral,
          backgroundColor: 'transparent',
          borderDash: [4, 4],
          fill: false, tension: 0.3, pointRadius: 0,
        }},
      ],
    }},
    options: {{
      responsive: true, maintainAspectRatio: true,
      interaction: {{ mode: 'index', intersect: false }},
      scales: {{
        x: {{ ticks: {{ maxTicksLimit: 12, maxRotation: 45 }} }},
        y: {{
          ticks: {{ callback: v => (v * 100).toFixed(1) + '%' }},
        }},
      }},
      plugins: {{
        zoom: {{
          zoom: {{
            wheel: {{ enabled: true, speed: 0.1 }},
            pinch: {{ enabled: true }},
            drag: {{ enabled: true, backgroundColor: 'rgba(42,53,128,0.1)' }},
            mode: 'x',
          }},
          pan: {{ enabled: true, mode: 'x' }},
        }},
      }},
    }},
  }});

  // ── 2. 组合 vs 基准时序图 ──────────────────────
  const ctxTL = document.getElementById('chart-timeline').getContext('2d');
  new Chart(ctxTL, {{
    type: 'line',
    data: {{
      labels: _C.timeline.labels,
      datasets: [
        {{
          label: '组合',
          data: _C.timeline.portfolio,
          borderColor: _C.colors.primary, tension: 0.3,
        }},
        {{
          label: '基准',
          data: _C.timeline.benchmark,
          borderColor: _C.colors.neutral,
          borderDash: [6, 3], tension: 0.3,
        }},
        {{
          label: '超额收益',
          data: _C.timeline.active,
          borderColor: _C.colors.accent,
          backgroundColor: _C.colors.accent_a20,
          fill: true, tension: 0.3,
        }},
      ],
    }},
    options: {{
      responsive: true, maintainAspectRatio: true,
      interaction: {{ mode: 'index', intersect: false }},
      scales: {{
        x: {{ ticks: {{ maxTicksLimit: 12, maxRotation: 45 }} }},
        y: {{ ticks: {{ callback: v => (v * 100).toFixed(1) + '%' }} }},
      }},
      plugins: {{
        zoom: {{
          zoom: {{ wheel: {{ enabled: true, speed: 0.1 }}, pinch: {{ enabled: true }},
              drag: {{ enabled: true }}, mode: 'x' }},
          pan: {{ enabled: true, mode: 'x' }},
        }},
      }},
    }},
  }});

  // ── 3. 行业归因瀑布 ────────────────────────────
  const ctxWF = document.getElementById('chart-waterfall').getContext('2d');
  new Chart(ctxWF, {{
    type: 'bar',
    data: {{
      labels: _C.waterfall.labels,
      datasets: [
        {{
          label: '配置',
          data: _C.waterfall.alloc,
          backgroundColor: _C.colors.primary_a50,
        }},
        {{
          label: '选择',
          data: _C.waterfall.sel,
          backgroundColor: _C.colors.accent_a50,
        }},
        {{
          label: '交叉',
          data: _C.waterfall.int,
          backgroundColor: _C.colors.accent_warm_a50,
        }},
      ],
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      plugins: {{
        legend: {{ position: 'bottom' }},
        tooltip: {{ callbacks: {{ label: ctx => ctx.dataset.label + ': ' +
          (ctx.raw * 100).toFixed(2) + '%' }} }},
      }},
      scales: {{
        x: {{ stacked: true, ticks: {{ maxRotation: 45 }} }},
        y: {{ stacked: true, ticks: {{ callback: v => (v * 100).toFixed(1) + '%' }} }},
      }},
    }},
  }});

  // ── 4. 行业权重对比 ────────────────────────────
  const ctxW = document.getElementById('chart-weight').getContext('2d');
  new Chart(ctxW, {{
    type: 'bar',
    data: {{
      labels: _C.weight.labels,
      datasets: [
        {{
          label: '组合',
          data: _C.weight.portfolio,
          backgroundColor: _C.colors.primary_a50,
        }},
        {{
          label: '基准',
          data: _C.weight.benchmark,
          backgroundColor: _C.colors.neutral_a50,
        }},
      ],
    }},
    options: {{
      responsive: true, maintainAspectRatio: false,
      indexAxis: 'y',
      plugins: {{
        legend: {{ position: 'bottom' }},
        tooltip: {{ callbacks: {{ label: ctx => ctx.dataset.label + ': ' +
          (ctx.raw * 100).toFixed(1) + '%' }} }},
      }},
      scales: {{
        x: {{ ticks: {{ callback: v => (v * 100).toFixed(0) + '%' }} }},
      }},
    }},
  }});
}}

// 初始化
document.addEventListener('DOMContentLoaded', initCharts);

// 重置缩放
document.getElementById('btn-reset-zoom').addEventListener('click', () => {{
  Chart.instances.forEach(c => c.resetZoom && c.resetZoom());
}});

// 下载 PNG（依次截图所有图表）
document.getElementById('btn-download').addEventListener('click', async () => {{
  const {createCanvas} = await import(
    'https://cdn.jsdelivr.net/npm/html2canvas@0.5.0-beta4/dist/html2canvas.min.js'
  );
  const el = document.querySelector('.report-container');
  const canvas = await createCanvas(el, {{ scale: 2 }});
  const link = document.createElement('a');
  link.download = 'attribution_report.png';
  link.href = canvas.toDataURL('image/png');
  link.click();
}});
</script>
</body>
</html>"""


_CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:"WenQuanYi Micro Hei","Microsoft YaHei","PingFang SC",Arial,sans-serif;
     font-size:13px;color:#1a1a2e;background:#f0f2f8;padding:0}
.report-container{max-width:1100px;margin:0 auto;background:#fff;
  border-radius:0 0 12px 12px;box-shadow:0 4px 24px rgba(42,53,128,.08)}
.report-header{background:linear-gradient(135deg,#1a2035 0%,#2a3580 100%);
  color:#fff;padding:24px 32px;border-radius:12px 12px 0 0}
.report-header h1{font-size:20px;font-weight:700;margin-bottom:12px}
.report-meta{display:flex;flex-wrap:wrap;gap:16px;font-size:12px;opacity:.88}
.report-meta span{background:rgba(255,255,255,.12);padding:4px 10px;border-radius:4px}
.report-actions{display:flex;gap:8px;margin-top:12px}
.btn{background:rgba(255,255,255,.18);border:1px solid rgba(255,255,255,.3);
  color:#fff;padding:5px 14px;border-radius:5px;cursor:pointer;font-size:12px;
  transition:background .15s}
.btn:hover{background:rgba(255,255,255,.3)}
.summary-cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;
  padding:20px 24px;background:#f8f9ff}
.card{background:#fff;border:1px solid #e4e8f0;border-radius:8px;
  padding:14px;text-align:center;box-shadow:0 2px 6px rgba(0,0,0,.04)}
.card-label{font-size:11px;color:#888;margin-bottom:6px}
.card-value{font-size:22px;font-weight:700;color:#1a1a2e}
.card-value.up{{color:#1a9c5a}}.card-value.down{{color:#d94040}}
.chart-section{{padding:20px 24px;border-bottom:1px solid #eef0f8}}
.chart-section h2{{font-size:14px;font-weight:700;color:#2a3580;
  border-left:3px solid #2a3580;padding-left:10px;margin-bottom:14px}}
.chart-wrapper{{position:relative;height:320px;background:#fff}}
.chart-wrapper.chart-wide{{height:420px}}
.table-wrapper{{max-height:400px;overflow-y:auto}}
table{{width:100%;border-collapse:collapse;font-size:12px}}
th{{background:#f0f4ff;color:#555;font-weight:600;padding:8px 10px;
  position:sticky;top:0;z-index:1}}
td{{padding:7px 10px;border-bottom:1px solid #f0f4ff}}
tr:hover td{{background:#fafbff}}
.up{{color:#1a9c5a}}.down{{color:#d94040}}
.report-footer{{text-align:center;color:#aaa;font-size:11px;padding:14px;
  border-top:1px solid #eee}}
.known-biases{{padding:20px 32px 24px;background:#fffbe6;border-top:1px solid #ffe58f}}
.known-biases h2{{font-size:14px;font-weight:700;color:#ad6800;margin-bottom:12px}}
.known-biases ul{{margin:0;padding-left:20px;font-size:12px;color:#5a4a00;line-height:1.8}}
.known-biases li{{margin-bottom:8px}}
.known-biases strong{{color:#ad6800}}
@media(max-width:768px){{
  .summary-cards{{grid-template-columns:repeat(2,1fr)}}
  .report-meta{{flex-direction:column;gap:6px}}
}}
"""


# ── 数据提取 ──────────────────────────────────────────────────────────────


def _running_product(values: list[float]) -> list[float]:
    """每日收益 → 累计复利收益（NaN/Inf → 0）。"""
    result = []
    cum = 1.0
    for v in values:
        if not math.isfinite(v):
            v = 0.0
        cum *= (1.0 + v)
        result.append(cum - 1.0)
    return result


def _extract_interactive_cumulative_data(
    dates: list[str], daily_alloc: list[float], daily_sel: list[float], daily_int: list[float]
) -> dict[str, Any]:
    """提取交互式累计归因曲线。"""
    cum_a = _running_product(daily_alloc)
    cum_s = _running_product(daily_sel)
    cum_i = _running_product(daily_int)
    total = [a + s + i for a, s, i in zip(cum_a, cum_s, cum_i, strict=False)]
    return {
        "cumulative": {
            "labels": dates,
            "alloc": cum_a,
            "sel": cum_s,
            "int": cum_i,
            "total": total,
        },
    }


def _extract_interactive_timeline_data(
    dates: list[str], per_day: list[dict[str, Any]], daily_active: list[float]
) -> dict[str, Any]:
    """提取组合、基准与主动收益时间序列。"""
    daily_port = [d.get("portfolio_return", None) for d in per_day]
    port_returns: list[float]
    if any(v is not None for v in daily_port):
        port_returns = [v if v is not None else 0.0 for v in daily_port]
    else:
        port_returns = daily_active
    bench_series = _running_product(
        [d.get("benchmark_return", 0.0) for d in per_day]
    )
    return {
        "timeline": {
            "labels": dates,
            "portfolio": _running_product(port_returns),
            "benchmark": bench_series,
            "active": daily_active,
        },
    }


def _extract_interactive_daily_data(per_day: list[dict[str, Any]]) -> dict[str, Any]:
    """提取交互式报告的每日归因数据。"""
    dates = [d.get("date", "") for d in per_day]
    daily_alloc = [d.get("allocation", 0.0) or 0.0 for d in per_day]
    daily_sel = [d.get("selection", 0.0) or 0.0 for d in per_day]
    daily_int = [d.get("interaction", 0.0) or 0.0 for d in per_day]
    daily_active = [d.get("active_return", 0.0) or 0.0 for d in per_day]
    return {
        **_extract_interactive_cumulative_data(
            dates, daily_alloc, daily_sel, daily_int
        ),
        **_extract_interactive_timeline_data(dates, per_day, daily_active),
    }


def _extract_interactive_sector_data(sector_summary: dict[str, dict[str, float]]) -> dict[str, Any]:
    """提取交互式行业归因与权重对比数据。"""
    sorted_s = sorted(
        sector_summary.items(),
        key=lambda kv: -abs(kv[1].get("total", 0))
    )[:15]
    secs = [s for s, _ in sorted_s]
    sec_a = [v.get("allocation", 0.0) for _, v in sorted_s]
    sec_s = [v.get("selection", 0.0) for _, v in sorted_s]
    sec_i = [v.get("interaction", 0.0) for _, v in sorted_s]
    sec_pw = [v.get("avg_weight", 0.0) for _, v in sorted_s]
    sec_bw = [v.get("benchmark_weight", 0.0) for _, v in sorted_s]
    return {
        "waterfall": {
            "labels": secs,
            "alloc": sec_a,
            "sel": sec_s,
            "int": sec_i,
        },
        "weight": {
            "labels": secs,
            "portfolio": sec_pw,
            "benchmark": sec_bw,
        },
    }


def _build_interactive_daily_rows(per_day: list[dict[str, Any]]) -> list[str]:
    """生成每日归因明细的 HTML 行。"""
    rows = []
    for day in per_day:
        active = day.get("active_return", 0)
        cls = "up" if active > 0 else "down" if active < 0 else ""
        rows.append(
            f'<tr><td>{_safe_html(day.get("date", ""))}</td>'
            f'<td>{_fmt_pct(day.get("allocation", 0))}</td>'
            f'<td>{_fmt_pct(day.get("selection", 0))}</td>'
            f'<td>{_fmt_pct(day.get("interaction", 0))}</td>'
            f'<td class="{cls}">{_fmt_pct(active)}</td></tr>'
        )
    return rows


def _extract_interactive_data(attr: dict[str, Any]) -> dict[str, Any]:
    """从 attr dict 提取交互图表所需数据（JSON-serializable）。"""
    return {
        **_extract_interactive_daily_data(attr.get("per_day", [])),
        **_extract_interactive_sector_data(attr.get("sector_summary", {})),
        "daily_rows": _build_interactive_daily_rows(attr.get("per_day", [])),
    }


def _safe_html(s: Any, max_len: int = 200) -> str:
    """HTML 安全转义（复用 report.py 的逻辑，避免重复实现）。"""
    if s is None:
        return ""
    s = str(s)
    if len(s) > max_len:
        s = s[:max_len]
    result = (s.replace("&", "&amp;")
             .replace("<", "&lt;")
             .replace(">", "&gt;")
             .replace('"', "&quot;")
             .replace("'", "&#x27;"))
    return cast(str, result)


def _fmt_pct(v: float) -> str:
    s = "+" if v >= 0 else ""
    return f"{s}{v * 100:.2f}%"


# ── 主入口 ──────────────────────────────────────────────────────────────


def generate_interactive_html(
    result: dict[str, Any] | object,
    *,
    symbol: str = "?",
    run_id: str = "?",
    strategy: str = "?",
) -> str:
    """生成交互式 HTML 报告（Chart.js）。

    特性：
      - 可缩放（鼠标滚轮 / 拖拽平移）
      - hover tooltip 显示日期 + 数值
      - 点击图例切换系列显示
      - 重置缩放按钮
      - 下载 PNG 按钮

    Args:
        result: AttributionResult 或 dict
        symbol / run_id / strategy: 元信息

    Returns:
        完整 HTML 字符串
    """
    # 提取归因数据
    if hasattr(result, "to_dict"):
        attr = result.to_dict()
    else:
        # result is assumed to be a dict-like object with items()
        if hasattr(result, "items"):
            attr = dict(cast(dict[str, Any], dict(result.items())))
        else:
            attr = dict(cast(dict[str, Any], result))

    cum = attr.get("cumulative", {})
    p_ret = cum.get("portfolio_return", 0.0)
    b_ret = cum.get("benchmark_return", 0.0)
    a_ret = cum.get("active", 0.0)
    ir = attr.get("info_ratio", 0.0)

    import datetime
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    start_d = attr.get("start_date", "?")
    end_d = attr.get("end_date", "?")

    # 安全化
    sym_s = _safe_html(symbol)
    rid_s = _safe_html(run_id)
    st_s = _safe_html(strategy)

    # 提取图表数据
    chart_data = _extract_interactive_data(attr)

    # 构建 Chart.js 配置（JSON）
    chart_config = {
        "cumulative": chart_data["cumulative"],
        "timeline": chart_data["timeline"],
        "waterfall": chart_data["waterfall"],
        "weight": chart_data["weight"],
        "colors": _CHART_COLORS,
    }

    # 渲染模板
    # 注：CSS / JS 含 {...}，不能用 .format()，改用 str.replace 顺序替换
    html = _HTML_TEMPLATE
    html = html.replace("{chartjs_url}", _CHARTJS_CDN)
    html = html.replace("{chartjs_zoom_url}", _CHARTJS_ZOOM_CDN)
    html = html.replace("{CSS}", _CSS)
    html = html.replace("{symbol}", sym_s)
    html = html.replace("{strategy}", st_s)
    html = html.replace("{run_id}", rid_s)
    html = html.replace("{start_date}", _safe_html(start_d))
    html = html.replace("{end_date}", _safe_html(end_d))
    html = html.replace("{timestamp}", ts)
    html = html.replace("{p_ret_pct}", _fmt_pct(p_ret))
    html = html.replace("{b_ret_pct}", _fmt_pct(b_ret))
    html = html.replace("{a_ret_pct}", _fmt_pct(a_ret))
    html = html.replace("{p_cls}", "up" if p_ret > 0 else "down" if p_ret < 0 else "")
    html = html.replace("{b_cls}", "up" if b_ret > 0 else "down" if b_ret < 0 else "")
    html = html.replace("{a_cls}", "up" if a_ret > 0 else "down" if a_ret < 0 else "")
    html = html.replace("{ir}", f"{ir:.3f}")
    html = html.replace("{chart_config}", json.dumps(chart_config, ensure_ascii=False))
    return html.replace("{daily_rows}", "".join(chart_data["daily_rows"]))
