// W3.7 前端集成：Brinson 业绩归因 UI + 数据源状态指示器
// 依赖：drawPie / drawLine / fmt / pctCls / esc / API (定义在 core.js)

let _brinsonCurrent = null;  // 当前归因数据缓存（用于重绘）

// ────────────────────────────────────────────────────────────
// Brinson 归因 API 客户端
// ────────────────────────────────────────────────────────────

async function fetchAttribution(runId) {
  try {
    return await API.get('/api/backtest/attribution?id=' + encodeURIComponent(runId));
  } catch (e) {
    console.warn('[attribution] API failed:', e.message);
    return { error: e.message };
  }
}

// ────────────────────────────────────────────────────────────
// 三因子饼图（Allocation / Selection / Interaction）
// ────────────────────────────────────────────────────────────

function drawBrinsonPie(canvas, allocation, selection, interaction) {
  if (!canvas) return;
  // 用核心 drawPie 但传入绝对值（饼图需要非负，但保留正负信息在图例）
  const items = [
    { label: '配置效应 Allocation', value: Math.abs(allocation) },
    { label: '选择效应 Selection',  value: Math.abs(selection) },
    { label: '交叉效应 Interaction', value: Math.abs(interaction) }
  ];
  drawPie(canvas, items);
  // 在饼图上方叠加正负标记
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  ctx.font = 'bold 13px sans-serif';
  ctx.fillStyle = allocation >= 0 ? '#2ebd6e' : '#e5534b';
  ctx.fillText(`A ${allocation >= 0 ? '+' : ''}${(allocation * 100).toFixed(2)}%`, W - 130, 12);
  ctx.fillStyle = selection >= 0 ? '#2ebd6e' : '#e5534b';
  ctx.fillText(`S ${selection >= 0 ? '+' : ''}${(selection * 100).toFixed(2)}%`, W - 130, 30);
  ctx.fillStyle = interaction >= 0 ? '#2ebd6e' : '#e5534b';
  ctx.fillText(`I ${interaction >= 0 ? '+' : ''}${(interaction * 100).toFixed(2)}%`, W - 130, 48);
}

// ────────────────────────────────────────────────────────────
// 每日三因子趋势线
// ────────────────────────────────────────────────────────────

function drawBrinsonTrend(canvas, perDay) {
  if (!canvas) return;
  const dataA = perDay.map(d => [d.date, d.allocation * 100]);
  const dataS = perDay.map(d => [d.date, d.selection * 100]);
  const dataI = perDay.map(d => [d.date, d.interaction * 100]);
  drawLine(canvas, [
    { data: dataA, color: '#4f7cff', label: 'Allocation' },
    { data: dataS, color: '#2ebd6e', label: 'Selection' },
    { data: dataI, color: '#e5a04b', label: 'Interaction' }
  ], { decimals: 2 });
}

// ────────────────────────────────────────────────────────────
// 行业汇总表
// ────────────────────────────────────────────────────────────

function renderSectorSummary(container, sectorSummary) {
  if (!container) return;
  const entries = Object.entries(sectorSummary || {});
  if (!entries.length) {
    window.VibeUtils.setHTML(container, '<tr><td colspan="6" class="hint">无行业数据</td></tr>');
    return;
  }
  // 按 total 绝对值排序
  entries.sort((a, b) => Math.abs(b[1].total) - Math.abs(a[1].total));
  const rows = entries.map(([sector, v]) => {
    const totalCls = v.total >= 0 ? 'up' : 'down';
    const totalStr = (v.total >= 0 ? '+' : '') + (v.total * 100).toFixed(2) + '%';
    return `<tr>
      <td>${esc(sector)}</td>
      <td class="${pctCls(v.allocation)}">${(v.allocation * 100).toFixed(2)}%</td>
      <td class="${pctCls(v.selection)}">${(v.selection * 100).toFixed(2)}%</td>
      <td class="${pctCls(v.interaction)}">${(v.interaction * 100).toFixed(2)}%</td>
      <td class="${totalCls}"><b>${totalStr}</b></td>
      <td>${(v.avg_weight * 100).toFixed(1)}%</td>
    </tr>`;
  }).join('');
  const header = `<tr>
    <th>行业</th><th>配置</th><th>选择</th><th>交叉</th><th>合计</th><th>平均权重</th>
  </tr>`;
  window.VibeUtils.setHTML(container, header + rows);
}

// ────────────────────────────────────────────────────────────
// 主渲染：BrinsonPanel
// ────────────────────────────────────────────────────────────

async function loadAttributionFor(runId) {
  const panel = $('#bt-attribution');
  if (!panel) return;
  panel.classList.remove('hidden');
  $('#att-loading').classList.remove('hidden');
  $('#att-content').classList.add('hidden');
  $('#att-error').classList.add('hidden');

  const data = await fetchAttribution(runId);
  _brinsonCurrent = data;
  $('#att-loading').classList.add('hidden');

  if (data.error || !data.attribution) {
    $('#att-error').textContent = '⚠️ 归因计算失败：' + (data.error || '未知错误');
    $('#att-error').classList.remove('hidden');
    return;
  }

  $('#att-content').classList.remove('hidden');
  const attr = data.attribution;
  const cum = attr.cumulative || {};

  // 顶部累计卡片
  const cards = [
    ['配置效应', fmt(cum.allocation * 100, 2) + '%', pctCls(cum.allocation)],
    ['选择效应', fmt(cum.selection * 100, 2) + '%',  pctCls(cum.selection)],
    ['交叉效应', fmt(cum.interaction * 100, 2) + '%', pctCls(cum.interaction)],
    ['总超额', fmt(cum.active * 100, 2) + '%', pctCls(cum.active)],
    ['年化 IR', fmt(attr.info_ratio, 3), attr.info_ratio > 1 ? 'up' : (attr.info_ratio < 0 ? 'down' : '')],
    ['跟踪误差', fmt(attr.tracking_error * 100, 2) + '%', '']
  ];
  window.VibeUtils.setHTML($('#att-cards'), cards.map(c =>
    `<div class="card"><div class="label">${c[0]}</div><div class="value ${c[2]}">${c[1]}</div></div>`
  ).join(''));

  // 三因子饼图（基于绝对值，但显示正负标记）
  drawBrinsonPie($('#att-pie'), cum.allocation || 0, cum.selection || 0, cum.interaction || 0);

  // 每日趋势线
  const perDay = attr.per_day || [];
  if (perDay.length > 0) {
    $('#att-trend-wrap').classList.remove('hidden');
    drawBrinsonTrend($('#att-trend'), perDay);
  } else {
    $('#att-trend-wrap').classList.add('hidden');
  }

  // 行业汇总表
  renderSectorSummary($('#att-sector'), attr.sector_summary || {});
}

// 暴露给回测结果加载
window.loadAttributionFor = loadAttributionFor;

// 自动绑定到回测结果渲染
// 修复：原实现只包装 loadRun（历史查看），新跑回测 runBacktest → renderBtResult
// 路径永远不加载归因。改为挂钩 renderBtResult 统一覆盖两条路径；
// backtest.js 内部以全局名调用 renderBtResult，补丁必然生效（事件引用捕获则不然）。
function hookAttribution() {
  if (window._attributionPatched) return;
  if (typeof window.renderBtResult !== 'function') return;
  window._attributionPatched = true;
  const origRender = window.renderBtResult;
  window.renderBtResult = function(r) {
    origRender.call(this, r);
    // 后端回测响应含 id（= run_id，BacktestService.run 返回 "id" 字段已核验）
    if (r && r.id) {
      loadAttributionFor(r.id);
    } else {
      // 无 id（旧记录等）→ 隐藏面板，避免残留上一次的归因数据
      const p = $('#bt-attribution');
      if (p) p.classList.add('hidden');
    }
  };
}

document.addEventListener('DOMContentLoaded', hookAttribution);
