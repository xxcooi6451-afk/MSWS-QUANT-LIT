(function () {
'use strict';
// 资金流向：宽基/指数 + 行业 ETF 净申赎 + 北上/南下（一年默认）
// NOT_REAL_INTENT — 研究投影

const esc = window.VibeUtils ? window.VibeUtils.esc : (s) => String(s == null ? '' : s);

const CF = {
  data: null,
  stockdb: null,
  tab: 'etf',
  inited: false,
  COLORS: { barPos: '#c44', barNeg: '#2a9d6e', line: '#4f7cff', zero: '#888' },
};

function initCapitalFlow() {
  setupCapitalFlowEvents();
  loadCapitalFlow();
  loadStockdbAudit();
}

function setupCapitalFlowEvents() {
  if (CF.inited) return;
  CF.inited = true;
  const win = document.getElementById('cf-window');
  if (win) win.addEventListener('change', () => loadCapitalFlow());
  const btn = document.getElementById('cf-refresh');
  if (btn) btn.addEventListener('click', () => refreshCapitalFlow(false));
  const bfBtn = document.getElementById('cf-backfill-year');
  if (bfBtn) bfBtn.addEventListener('click', () => refreshCapitalFlow(true));
  const syncBtn = document.getElementById('cf-stockdb-sync');
  if (syncBtn) syncBtn.addEventListener('click', () => syncStockdbYear());
  document.getElementById('cf-tabs')?.addEventListener('click', (e) => {
    const t = e.target.closest('.cf-tab');
    if (!t) return;
    CF.tab = t.dataset.tab || 'etf';
    document.querySelectorAll('.cf-tab').forEach((x) => x.classList.toggle('active', x === t));
    renderCapitalFlow();
  });
  document.getElementById('cf-table')?.addEventListener('click', (e) => {
    if (CF.tab !== 'stockdb') return;
    const tr = e.target.closest('tr[data-code]');
    if (!tr) return;
    const code = tr.getAttribute('data-code');
    if (code) loadStockdbAudit(code);
  });
}

async function loadCapitalFlow() {
  const win = (document.getElementById('cf-window')?.value || '1y').trim();
  const meta = document.getElementById('cf-meta');
  if (meta) meta.textContent = '加载中…';
  try {
    const d = await API.get('/api/capital_flow/summary?window=' + encodeURIComponent(win));
    CF.data = d;
    if (meta) {
      meta.textContent = (d.asof ? ('asof ' + d.asof) : '—')
        + (d.updated_at ? (' · ' + String(d.updated_at).replace('T', ' ').slice(0, 19)) : '');
    }
    renderCapitalFlow();
  } catch (e) {
    if (meta) meta.textContent = '加载失败';
    const gaps = document.getElementById('cf-gaps');
    if (gaps) gaps.textContent = String(e.message || e);
  }
}

async function loadStockdbAudit(code) {
  try {
    const q = code ? ('?code=' + encodeURIComponent(code)) : '';
    const d = await API.get('/api/capital_flow/stockdb_audit' + q);
    CF.stockdb = d;
    renderCfStockdbBanner(d);
    if (CF.tab === 'stockdb') renderCapitalFlow();
  } catch (e) {
    const el = document.getElementById('cf-stockdb-banner');
    if (el) el.textContent = 'StockDB 一年核对未加载：' + String(e.message || e);
  }
}

async function refreshCapitalFlow(backfillYear) {
  const meta = document.getElementById('cf-meta');
  const doBf = !!backfillYear;
  if (meta) {
    meta.textContent = doBf
      ? '回填一年份额中（沪市按日归档，可能需数分钟）…'
      : '刷新中（可能需数十秒）…';
  }
  try {
    const body = doBf ? { backfill_days: 400, fetch_nav: true } : {};
    const opts = doBf ? { timeoutMs: 920000 } : undefined;
    const r = await API.post('/api/capital_flow/refresh', body, opts);
    await loadCapitalFlow();
    await loadStockdbAudit();
    if (meta && doBf && r && r.backfill) {
      meta.textContent = '一年回填完成 · 沪市有效日 '
        + (r.backfill.sse_ok_n != null ? r.backfill.sse_ok_n : '—')
        + ' · 净申赎日 '
        + (r.backfill.net_creation_days != null ? r.backfill.net_creation_days : '—');
    }
  } catch (e) {
    if (meta) meta.textContent = doBf ? '一年回填失败' : '刷新失败';
    const gaps = document.getElementById('cf-gaps');
    if (gaps) gaps.textContent = String(e.message || e);
  }
}

async function syncStockdbYear() {
  const meta = document.getElementById('cf-meta');
  if (meta) meta.textContent = '同步 StockDB 一年日K中（可能需数分钟）…';
  try {
    const r = await API.post('/api/capital_flow/stockdb_sync', { days: 400 }, { timeoutMs: 920000 });
    await loadStockdbAudit();
    if (meta) {
      meta.textContent = r && r.ok
        ? ('StockDB 同步完成 · 收盘吻合 ' + ((r.audit && r.audit.avg_close_match_rate) != null ? r.audit.avg_close_match_rate : '—'))
        : 'StockDB 同步结束（请看核对区）';
    }
    CF.tab = 'stockdb';
    document.querySelectorAll('.cf-tab').forEach((x) => x.classList.toggle('active', x.dataset.tab === 'stockdb'));
    renderCapitalFlow();
  } catch (e) {
    if (meta) meta.textContent = 'StockDB 同步失败';
    const el = document.getElementById('cf-stockdb-banner');
    if (el) el.textContent = String(e.message || e);
  }
}

function renderCfStockdbBanner(d) {
  const el = document.getElementById('cf-stockdb-banner');
  if (!el) return;
  if (!d || !d.ok) {
    el.textContent = (d && d.hint) ? d.hint : '尚无 StockDB 一年落盘；可点「同步StockDB年K」';
    return;
  }
  el.textContent = 'StockDB一年核对：' + (d.start || '') + ' ~ ' + (d.end || '')
    + ' · ' + (d.n_codes || 0) + ' 只'
    + ' · 收盘吻合率 ' + (d.avg_close_match_rate != null ? d.avg_close_match_rate : '—')
    + ' · 量吻合率 ' + (d.avg_volume_match_rate != null ? d.avg_volume_match_rate : '—')
    + ' · 资金流空表 ' + (d.moneyflow_empty_n != null ? d.moneyflow_empty_n : '—')
    + (d.generated_at ? (' · ' + String(d.generated_at).replace('T', ' ').slice(0, 19)) : '');
}

function cfFmtYi(v) {
  if (v == null || v === '' || Number.isNaN(Number(v))) return '—';
  const n = Number(v);
  const sign = n > 0 ? '+' : '';
  return sign + n.toFixed(2) + ' 亿';
}

function cfCls(v) {
  if (v == null || Number.isNaN(Number(v))) return '';
  const n = Number(v);
  if (n > 0) return 'neg'; // A股习惯：流入偏红
  if (n < 0) return 'pos';
  return '';
}

function setCfIndustryVisible(show) {
  document.getElementById('cf-industry-block')?.classList.toggle('hidden', !show);
  document.getElementById('cf-industry-table-wrap')?.classList.toggle('hidden', !show);
}

function renderCapitalFlow() {
  const d = CF.data || {};
  renderCfKpi(d);
  renderCfGaps(d);
  renderCfStockdbBanner(CF.stockdb || (d && d.stockdb_audit) || null);
  const notes = CF.tab === 'notes';
  document.getElementById('cf-notes-panel')?.classList.toggle('hidden', !notes);
  document.getElementById('cf-table-panel')?.classList.toggle('hidden', notes);
  document.getElementById('cf-chart')?.classList.toggle('hidden', notes);
  document.getElementById('cf-chart-title')?.classList.toggle('hidden', notes);
  if (notes) {
    setCfIndustryVisible(false);
    document.getElementById('cf-chart-hint').textContent = '';
    return;
  }
  if (CF.tab === 'stockdb') {
    setCfIndustryVisible(false);
    const payload = cfStockdbPayload(CF.stockdb);
    document.getElementById('cf-chart-title').textContent = 'StockDB 收盘';
    document.getElementById('cf-table-title').textContent = payload.title;
    document.getElementById('cf-table').innerHTML = payload.tableHtml;
    document.getElementById('cf-chart-hint').textContent = payload.hint;
    drawCfChart(payload.points, { mode: 'price', title: ((CF.stockdb || {}).series || {}).code || '', canvasId: 'cf-chart' });
    return;
  }
  if (!CF.data) return;
  const payload = cfTabPayload(d, CF.tab);
  document.getElementById('cf-chart-title').textContent = payload.chartTitle || '宽基 / 指数';
  document.getElementById('cf-table-title').textContent = payload.title;
  document.getElementById('cf-table').innerHTML = payload.tableHtml;
  document.getElementById('cf-chart-hint').textContent = payload.hint;
  drawCfChart(payload.points, { mode: 'flow', canvasId: 'cf-chart' });

  const showIndustry = CF.tab === 'etf' || CF.tab === 'category';
  setCfIndustryVisible(showIndustry);
  if (showIndustry) {
    document.getElementById('cf-table-industry-title').textContent = payload.industryTitle || '行业 ETF 排行';
    document.getElementById('cf-table-industry').innerHTML = payload.industryTableHtml || '';
    document.getElementById('cf-chart-industry-hint').textContent = payload.industryHint || '';
    drawCfChart(payload.industryPoints || [], { mode: 'flow', canvasId: 'cf-chart-industry', emptyText: '暂无行业 ETF 净申赎序列（需份额日更；可点「刷新资金」）' });
  }
}

function cfStockdbPayload(audit) {
  const d = audit || {};
  if (!d.ok) {
    return {
      points: [],
      tableHtml: '<tbody><tr><td class="hint">' + esc(d.hint || d.error || '无 StockDB 核对数据') + '</td></tr></tbody>',
      title: 'StockDB × 在线一年核对',
      hint: '请先「同步StockDB年K」',
    };
  }
  const items = d.items || [];
  const tableHtml = '<thead><tr><th>代码</th><th>名称</th><th>类别</th><th>SDB条数</th><th>在线条数</th><th>收盘吻合</th><th>量吻合</th><th>资金流</th></tr></thead><tbody>'
    + items.map((r) => (
      '<tr data-code="' + esc(r.code) + '"><td>' + esc(r.code)
      + '</td><td>' + esc(r.name || '')
      + '</td><td>' + esc(r.category_name || '')
      + '</td><td>' + esc(String(r.stockdb_n != null ? r.stockdb_n : '—'))
      + '</td><td>' + esc(String(r.online_n != null ? r.online_n : '—'))
      + '</td><td>' + esc(String(r.close_match_rate != null ? r.close_match_rate : '—'))
      + '</td><td>' + esc(String(r.volume_match_rate != null ? r.volume_match_rate : '—'))
      + '</td><td>' + esc(String(r.moneyflow_n != null ? r.moneyflow_n : '—'))
      + '</td></tr>'
    )).join('')
    + '</tbody>';
  const pts = ((d.series || {}).points || []).map((p) => ({
    date: p.date,
    net_yi: p.close != null ? p.close : p.net_yi,
  }));
  return {
    points: pts,
    tableHtml,
    title: 'StockDB × 在线一年核对（' + (d.start || '') + ' ~ ' + (d.end || '') + '）',
    hint: '图：' + ((d.series && d.series.code) || '—') + ' StockDB 收盘（近1年）；表：全池核对。资金流空表属 StockDB 缺口。点击行可切换曲线代码。',
  };
}

function renderCfKpi(d) {
  const kpi = d.kpi || {};
  const boxes = [
    { label: '宽基净申赎·今日', v: (kpi.etf_creation || {}).today },
    { label: '宽基净申赎·近一年', v: (kpi.etf_creation || {})['1y'] },
    { label: '行业净申赎·今日', v: (kpi.etf_industry || {}).today },
    { label: '行业净申赎·近一年', v: (kpi.etf_industry || {})['1y'] },
    { label: '北上·今日', v: (kpi.north || {}).today },
    { label: '北上·近一年', v: (kpi.north || {})['1y'] },
    { label: '南下·今日', v: (kpi.south || {}).today },
    { label: '南下·近一年', v: (kpi.south || {})['1y'] },
  ];
  const el = document.getElementById('cf-kpi');
  if (!el) return;
  el.innerHTML = boxes.map((b) => (
    '<div class="cf-kpi-card">'
    + '<div class="hint">' + esc(b.label) + '</div>'
    + '<div class="cf-kpi-val ' + cfCls(b.v) + '">' + esc(cfFmtYi(b.v)) + '</div>'
    + '</div>'
  )).join('');
}

function cfEtfRankTable(rows) {
  const table = rows || [];
  if (!table.length) {
    return '<tbody><tr><td class="hint">暂无行业 ETF 落盘；点「刷新资金」拉取份额后重算</td></tr></tbody>';
  }
  return '<thead><tr><th>代码</th><th>名称</th><th>类别</th><th>今日净申赎</th><th>窗内累计</th><th>主力净流入(副)</th><th>份额</th></tr></thead><tbody>'
    + table.map((r) => (
      '<tr><td>' + esc(r.code)
      + '</td><td>' + esc(r.name || '')
      + '</td><td>' + esc(r.category_name || '')
      + '</td><td class="' + cfCls(r.net_creation_yi_today) + '">' + esc(cfFmtYi(r.net_creation_yi_today))
      + '</td><td class="' + cfCls(r.net_creation_yi_window) + '">' + esc(cfFmtYi(r.net_creation_yi_window))
      + '</td><td class="' + cfCls(r.main_force_yi) + '">' + esc(cfFmtYi(r.main_force_yi))
      + '</td><td>' + esc(r.shares != null ? Number(r.shares).toLocaleString() : '—')
      + '</td></tr>'
    )).join('')
    + '</tbody>';
}

function cfCategoryTable(rows) {
  return '<thead><tr><th>类别</th><th>类型</th><th>窗内净申赎</th></tr></thead><tbody>'
    + (rows || []).map((r) => (
      '<tr><td>' + esc(r.category_name || r.category_id)
      + '</td><td>' + esc(r.kind || '')
      + '</td><td class="' + cfCls(r.net_yi_window) + '">' + esc(cfFmtYi(r.net_yi_window))
      + '</td></tr>'
    )).join('')
    + '</tbody>';
}

function renderCfGaps(d) {
  const gaps = d.source_gap || [];
  const el = document.getElementById('cf-gaps');
  if (!el) return;
  if (!gaps.length) {
    el.textContent = '';
    return;
  }
  el.textContent = '数据缺口 source_gap（' + gaps.length + '）：' + gaps.slice(0, 8).join(' · ')
    + (gaps.length > 8 ? ' …' : '');
}

function cfTabPayload(d, tab) {
  const etf = d.etf || {};
  const hsgt = d.hsgt || {};
  if (tab === 'category') {
    const catsBroad = etf.by_category_broad || (etf.by_category || []).filter((r) => String(r.kind || '') !== 'industry');
    const catsInd = etf.by_category_industry || (etf.by_category || []).filter((r) => String(r.kind || '') === 'industry');
    return {
      chartTitle: '宽基 / 指数合计',
      points: etf.series_total || [],
      tableHtml: cfCategoryTable(catsBroad),
      title: '宽基 / 指数归集（窗内累计）',
      hint: '柱/线：宽基+指数合计日净申赎；表：各类窗内累计',
      industryPoints: etf.series_industry || [],
      industryTableHtml: cfCategoryTable(catsInd),
      industryTitle: '行业归集（窗内累计）',
      industryHint: '柱/线：行业 ETF 合计日净申赎；表：各行业窗内累计',
    };
  }
  if (tab === 'north') {
    const parts = hsgt.parts || {};
    const rows = [
      { name: '北上合计', series: hsgt.north || [] },
      { name: '沪股通', series: parts['沪股通'] || [] },
      { name: '深股通', series: parts['深股通'] || [] },
    ];
    return {
      chartTitle: '北上资金',
      points: hsgt.north || [],
      tableHtml: cfHsgtTable(rows),
      title: '北上资金（沪股通 + 深股通）',
      hint: (hsgt.note || '') + ' · 柱=日净额，线=累计',
    };
  }
  if (tab === 'south') {
    const parts = hsgt.parts || {};
    const rows = [
      { name: '南下合计', series: hsgt.south || [] },
      { name: '港股通沪', series: parts['港股通沪'] || [] },
      { name: '港股通深', series: parts['港股通深'] || [] },
    ];
    return {
      chartTitle: '南下资金',
      points: hsgt.south || [],
      tableHtml: cfHsgtTable(rows),
      title: '南下资金（港股通沪 + 港股通深）',
      hint: (hsgt.note || '') + ' · 柱=日净额，线=累计',
    };
  }
  // etf default：宽基图+表，其下行业图+表
  return {
    chartTitle: '宽基 / 指数',
    points: etf.series_total || [],
    tableHtml: cfEtfRankTable(etf.table || []),
    title: '宽基 / 指数 ETF 排行',
    hint: '柱=日净申赎合计，线=累计；表含副口径主力净流入',
    industryPoints: etf.series_industry || [],
    industryTableHtml: cfEtfRankTable(etf.table_industry || []),
    industryTitle: '行业 ETF 排行',
    industryHint: '柱=行业合计日净申赎，线=累计；尚无份额史时图为空',
  };
}

function cfHsgtTable(rows) {
  return '<thead><tr><th>通道</th><th>今日</th><th>窗内累计</th><th>有效日数</th></tr></thead><tbody>'
    + rows.map((r) => {
      const pts = r.series || [];
      const today = pts.length ? pts[pts.length - 1].net_yi : null;
      let cum = 0;
      let n = 0;
      pts.forEach((p) => {
        if (p.net_yi != null && !Number.isNaN(Number(p.net_yi))) {
          cum += Number(p.net_yi);
          n += 1;
        }
      });
      return '<tr><td>' + esc(r.name)
        + '</td><td class="' + cfCls(today) + '">' + esc(cfFmtYi(today))
        + '</td><td class="' + cfCls(n ? cum : null) + '">' + esc(n ? cfFmtYi(cum) : '—')
        + '</td><td>' + n + '</td></tr>';
    }).join('')
    + '</tbody>';
}

function drawCfChart(points, opts) {
  const canvasId = (opts && opts.canvasId) || 'cf-chart';
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  const mode = (opts && opts.mode) || 'flow';
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  // 先锁 CSS 尺寸，再设 backing store——否则改 canvas.height 会把布局撑成超高方块，曲线跑出可视区
  const cssH = 300;
  canvas.style.width = '100%';
  canvas.style.height = cssH + 'px';
  const parentW = canvas.parentElement ? canvas.parentElement.clientWidth : 0;
  const cssW = canvas.clientWidth || parentW || 800;
  canvas.width = Math.floor(cssW * dpr);
  canvas.height = Math.floor(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const muted = getComputedStyle(document.body).getPropertyValue('--muted') || '#888';
  const pts = (points || []).filter((p) => p && p.date);
  if (!pts.length) {
    ctx.fillStyle = muted;
    ctx.font = '14px sans-serif';
    ctx.fillText(
      (opts && opts.emptyText)
        || (mode === 'price'
          ? '暂无 StockDB 价格序列（请点「同步StockDB年K」）'
          : '暂无资金流序列（净申赎需至少两日份额；可先看「StockDB一年核对」）'),
      16,
      40,
    );
    return;
  }

  const vals = pts.map((p) => {
    const v = p.net_yi != null ? p.net_yi : p.close;
    return v == null ? null : Number(v);
  });
  const finiteVals = vals.filter((v) => v != null && !Number.isNaN(v));
  if (!finiteVals.length) {
    ctx.fillStyle = muted;
    ctx.font = '14px sans-serif';
    ctx.fillText('序列全为空值（source_gap）', 16, 40);
    return;
  }

  let seriesA = finiteVals;
  let seriesB = null;
  let ymin;
  let ymax;
  if (mode === 'price') {
    ymin = Math.min(...finiteVals);
    ymax = Math.max(...finiteVals);
    const padY = (ymax - ymin) * 0.08 || Math.abs(ymax) * 0.02 || 0.05;
    ymin -= padY;
    ymax += padY;
  } else {
    let cum = 0;
    const cums = vals.map((v) => {
      if (v == null || Number.isNaN(v)) return null;
      cum += v;
      return cum;
    });
    seriesB = cums;
    const finite = [...vals, ...cums].filter((v) => v != null && !Number.isNaN(v));
    ymin = Math.min(0, ...finite);
    ymax = Math.max(0, ...finite);
    if (ymin === ymax) {
      ymin -= 1;
      ymax += 1;
    }
  }

  const pad = { l: 52, r: 12, t: 20, b: 28 };
  const w = cssW - pad.l - pad.r;
  const h = cssH - pad.t - pad.b;
  const n = pts.length;
  const yScale = (v) => pad.t + h * (1 - (v - ymin) / (ymax - ymin || 1));
  const xScale = (i) => pad.l + (n <= 1 ? w / 2 : (i * w) / (n - 1));

  // 背景格线
  ctx.strokeStyle = 'rgba(127,127,127,0.25)';
  ctx.lineWidth = 1;
  for (let g = 0; g <= 4; g++) {
    const y = pad.t + (h * g) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + w, y);
    ctx.stroke();
  }

  if (mode === 'flow') {
    ctx.strokeStyle = CF.COLORS.zero;
    ctx.beginPath();
    ctx.moveTo(pad.l, yScale(0));
    ctx.lineTo(pad.l + w, yScale(0));
    ctx.stroke();
    const barW = Math.max(1, Math.min(8, (w / Math.max(n, 1)) * 0.6));
    vals.forEach((v, i) => {
      if (v == null || Number.isNaN(v)) return;
      const x = xScale(i);
      const y0 = yScale(0);
      const y1 = yScale(v);
      ctx.fillStyle = v >= 0 ? CF.COLORS.barPos : CF.COLORS.barNeg;
      ctx.fillRect(x - barW / 2, Math.min(y0, y1), barW, Math.abs(y1 - y0) || 1);
    });
    // 累计线
    ctx.strokeStyle = CF.COLORS.line;
    ctx.lineWidth = 2;
    ctx.beginPath();
    let started = false;
    (seriesB || []).forEach((v, i) => {
      if (v == null || Number.isNaN(v)) return;
      const x = xScale(i);
      const y = yScale(v);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else ctx.lineTo(x, y);
    });
    if (started) ctx.stroke();
  } else {
    // 价格：仅折线，按自身 min/max 缩放
    ctx.strokeStyle = CF.COLORS.line;
    ctx.lineWidth = 2;
    ctx.beginPath();
    let started = false;
    vals.forEach((v, i) => {
      if (v == null || Number.isNaN(v)) return;
      const x = xScale(i);
      const y = yScale(v);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else ctx.lineTo(x, y);
    });
    if (started) ctx.stroke();
    if (opts && opts.title) {
      ctx.fillStyle = muted;
      ctx.font = '12px sans-serif';
      ctx.fillText(String(opts.title) + ' 收盘', pad.l, 14);
    }
  }

  ctx.fillStyle = muted;
  ctx.font = '11px sans-serif';
  ctx.fillText(pts[0].date, pad.l, cssH - 8);
  ctx.fillText(pts[pts.length - 1].date, Math.max(pad.l, pad.l + w - 72), cssH - 8);
  ctx.fillText(ymax.toFixed(mode === 'price' ? 3 : 1), 4, pad.t + 10);
  ctx.fillText(ymin.toFixed(mode === 'price' ? 3 : 1), 4, pad.t + h);
}

window.initCapitalFlow = initCapitalFlow;
  // 页面已停留在本视图时（脚本晚载/修复后）立即初始化
  if (document.getElementById('view-capital_flow') && document.getElementById('view-capital_flow').classList.contains('active')) {
    initCapitalFlow();
  }

// 切入本页时若 canvas 宽为 0，下一帧重绘
document.addEventListener('view:change', (ev) => {
  if (!ev.detail || ev.detail.view !== 'capital_flow') return;
  requestAnimationFrame(() => {
    if (typeof renderCapitalFlow === 'function') renderCapitalFlow();
  });
});

})();
