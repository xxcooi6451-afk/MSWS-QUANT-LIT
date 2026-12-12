// ============================================================
// 主力资金雷达 V2.0 — 前端模块
// 指标说明：MRS = (主力净流入 − 散户净流入) / 成交额 × 100
//          是二次衍生指标，不代表主力真实交易意图
// ============================================================

const RAD = {
  // 状态
  boardList: [],        // 当日全量板块列表
  discoverList: [],
  tradeDate: '',
  selectedBoards: new Set(),  // 勾选显示的板块（最多 10 个）
  cumData: [],
  cumLoaded: false,
  MAX_SERIES: 10,

  // 曲线颜色池（10色）
  COLORS: ['#4f7cff','#2ebd6e','#e5534b','#e5a04b','#9b59b6','#1abc9c','#f39c12','#e74c3c','#00bcd4','#ff6f61'],
};

// ─── 初始化 ───────────────────────────────────────────────
async function initRadar(){
  await loadRadarBoards();
  await loadRadarDiscover();
  await loadRadarDateRange();
  setupRadarEvents();
  renderBoardPicker();
  renderRadarCards();
}

async function loadRadarDateRange(){
  try {
    const d = await API.get('/api/sector/radar/history?limit=5000');
    const dates = (d.snapshots || []).map(x => x.trade_date).filter(Boolean).sort();
    if(!dates.length) return;
    const start = $('#radar-start');
    const end = $('#radar-end');
    if(start && !start.value) start.value = dates[0];
    if(end && !end.value) end.value = dates[dates.length - 1];
    if(start) start.min = dates[0], start.max = dates[dates.length - 1];
    if(end) end.min = dates[0], end.max = dates[dates.length - 1];
  } catch(e) {
    console.warn('[radar] history date range unavailable:', e.message || e);
  }
}

// ─── 加载当日板块列表 ──────────────────────────────────────
async function loadRadarBoards(){

  const tab = $('#radar-tab').value;
  try {
    const d = await API.get('/api/sector/radar?tab=' + tab);
    RAD.boardList = d.items || [];
    RAD.tradeDate = d.trade_date || '';
    const n = RAD.boardList.length;
    $('#radar-date').textContent = RAD.tradeDate
      ? ('数据日: ' + RAD.tradeDate + ' · ' + n + ' 板块')
      : '暂无数据';
    if (!n) {
      toast('当日板块为空：请点「更新数据」强制重拉 home/data/sectors', true);
    }
  } catch(e) {
    RAD.boardList = [];
    toast('板块数据加载失败: ' + (e.message || e), true);
  }
  renderBoardPicker();
  renderRadarCards();
}

async function loadRadarDiscover(){
  const tab = ($('#radar-tab') && $('#radar-tab').value) || 'concept';
  const sortBy = ($('#radar-sort') && $('#radar-sort').value) || 'mrs';
  const topN = parseInt(($('#radar-topn') && $('#radar-topn').value) || '20', 10) || 20;
  const hint = $('#radar-discover-hint');
  try {
    const q = new URLSearchParams({
      tab: tab === 'all' ? 'concept' : tab,
      top_n: String(topN),
      sort_by: sortBy,
    });
    const d = await API.get('/api/sector/radar/discover?' + q.toString());
    RAD.discoverList = d.items || [];
    if (hint) {
      hint.textContent = (d.trade_date ? ('基准日 ' + d.trade_date + ' · ') : '')
        + '排序 ' + (d.sort_by || sortBy)
        + ' · ' + (RAD.discoverList.length || 0) + ' 条'
        + ' · MRS 为行为信号非真实意图';
    }
  } catch (e) {
    RAD.discoverList = [];
    if (hint) hint.textContent = '发掘榜加载失败：' + (e.message || e);
  }
  renderRadarDiscover();
}

function renderRadarDiscover(){
  const tbl = $('#radar-discover-table');
  if (!tbl) return;
  const rows = RAD.discoverList || [];
  if (!rows.length) {
    window.VibeUtils.setHTML(tbl, '<tr><td class="hint" style="padding:14px">暂无发掘数据。请先「更新数据」或检查板块快照。</td></tr>');
    return;
  }
  let html = '<thead><tr>'
    + '<th>#</th><th>板块</th><th>MRS</th><th>主力净流入</th><th>涨幅</th>'
    + '<th>行为/状态</th><th>题材交叉</th><th>领涨</th><th></th>'
    + '</tr></thead><tbody>';
  rows.forEach((r) => {
    const tx = r.theme_cross || {};
    const roles = (r.handoff_roles || tx.handoff_roles || []).join('/') || '—';
    const heat = (r.heat_rank != null || tx.heat_rank != null)
      ? ('热度#' + (r.heat_rank != null ? r.heat_rank : tx.heat_rank))
      : '';
    const related = tx.related_concept && tx.related_concept !== tx.theme
      ? ('关联:' + tx.related_concept)
      : (tx.match === 'lead_concept' && tx.theme ? ('关联:' + tx.theme) : '');
    const themeBit = (tx.theme && heat) ? tx.theme : '';
    const cross = [themeBit, heat, related, roles !== '—' ? ('交接:' + roles) : '']
      .filter(Boolean).join(' · ') || '—';
    const state = r.fund_state || r.behavior || '—';
    const leadCode = r.lead_code || (r.research_hint && r.research_hint.lead_code) || '';
    const leadLabel = leadCode
      ? (esc(r.lead_stock || '') + ' <span class="muted mono">' + esc(leadCode) + '</span>')
      : esc(r.lead_stock || '—');
    html += `<tr data-code="${esc(r.code || '')}">
      <td class="mono">${esc(String(r.rank || ''))}</td>
      <td><b>${esc(r.name || '—')}</b> <span class="muted mono">${esc(r.code || '')}</span></td>
      <td class="${pctCls(r.mrs)}">${(r.mrs ?? 0) >= 0 ? '+' : ''}${(r.mrs || 0).toFixed(2)}</td>
      <td class="${pctCls(r.main_inflow)}">${secYi(r.main_inflow || 0)} 亿</td>
      <td class="${pctCls(r.pct)}">${(r.pct ?? 0) >= 0 ? '+' : ''}${(r.pct || 0).toFixed(2)}%</td>
      <td>${esc(state)}${r.confidence ? (' <span class="muted">' + esc(r.confidence) + '</span>') : ''}</td>
      <td class="hint">${esc(cross)}</td>
      <td>${leadLabel}</td>
      <td>
        <button type="button" class="btn rc-detail-btn" data-code="${esc(r.code || '')}">详情</button>
        <button type="button" class="btn rc-research-btn" data-theme="${esc((tx.theme || r.name) || '')}" data-lead="${esc(r.lead_stock || '')}" data-lead-code="${esc(leadCode)}">研究</button>
      </td>
    </tr>`;
  });
  html += '</tbody>';
  window.VibeUtils.setHTML(tbl, html);
}

function _radarLeadCode(lead, leadCode){
  const fromAttr = String(leadCode || '').replace(/\D/g, '').slice(-6);
  if (fromAttr.length === 6) return fromAttr;
  const fromLead = String(lead || '').replace(/\D/g, '').slice(-6);
  if (fromLead.length === 6 && /^\d+$/.test(String(lead || '').trim())) return fromLead;
  return '';
}

function jumpRadarResearch(theme, lead, leadCode){
  try {
    const code = _radarLeadCode(lead, leadCode);
    const q = new URLSearchParams();
    if (theme) q.set('theme', theme);
    if (code) q.set('q', code);
    else if (lead) q.set('lead_name', lead);
    q.set('source', 'sector_radar');
    const nav = document.querySelector('.nav-btn[data-view="research"]');
    if (nav) {
      nav.click();
      const input = $('#research-symbol')
        || $('#research-q')
        || $('#rs-q')
        || document.querySelector('#view-research input[placeholder*="代码"]');
      if (!code) {
        toast('领涨股「' + (lead || '') + '」无六位代码，无法自动研究', true);
        return;
      }
      if (input) {
        input.value = code;
        input.dispatchEvent(new Event('input', { bubbles: true }));
      }
      const runner = (window.VibeResearch && window.VibeResearch.run)
        || (window.Research && window.Research.run);
      if (typeof runner === 'function') {
        setTimeout(() => runner(code), 0);
      } else {
        const runBtn = $('#research-run');
        if (runBtn) setTimeout(() => runBtn.click(), 0);
      }
      toast('已带入研究代码：' + code + (lead ? ('（' + lead + '）') : ''));
      return;
    }
    window.open('/?view=research&' + q.toString(), '_blank');
  } catch (e) {
    toast('跳转研究失败: ' + (e.message || e), true);
  }
}

// ─── 渲染板块勾选列表 ─────────────────────────────────────
function renderBoardPicker(){
  const container = $('#radar-board-picker');
  if(!RAD.cumLoaded || !RAD.cumData.length){
    window.VibeUtils.setHTML(container, '<p class="hint">👆 请先设置日期范围，点击「加载累计曲线」获取累计排名前10数据</p>');
    return;
  }
  const boards = RAD.cumData.map(b => ({ code: b.board_code, name: b.board_name, type: b.board_type }));
  const uniq = [];
  const seen = new Set();
  for(const b of boards){
    if(!seen.has(b.code)){ seen.add(b.code); uniq.push(b); }
  }
  // 按 cum_main_flow 默认排序
  uniq.sort((a,b)=>{
    const da = RAD.cumData.find(x=>x.board_code===a.code);
    const db = RAD.cumData.find(x=>x.board_code===b.code);
    return (db?.total_main_flow||0) - (da?.total_main_flow||0);
  });

  window.VibeUtils.setHTML(container, '<div class="board-list">' + uniq.map(b=>{
    const checked = RAD.selectedBoards.has(b.code);
    // 计算该板块在 selectedBoards 中的颜色索引（有序）
    const colorIdx = [...RAD.selectedBoards].indexOf(b.code);
    const color = checked ? RAD.COLORS[colorIdx % RAD.COLORS.length] : '#8b94a7';
    const badge = checked ? `<span class="color-badge" style="background:${esc(color)}"></span>` : '';
    return `<label class="board-item${checked?' checked':''}" data-code="${esc(b.code)}">
      <input type="checkbox" ${checked?'checked':''} data-code="${esc(b.code)}">
      ${badge}${esc(b.name)} <span class="muted">${esc(b.code)}</span>
    </label>`;
  }).join('') + '</div>');
}

// ─── 渲染当日板块卡片 ──────────────────────────────────────
function renderRadarCards(){
  const search = ($('#radar-board-search').value || '').trim().toLowerCase();
  const sortKey = $('#radar-sort').value;
  const topN = parseInt($('#radar-topn').value) || 20;

  const sortDesc = ['mrs', 'main_inflow', 'pct', 'amount', 'main_retail_diff'];
  let items = RAD.boardList;
  if(search) items = items.filter(x =>
    (x.name||'').toLowerCase().includes(search) || (x.code||'').toLowerCase().includes(search)
  );

  items = items.slice().sort((a,b)=>{
    const desc = sortDesc.includes(sortKey);
    const va = a[sortKey]; const vb = b[sortKey];
    if(va == null) return 1; if(vb == null) return -1;
    return desc ? (vb - va) : (va > vb ? 1 : va < vb ? -1 : 0);
  }).slice(0, topN);

  const container = $('#radar-cards');
  if(!items.length){
    window.VibeUtils.setHTML(container, '<p class="hint">暂无数据</p>');
    return;
  }

  window.VibeUtils.setHTML(container, items.map(b => {
    const mrs = b.mrs ?? 0;
    const mrsColor = mrs > 0 ? 'var(--green)' : mrs < 0 ? 'var(--red)' : 'var(--muted)';
    const mrsBadge = mrsCls(mrs);
    const tx = b.theme_cross || {};
    const roles = (b.handoff_roles || tx.handoff_roles || []).join('/');
    const heat = b.heat_rank != null ? ('热度#' + b.heat_rank)
      : (tx.heat_rank != null ? ('热度#' + tx.heat_rank) : '');
    const related = tx.related_concept || (tx.match === 'lead_concept' ? tx.theme : '');
    const crossBits = [heat, related ? ('关联 ' + related) : '', roles ? ('交接 ' + roles) : '']
      .filter(Boolean).join(' · ');
    const leadCode = b.lead_code || '';
    return `<div class="radar-card" data-code="${esc(b.code||'')}">
      <div class="rc-head">
        <span class="rc-name">${esc(b.name||'-')}</span>
        <span class="rc-code muted">${esc(b.code||'')}</span>
      </div>
      <div class="rc-mrs" style="color:${mrsColor}">
        <span class="rc-mrs-val">${mrs >= 0 ? '+' : ''}${mrs.toFixed(2)}</span>
        <span class="rc-mrs-badge ${mrsBadge}">${mrsBadge}</span>
      </div>
      ${crossBits ? `<div class="hint" style="margin:4px 0 8px">${esc(crossBits)}</div>` : ''}
      <div class="rc-metrics">
        <div class="rc-metric">
          <span class="label">主力净流入</span>
          <span class="value ${pctCls(b.main_inflow)}">${secYi(b.main_inflow||0)} 亿</span>
        </div>
        <div class="rc-metric">
          <span class="label">散户净流入</span>
          <span class="value muted">${secYi(b.retail_inflow||0)} 亿</span>
        </div>
        <div class="rc-metric">
          <span class="label">主散差</span>
          <span class="value ${pctCls(b.main_retail_diff)}">${secYi(b.main_retail_diff||0)} 亿</span>
        </div>
        <div class="rc-metric">
          <span class="label">涨跌幅</span>
          <span class="value ${pctCls(b.pct)}">${(b.pct??0) >= 0 ? '+' : ''}${(b.pct||0).toFixed(2)}%</span>
        </div>
        <div class="rc-metric">
          <span class="label">成交额</span>
          <span class="value">${secYi(b.amount||0)} 亿${b.amount_estimated ? '≈' : ''}</span>
        </div>
        <div class="rc-metric">
          <span class="label">MRS 强度</span>
          <span class="value" style="color:${mrsColor}">${mrsBadge}</span>
        </div>
      </div>
      <button type="button" class="btn rc-detail-btn" data-code="${esc(b.code||'')}">📡 查看详情</button>
      <button type="button" class="btn rc-research-btn" data-theme="${esc((tx.theme || b.name) || '')}" data-lead="${esc(b.lead_stock||'')}" data-lead-code="${esc(leadCode)}">研究</button>
    </div>`;
  }).join(''));
}

// ─── MRS 分类 ─────────────────────────────────────────────
function mrsCls(mrs){
  if(mrs >= 3) return '抢筹';
  if(mrs >= 1) return '偏强';
  if(mrs > -1) return '中性';
  if(mrs > -3) return '偏弱';
  return '出逃';
}

function secYi(n){ return (Number(n)||0).toFixed(2); }

// ─── 加载累计曲线 ──────────────────────────────────────────
async function loadRadarCumulative(){
  const startDate = $('#radar-start').value;
  const endDate = $('#radar-end').value;
  const metric = $('#radar-metric').value;

  try {
    toast('正在加载累计曲线…');
    const params = new URLSearchParams({ limit: 5000, tab: 'all' });
    if(startDate) params.set('start_date', startDate);
    if(endDate) params.set('end_date', endDate);
    if(metric) params.set('sort_by', metric);
    params.set('top_n', '10');  // 只加载累计排名前10

    const d = await API.get('/api/sector/radar/cumulative?' + params.toString());
    if(d.error){
      toast(d.error + (d.hint ? ' ' + d.hint : ''), true);
      return;
    }
    RAD.cumData = d.displayed || [];
    RAD.cumLoaded = true;
    // 默认显示累计排名前 10 个
    RAD.selectedBoards = new Set();
    RAD.cumData.slice(0, 10).forEach(b => RAD.selectedBoards.add(b.board_code));
    renderBoardPicker();
    drawRadarChart();
    toast('累计曲线加载成功，共 ' + RAD.cumData.length + ' 个板块');
  } catch(e) {
    toast('加载累计曲线失败: ' + (e.message||e), true);
  }
}

// ─── 绘制累计曲线 ─────────────────────────────────────────
function drawRadarChart(){
  const canvas = $('#radar-cumulative-chart');
  if(!canvas) return;
  const metric = $('#radar-metric').value;
  const selected = [...RAD.selectedBoards];

  if(!selected.length || !RAD.cumData.length){
    const ctx = canvas.getContext('2d');
    canvas.width = canvas.offsetWidth || 600;
    canvas.height = 300;
    ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.fillStyle='#8b94a7'; ctx.font='13px sans-serif';
    ctx.fillText('请先勾选要显示的板块', canvas.width/2-70, 150);
    return;
  }

  const series = selected.map((code, i)=>{
    const board = RAD.cumData.find(b=>b.board_code===code);
    if(!board) return null;
    return {
      code,
      name: board.board_name,
      color: RAD.COLORS[i % RAD.COLORS.length],
      data: (board.points||[]).map(p=>[p.date, p[metric] ?? 0]),
    };
  }).filter(Boolean);

  drawLine(canvas, series, { decimals: 1 });
  renderChartLegend(series);
}

// ─── 渲染图例 ─────────────────────────────────────────────
function renderChartLegend(series){
  const container = $('#radar-chart-legend');
  if(!container) return;
  window.VibeUtils.setHTML(container, '<div class="legend-items">' + series.map((s,i)=>
    `<span class="legend-item"><span class="legend-color" style="background:${s.color}"></span>${esc(s.name||s.code)}</span>`
  ).join('') + '</div>');
}

// ─── 绑定事件 ─────────────────────────────────────────────
function setupRadarEvents(){
  if (RAD._eventsBound) return;
  RAD._eventsBound = true;

  // 切换 tab → 重新加载
  $('#radar-tab')?.addEventListener('change', async ()=>{
    await loadRadarBoards();
    await loadRadarDiscover();
  });

  // 搜索过滤
  $('#radar-board-search')?.addEventListener('input', ()=>{
    clearTimeout(RAD._searchTimer);
    RAD._searchTimer = setTimeout(renderRadarCards, 300);
  });

  // 排序 / TopN 变化
  $('#radar-sort')?.addEventListener('change', async ()=>{
    renderRadarCards();
    await loadRadarDiscover();
  });
  $('#radar-topn')?.addEventListener('change', async ()=>{
    renderRadarCards();
    await loadRadarDiscover();
  });

  // 加载累计曲线
  $('#radar-load-cumulative')?.addEventListener('click', loadRadarCumulative);

  // 更新数据：强制重拉 + 立刻重载列表/发掘榜
  $('#radar-refresh')?.addEventListener('click', async ()=>{
    try {
      toast('正在强制更新板块资金…');
      $('#radar-date').textContent = '正在更新…';
      const r = await API.post('/api/sector/refresh', { force: true, no_l3: true });
      if (!r || !r.ok) {
        toast('更新失败: ' + ((r && (r.message || r.error)) || '未知错误'), true);
        return;
      }
      toast(r.message || ('已更新 ' + (r.trade_date || '')));
      await loadRadarBoards();
      await loadRadarDiscover();
    } catch(e){ toast(e.message, true); }
  });

  // 发掘表 / 卡片：详情与研究（委托到 view-radar）
  document.getElementById('view-radar')?.addEventListener('click', async (e)=>{
    const researchBtn = e.target.closest('.rc-research-btn');
    if (researchBtn) {
      e.preventDefault();
      jumpRadarResearch(
        researchBtn.getAttribute('data-theme') || '',
        researchBtn.getAttribute('data-lead') || '',
        researchBtn.getAttribute('data-lead-code') || ''
      );
      return;
    }
    const detailBtn = e.target.closest('.rc-detail-btn');
    if (detailBtn) {
      e.preventDefault();
      const code = detailBtn.getAttribute('data-code') || detailBtn.dataset.code || '';
      if (code) await showRadarDetail(code);
    }
  });

  // 板块勾选（事件委托）
  $('#radar-board-picker')?.addEventListener('change', e=>{
    if(e.target.tagName !== 'INPUT') return;
    const code = e.target.dataset.code;
    if(!code) return;
    if(RAD.selectedBoards.has(code)){
      RAD.selectedBoards.delete(code);
    } else {
      if(RAD.selectedBoards.size >= RAD.MAX_SERIES){
        toast('最多只能同时显示 10 条曲线，请先取消其他勾选', true);
        e.target.checked = false;
        return;
      }
      RAD.selectedBoards.add(code);
    }
    renderBoardPicker();
    drawRadarChart();
  });

  // 图表鼠标悬停 tooltip
  const canvas = $('#radar-cumulative-chart');
  if(canvas){
    canvas.addEventListener('mousemove', handleChartHover);
    canvas.addEventListener('mouseleave', ()=>{
      $('#radar-cumulative-tooltip')?.classList.add('hidden');
    });
  }
}

// ─── 图表 Hover Tooltip ───────────────────────────────────
function handleChartHover(e){
  const canvas = e.currentTarget;
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const W = canvas.offsetWidth;
  const padL = 56, padR = 14;
  if(x < padL || x > W - padR) return;

  const metric = $('#radar-metric').value;
  const selected = [...RAD.selectedBoards];
  const n = selected.length;
  if(!n || !RAD.cumData.length) return;

  // 计算最近的日期索引
  const firstBoard = RAD.cumData.find(b=>b.board_code===selected[0]);
  const points = firstBoard?.points || [];
  if(!points.length) return;

  const rel = (x - padL) / (W - padL - padR);
  const idx = Math.round(rel * (points.length - 1));
  if(idx < 0 || idx >= points.length) return;

  const date = points[idx]?.date;
  const tooltip = $('#radar-cumulative-tooltip');
  if(!tooltip) return;

  let html = '<div class="tt-date">' + esc(date) + '</div>';
  selected.forEach((code, i)=>{
    const board = RAD.cumData.find(b=>b.board_code===code);
    const pt = board?.points?.[idx];
    if(!pt) return;
    const val = pt[metric] ?? 0;
    html += `<div class="tt-row"><span class="tt-dot" style="background:${RAD.COLORS[i%8]}"></span><span>${esc(board.board_name||code)}: ${val>=0?'+':''}${val.toFixed(2)}</span></div>`;
  });

  window.VibeUtils.setHTML(tooltip, html);
  tooltip.style.left = (x + 10) + 'px';
  tooltip.style.top = '10px';
  tooltip.classList.remove('hidden');
}

// ─── 板块详情弹窗 ─────────────────────────────────────────
async function showRadarDetail(code){
  function closeRadarDetail(){
    $('#rd-modal')?.remove();
  }
  try {
    toast('加载板块详情…');
    const d = await API.get('/api/sector/radar?board_code=' + encodeURIComponent(code));
    if(!d || d.error){ toast((d && d.error) || '详情加载失败', true); return; }
    const b = d.board || d;
    const hist = d.history || [];
    const histCount = d.history_count || hist.length || 0;
    const mrs = Number(b.mrs ?? 0);
    const mrsBadge = mrsCls(mrs);
    const mrsColor = mrs > 0 ? 'var(--green)' : mrs < 0 ? 'var(--red)' : 'var(--muted)';
    const leadCode = b.lead_code || '';

    const trendHtml = histCount > 1
      ? `<div class="rd-metrics" style="margin-top:8px">
           <div class="rc-metric"><span class="label">3日 MRS 均值</span><span class="value">${(d.mrs_3d_avg??0)>=0?'+':''}${(d.mrs_3d_avg||0).toFixed(2)}</span></div>
           <div class="rc-metric"><span class="label">5日 MRS 均值</span><span class="value">${(d.mrs_5d_avg??0)>=0?'+':''}${(d.mrs_5d_avg||0).toFixed(2)}</span></div>
           <div class="rc-metric"><span class="label">持续性</span><span class="value">${esc(d.continuity||'-')}</span></div>
           <div class="rc-metric"><span class="label">MRS 趋势</span><span class="value">${esc(d.mrs_trend||'-')}</span></div>
         </div>`
      : '';

    $('#rd-modal')?.remove();
    const eng = d.engine || {};
    const tx = d.theme_cross || {};
    const roles = (tx.handoff_roles || []).join('/') || '—';
    const related = tx.related_concept || (tx.match === 'lead_concept' ? tx.theme : '');
    const html = `<div class="radar-detail-modal modal" id="rd-modal" role="dialog" aria-modal="true">
      <div class="modal-overlay" id="rd-overlay"></div>
      <div class="modal-box rd-box">
        <div class="modal-head">
          <span>📡 ${esc(b.name||code)} <span class="muted">${esc(b.code||'')}</span></span>
          <button type="button" class="btn" id="rd-close">✕</button>
        </div>
        <div class="modal-body">
          <div class="rd-mrs" style="border-left:4px solid ${mrsColor}">
            <div class="rd-mrs-val" style="color:${mrsColor}">MRS ${mrs>=0?'+':''}${mrs.toFixed(2)}</div>
            <div class="rd-mrs-badge ${mrsBadge}">${mrsBadge}</div>
            <div class="rd-behavior">${esc(d.behavior||d.mrs_trend||mrsBadge)}</div>
          </div>
          <div class="rd-metrics">
            <div class="rc-metric"><span class="label">主力净流入</span><span class="value ${pctCls(b.main_inflow)}">${secYi(b.main_inflow||0)} 亿</span></div>
            <div class="rc-metric"><span class="label">散户净流入</span><span class="value muted">${secYi(b.retail_inflow||0)} 亿</span></div>
            <div class="rc-metric"><span class="label">主散资金差</span><span class="value ${pctCls(b.main_retail_diff)}">${secYi(b.main_retail_diff||0)} 亿</span></div>
            <div class="rc-metric"><span class="label">涨跌幅</span><span class="value ${pctCls(b.pct)}">${(b.pct||0)>=0?'+':''}${(Number(b.pct)||0).toFixed(2)}%</span></div>
            <div class="rc-metric"><span class="label">成交额</span><span class="value">${secYi(b.amount||0)} 亿</span></div>
            <div class="rc-metric"><span class="label">规模</span><span class="value">${esc(d.scale||'-')}</span></div>
            <div class="rc-metric"><span class="label">强度</span><span class="value" style="color:${mrsColor}">${esc(d.strength||mrsBadge)}</span></div>
            <div class="rc-metric"><span class="label">价量关系</span><span class="value">${esc(d.price_money_relation||'-')}</span></div>
          </div>
          ${trendHtml}
          <div class="rd-engine" style="margin-top:12px">
            <div class="hint"><b>五级解释</b> · ${esc(eng.fund_state || '—')}
              ${eng.confidence ? (' · 可信度 ' + esc(eng.confidence)) : ''}</div>
            <p class="hint">${esc(eng.ai_interpretation || '暂无引擎解读')}</p>
            <p class="hint">题材交叉：${esc(tx.theme || '—')}
              · 热度#${esc(String(tx.heat_rank != null ? tx.heat_rank : '—'))}
              ${related ? (' · 关联 ' + esc(related)) : ''}
              · 交接 ${esc(roles)}
              · 领涨 ${esc(b.lead_stock || '—')}${leadCode ? (' (' + esc(leadCode) + ')') : ''}</p>
            <button type="button" class="btn primary" id="rd-research"
              data-theme="${esc((tx.theme || b.name) || '')}"
              data-lead="${esc(b.lead_stock || '')}"
              data-lead-code="${esc(leadCode)}">转入多角色研究</button>
          </div>
          <div class="rd-warning">
            ⚠️ MRS = (主力净流入 − 散户净流入) / 成交额 × 100，是<b style="color:var(--red)">二次衍生指标</b>，不代表主力真实交易意图
          </div>
          <canvas id="rd-chart" height="200" style="margin-top:16px;width:100%"></canvas>
        </div>
      </div>
    </div>`;
    document.body.insertAdjacentHTML('beforeend', html);
    $('#rd-close')?.addEventListener('click', closeRadarDetail);
    $('#rd-overlay')?.addEventListener('click', closeRadarDetail);
    $('#rd-research')?.addEventListener('click', (ev)=>{
      const btn = ev.currentTarget;
      jumpRadarResearch(
        btn.getAttribute('data-theme') || '',
        btn.getAttribute('data-lead') || '',
        btn.getAttribute('data-lead-code') || ''
      );
      closeRadarDetail();
    });

    // 绘制详情小图（主散资金差曲线，旧→新）
    if(hist.length){
      const rdSeries = [{
        color: '#4f7cff',
        data: hist.map(p => [p.date || p.trade_date, p.main_retail_diff ?? 0]),
      }];
      try { drawLine($('#rd-chart'), rdSeries, { decimals: 2 }); }
      catch (_) { /* 无图不阻断弹窗 */ }
    }
  } catch(e){ toast(e.message || String(e), true); }
}

// ─── 兼容旧 sector.js（如果被其他页面使用）────────────────
if(typeof loadSector === 'undefined'){
  window.loadSector = ()=>{};
}
