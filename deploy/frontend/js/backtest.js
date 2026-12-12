// 回测分析
let btStrategies = [];
let btCoverage = null; // {start,end,bars,code,source}

function _isoDate(d){
  const y = d.getFullYear();
  const m = String(d.getMonth()+1).padStart(2,'0');
  const day = String(d.getDate()).padStart(2,'0');
  return y + '-' + m + '-' + day;
}

function _parseIso(s){
  if(!s) return null;
  const p = String(s).slice(0,10).split('-').map(Number);
  if(p.length !== 3 || p.some(n => !n && n !== 0)) return null;
  return new Date(p[0], p[1]-1, p[2]);
}

function initBtEndDefault(){
  const endEl = $('#bt-end');
  if(endEl && !endEl.value) endEl.value = _isoDate(new Date());
}

function applyBtRangePreset(key){
  const end = new Date();
  let start = new Date(end);
  if(key === '1m') start.setMonth(start.getMonth()-1);
  else if(key === '3m') start.setMonth(start.getMonth()-3);
  else if(key === '6m') start.setMonth(start.getMonth()-6);
  else if(key === '1y') start.setFullYear(start.getFullYear()-1);
  else if(key === '3y') start.setFullYear(start.getFullYear()-3);
  else if(key === 'ytd') start = new Date(end.getFullYear(), 0, 1);
  else return;
  // 若已探测到本地覆盖区间，则钳制在可用范围内
  if(btCoverage && btCoverage.start && btCoverage.end){
    const covStart = _parseIso(btCoverage.start);
    const covEnd = _parseIso(btCoverage.end);
    if(covStart && start < covStart) start = covStart;
    if(covEnd && end > covEnd){
      $('#bt-end').value = btCoverage.end;
    } else {
      $('#bt-end').value = _isoDate(end);
    }
    $('#bt-start').value = _isoDate(start > covEnd ? covStart : start);
  } else {
    $('#bt-start').value = _isoDate(start);
    $('#bt-end').value = _isoDate(end);
  }
  const hint = $('#bt-range-hint');
  if(hint) hint.textContent = `已选 ${_isoDate(start)} ~ ${$('#bt-end').value}`;
}

function validateBtRange(){
  const start = $('#bt-start').value;
  const end = $('#bt-end').value;
  if(!start || !end){
    toast('请选择开始与结束日期', true);
    return false;
  }
  if(start > end){
    toast('开始日期不能晚于结束日期', true);
    return false;
  }
  if(btCoverage && btCoverage.start && btCoverage.end){
    if(end < btCoverage.start || start > btCoverage.end){
      toast(`所选区间与可用数据无交集（可用 ${btCoverage.start} ~ ${btCoverage.end}）`, true);
      return false;
    }
  }
  return true;
}

async function probeBtRange(){
  const code = ($('#bt-code').value || '').trim();
  const hint = $('#bt-range-hint');
  if(!code){ toast('请先填写股票代码', true); return; }
  const ds = ($('#bt-ds') && $('#bt-ds').value) || 'stockdb';
  const source = ds || 'stockdb';
  if(hint) hint.textContent = '⏳ 正在探测可用区间…';
  try{
    const r = await API.get('/api/data/range?code='+encodeURIComponent(code)+'&source='+encodeURIComponent(source));
    if(!r || !r.ok){
      btCoverage = null;
      if(hint) hint.textContent = '❌ '+(r && r.error ? r.error : '无可用区间');
      toast((r && r.error) || '探测失败', true);
      return;
    }
    btCoverage = r;
    $('#bt-start').value = r.start;
    $('#bt-end').value = r.end;
    if(hint) hint.textContent = `可用 ${r.start} ~ ${r.end}（${r.bars} 根，${r.source}，不复权）`;
    toast(`已填入可用区间：${r.start} ~ ${r.end}`);
  }catch(e){
    btCoverage = null;
    if(hint) hint.textContent = '❌ '+e.message;
    toast(e.message, true);
  }
}

async function loadBtStrategies(){
  try{
    btStrategies = ((await API.get('/api/strategies')).items)||[];
    window.VibeUtils.setHTML($('#bt-strategy'), btStrategies.map(s=>`<option value="${esc(s.id)}">${esc(s.name)}</option>`).join(''));
  }catch(e){ toast('加载策略失败：'+e.message, true); }
}

// 组合引擎相关控件（组合标的 / 组合模式 / UMP 裁判）按引擎切换显示
function syncBtEngine(){
  const engine = $('#bt-engine') ? $('#bt-engine').value : 'next_open';
  const extra = $('#bt-portfolio-extra');
  if(extra) extra.classList.toggle('hidden', engine !== 'portfolio' && engine !== 'assembled');
  const mlExtra = $('#bt-ml-extra');
  const mode = $('#bt-portfolio-mode') ? $('#bt-portfolio-mode').value : '';
  if(mlExtra) mlExtra.classList.toggle('hidden', engine !== 'portfolio' || mode !== 'ml_selection');
}

function buildBtMlConfig(){
  const factorIds = ($('#bt-ml-factor-ids').value || '')
    .split(/[\s,，]+/).filter(Boolean);
  if(!factorIds.length){
    toast('ML 选股请至少填写一个因子 ID', true);
    return null;
  }
  const numberField = (id, fallback, min, max, integer=false) => {
    const raw = $(id).value;
    const parsed = integer ? parseInt(raw, 10) : parseFloat(raw);
    const value = Number.isFinite(parsed) ? parsed : fallback;
    return Math.min(Math.max(value, min), max);
  };
  return {
    factor_ids:factorIds,
    model_name:$('#bt-ml-model').value || 'ridge',
    horizon:numberField('#bt-ml-horizon', 5, 1, 60, true),
    train_window_bars:numberField('#bt-ml-train-window', 252, 20, 5000, true),
    purge_bars:numberField('#bt-ml-purge', 5, 0, 252, true),
    min_train_samples:numberField('#bt-ml-min-samples', 200, 10, 100000, true),
    rebalance_freq:$('#bt-ml-rebalance').value || 'M',
    top_n:numberField('#bt-ml-topn', 5, 1, 100, true),
    max_weight:numberField('#bt-ml-max-weight', 0.2, 0.01, 1),
    weighting:$('#bt-ml-weighting').value || 'equal'
  };
}

async function loadUmpModels(){
  const select = $('#bt-ump');
  if(!select) return;
  try{
    const data = await API.get('/api/backtest/ump-models');
    const models = (data && data.models) || [];
    const options = ['<option value="">不启用</option>'].concat(
      models.map(m=>{
        const tag = m.proven === true ? '已认证'
                  : (m.registered ? '未认证' : '未登记');
        return `<option value="${esc(m.path)}">${esc(m.name)}（${esc(m.kind)}·${tag}）</option>`;
      }));
    window.VibeUtils.setHTML(select, options.join(''));
  }catch(e){ /* 裁判模型缺失时保持"不启用"，不打断回测 */ }
}

async function loadAssembledStrategies(){
  const select = $('#bt-assembled');
  if(!select) return;
  try{
    const data = await API.get('/api/strategies/assembled');
    const items = (data && data.strategies) || [];
    const options = ['<option value="">不使用</option>'].concat(
      items.map(s=>{
        const mode = (s && s.sizing && s.sizing.mode) || '';
        const label = mode ? `${esc(s.name)}（${esc(s.style)}·${esc(mode)}）`
                           : `${esc(s.name)}（${esc(s.style)}）`;
        return `<option value="${esc(s.name)}">${label}</option>`;
      }));
    window.VibeUtils.setHTML(select, options.join(''));
  }catch(e){ /* 没有已装配策略时保持空列表 */ }
}

async function runBacktest(){
  if(!validateBtRange()) return;
  const engine = $('#bt-engine') ? $('#bt-engine').value : 'next_open';
  const code = $('#bt-code').value.trim();
  const codes = ($('#bt-codes') ? $('#bt-codes').value : '')
    .split(/[\s,，]+/).filter(Boolean);
  if(engine === 'portfolio'){
    if(!codes.length){ toast('请输入组合标的（逗号分隔）', true); return; }
  }else if(!code){ toast('请输入股票代码', true); return; }
  const sid = $('#bt-strategy').value;
  const st = btStrategies.find(s=>s.id===sid) || {type:'ma_cross', params:{short:5,long:20}};
  const cost = {};
    const feeRaw = $('#bt-fee').value.trim();
    const slipRaw = $('#bt-slip').value.trim();
    if(feeRaw !== '' && !isNaN(parseFloat(feeRaw))){
      const f = parseFloat(feeRaw);
      cost.fee = Math.min(Math.max(f, 0), 100);
    }
    if(slipRaw !== '' && !isNaN(parseFloat(slipRaw))){
      const s = parseFloat(slipRaw);
      cost.slippage = Math.min(Math.max(s, 0), 100);
    }
  const common = {
    start:$('#bt-start').value, end:$('#bt-end').value,
    cash:parseFloat($('#bt-cash').value)||100000,
    cost
  };
  const ds = ($('#bt-ds') && $('#bt-ds').value) || 'stockdb';
  if(ds) common.data_source = ds;
  let body;
  if(engine === 'portfolio'){
    const portfolio = {
      codes,
      mode:($('#bt-portfolio-mode')||{}).value || 'equal_weight'
    };
    const assembledName = ($('#bt-assembled')||{}).value || '';
    if(portfolio.mode === 'ml_selection'){
      if(assembledName){
        toast('ML 选股不能与已装配策略同时使用，请先将已装配策略改为“不使用”', true);
        return;
      }
      const ml = buildBtMlConfig();
      if(!ml) return;
      portfolio.ml = ml;
    }
    const umpPath = ($('#bt-ump')||{}).value || '';
    if(umpPath) portfolio.ump = { model_path: umpPath };
    if(assembledName) portfolio.strategy_name = assembledName;
    body = Object.assign({ engine_version:'portfolio', portfolio }, common);
    body.max_order_value_pct = 1.0;
    body.max_position_pct = 1.0;
  }else if(engine === 'assembled'){
    const assembledName = ($('#bt-assembled')||{}).value || '';
    if(!assembledName){ toast('请选择已装配策略', true); return; }
    body = Object.assign({
      code,
      engine_version:'assembled',
      assembled_name: assembledName,
      execution:{timing:'next_open'}
    }, common);
  }else{
    body = Object.assign({
      code,
      engine_version: engine === 'next_open' ? 'next_open' : engine,
      strategy_id:sid, strategy_version:st.strategy_version||'1.0.0',
      type:st.type, params:st.params,
      execution:{timing:'next_open'}
    }, common);
  }
  const btn = $('#bt-run'), status = $('#bt-status');
  btn.disabled = true; status.textContent = `⏳ 正在回测 ${common.start} ~ ${common.end}…`;
  try{
    const r = await API.post('/api/backtest', body);
    renderBtResult(r);
    const used = `${r.start||common.start} ~ ${r.end||common.end}`;
    status.textContent = `✅ 完成：${r.strategy||r.strategy_type||''}｜区间 ${used}`+(r.data_source?`｜源 ${r.data_source}`:'')+(r.warning?`｜⚠ ${r.warning}`:'');
    if(r.warning) toast(r.warning, true);
    loadBtHistory();
  }catch(e){
    status.textContent = '❌ '+e.message; toast(e.message, true);
  }
  btn.disabled = false;
}

function renderBtResult(r){
  $('#bt-result').classList.remove('hidden');
  const m = r.metrics || {};
  const items = [
    ['总收益率', fmt(m.total_return)+'%', pctCls(m.total_return)],
    ['年化收益', fmt(m.annual_return)+'%', pctCls(m.annual_return)],
    ['最大回撤', fmt(m.max_drawdown)+'%', m.max_drawdown>0?'down':''],
    ['夏普比率', fmt(m.sharpe), m.sharpe>0?'up':''],
    ['胜率', fmt(m.win_rate,1)+'%', ''],
    ['期末资产', fmt(m.final_value), ''],
    ['基准收益', fmt(m.benchmark_return)+'%', pctCls(m.benchmark_return)],
    ['交易天数', m.days, '']
  ];
  window.VibeUtils.setHTML($('#bt-metrics'), items.map(i=>
    `<div class="card"><div class="label">${i[0]}</div><div class="value ${i[2]}">${i[1]}</div></div>`).join(''));
  const nav = (r.nav||[]).map(p=>[p.date, p.value]);
  // 记录里的字段名是 bench（历史别名 benchmark / bench_nav 一并兼容）
  const bench = (r.benchmark||r.bench||r.bench_nav||[]).map(p=>[p.date, p.value]);
  const plain = (((r.ump_impact||{}).without_nav)||[]).map(p=>[p.date, p.value]);
  const series = [{data:nav, color:'#4f7cff', label:'策略'}];
  if (plain.length) series.push({data:plain, color:'#e0a458', label:'不挂裁判'});
  series.push({data:bench, color:'#8b94a7', label:'基准'});
  drawLine($('#bt-chart'), series, {decimals:0});
  const trades = r.trades||[];
  window.VibeUtils.setHTML($('#bt-trades'), '<tr><th>日期</th><th>方向</th><th>价格</th><th>股数</th><th>费用</th></tr>' +
    (trades.map(t=>`<tr><td>${esc(t.date||'')}</td><td class="${t.side==='buy'?'up':'down'}">${t.side==='buy'?'买入':'卖出'}</td><td>${fmt(t.price)}</td><td>${fmt(t.qty!=null?t.qty:t.shares,0)}</td><td>${fmt(t.fee)}</td></tr>`).join('') || '<tr><td colspan="5" class="hint">无交易记录</td></tr>'));
  renderExecutionEvents(r);
  renderFactorAttribution(r.factor_attribution);
  renderUmpImpact(r);
  renderMlDiagnostics(r.ml_diagnostics);
}

function renderExecutionEvents(r){
  const panel = $('#bt-execution-events-panel');
  const table = $('#bt-execution-events');
  if(!panel || !table) return;
  const rejected = Array.isArray(r.rejected) ? r.rejected : [];
  const cancelled = Array.isArray(r.cancelled) ? r.cancelled : [];
  if(!rejected.length && !cancelled.length){ panel.classList.add('hidden'); return; }
  panel.classList.remove('hidden');
  $('#bt-execution-events-summary').textContent =
    `风控拒单 ${rejected.length} 笔｜执行撤单 ${cancelled.length} 笔`;
  const direction = value => {
    if(value === 1 || value === '1' || value === 'buy') return '买入';
    if(value === -1 || value === '-1' || value === 'sell') return '卖出';
    return value == null || value === '' ? '-' : String(value);
  };
  const rows = rejected.map(row=>
    `<tr><td>风控拒单</td><td>${esc(row.date||'')}</td><td>${esc(row.security_id||'')}</td>`+
    `<td>-</td><td>${esc(row.plugin||'-')}</td><td>${esc(row.reason||'')}</td></tr>`
  ).concat(cancelled.map(row=>
    `<tr><td>执行撤单</td><td>${esc(row.cancelled_at||row.submitted_time||'')}</td>`+
    `<td>${esc(row.security_id||'')}</td><td>${esc(direction(row.direction))}</td>`+
    `<td>-</td><td>${esc(row.reason||'')}</td></tr>`
  )).join('');
  window.VibeUtils.setHTML(table,
    '<tr><th>类型</th><th>时间</th><th>标的</th><th>方向</th><th>插件</th><th>原因</th></tr>'+rows);
}

function renderMlDiagnostics(diagnostics){
  const panel = $('#bt-ml-panel');
  const table = $('#bt-ml-diagnostics');
  if(!panel || !table) return;
  if(!diagnostics){ panel.classList.add('hidden'); return; }
  panel.classList.remove('hidden');
  const factorIds = Array.isArray(diagnostics.factor_ids) ? diagnostics.factor_ids : [];
  const rebalances = Array.isArray(diagnostics.rebalances) ? diagnostics.rebalances : [];
  const manifest = diagnostics.run_manifest || {};
  $('#bt-ml-summary').textContent =
    `模型 ${diagnostics.model||'-'}｜因子 ${factorIds.join(', ')||'-'}｜`+
    `训练窗口 ${diagnostics.train_window_bars??'-'}｜最少样本 ${diagnostics.min_train_samples??'-'}｜`+
    `调仓 ${rebalances.length} 次｜复现指纹 ${manifest.fingerprint||'未生成'}`;
  const rows = rebalances.map(row=>{
    const selected = Array.isArray(row.selected) ? row.selected.join(', ') : '';
    return `<tr><td>${esc(row.date||'')}</td><td>${fmt(row.n_train,0)}</td>`+
      `<td>${fmt(row.n_pred,0)}</td><td>${esc(selected)}</td></tr>`;
  }).join('');
  window.VibeUtils.setHTML(table,
    '<tr><th>日期</th><th>训练样本</th><th>预测标的</th><th>选中标的</th></tr>'+
    (rows || '<tr><td colspan="4" class="hint">无调仓记录</td></tr>'));
}

// 裁判影响：只有启用 UMP 的回测才带 ump_impact（拦前 vs 拦后）
function renderUmpImpact(r){
  const panel = $('#bt-ump-panel');
  const table = $('#bt-ump-impact');
  if (!panel || !table) return;
  const impact = r.ump_impact;
  if (!impact){ panel.classList.add('hidden'); return; }
  panel.classList.remove('hidden');
  const w = impact.with || {}, o = impact.without || {};
  const blocked = r.ump_rejected || [];
  const delta = function(a, b){ return (a||0) - (b||0); };
  let html = '<tr><th>口径</th><th>总收益率</th><th>夏普</th><th>最大回撤</th></tr>';
  html += `<tr><td>不挂裁判</td><td>${fmt(o.total_return)}%</td><td>${fmt(o.sharpe)}</td><td>${fmt(o.max_drawdown)}%</td></tr>`;
  html += `<tr><td>挂裁判</td><td>${fmt(w.total_return)}%</td><td>${fmt(w.sharpe)}</td><td>${fmt(w.max_drawdown)}%</td></tr>`;
  const dReturn = delta(w.total_return, o.total_return);
  html += `<tr><td>变化（拦截 ${blocked.length} 笔）</td><td class="${pctCls(dReturn)}">${fmt(dReturn)}%</td>`+
    `<td>${fmt(delta(w.sharpe, o.sharpe))}</td><td>${fmt(delta(w.max_drawdown, o.max_drawdown))}%</td></tr>`;
  blocked.slice(0, 20).forEach(function(x){
    html += `<tr><td colspan="4" class="hint">拦截 ${esc(x.date||'')} ${esc(x.security_id||'')}：${esc(x.reason||'')}</td></tr>`;
  });
  window.VibeUtils.setHTML(table, html);
}

// 因子级贡献：仅在装配模型产出了归属信息时显示
function renderFactorAttribution(attr){
  const panel = $('#bt-factor-panel');
  const table = $('#bt-factor-attribution');
  const byEntry = (attr && attr.by_entry_factor) || {};
  const byExit = (attr && attr.by_exit_factor) || {};
  const names = Array.from(new Set([...Object.keys(byEntry), ...Object.keys(byExit)]));
  if (!panel || !table || !names.length){ if(panel) panel.classList.add('hidden'); return; }
  panel.classList.remove('hidden');
  let html = '<tr><th>因子</th><th>角色</th><th>笔数</th><th>股数</th><th>已实现盈亏</th></tr>';
  names.forEach(function(name){
    const e = byEntry[name], x = byExit[name];
    if (e) {
      html += `<tr><td>${esc(name)}</td><td>买入</td><td>${fmt(e.trades,0)}</td><td>${fmt(e.qty,0)}</td>`+
        `<td class="${pctCls(e.pnl)}">${fmt(e.pnl)}</td></tr>`;
    }
    if (x) {
      html += `<tr><td>${esc(name)}</td><td>卖出</td><td>${fmt(x.trades,0)}</td><td>${fmt(x.qty,0)}</td>`+
        `<td class="${pctCls(x.pnl)}">${fmt(x.pnl)}</td></tr>`;
    }
  });
  window.VibeUtils.setHTML(table, html);
}

async function loadBtHistory(){
  try{
    const h = (await API.get('/api/backtest/history')).items || [];
    // HIGH-2: 改用 data-id，onclick 改事件委托
    window.VibeUtils.setHTML($('#bt-history'), '<tr><th>时间/ID</th><th>标的</th><th>策略</th><th>区间</th><th>收益</th><th>操作</th></tr>' +
      (h.map(x=>`<tr><td>${esc(x.id||'')}</td><td>${esc(x.symbol||'')}</td><td>${esc(x.strategy||'')}</td><td>${esc(x.start||'')} ~ ${esc(x.end||'')}</td><td class="${pctCls(x.total_return)}">${x.total_return!=null?fmt(x.total_return)+'%':'-'}</td><td>`+
        `<button class="btn" data-action="loadRun" data-id="${esc(x.id||'')}">查看</button> `+
        `<a class="btn" href="/api/backtest/report?id=${encodeURIComponent(x.id||'')}" download>导出</a> `+
        `<a class="btn" href="/api/backtest/report?id=${encodeURIComponent(x.id||'')}&fmt=html" download>HTML</a>`+
        `</td></tr>`).join('') || '<tr><td colspan="6" class="hint">暂无回测记录</td></tr>'));
    const sel = $('#bt-dash-run');
    window.VibeUtils.setHTML(sel, h.map(x=>`<option value="${esc(x.id||'')}">${esc(x.symbol||x.id||'')} / ${esc(x.strategy||'')} · ${x.total_return!=null?fmt(x.total_return,1)+'%':'-'}</option>`).join('') ||
      '<option value="">（暂无回测记录）</option>');
  }catch(e){ /* 静默 */ }
}

async function loadRun(id){
  try{
    const r = await API.get('/api/backtest/result?id='+encodeURIComponent(id));
    renderBtResult(r);
    document.querySelector('.nav-btn[data-view="backtest"]').click();
  }catch(e){ toast(e.message, true); }
}

async function generateDashboard(){
  const btn = $('#bt-dashboard');
  btn.disabled = true;
  const rid = $('#bt-dash-run').value;
  try{
    const r = await API.post('/api/dashboard', rid ? {run_id: rid} : {});
    toast('✅ 看板已生成：' + r.file);
    window.open('/api/dashboard/' + encodeURIComponent(r.file), '_blank');
  }catch(e){
    toast('❌ ' + e.message, true);
  }
  btn.disabled = false;
}

// HIGH-2: 事件委托——替代 backtest 页面所有内联 onclick
document.addEventListener('click', e => {
  const rangeBtn = e.target.closest('[data-bt-range]');
  if(rangeBtn){
    applyBtRangePreset(rangeBtn.getAttribute('data-bt-range'));
    return;
  }
  const btn = e.target.closest('[data-action]');
  if(!btn) return;
  const action = btn.dataset.action;
  if(action === 'loadRun'){
    const id = btn.dataset.id;
    if(id) loadRun(id);
  }
});

$('#bt-run').addEventListener('click', runBacktest);
$('#bt-dashboard').addEventListener('click', generateDashboard);
if($('#bt-engine')) $('#bt-engine').addEventListener('change', syncBtEngine);
if($('#bt-portfolio-mode')) $('#bt-portfolio-mode').addEventListener('change', syncBtEngine);
if($('#bt-probe-range')) $('#bt-probe-range').addEventListener('click', probeBtRange);
initBtEndDefault();
syncBtEngine();
loadUmpModels();
loadAssembledStrategies();
