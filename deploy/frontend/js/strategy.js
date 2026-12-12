// 策略管理
let stEditing = null;
const STAT_KEY = 'vibe_backtest_last';

let STRATEGY_METADATA = {};
let STRATEGY_PARAM_FIELDS = {};

async function loadStrategyMetadata() {
  try {
    const meta = await API.get('/api/strategies/metadata');
    STRATEGY_METADATA = meta || {};
    STRATEGY_PARAM_FIELDS = {};
    for (const [type, info] of Object.entries(STRATEGY_METADATA)) {
      const defaultParams = info.default_params || {};
      STRATEGY_PARAM_FIELDS[type] = Object.keys(defaultParams);
    }
    populateStrategyTypes();
  } catch (e) {
    console.warn('Failed to load strategy metadata:', e);
    STRATEGY_METADATA = {
      ma_cross: {name: '双均线', default_params: {short: 5, long: 20}},
      macd: {name: 'MACD', default_params: {fast: 12, slow: 26, sig: 9}},
      kdj: {name: 'KDJ', default_params: {n: 9, m1: 3, m2: 3}},
      rsi: {name: 'RSI', default_params: {n: 14, low: 30, high: 70}},
      boll: {name: '布林带', default_params: {n: 20, k: 2}},
    };
    populateStrategyTypes();
  }
}

function populateStrategyTypes() {
  const select = document.getElementById('st-type');
  if (!select) return;
  const current = select.value;
  window.VibeUtils.setHTML(select, Object.entries(STRATEGY_METADATA).map(([type, info]) =>
    '<option value="' + type + '">' + (info.name || type) + '</option>'
  ).join(''));
  select.value = current || 'ma_cross';
}

function toggleStType(){
  const tp = document.getElementById('st-type').value;
  document.querySelectorAll('[class*="p-"]').forEach(e=>{
    const cls = [...e.classList].find(c=>c.startsWith('p-'));
    if(cls) e.classList.toggle('hidden', cls !== 'p-'+tp);
  });
}
loadStrategyMetadata();

function getDefaultParams(type) {
  return STRATEGY_METADATA[type]?.default_params || {};
}

function openEditor(st){
  stEditing = st || null;
  document.getElementById('st-editor').classList.remove('hidden');
  document.getElementById('st-name').value = st ? st.name : '';
  document.getElementById('st-type').value = st ? st.type : 'ma_cross';
  const p = st ? (st.params||{}) : getDefaultParams(document.getElementById('st-type').value);
  for (const [key, value] of Object.entries(p)) {
    const el = document.getElementById('st-' + key);
    if (el) el.value = value;
  }
  const type = document.getElementById('st-type').value;
  if (type === 'kdj' && p.n) { const el = document.getElementById('st-kdj-n'); if (el) el.value = p.n; }
  if (type === 'kdj' && p.m1) { const el = document.getElementById('st-kdj-m1'); if (el) el.value = p.m1; }
  if (type === 'kdj' && p.m2) { const el = document.getElementById('st-kdj-m2'); if (el) el.value = p.m2; }
  if (type === 'rsi' && p.n) { const el = document.getElementById('st-rsi-n'); if (el) el.value = p.n; }
  if (type === 'rsi' && p.low) { const el = document.getElementById('st-rsi-low'); if (el) el.value = p.low; }
  if (type === 'rsi' && p.high) { const el = document.getElementById('st-rsi-high'); if (el) el.value = p.high; }
  if (type === 'boll' && p.n) { const el = document.getElementById('st-boll-n'); if (el) el.value = p.n; }
  if (type === 'boll' && p.k) { const el = document.getElementById('st-boll-k'); if (el) el.value = p.k; }
  toggleStType();
}
document.getElementById('st-new').addEventListener('click', ()=>openEditor(null));

document.getElementById('st-ai-parse').addEventListener('click', async ()=>{
  const text = document.getElementById('st-ai-input').value.trim();
  if(!text){ toast('先写一句策略描述', true); return; }
  const btn = document.getElementById('st-ai-parse'); btn.disabled = true; btn.textContent = '解析中...';
  try{
    const r = await API.post('/api/strategies', {action:'parse', text});
    const s = r.strategy;
    document.getElementById('st-ai-preview').classList.remove('hidden');
    const label = STRATEGY_METADATA[s.type]?.name || s.type;
    window.VibeUtils.setHTML(document.getElementById('st-ai-preview'), '<div class="card" style="border:1px solid var(--accent,#4c8dff)">' +
'        <div class="label">' + label + ' · AI 解析结果</div>' +
'        <div class="value" style="font-size:16px">' + esc(s.name) + '</div>' +
'        <div class="sub">' + Object.entries(s.params||{}).map(([k,v])=>'<span class="tag">' + esc(k) + '=' + esc(v) + '</span>').join('') + (s.desc?' <span style="color:var(--muted,#8b93a7)">' + esc(s.desc||'') + '</span>':'') + '</div>' +
'        <div style="margin-top:10px" class="row-actions">' +
'          <button class="btn primary" id="st-ai-save">💾 保存为策略</button>' +
'          <button class="btn" id="st-ai-edit">✏️ 编辑后保存</button>' +
'        </div>' +
        '      </div>');
    document.getElementById('st-ai-save').addEventListener('click', async ()=>{
      try{
        await API.post('/api/strategies', {action:'create', name:s.name, type:s.type, params:s.params, desc:s.desc});
        toast('策略已保存'); document.getElementById('st-ai-preview').classList.add('hidden'); document.getElementById('st-ai-input').value='';
        renderStrategies(); if(window.loadBtStrategies) loadBtStrategies();
      }catch(e){ toast(e.message, true); }
    });
    document.getElementById('st-ai-edit').addEventListener('click', ()=> openEditor({name:s.name, type:s.type, params:s.params}));
  }catch(e){ toast(e.message, true); }
  finally{ btn.disabled = false; btn.textContent = '✨ 解析为策略'; }
});

document.getElementById('st-cancel').addEventListener('click', ()=>document.getElementById('st-editor').classList.add('hidden'));

async function saveStrategy(){
  const name = document.getElementById('st-name').value.trim();
  if(!name){ toast('请输入策略名称', true); return; }
  const type = document.getElementById('st-type').value;
  const paramKeys = STRATEGY_PARAM_FIELDS[type] || [];
  const params = {};
  for(const key of paramKeys){
    const el = document.getElementById('st-' + key);
    if (el) params[key] = parseFloat(el.value);
  }
  try{
    if(stEditing)
      await API.post('/api/strategies', {action:'update', id:stEditing.id, name, type, params});
    else
      await API.post('/api/strategies', {action:'create', name, type, params});
    toast('已保存'); document.getElementById('st-editor').classList.add('hidden'); renderStrategies();
  }catch(e){ toast(e.message, true); }
}
document.getElementById('st-save').addEventListener('click', saveStrategy);

async function renderStrategies(){
  try{
    const list = ((await API.get('/api/strategies')).items)||[];
    if(!list.length){ window.VibeUtils.setHTML(document.getElementById('st-list'), '<div class="card"><div class="label">暂无策略，点右上角新建</div></div>'); return; }
    window.VibeUtils.setHTML(document.getElementById('st-list'), list.map(s=>{
      const ps = Object.entries(s.params||{}).map(([k,v])=>'<span class="tag">' + esc(k) + '=' + esc(v) + '</span>').join('');
      const label = STRATEGY_METADATA[s.type]?.name || s.type;
      return '<div class="card">' +
'        <div class="label">' + label + '</div>' +
'        <div class="value" style="font-size:16px">' + esc(s.name||'') + '</div>' +
'        <div class="sub">' + ps + '</div>' +
'        <div style="margin-top:10px" class="row-actions">' +
'          <button class="btn" data-action="editSt" data-id="' + esc(s.id||'') + '">编辑</button>' +
'          <button class="btn danger" data-action="delSt" data-id="' + esc(s.id||'') + '">删除</button>' +
'          <button class="btn primary" data-action="useSt" data-id="' + esc(s.id||'') + '">去回测</button>' +
'        </div>' +
'      </div>';
    }).join(''));
    window._strats = list;
  }catch(e){ toast('加载策略失败:'+e.message, true); }
}

function editSt(id){ openEditor((window._strats||[]).find(s=>s.id===id)); }

async function delSt(id){
  if(!confirm('确认删除该策略？')) return;
  try{ await API.post('/api/strategies', {action:'delete', id}); toast('已删除'); renderStrategies(); }
  catch(e){ toast(e.message, true); }
}

function useSt(id){
  document.querySelector('.nav-btn[data-view="backtest"]').click();
  setTimeout(()=>{ document.getElementById('bt-strategy').value = id; }, 100);
}

document.addEventListener('click', e => {
  const btn = e.target.closest('[data-action]');
  if(!btn) return;
  const action = btn.dataset.action;
  const id = btn.dataset.id;
  if(action === 'editSt' && id) editSt(id);
  else if(action === 'delSt' && id) delSt(id);
  else if(action === 'useSt' && id) useSt(id);
  else if(action === 'editCp' && id) editConversion(id);
  else if(action === 'delCp' && id) delConversion(id);
  else if(action === 'activateCp' && id) setConversionStatus(id, 'active');
  else if(action === 'pauseCp' && id) setConversionStatus(id, 'paused');
});

/* ── A股转换策略池（仅个股 00/30/60/68） ─────────────────────── */
let cpEditing = null;
const CP = { tab: 'legacy' };

function setupStrategyTabs() {
  const tabs = document.getElementById('st-tabs');
  if (!tabs || tabs.dataset.bound) return;
  tabs.dataset.bound = '1';
  tabs.addEventListener('click', (e) => {
    const t = e.target.closest('.cf-tab');
    if (!t) return;
    CP.tab = t.dataset.stTab || 'legacy';
    tabs.querySelectorAll('.cf-tab').forEach((x) => x.classList.toggle('active', x === t));
    const legacy = document.getElementById('st-legacy-pane');
    const conv = document.getElementById('st-conversion-pane');
    const isConv = CP.tab === 'conversion';
    if (legacy) legacy.classList.toggle('hidden', isConv);
    if (conv) conv.classList.toggle('hidden', !isConv);
    document.getElementById('st-new')?.classList.toggle('hidden', isConv);
    document.getElementById('cp-new')?.classList.toggle('hidden', !isConv);
    if (isConv) renderConversionPool();
    else renderStrategies();
  });
  document.getElementById('cp-new')?.addEventListener('click', () => {
    resetConversionForm();
    document.getElementById('cp-name')?.focus();
  });
  document.getElementById('cp-save')?.addEventListener('click', saveConversion);
  document.getElementById('cp-reset')?.addEventListener('click', resetConversionForm);
}
setupStrategyTabs();

function resetConversionForm() {
  cpEditing = null;
  const set = (id, v) => { const el = document.getElementById(id); if (el) el.value = v; };
  set('cp-name', '');
  set('cp-style', 'rotation');
  set('cp-status', 'draft');
  set('cp-symbols', '');
  set('cp-linked-strategy', '');
  set('cp-linked-assembled', '');
  set('cp-desc', '');
}

function editConversion(id) {
  const row = (window._cpItems || []).find((x) => x.id === id);
  if (!row) return;
  cpEditing = row;
  const set = (id, v) => { const el = document.getElementById(id); if (el) el.value = v == null ? '' : v; };
  set('cp-name', row.name || '');
  set('cp-style', row.style || 'custom');
  set('cp-status', row.status || 'draft');
  set('cp-symbols', (row.symbols || []).join(','));
  set('cp-linked-strategy', row.linked_strategy_id || '');
  set('cp-linked-assembled', row.linked_assembled || '');
  set('cp-desc', row.desc || '');
  document.getElementById('cp-name')?.focus();
}

async function saveConversion() {
  const name = (document.getElementById('cp-name')?.value || '').trim();
  if (!name) { toast('请输入转换策略名称', true); return; }
  const symbols = String(document.getElementById('cp-symbols')?.value || '')
    .split(/[,，\s]+/).map((s) => s.trim()).filter(Boolean);
  const payload = {
    action: 'upsert',
    item: {
      id: cpEditing?.id,
      name,
      style: document.getElementById('cp-style')?.value || 'custom',
      status: document.getElementById('cp-status')?.value || 'draft',
      symbols,
      linked_strategy_id: document.getElementById('cp-linked-strategy')?.value || '',
      linked_assembled: document.getElementById('cp-linked-assembled')?.value || '',
      desc: document.getElementById('cp-desc')?.value || '',
      market: 'A_SHARE',
      tags: ['conversion', 'ashare'],
    },
  };
  try {
    await API.post('/api/strategies/conversion_pool', payload);
    toast('已写入转换策略池');
    resetConversionForm();
    renderConversionPool();
  } catch (e) {
    toast(e.message || String(e), true);
  }
}

async function delConversion(id) {
  if (!confirm('确认从转换策略池删除？')) return;
  try {
    await API.post('/api/strategies/conversion_pool', { action: 'delete', id });
    toast('已删除');
    if (cpEditing?.id === id) resetConversionForm();
    renderConversionPool();
  } catch (e) {
    toast(e.message || String(e), true);
  }
}

async function setConversionStatus(id, status) {
  try {
    await API.post('/api/strategies/conversion_pool', { action: 'set_status', id, status });
    toast('状态 → ' + status);
    renderConversionPool();
  } catch (e) {
    toast(e.message || String(e), true);
  }
}

async function renderConversionPool() {
  const listEl = document.getElementById('cp-list');
  const meta = document.getElementById('cp-meta');
  if (!listEl) return;
  try {
    const d = await API.get('/api/strategies/conversion_pool');
    const items = d.items || [];
    window._cpItems = items;
    if (meta) {
      meta.textContent = 'A股 · ' + (d.n != null ? d.n : items.length) + ' 条'
        + (d.by_status ? (' · ' + Object.entries(d.by_status).map(([k, v]) => k + '=' + v).join(' ')) : '');
    }
    if (!items.length) {
      window.VibeUtils.setHTML(listEl, '<div class="card"><div class="label">转换池为空 · 填写 A 股策略后保存</div></div>');
      return;
    }
    window.VibeUtils.setHTML(listEl, items.map((s) => {
      const sym = (s.symbols || []).map((c) => '<span class="tag">' + esc(c) + '</span>').join('') || '<span class="hint">未绑个股</span>';
      return '<div class="card">'
        + '<div class="label">' + esc(s.style || '') + ' · ' + esc(s.status || '') + ' · 个股</div>'
        + '<div class="value" style="font-size:16px">' + esc(s.name || '') + '</div>'
        + '<div class="sub">' + sym + (s.desc ? (' · ' + esc(s.desc)) : '') + '</div>'
        + '<div style="margin-top:10px" class="row-actions">'
        + '<button class="btn" data-action="editCp" data-id="' + esc(s.id || '') + '">编辑</button>'
        + '<button class="btn" data-action="activateCp" data-id="' + esc(s.id || '') + '">激活</button>'
        + '<button class="btn" data-action="pauseCp" data-id="' + esc(s.id || '') + '">暂停</button>'
        + '<button class="btn danger" data-action="delCp" data-id="' + esc(s.id || '') + '">删除</button>'
        + '</div></div>';
    }).join(''));
  } catch (e) {
    toast('加载转换策略池失败:' + (e.message || e), true);
  }
}

// 进入策略页时：按当前 tab 刷新
const _renderStrategiesOrig = renderStrategies;
renderStrategies = async function renderStrategiesWrapped() {
  setupStrategyTabs();
  if (CP.tab === 'conversion') return renderConversionPool();
  return _renderStrategiesOrig();
};
