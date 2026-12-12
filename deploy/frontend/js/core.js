// @ts-check
// 公共工具：API 封装、导航、提示、画板
// ── 鉴权：localStorage 缓存 Bearer token，自动注入所有业务请求 ──
// HIGH-4: httpOnly cookie 优先（XSS 无法读取），localStorage 作为后备降级
/** @returns {string} */
function authToken(){ try{ return localStorage.getItem('auth_token') || ''; }catch(e){ return ''; } }
/**
 * @param {Record<string, string>} [extra]
 * @returns {Record<string, string>}
 */
function authHeaders(extra={}){
  const h = Object.assign({}, extra);
  const t = authToken();
  if(t) h['Authorization'] = 'Bearer ' + t;
  return h;
}
// HIGH-3: 从 cookie 读取 CSRF token（浏览器自动管理）
/** @returns {string} */
function csrfToken(){
  const match = document.cookie.match(/\bcsrftoken=([^;]+)/);
  return match ? match[1] : '';
}
const API = {
  async get(url, opts){
    const timeoutMs = (opts && opts.timeoutMs) || 15000;
    const ctrl = new AbortController();
    const to = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const r = await fetch(url, {headers: authHeaders(), signal: ctrl.signal});
      return chk(r);
    } catch(e){
      if(e && (e.name === 'AbortError' || /aborted/i.test(String(e.message||'')))){
        throw new Error(`请求超时（${Math.round(timeoutMs/1000)}s）`);
      }
      throw e;
    } finally {
      clearTimeout(to);
    }
  },
  async post(url, body, opts){
    const timeoutMs = (opts && opts.timeoutMs) || 15000;
    const ctrl = new AbortController();
    const to = setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      // HIGH-3: POST 请求附送 CSRF Double-Submit token
      const hdrs = authHeaders({'Content-Type':'application/json'});
      const csrf = csrfToken();
      if(csrf) hdrs['X-CSRF-Token'] = csrf;
      const r = await fetch(url, {method:'POST', headers:hdrs, body:JSON.stringify(body||{}), signal: ctrl.signal, credentials:'same-origin'});
      return chk(r);
    } catch(e){
      if(e && (e.name === 'AbortError' || /aborted/i.test(String(e.message||'')))){
        throw new Error(`请求超时（${Math.round(timeoutMs/1000)}s）`);
      }
      throw e;
    } finally {
      clearTimeout(to);
    }
  }
};
async function chk(r){
  // CSRF 失败是 403，但不是鉴权失效；先读 body 再决定是否 forceReauth
  if((r.status === 401 || r.status === 403) && !String(r.url).endsWith('/api/auth/status')){
    const j = await r.clone().json().catch(()=>({}));
    if(r.status === 403 && j && j.error === 'csrf_error'){
      const err = new Error('csrf_error');
      err.status = 403;
      err.response = r;
      err.payload = j;
      throw err;
    }
    const err = new Error('unauthorized');
    err.status = r.status;
    err.response = r;
    forceReauth(r.status === 401 ? '鉴权失效（HTTP 401）' : '权限不足（HTTP 403）')
      .catch(()=>{});
    throw err;
  }
  const j = await r.json().catch(()=>({error:'响应不是 JSON'}));
  if(!r.ok || j.error){
    const err = new Error(j.error || ('HTTP '+r.status));
    err.status = r.status;
    throw err;
  }
  return j;
}
// ── 解锁层（跨机/手动录入 token 用） ──
function showUnlock(){
  const o = document.getElementById('unlock-overlay');
  if(!o || !o.classList.contains('hidden')) return;
  o.classList.remove('hidden');
  const t = document.getElementById('unlock-token');
  if(t) t.focus();
}
function hideUnlock(){
  const o = document.getElementById('unlock-overlay');
  if(o) o.classList.add('hidden');
  const m = document.getElementById('unlock-msg');
  if(m) m.textContent = '';
}
// L-3: 主界面显隐（登出/重认证时切回 unlock-modal 并隐藏业务视图）
function hideApp(){
  const main = document.getElementById('app-main');
  if(main) main.style.display = 'none';
}
function showApp(){
  const main = document.getElementById('app-main');
  if(main) main.style.display = '';
}

// L-3: 彻底清残留（cookie + localStorage + sessionStorage + 业务缓存）
async function _fullReset(){
  try{ await fetch('/api/auth/logout', {method:'POST', credentials:'include'}); }catch(_){}
  try{ localStorage.removeItem('auth_token'); }catch(_){}
  try{ sessionStorage.clear(); }catch(_){}
  // 清前端自存缓存（避免业务数据在登出后仍可见）
  try{ localStorage.removeItem('vb_cache_nav'); }catch(_){}
  try{ localStorage.removeItem('vb_cache_settings'); }catch(_){}
  // L-3 补漏：聊天记录（vibe_chats_v1）也是业务数据，登出后不得残留
  try{ localStorage.removeItem('vibe_chats_v1'); }catch(_){}
  // 通知 chat.js 清空内存会话（内存变量无法从外部直接清理）
  try{ document.dispatchEvent(new CustomEvent('auth:reset')); }catch(_){}
}

// L-3: 登出（用户主动）
async function logout(){
  try{ await fetch('/api/auth/logout', {method:'POST', credentials:'include'}); }catch(_){}
  await _fullReset();
  hideApp();
  showUnlock();
  toast('已登出');
}

// L-3: 强制重认证（token 过期 / 运维强制）
async function forceReauth(reason){
  try{ await fetch('/api/auth/reauth', {method:'POST', credentials:'include'}); }catch(_){}
  await _fullReset();
  hideApp();
  showUnlock();
  toast('请重新输入 Token: ' + (reason || '鉴权失效'), true);
}

async function tryToken(tok){
  const clean = String(tok||'').trim();
  if(clean.length < 16){ toast('Token 格式不正确（至少 16 位）', true); return false; }
  // HIGH-4: 必须设置 httpOnly cookie 成功（防 XSS 盗取）
  try {
    const r = await fetch('/api/auth/cookie', {
      method:'POST', credentials:'include',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({token: clean})
    });
    if(!r.ok){
      const m = document.getElementById('unlock-msg');
      if(m) m.textContent = '❌ Token 无效（HTTP ' + r.status + '）';
      toast('Token 无效', true);
      return false;
    }
  } catch(e){
    const m = document.getElementById('unlock-msg');
    if(m) m.textContent = '❌ 网络错误：' + e.message;
    return false;
  }
  // localStorage 保留作为 fallback（同源 XSS 仍可读，但 cookie 是主路径）
  localStorage.setItem('auth_token', clean);
  try{
    await API.get('/api/strategies');
    hideUnlock();
    showApp();
    toast('🔓 已解锁');
    return true;
  }catch(e){
    // cookie 应已生效，业务再 401 → 强制重认证
    await _fullReset();
    const m = document.getElementById('unlock-msg');
    if(m) m.textContent = '❌ Token 无效：' + (e.message || '');
    toast('Token 无效', true);
    return false;
  }
}
async function initAuth(){
  // 1) 探测鉴权状态：本机返回 auth_required + token_set
  try{
    const s = await fetch('/api/auth/status', {headers:{'Cache-Control':'no-cache'}})
      .then(r=>r.json()).catch(()=>null);
    if(s && s.auth_required === false){ hideUnlock(); showApp(); return; }   // 鉴权已禁用
  }catch(e){}
  // 2) 用 cookie 实测业务接口（localStorage 不再兜底）。
  //    失败 → 清全部残留 + 显示 unlock
  try{
    await API.get('/api/strategies');
    hideUnlock(); showApp();
  }catch(e){
    if(e && (e.status === 401 || e.status === 403)){
      // 鉴权失效：清 cookie + localStorage + 提示重认证
      await _fullReset();
      showUnlock();
    } else {
      // 网络错误等：保留现状，仅显示 unlock 让用户重试
      showUnlock();
    }
  }
}
function toast(msg, bad){
  const t = document.getElementById('toast');
  if (!t) return;
  t.textContent = msg; t.style.borderColor = bad ? 'var(--red)' : 'var(--green)';
  t.classList.add('show'); setTimeout(()=>t.classList.remove('show'), 2600);
}
/** @param {string} s @returns {Element | null} */
function $(s){ return document.querySelector(s); }
/** @param {string} s @returns {Element[]} */
function $all(s){ return Array.from(document.querySelectorAll(s)); }
// F-4：复用 utils.js 的 esc，避免散落实现漂移（hotspot.js 已统一）
/** @param {unknown} s @returns {string} */
function esc(s){ return window.VibeUtils.esc(s); }
/** @param {number | null | undefined} n @param {number} [d] @returns {string} */
function fmt(n, d=2){ return n==null?'-':Number(n).toLocaleString('zh-CN',{minimumFractionDigits:d, maximumFractionDigits:d}); }
/** @param {number} n @returns {'up' | 'down' | ''} */
function pctCls(n){ return n>0?'up':(n<0?'down':''); }

// ── 主题（TSP 风格亮/暗）────────────────────────────────
const THEME_KEY = 'vibe-theme';
/** @returns {'dark'|'light'} */
function getTheme(){
  try { return localStorage.getItem(THEME_KEY) === 'light' ? 'light' : 'dark'; }
  catch(e){ return 'dark'; }
}
/** @param {'dark'|'light'} theme */
function applyTheme(theme){
  const root = document.documentElement;
  if(theme === 'dark') root.classList.add('dark');
  else root.classList.remove('dark');
  root.dataset.theme = theme;
  window.dispatchEvent(new CustomEvent('theme:change', {detail:{theme}}));
}
/** @param {'dark'|'light'} theme */
function setTheme(theme){
  try { localStorage.setItem(THEME_KEY, theme); } catch(e){ /* ignore */ }
  applyTheme(theme);
}
/** @returns {'dark'|'light'} */
function toggleTheme(){
  const next = getTheme() === 'dark' ? 'light' : 'dark';
  setTheme(next);
  return next;
}
applyTheme(getTheme());
const _themeBtn = document.getElementById('btn-theme');
if(_themeBtn) _themeBtn.addEventListener('click', ()=> toggleTheme());

// ── 侧栏分组折叠 ────────────────────────────────────────
const NAV_GROUP_KEY = 'vibe-nav-groups';
function loadNavGroupState(){
  try { return JSON.parse(localStorage.getItem(NAV_GROUP_KEY) || '{}') || {}; }
  catch(e){ return {}; }
}
function saveNavGroupState(state){
  try { localStorage.setItem(NAV_GROUP_KEY, JSON.stringify(state)); } catch(e){ /* ignore */ }
}
(function initNavGroups(){
  const state = loadNavGroupState();
  $all('.nav-group').forEach(g=>{
    const id = g.getAttribute('data-nav-group') || '';
    if(id && state[id] === false){
      g.classList.add('collapsed');
      const t = g.querySelector('.nav-group-toggle');
      if(t) t.setAttribute('aria-expanded', 'false');
    }
    const toggle = g.querySelector('.nav-group-toggle');
    if(!toggle) return;
    toggle.addEventListener('click', ()=>{
      const collapsed = g.classList.toggle('collapsed');
      toggle.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
      if(id){
        const next = loadNavGroupState();
        next[id] = !collapsed;
        saveNavGroupState(next);
      }
    });
  });
})();

// 导航切换（仅 data-view 按钮；外链 href 保持默认）
function showView(viewName){
  const v = String(viewName || '');
  if(!v) return false;
  const targetView = document.getElementById('view-'+v);
  if(!targetView) return false;
  $all('.nav-btn').forEach(x=>{
    if(x.dataset.view === v) x.classList.add('active');
    else x.classList.remove('active');
  });
  $all('.view').forEach(el=>el.classList.remove('active'));
  targetView.classList.add('active');
  const navBtn = document.querySelector('.nav-btn[data-view="'+v+'"]');
  const group = navBtn && navBtn.closest('.nav-group');
  if(group && group.classList.contains('collapsed')){
    group.classList.remove('collapsed');
    const t = group.querySelector('.nav-group-toggle');
    if(t) t.setAttribute('aria-expanded', 'true');
  }
  const hooks = {backtest:()=>{loadBtStrategies();loadBtHistory();}, strategy:()=>renderStrategies(),
                  portfolio:()=>loadPortfolio(), settings:()=>loadSettings(),
                  radar:()=>initRadar(), capital_flow:()=>{window.initCapitalFlow && window.initCapitalFlow();},
                  sector:()=>loadSector(), pool:()=>loadPools(),
                  tear_sheet:()=>{window.initTearSheet && window.initTearSheet();},
                  risk_dashboard:()=>{window.RiskDashboard && window.RiskDashboard.init && window.RiskDashboard.init();},
                  extended_metrics:()=>{
                    window.initExtendedMetrics && window.initExtendedMetrics();
                    window.initBatchEvaluate && window.initBatchEvaluate();
                    window.initTaskHistory && window.initTaskHistory();
                    window.initFactorDiagnostics && window.initFactorDiagnostics();
                  },
                  factor_templates:()=>{window.initFactorTemplates && window.initFactorTemplates();},
                  research:()=>{window.VibeResearch && window.VibeResearch.init && window.VibeResearch.init();},
                  valuation:()=>{window.VibeValuation && window.VibeValuation.init && window.VibeValuation.init();},
                  theme_radar:()=>{
                    window.ThemeRadar && window.ThemeRadar.init && window.ThemeRadar.init();
                    window.ThemeRadarV2 && window.ThemeRadarV2.initEmbedded && window.ThemeRadarV2.initEmbedded();
                  },
                  theme_v2:()=>{
                    window.ThemeRadarV2 && window.ThemeRadarV2.initPage && window.ThemeRadarV2.initPage();
                  }
};
  if(hooks[v]) hooks[v]();
  document.dispatchEvent(new CustomEvent('view:change', {detail:{view:v}}));
  return true;
}
window.VibeNav = { show: showView };

$all('.nav-btn').forEach(b=>b.addEventListener('click', (ev)=>{
  if(!b.dataset.view) return; // 外链
  ev.preventDefault();
  showView(b.dataset.view);
}));

// 健康检查
API.get('/api/health').then(()=>{
  $('#health').textContent = '服务在线'; $('#health').classList.add('ok');
}).catch(()=>{
  $('#health').textContent = '服务离线'; $('#health').classList.add('bad');
});

// 解锁层事件 + 登出 + 启动鉴权初始化
// （原 app.html 底部内联脚本违反 CSP script-src 'self' 被浏览器整块拦截，
//   登出按钮与 Enter 提交实际失效；统一迁移至此，并消除与内联版本的重复注册）
const _unlockSave = document.getElementById('unlock-save');
if(_unlockSave) _unlockSave.addEventListener('click', ()=>{
  tryToken((document.getElementById('unlock-token')||{}).value);
});
const _unlockClear = document.getElementById('unlock-clear');
if(_unlockClear) _unlockClear.addEventListener('click', async ()=>{
  await _fullReset();   // 服务端登出 + 清 cookie/localStorage + 清业务缓存（含聊天记录）
  const ti = document.getElementById('unlock-token'); if(ti) ti.value = '';
  const m = document.getElementById('unlock-msg'); if(m) m.textContent = '';
  // 注意：不 hideUnlock——解锁层保持可见，避免 forceReauth 后（app-main 已隐藏）点清除出现无入口的空白页
  toast('已清除所有凭证，请重新解锁');
});
const _logoutBtn = document.getElementById('btn-logout');
if(_logoutBtn) _logoutBtn.addEventListener('click', ()=>{ logout(); });
const _tokenInput = document.getElementById('unlock-token');
if(_tokenInput) _tokenInput.addEventListener('keydown', e=>{
  if(e.key === 'Enter'){ e.preventDefault(); if(_unlockSave) _unlockSave.click(); }
});
initAuth();

// 简易画布折线图（支持图例）
function drawLine(canvas, series, opts={}){
  if(!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width = canvas.offsetWidth || 600;
  const H = canvas.height;
  ctx.clearRect(0,0,W,H);
  const all = series.flatMap(s=>s.data.map(p=>p[1])).filter(v=>v!=null);
  if(!all.length){ ctx.fillStyle='#8b94a7'; ctx.font='13px sans-serif'; ctx.fillText('暂无数据', W/2-30, H/2); return; }
  let min = Math.min(...all), max = Math.max(...all);
  if(min===max){ min*=0.99; max*=1.01; }
  // 图例占位：带 label 的系列在顶部绘制图例，加高上边距避免与曲线重叠
  const hasLegend = series.some(s=>s.label);
  const pad = {l:56,r:14,t:hasLegend?28:14,b:22};
  // 修复：x 轴按每条系列自身长度缩放，多系列长度不一致时不再压扁/溢出画布
  const x = (i,n) => pad.l + (W-pad.l-pad.r) * (n<=1 ? 0 : i/(n-1));
  const y = v => pad.t + (H-pad.t-pad.b) * (1-(v-min)/(max-min));
  ctx.strokeStyle = '#2a3243'; ctx.fillStyle = '#8b94a7'; ctx.font='11px sans-serif';
  for(let g=0; g<=4; g++){
    const v = min + (max-min)*g/4, yy = y(v);
    ctx.beginPath(); ctx.moveTo(pad.l,yy); ctx.lineTo(W-pad.r,yy); ctx.stroke();
    ctx.fillText(fmt(v, opts.decimals!==undefined?opts.decimals:0), 4, yy+4);
  }
  series.forEach((s,i)=>{
    const n = s.data.length;
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.8; ctx.beginPath();
    s.data.forEach((p,ii)=> ii?ctx.lineTo(x(ii,n),y(p[1])):ctx.moveTo(x(ii,n),y(p[1])));
    ctx.stroke();
  });
  // 图例：带 label 的系列绘制在顶部（回测"策略/基准"、归因三因子等场景）
  if(hasLegend){
    ctx.font = '11px sans-serif';
    let lx = pad.l;
    series.forEach(s=>{
      if(!s.label) return;
      ctx.strokeStyle = s.color; ctx.lineWidth = 2.6;
      ctx.beginPath(); ctx.moveTo(lx, 8); ctx.lineTo(lx+14, 8); ctx.stroke();
      ctx.fillStyle = '#e6e9f0';
      ctx.fillText(s.label, lx+18, 12);
      lx += 18 + ctx.measureText(s.label).width + 16;
    });
  }
}
// 简易饼图
function drawPie(canvas, items){
  if(!canvas) return;
  const ctx = canvas.getContext('2d');
  const W = canvas.width = canvas.offsetWidth || 400;
  const H = canvas.height;
  ctx.clearRect(0,0,W,H);
  const total = items.reduce((s,i)=>s+i.value,0);
  if(!total) return;
  const cx = 90, cy = H/2, r = Math.min(70, H/2-10);
  const cs = getComputedStyle(document.documentElement);
  const colors = [
    cs.getPropertyValue('--accent').trim() || '#3b82f6',
    cs.getPropertyValue('--bear').trim() || '#12b76a',
    cs.getPropertyValue('--bull').trim() || '#f04438',
    cs.getPropertyValue('--warning').trim() || '#f79009',
    '#8b5cf6', '#14b8a6', '#eab308',
  ];
  const labelColor = cs.getPropertyValue('--fg-primary').trim() || '#fafafa';
  let a = -Math.PI/2;
  items.forEach((it,i)=>{
    const a2 = a + it.value/total*Math.PI*2;
    ctx.beginPath(); ctx.moveTo(cx,cy); ctx.arc(cx,cy,r,a,a2); ctx.closePath();
    ctx.fillStyle = colors[i%colors.length]; ctx.fill();
    a = a2;
  });
  ctx.font='12px sans-serif';
  items.forEach((it,i)=>{
    ctx.fillStyle = colors[i%colors.length]; ctx.fillRect(185, 20+i*22, 10, 10);
    ctx.fillStyle = labelColor;
    ctx.fillText(it.label+' '+fmt(it.value/total*100,1)+'%', 202, 29+i*22);
  });
}
