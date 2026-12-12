// W3.7 数据源状态指示器
// 用途：侧边栏显示当前可用的 Provider（akshare / tushare / tencent）

const PROVIDER_LABELS = {
  stockdb: { name: 'stockdb', desc: '仙子本地库（推荐回测）', color: '#1abc9c' },
  akshare: { name: 'akshare', desc: 'A 股首选（免费）', color: '#2ebd6e' },
  tushare: { name: 'tushare', desc: 'A 股备援（需 token）', color: '#e5a04b' },
  tencent: { name: 'tencent', desc: '腾讯财经（兜底）', color: '#4f7cff' },
  tdx: { name: 'tdx', desc: '通达信本地 vipdoc（不复权）', color: '#16a085' },
  csv_snapshot: { name: 'csv', desc: 'CSV 快照（离线）', color: '#9b59b6' },
  cached_tencent: { name: 'cached', desc: '缓存层', color: '#8b94a7' }
};

async function refreshDataSources() {
  const el = $('#data-sources');
  if (!el) return;
  window.VibeUtils.setHTML(el, '<span class="hint">⏳ 检测数据源…</span>');
  try {
    const data = await API.get('/api/data/sources');
    renderDataSources(el, data);
  } catch (e) {
    window.VibeUtils.setHTML(el, `<span class="hint down">🔴 数据源 API 不可用：${esc(e.message)}</span>`);
  }
}

function renderDataSources(container, data) {
  const providers = data.providers || [];
  const active = data.active || providers[0] || '?';
  if (!providers.length) {
    window.VibeUtils.setHTML(container, '<span class="hint down">⚠️ 无可用数据源</span>');
    return;
  }
  const chips = providers.map(p => {
    const meta = PROVIDER_LABELS[p] || { name: p, desc: '', color: '#8b94a7' };
    const isActive = (p === active);
    return `<span class="provider-chip ${isActive ? 'active' : ''}"
                  title="${esc(meta.desc)}"
                  style="--chip-color:${meta.color}">
              <span class="dot"></span>${esc(meta.name)}
              ${isActive ? '<span class="active-mark">主</span>' : ''}
            </span>`;
  }).join('');
  window.VibeUtils.setHTML(container, `<div class="provider-chips">${chips}</div>
    <div class="hint" style="margin-top:6px">活跃：<b>${esc(active)}</b></div>`);
}

window.refreshDataSources = refreshDataSources;

// 进入设置页或启动时自动刷新
let _dsTimer = null;
function _startDsPolling(){
  if(_dsTimer) clearInterval(_dsTimer);
  _dsTimer = setInterval(() => {
    if (document.visibilityState === 'visible') refreshDataSources();
  }, 30000);  // 30s 自动刷新（隐藏页签暂停，避免刷审计日志）
}
document.addEventListener('DOMContentLoaded', () => {
  refreshDataSources();
  _startDsPolling();
});
// 隐藏→可见切换时复位定时器，避免后台堆积多次回调
document.addEventListener('visibilitychange', () => {
  if(document.visibilityState === 'visible') _startDsPolling();
});
