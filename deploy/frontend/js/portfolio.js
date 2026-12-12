// 投资组合
async function loadPortfolio(){
  try{
    const d = await API.get('/api/portfolio');
    renderPortfolio(d);
  }catch(e){ toast('加载组合失败：'+e.message, true); }
}

function renderPortfolio(d){
  const s = d.summary || {};
  window.VibeUtils.setHTML($('#pf-summary'), [
    ['总市值', fmt(s.market_value), ''],
    ['可用现金', fmt(s.cash), ''],
    ['总资产', fmt(s.total), ''],
    ['浮动盈亏', fmt(s.pnl), pctCls(s.pnl)],
    ['盈亏比例', fmt(s.pnl_pct)+'%', pctCls(s.pnl_pct)],
    ['今日变化', fmt(s.today_chg), pctCls(s.today_chg)]
  ].map(i=>`<div class="card"><div class="label">${i[0]}</div><div class="value ${i[2]}">${i[1]}</div></div>`).join(''));

  const hs = d.holdings || [];
  // HIGH-2 audit: 改用 data-action + data-code，JS 端用事件委托，不再内联 onclick
  window.VibeUtils.setHTML($('#pf-table'), '<tr><th>代码</th><th>名称</th><th>持仓</th><th>成本</th><th>现价</th><th>市值</th><th>盈亏</th><th>今日</th><th>操作</th></tr>' +
    (hs.map(h=>`<tr><td>${esc(h.code||'')}</td><td>${esc(h.name||'')}</td><td>${fmt(h.shares,0)}</td><td>${fmt(h.cost)}</td><td>${fmt(h.price)}</td>` +
      `<td>${fmt(h.value)}</td><td class="${pctCls(h.pnl)}">${fmt(h.pnl)} (${fmt(h.pnl_pct)}%)</td>` +
      `<td class="${pctCls(h.day_pct)}">${fmt(h.day_pct)}%</td>` +
      `<td><button class="btn danger" data-action="delHolding" data-code="${esc(h.code||'')}">卖出清仓</button></td></tr>`).join('') ||
      '<tr><td colspan="9" class="hint">暂无持仓，先在上方添加</td></tr>'));

  drawPie($('#pf-pie'),
    hs.map(h=>({label:h.name||h.code, value:h.value})).concat([{label:'现金', value:s.cash||0}]));

  const hist = (d.history||[]).map(p=>[p.date, p.total]);
  drawLine($('#pf-curve'), [{data:hist, color:'#2ebd6e', label:'总资产'}], {decimals:0});
}

async function addHolding(){
  const body = {
    action:'add',
    code:$('#pf-code').value.trim(),
    name:$('#pf-name').value.trim(),
    shares:parseFloat($('#pf-shares').value),
    cost:parseFloat($('#pf-cost').value)
  };
  if(!body.code || !body.shares){ toast('代码和股数必填', true); return; }
  try{
    await API.post('/api/portfolio', body);
    toast('已添加持仓');
    $('#pf-code').value=''; $('#pf-name').value=''; $('#pf-shares').value=''; $('#pf-cost').value='';
    loadPortfolio();
  }catch(e){ toast(e.message, true); }
}

// HIGH-2 audit: 私有 delHolding，不再挂 window，改为事件委托
async function delHolding(code){
  if(!confirm('确认卖出 '+' 全部持仓？')) return;
  try{ await API.post('/api/portfolio', {action:'remove', code}); toast('已清仓'); loadPortfolio(); }
  catch(e){ toast(e.message, true); }
}

// HIGH-2 audit: 事件委托——替代所有内联 onclick
document.addEventListener('click', e => {
  const btn = e.target.closest('[data-action]');
  if(!btn) return;
  const action = btn.dataset.action;
  if(action === 'delHolding'){
    const code = btn.dataset.code;
    if(code) delHolding(code);
  }
});

$('#pf-add').addEventListener('click', addHolding);
$('#pf-refresh').addEventListener('click', ()=>{ toast('正在刷新…'); loadPortfolio(); });
