// @ts-check
function authFail(e){
  if(e && (e.status === 401 || e.status === 403)){
    toast('鉴权失效，正在返回主界面登录…', true);
    location.href = '/';
    return true;
  }
  return false;
}

function methodBadge(m){
  const name = String(m || 'GET').toUpperCase();
  return '<span class="method ' + (name === 'POST' ? 'post' : 'get') + '">' + esc(name) + '</span>';
}

function authTag(auth){
  return auth
    ? '<span class="auth-tag yes" title="需 Authorization: Bearer 或 auth_token cookie">🔒 需令牌</span>'
    : '<span class="auth-tag no">公开</span>';
}

async function loadAuthStatus(){
  const mode = $('#as-mode'), tok = $('#as-token'),
        csrf = $('#as-csrf'), inj = $('#as-inject');
  try{
    const s = await fetch('/api/auth/status', {headers:{'Cache-Control':'no-cache'}})
      .then(r=>r.json()).catch(()=>null);
    if(s && s.auth_required === false){
      mode.textContent = '已禁用';
      mode.className = 'value up';
      tok.textContent = '无需令牌';
      inj.textContent = '自动放行';
      inj.className = 'value';
    } else {
      const injected = !!authToken();
      mode.textContent = 'Bearer';
      tok.textContent = s && s.token_set ? '已配置' : '未配置';
      inj.textContent = injected ? '已注入' : '待解锁';
      inj.className = 'value ' + (injected ? 'up' : 'down');
    }
  }catch(e){
    mode.textContent = '未知';
    tok.textContent = '-';
    inj.textContent = '-';
  }
  csrf.textContent = csrfToken() ? '已就绪' : '未下发';
}

async function loadEndpoints(){
  let items = [];
  try{
    const d = await API.get('/api/endpoints');
    items = d.items || [];
  }catch(e){
    if(authFail(e)) return;
    window.VibeUtils.setHTML($('#catalog'), '<span class="hint down">端点目录加载失败：' + esc(e.message || '') + '</span>');
    return;
  }
  const groups = {};
  items.forEach(it=>{
    const g = it.group || '其他';
    (groups[g] = groups[g] || []).push(it);
  });
  const order = ['系统','鉴权','设置','策略','数据','股票池','回测','板块','热点','组合','阿祖','审计','其他'];
  const names = Object.keys(groups).sort((a,b)=>{
    const ia = order.indexOf(a), ib = order.indexOf(b);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
  });
  window.VibeUtils.setHTML($('#ep-list'), items
    .map(it=>'<option value="' + esc(it.path || '') + '">').join(''));
  $('#cat-meta').textContent = '共 ' + items.length + ' 个端点 · ' + names.length + ' 个分组';
  window.VibeUtils.setHTML($('#catalog'), names.map(g=>
    '<div class="panel reveal"><h3>' + esc(g) + '<span class="ep-count">' + groups[g].length + ' 个</span></h3>' +
    '<div class="table-wrap"><table><thead><tr><th style="width:72px">方法</th><th>路径</th><th>说明</th><th style="width:92px">鉴权</th></tr></thead><tbody>' +
    groups[g].map(it=>
      '<tr class="ep-row" data-method="' + esc(it.method || 'GET') + '" data-path="' + esc(it.path || '') + '">' +
      '<td>' + methodBadge(it.method) + '</td>' +
      '<td><code>' + esc(it.path || '') + '</code></td>' +
      '<td class="ep-desc">' + esc(it.desc || '') + '</td>' +
      '<td>' + authTag(it.auth) + '</td></tr>'
    ).join('') +
    '</tbody></table></div></div>'
  ).join(''));
  $all('.ep-row').forEach(tr=>tr.addEventListener('click', ()=>{
    fillTester(tr.dataset.path, tr.dataset.method);
  }));
}

function fillTester(path, method){
  const m = String(method || 'GET').toUpperCase();
  $('#req-method').value = m;
  $('#req-path').value = path || '';
  $('#req-body').classList.toggle('hidden', m !== 'POST');
  $('#req-path').focus();
  window.scrollTo({top: 0, behavior: 'smooth'});
}

async function sendRequest(){
  const method = $('#req-method').value;
  const rawPath = ($('#req-path').value || '').trim();
  if(!rawPath){ toast('请输入请求路径', true); return; }
  if(!rawPath.startsWith('/api/')){ toast('路径需以 /api/ 开头', true); return; }
  let body = null;
  if(method === 'POST'){
    const txt = ($('#req-body').value || '').trim();
    if(txt){
      try{ body = JSON.parse(txt); }
      catch(e){ toast('请求体不是合法 JSON', true); return; }
    }
  }
  const btn = $('#req-send');
  btn.disabled = true;
  $('#req-meta').textContent = '⏳ 请求中 ' + method + ' ' + rawPath;
  const t0 = performance.now();
  try{
    const url = rawPath + (rawPath.includes('?') ? '&' : '?') + '_=' + Date.now();
    const hdrs = authHeaders();
    if(method === 'POST'){
      hdrs['Content-Type'] = 'application/json';
      const csrf = csrfToken();
      if(csrf) hdrs['X-CSRF-Token'] = csrf;
    }
    const r = await fetch(url, {
      method, headers: hdrs, credentials: 'same-origin',
      body: method === 'POST' ? JSON.stringify(body || {}) : undefined,
    });
    const ms = Math.round(performance.now() - t0);
    const text = await r.text();
    let pretty = text;
    try{ pretty = JSON.stringify(JSON.parse(text), null, 2); }catch(e){}
    $('#req-response').classList.remove('hidden');
    $('#req-response').textContent = 'HTTP ' + r.status + ' · ' + ms + 'ms\n\n' + (pretty || '（空响应）');
    window.VibeUtils.setHTML($('#req-meta'), methodBadge(method) + ' <code>' + esc(rawPath) + '</code> → ' +
      '<span class="' + (r.ok ? 'up' : 'down') + '">HTTP ' + r.status + '</span> · ' + ms + 'ms · ' + pretty.length + ' 字符');
    if(r.ok && rawPath.startsWith('/api/auth/')) loadAuthStatus();
    if(r.status === 401 || r.status === 403){
      toast('鉴权失效，正在返回主界面登录…', true);
      setTimeout(()=>{ location.href = '/'; }, 900);
    }
  }catch(e){
    $('#req-response').classList.remove('hidden');
    $('#req-response').textContent = '请求失败：' + (e.message || '');
    $('#req-meta').textContent = '✗ 请求失败';
  }finally{
    btn.disabled = false;
  }
}

$('#req-send').addEventListener('click', sendRequest);
$('#req-method').addEventListener('change', ()=>{
  $('#req-body').classList.toggle('hidden', $('#req-method').value !== 'POST');
});
$('#req-path').addEventListener('keydown', e=>{
  if(e.key === 'Enter'){ e.preventDefault(); sendRequest(); }
});
loadAuthStatus();
loadEndpoints();
