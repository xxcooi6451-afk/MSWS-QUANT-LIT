// 设置
async function loadSettings(){
  try{
    const s = await API.get('/api/settings');
    $('#set-model').value = s.model||'';
    $('#set-base').value = s.base_url||'';
    // api_key 不回显明文；仅用 api_key_set 提示是否已注入进程/环境变量
    const keyEl = $('#set-key');
    keyEl.value = '';
    keyEl.placeholder = s.api_key_set
      ? '已配置（留空保持；重启后需重填或设 OPENAI_API_KEY）'
      : '未配置 · 粘贴 sk-… 后保存';
    keyEl.classList.toggle('warn-empty', !s.api_key_set);
    const keyHint = $('#set-key-hint');
    if(keyHint){
      keyHint.textContent = s.api_key_set
        ? '当前进程已有密钥。密钥不落盘：服务重启后会丢失，除非设置 OPENAI_API_KEY / OPENAI_API_KEY_FILE。'
        : '未检测到 API Key。大模型聊天/多角色分析不可用，请填写后保存。';
      keyHint.style.color = s.api_key_set ? 'var(--muted)' : 'var(--red)';
    }
    $('#set-temp').value = s.temperature!=null?s.temperature:0.7;
    $('#set-prompt').value = s.system_prompt||'';
    $('#set-ds').value = s.data_source||'stockdb';
    $('#set-ds-url').value = s.data_source_url||'';
    $('#set-ds-key').value = '';
    $('#set-ds-key').placeholder = s.data_source_key ? '已配置（留空保持）' : '可选';
    $('#set-fast-model').value = s.fast_model||'';
    $('#set-deep-model').value = s.deep_model||'';
  }catch(e){ toast('读取设置失败：'+e.message, true); }
  loadFailures();
}

// P4-2：失败任务可视化
async function loadFailures(){
  try{
    const {items} = await API.get('/api/audit/failures?limit=50');
    // F-4：复用 utils.esc，不再内联转义实现（避免漂移）
    const esc = window.VibeUtils.esc;
    const tb = $('#fail-table tbody');
    window.VibeUtils.setHTML(tb, items.map(i=>{
      const t = i.ts_iso || new Date((i.ts||0)*1000).toLocaleString();
      const colour = i.status>=500 ? '#e74c3c' : '#e67e22';
      return `<tr><td>${esc(t)}</td><td>${esc(i.method)}</td><td>${esc(i.path)}</td>`+
             `<td style="color:${colour};font-weight:600">${esc(i.status)}</td>`+
             `<td>${i.ms??''}</td></tr>`;
    }).join(''));
    $('#fail-empty').textContent = items.length ? '' : '暂无失败记录（近 2 天内无 4xx/5xx）';
  }catch(e){ $('#fail-empty').textContent = '读取失败任务失败：'+e.message; }
}
$('#fail-refresh').addEventListener('click', loadFailures);

$('#set-save').addEventListener('click', async()=>{
  const body = {
    model:$('#set-model').value.trim(),
    base_url:$('#set-base').value.trim(),
    api_key:$('#set-key').value.trim(),
    temperature:parseFloat($('#set-temp').value),
    system_prompt:$('#set-prompt').value,
    data_source:$('#set-ds').value,
    data_source_url:$('#set-ds-url').value.trim(),
    data_source_key:$('#set-ds-key').value.trim(),
    fast_model:$('#set-fast-model').value.trim(),
    deep_model:$('#set-deep-model').value.trim()
  };
  try{
    await API.post('/api/settings', body);
    $('#set-msg').textContent = '✅ 已保存，立即生效';
    toast('设置已保存');
    loadSettings();
  }catch(e){
    $('#set-msg').textContent = '❌ '+e.message; toast(e.message, true);
  }
});

$('#set-llm-ping').addEventListener('click', async()=>{
  const msg = $('#set-msg');
  msg.textContent = '测试中…';
  const btn = $('#set-llm-ping');
  if(btn) btn.disabled = true;
  try{
    // 若输入框有新密钥，先保存再测，避免测到空进程密钥
    const typed = ($('#set-key').value || '').trim();
    if(typed){
      await API.post('/api/settings', {
        model:$('#set-model').value.trim(),
        base_url:$('#set-base').value.trim(),
        api_key: typed,
        temperature:parseFloat($('#set-temp').value),
        system_prompt:$('#set-prompt').value,
        data_source:$('#set-ds').value,
        data_source_url:$('#set-ds-url').value.trim(),
        data_source_key:$('#set-ds-key').value.trim(),
        fast_model:$('#set-fast-model').value.trim(),
        deep_model:$('#set-deep-model').value.trim()
      }, {timeoutMs: 20000});
    }
    // 独立长超时：不依赖可能被缓存的旧 API.post(15s)
    const ctrl = new AbortController();
    const to = setTimeout(() => ctrl.abort(), 90000);
    let r;
    try{
      const hdrs = authHeaders({'Content-Type':'application/json'});
      const csrf = csrfToken();
      if(csrf) hdrs['X-CSRF-Token'] = csrf;
      const resp = await fetch('/api/settings/llm_ping', {
        method:'POST', headers:hdrs, body:'{}',
        signal: ctrl.signal, credentials:'same-origin'
      });
      r = await chk(resp);
    }catch(e){
      if(e && (e.name === 'AbortError' || e.code === 20 || /aborted/i.test(String(e && e.message || '')))){
        throw new Error('请求超时（90s）：上游未在时限内返回');
      }
      throw e;
    }finally{
      clearTimeout(to);
    }
    if(r && r.ok){
      const listed = r.model_listed === false ? ' · ⚠模型未出现在 /models' : '';
      msg.textContent = `✅ 连通 ${r.model} · ${r.ms}ms · ${r.sample || '(空回复)'}${listed}`;
      toast('大模型连通正常');
      loadSettings();
    }else{
      throw new Error((r && r.error) || '连通失败');
    }
  }catch(e){
    const text = (e && e.message) || String(e);
    msg.textContent = '❌ ' + (/aborted/i.test(text) ? '请求超时：上游响应过慢或密钥/模型无效' : text);
    toast(msg.textContent.replace(/^❌\s*/, ''), true);
  }finally{
    if(btn) btn.disabled = false;
  }
});
