// 聊天 · 阿祖（多会话 + localStorage 持久化）
const CHAT_KEY = 'vibe_chats_v1';
let chats = loadChats(), curChat = chats[0] ? chats[0].id : null;

function loadChats(){
  try{ return JSON.parse(localStorage.getItem(CHAT_KEY)||'[]'); }catch(e){ return []; }
}
function saveChats(){
  // Round 10 audit: 截断每会话消息数 + 总字节上限，避免 localStorage 爆掉
  const capped = chats.slice(0,20).map(c => ({
    ...c,
    messages: (c.messages || []).slice(-100)
  }));
  let payload = JSON.stringify(capped);
  // 单次会话过大时进一步截断（按字节）
  while(payload.length > 4_000_000 && capped.length){
    capped[0].messages = capped[0].messages.slice(-50);
    payload = JSON.stringify(capped);
  }
  try {
    localStorage.setItem(CHAT_KEY, payload);
  } catch (e) {
    // QuotaExceededError → 丢弃最旧会话
    if (capped.length > 1) {
      capped.shift();
      try { localStorage.setItem(CHAT_KEY, JSON.stringify(capped)); } catch (_) {}
    }
  }
}
function getChat(){ return chats.find(c=>c.id===curChat); }

function refreshSessionList(){
  const sel = $('#chat-sessions');
  window.VibeUtils.setHTML(sel, chats.map(c=>`<option value="${esc(c.id)}" ${c.id===curChat?'selected':''}>${esc(c.title)}</option>`).join(''));
  if(!chats.length) window.VibeUtils.setHTML(sel, '<option value="">（暂无会话）</option>');
}
function newChat(){
  const c = {id:'c'+Date.now(), title:'新对话 '+new Date().toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'}), messages:[]};
  chats.unshift(c); curChat = c.id; saveChats(); refreshSessionList(); renderChat();
}
function renderChat(){
  const box = $('#chat-box'); window.VibeUtils.setHTML(box, '');
  const c = getChat();
  if(!c || !c.messages.length){
    window.VibeUtils.setHTML(box, '<div class="msg bot">你好，我是阿祖 👋 你的 AI 交易助手。\n可以问我行情、策略思路、回测解读，例如：\n · 帮我分析贵州茅台的走势\n · 双均线和 MACD 哪个更适合震荡市？</div>');
    return;
  }
  c.messages.forEach(m=>{
    const d = document.createElement('div');
    d.className = 'msg '+(m.role==='user'?'user':'bot');
    window.VibeUtils.setHTML(d, esc(m.content)+`<span class="time">${esc(m.time||'')}</span>`);
    box.appendChild(d);
  });
  box.scrollTop = box.scrollHeight;
}
async function ensureLlmReady(){
  try{
    const s = await API.get('/api/settings');
    if(s && s.api_key_set === false){
      return 'API Key 未配置：请到「设置」填写后保存（密钥不落盘，服务重启后需重填，或设置环境变量 OPENAI_API_KEY）';
    }
  }catch(_){ /* 设置探测失败时仍尝试发送，由 /api/chat 返回具体错误 */ }
  return '';
}

async function sendChat(){
  const ta = $('#chat-text'), text = ta.value.trim();
  if(!text) return;
  if(!getChat()) newChat();
  const c = getChat();
  const time = new Date().toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'});
  c.messages.push({role:'user', content:text, time, date:today()});
  if(c.messages.length===1) c.title = text.slice(0,16);
  ta.value=''; saveChats(); refreshSessionList(); renderChat();
  const btn = $('#btn-send'); btn.disabled = true; btn.textContent = '阿祖回答中…';
  const box = $('#chat-box');
  const bubble = document.createElement('div');
  bubble.className = 'msg bot'; bubble.textContent = '';
  box.appendChild(bubble);
  const hl = setInterval(()=>{
    bubble.style.opacity = bubble.style.opacity==='0.65' ? '1' : '0.65';
    box.scrollTop = box.scrollHeight;
  }, 400);
  let reply = '';
  try{
    const missingKey = await ensureLlmReady();
    if(missingKey) throw new Error(missingKey);
    // 首包含工具注入，放宽到 60s；流式空闲另有 30s 看门狗
    const _ctrl = new AbortController();
    const _to = setTimeout(() => _ctrl.abort(), 60000);
    let resp;
    try {
      // 鉴权修复：流式接口不能走 API.post（需要逐块读 body 流），
      // 手动携带 Bearer + CSRF，与其余业务请求保持一致
      const _hdrs = authHeaders({'Content-Type':'application/json'});
      const _csrf = csrfToken();
      if(_csrf) _hdrs['X-CSRF-Token'] = _csrf;
      resp = await fetch('/api/chat', {
        method:'POST', headers:_hdrs,
        body: JSON.stringify({message:text, history:c.messages.slice(-21,-1)}),
        signal: _ctrl.signal, credentials:'same-origin'
      });
    } finally { clearTimeout(_to); }
    if(!resp.ok || !resp.body){
      // 与 core.js chk() 行为对齐：401/403 触发强制重认证，而非裸报 HTTP 状态码
      if(resp.status === 401 || resp.status === 403){
        forceReauth(resp.status === 401 ? '鉴权失效（HTTP 401）' : '权限不足（HTTP 403）').catch(()=>{});
        throw new Error('鉴权失效，请重新解锁后再发送');
      }
      let detail = '';
      try{
        const j = await resp.json();
        detail = (j && (j.error || j.message)) || '';
      }catch(_){ /* ignore non-json body */ }
      if(detail) throw new Error(detail);
      throw new Error('HTTP '+resp.status);
    }
    // 卡死修复：reader.read() 空闲看门狗——30s 无数据即中断并提示，防 UI 无限等待
    const reader = VibeSSE.readWithWatchdog(resp.body.getReader(), 30000);
    const decoder = new TextDecoder('utf-8');
    let buf = '';
    while(true){
      const {done, value} = await reader.next();
      if(done) break;
      buf += decoder.decode(value, {stream:true});
      const parts = buf.split('\n\n'); buf = parts.pop();
      for(const part of parts){
        const line = part.trim();
        if(!line.startsWith('data:')) continue;
        const data = line.slice(5).trim();
        if(data === '[DONE]') continue;
        try{
          const j = JSON.parse(data);
          if(j.error) throw new Error(j.error);
          if(j.delta){ reply += j.delta; bubble.textContent = reply; box.scrollTop = box.scrollHeight; }
        }catch(e){ if(e.message && !e.message.startsWith('Unexpected')) throw e; }
      }
    }
    if(!reply) reply = '（阿祖没有回复内容）';
  }catch(e){
    reply = reply || '❌ ' + (e.name === 'IdleTimeoutError' ? '响应中断（长时间无数据），请重试' : e.message);
    bubble.textContent = reply;
    bubble.style.borderColor = 'var(--red)';
  }
  clearInterval(hl); bubble.style.opacity = '1';
  c.messages.push({role:'assistant', content:reply,
                   time:new Date().toLocaleTimeString('zh-CN',{hour:'2-digit',minute:'2-digit'})});
  saveChats(); renderChat();
  btn.disabled = false; btn.textContent = '发送 ⏎'; ta.focus();
}
$('#btn-send').addEventListener('click', sendChat);
$('#btn-new-chat').addEventListener('click', newChat);
$('#chat-sessions').addEventListener('change', e=>{ curChat = e.target.value; renderChat(); });
$('#chat-text').addEventListener('keydown', e=>{ if(e.key==='Enter' && !e.shiftKey){ e.preventDefault(); sendChat(); }});
refreshSessionList(); renderChat();

/* 历史归档：把当前所有会话按消息日期同步到服务器存档 */
function today(){ return new Date().toLocaleDateString('sv-SE'); }
function syncArchive(){
  // 走 API.post 以携带鉴权 Bearer + CSRF 头
  API.post('/api/chat_archive', {action:'save', chats}).catch(()=>{});
}

/* 历史归档弹窗 */
async function openArchive(){
  $('#arch-modal').classList.remove('hidden');
  const daysBox = $('#arch-days');
  window.VibeUtils.setHTML(daysBox, '<div class="label" style="color:var(--muted)">加载中…</div>');
  try{
    const r = await API.post('/api/chat_archive', {action:'list'});
    const days = r.days || [];
    if(!days.length){ window.VibeUtils.setHTML(daysBox, '<div class="label" style="color:var(--muted)">暂无归档</div>'); return; }
    window.VibeUtils.setHTML(daysBox, days.map(d=>
      `<div class="arch-day" data-date="${d.date}">${d.date}<span class="sub">${d.chats} 个会话 · ${d.messages} 条消息</span>`+
      `<span class="arch-del" data-date="${d.date}" title="删除该日归档">🗑</span></div>`).join(''));
    daysBox.querySelectorAll('.arch-day').forEach(el=>
      el.addEventListener('click', e=>{
        if(e.target.classList.contains('arch-del')) return;
        loadArchiveDay(el.dataset.date, el);
      }));
    daysBox.querySelectorAll('.arch-del').forEach(el=>
      el.addEventListener('click', async e=>{
        e.stopPropagation();
        const date = el.dataset.date;
        if(!confirm(`确定删除 ${date} 的聊天归档？该操作不可恢复。`)) return;
        try{
          await API.post('/api/chat_archive', {action:'delete', date});
          toast('已删除 '+date+' 的归档');
          window.VibeUtils.setHTML($('#arch-view'), '<div class="label" style="color:var(--muted)">← 点左侧日期查看当天的对话存档</div>');
          openArchive();
        }catch(err){ toast('删除失败: '+err.message, 1); }
      }));
  }catch(e){ window.VibeUtils.setHTML(daysBox, '<div class="label" style="color:var(--red)">加载失败: '+esc(e.message)+'</div>'); }
}
async function loadArchiveDay(date, el){
  $('#arch-days').querySelectorAll('.arch-day').forEach(x=>x.classList.toggle('active', x===el));
  const view = $('#arch-view');
  window.VibeUtils.setHTML(view, '<div class="label" style="color:var(--muted)">加载中…</div>');
  try{
    const r = await API.post('/api/chat_archive', {action:'day', date});
    const head = `<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">`+
      `<span class="label" style="color:var(--muted)">📅 ${date}</span>`+
      `<button class="btn" id="arch-export">⬇ 导出 Markdown</button></div>`;
    window.VibeUtils.setHTML(view, head + ((r.chats||[]).map(c=>
      `<div class="arch-chat-title">💬 ${esc(c.title)}</div>` +
      c.messages.map(m=>`<div class="msg ${m.role==='user'?'user':'bot'}">${esc(m.content)}<span class="time">${esc(m.time||'')}</span></div>`).join('')
    ).join('') || '<div class="label" style="color:var(--muted)">该日无内容</div>'));
    $('#arch-export').addEventListener('click', ()=>exportArchiveMarkdown(date, r.chats||[]));
    view.scrollTop = 0;
  }catch(e){ window.VibeUtils.setHTML(view, '<div class="label" style="color:var(--red)">加载失败: '+esc(e.message)+'</div>'); }
}
$('#btn-archive').addEventListener('click', openArchive);
$('#arch-close').addEventListener('click', ()=>$('#arch-modal').classList.add('hidden'));
$('#arch-modal').addEventListener('click', e=>{ if(e.target.id==='arch-modal') $('#arch-modal').classList.add('hidden'); });

function exportArchiveMarkdown(date, chats){
  let md = `# ${date} 聊天记录\n\n`;
  for(const c of chats){
    md += `## ${c.title}\n\n`;
    for(const m of c.messages){
      const who = m.role==='user' ? '🧑 我' : '🤖 阿祖';
      md += `**${who}${m.time ? ' · '+m.time : ''}**\n\n${m.content}\n\n`;
    }
  }
  const blob = new Blob([md], {type:'text/markdown;charset=utf-8'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `聊天记录_${date}.md`;
  a.click();
  URL.revokeObjectURL(a.href);
  toast('已导出 '+date+' 的聊天记录');
}

async function searchArchive(){
  const q = $('#arch-search').value.trim();
  if(!q){ toast('请输入搜索关键词', 1); return; }
  const view = $('#arch-view');
  window.VibeUtils.setHTML(view, '<div class="label" style="color:var(--muted)">搜索中…</div>');
  $('#arch-days').querySelectorAll('.arch-day').forEach(x=>x.classList.remove('active'));
  try{
    const r = await API.post('/api/chat_archive', {action:'search', q, scope:($('#arch-scope')||{}).value||'all'});
    const rs = r.results || [];
    if(!rs.length){ window.VibeUtils.setHTML(view, `<div class="label" style="color:var(--muted)">没有找到包含「${esc(q)}」的对话</div>`); return; }
    window.VibeUtils.setHTML(view, `<div class="label" style="color:var(--muted);margin-bottom:8px">「${esc(q)}」共 ${rs.length} 条结果${rs.length>=100?'（仅显示前 100 条）':''}，点击可跳转当日归档</div>` +
      rs.map(x=>`<div class="arch-hit" data-date="${x.date}">
        <div class="arch-hit-head">${x.date} · ${esc(x.title)} · ${x.role?(x.role==='user'?'🧑':'🤖'):'💬'} ${x.time||''}</div>
        <div class="arch-hit-body">${esc(x.snippet)}</div></div>`).join(''));
    view.querySelectorAll('.arch-hit').forEach(el=>
      el.addEventListener('click', ()=>{
        const dayEl = $('#arch-days').querySelector(`.arch-day[data-date="${el.dataset.date}"]`);
        loadArchiveDay(el.dataset.date, dayEl);
        if(dayEl) dayEl.scrollIntoView({block:'nearest'});
      }));
    view.scrollTop = 0;
  }catch(e){ window.VibeUtils.setHTML(view, '<div class="label" style="color:var(--red)">搜索失败: '+esc(e.message)+'</div>'); }
}
$('#arch-search-btn').addEventListener('click', searchArchive);
$('#arch-search').addEventListener('keydown', e=>{ if(e.key==='Enter'){ e.preventDefault(); searchArchive(); }});

/* L-3 补漏：登出/强制重认证 → 清空内存会话并重渲染（localStorage 由 core.js _fullReset 清理），
   避免登出后切回聊天页仍能看到历史对话 */
document.addEventListener('auth:reset', ()=>{
  chats = []; curChat = null;
  refreshSessionList(); renderChat();
});

syncArchive();
