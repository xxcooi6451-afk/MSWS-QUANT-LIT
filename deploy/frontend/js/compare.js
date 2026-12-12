// S3 价值闭环：Run 对比/谱系/版本页（views/compare.html 专用）
// 依赖加载顺序：utils.js → core.js → 本文件（esc 依赖 window.VibeUtils）
// 复用 core.js：API.get（Bearer/cookie 双通道 + 15s 超时 + 401 强制重认证）、
//               toast/fmt/esc/pctCls/drawLine（净值叠加曲线）

// 401/403 → 跳回主界面（app.html 的解锁层在那里；本页无解锁 UI）
function authFail(e){
  if(e && (e.status === 401 || e.status === 403)){
    toast('鉴权失效，正在返回主界面登录…', true);
    location.href = '/';
    return true;
  }
  return false;
}

async function loadRuns(){
  // 运行下拉：复用回测历史端点（加载兼作本页鉴权探测）
  try{
    const h = (await API.get('/api/backtest/history')).items || [];
    const opts = h.map(x =>
      `<option value="${esc(x.id||'')}">${esc(x.id||'')} · ${esc(x.symbol||'')}/${esc(x.strategy||'')} · ${x.total_return!=null ? fmt(x.total_return,1)+'%' : '-'}</option>`).join('');
    window.VibeUtils.setHTML($('#cmp-a'), opts || '<option value="">（暂无回测记录）</option>');
    window.VibeUtils.setHTML($('#cmp-b'), opts || '<option value="">（暂无回测记录）</option>');
    if(h.length > 1) $('#cmp-b').selectedIndex = 1;   // 默认相邻两条，便于对比
  }catch(e){
    if(!authFail(e)) toast('加载回测记录失败：' + (e.message||''), true);
  }
}

function badge(ok, label){
  if(ok === null || ok === undefined) return `<span class="rc-badge rc-unknown">❓ ${label} 未知</span>`;
  return ok ? `<span class="rc-badge rc-ok">✅ ${label} 一致</span>`
            : `<span class="rc-badge rc-no">❌ ${label} 不同</span>`;
}

// 根因结论：三层指纹（参数/配置/数据）+ 指标差异，给出可读的因果判定
function rootCauseText(rc, d){
  if(d.identical) return '两次回测完全一致（指标/净值/交易三层均无差异）。';
  const md = (d.metric_diffs||[]).length;
  const paramChanged = rc.params_equal === false;
  const cfgChanged = rc.config_equal === false;
  if(!paramChanged && !cfgChanged && rc.data_equal === false)
    return '配置与参数一致、数据指纹不同 → 差异源于数据集变化。';
  if(!paramChanged && !cfgChanged)
    return '配置与参数一致（数据指纹未知）但结果有差异 → 疑似引擎版本或非确定性执行，建议检查 engine_version。';
  if(md === 0)
    return '配置或参数有变动，但指标无差异 → 变动未影响指标表现。';
  if(paramChanged)
    return '策略参数不同 → 指标差异主要源于参数变化。';
  return '参数一致、配置不同 → 指标差异源于回测区间/费率/引擎版本等配置。';
}

async function runDiff(){
  const a = $('#cmp-a').value, b = $('#cmp-b').value;
  if(!a || !b){ toast('请先选择两个 run', true); return; }
  if(a === b){ toast('请选择两个不同的 run', true); return; }
  const btn = $('#cmp-run'); btn.disabled = true;
  $('#cmp-status').textContent = '⏳ 对比中…';
  try{
    const d = await API.get('/api/backtest/diff?a=' + encodeURIComponent(a) + '&b=' + encodeURIComponent(b));
    renderDiff(d);
    $('#cmp-status').textContent = '';
  }catch(e){
    $('#cmp-status').textContent = '';
    // 400（数据损坏/非法）/404（未找到）/500 服务端错误统一提示
    if(!authFail(e)) toast('❌ 对比失败：' + (e.message||''), true);
  }
  btn.disabled = false;
}

function renderDiff(d){
  const rc = d.root_cause || {};
  const nd = d.nav_diff || {};
  $('#cmp-result').classList.remove('hidden');
  // 摘要卡片
  const items = [
    ['对比结果', d.identical ? '✅ 完全一致' : '⚠️ 存在差异', d.identical ? 'up' : 'down'],
    ['指标差异数', String((d.metric_diffs||[]).length), ((d.metric_diffs||[]).length) ? 'down' : ''],
    ['净值最大偏差', fmt(nd.max_abs_deviation, 6), (nd.max_abs_deviation > 1e-6) ? 'down' : ''],
    ['净值对比点数', fmt(nd.points, 0), ''],
  ];
  window.VibeUtils.setHTML($('#cmp-summary'), items.map(i =>
    `<div class="card"><div class="label">${i[0]}</div><div class="value ${i[2]}">${i[1]}</div></div>`).join(''));
  // 根因层徽标 + 结论
  window.VibeUtils.setHTML($('#cmp-rootcause'), badge(rc.params_equal, '参数 parameter_hash') +
    badge(rc.config_equal, '配置 config_hash') +
    badge(rc.data_equal, '数据 dataset_sha256') +
    `<p class="hint" style="margin:10px 0 0">${esc(rootCauseText(rc, d))}</p>` +
    `<p class="hint" style="font-size:11px;word-break:break-all;margin-top:6px">config_hash A=${esc(rc.config_hash_a||'-')} · B=${esc(rc.config_hash_b||'-')}</p>`);
  // 指标差异表
  const md = d.metric_diffs || [];
  window.VibeUtils.setHTML($('#cmp-metrics'), '<tr><th>指标</th><th>A</th><th>B</th><th>Δ(B−A)</th></tr>' +
    (md.map(m => `<tr><td>${esc(m.metric)}</td><td>${m.a==null?'-':fmt(m.a,4)}</td><td>${m.b==null?'-':fmt(m.b,4)}</td><td class="${m.delta==null?'':pctCls(m.delta)}">${m.delta==null?'缺失':fmt(m.delta,6)}</td></tr>`).join('') ||
     '<tr><td colspan="4" class="hint">无指标差异（均在容差 1e-6 内）</td></tr>'));
  // 净值统计
  window.VibeUtils.setHTML($('#cmp-navstats'), `<div class="card"><div class="label">最大绝对偏差</div><div class="value">${fmt(nd.max_abs_deviation,6)}</div></div>` +
    `<div class="card"><div class="label">序列长度</div><div class="value" style="color:var(--${nd.length_mismatch?'red':'green'})">${nd.length_mismatch?'不一致':'一致'}</div></div>` +
    `<div class="card"><div class="label">Run A</div><div class="value" style="font-size:12px;word-break:break-all">${esc(d.run_a||'-')}</div></div>` +
    `<div class="card"><div class="label">Run B</div><div class="value" style="font-size:12px;word-break:break-all">${esc(d.run_b||'-')}</div></div>`);
  drawNavOverlay(d.run_a, d.run_b);
  // 交易差异（date:side:qty 键）
  const td = d.trade_diff || {};
  const ta = td.only_in_a || [], tb = td.only_in_b || [];
  window.VibeUtils.setHTML($('#cmp-trades'), '<tr><th>仅 A 有（date:side:qty）</th><th>仅 B 有（date:side:qty）</th></tr>' +
    `<tr><td>${ta.map(x=>esc(x)).join('<br>') || '<span class="hint">无</span>'}</td><td>${tb.map(x=>esc(x)).join('<br>') || '<span class="hint">无</span>'}</td></tr>`);
}

// 净值叠加曲线：两 run 的结果端点取 nav 序列，复用 drawLine（带图例）
async function drawNavOverlay(a, b){
  const canvas = $('#cmp-nav');
  try{
    const [ra, rb] = await Promise.all([
      API.get('/api/backtest/result?id=' + encodeURIComponent(a)),
      API.get('/api/backtest/result?id=' + encodeURIComponent(b)),
    ]);
    const ser = r => (r.nav||[]).map(p => [
      (p && typeof p === 'object') ? (p.date||'') : '',
      (p && typeof p === 'object') ? p.value : Number(p)]);
    drawLine(canvas, [
      {data: ser(ra), color:'#4f7cff', label:'A · ' + a},
      {data: ser(rb), color:'#e5a04b', label:'B · ' + b},
    ], {decimals:2});
  }catch(e){
    if(authFail(e)) return;
    canvas.width = canvas.offsetWidth || 600;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#8b94a7'; ctx.font = '13px sans-serif';
    ctx.fillText('净值序列不可用（run 结果加载失败：' + (e.message||'') + '）', 16, canvas.height/2);
  }
}

async function loadLineage(){
  const rid = $('#cmp-a').value;
  if(!rid){ toast('请先选择 Run A', true); return; }
  const box = $('#cmp-chain');
  window.VibeUtils.setHTML(box, '<span class="hint">⏳ 查询谱系…</span>');
  try{
    const r = await API.get('/api/backtest/lineage?id=' + encodeURIComponent(rid));
    const c = r.chain || [];
    window.VibeUtils.setHTML(box, c.length
      ? c.map(x => `<span class="lg-node${x===rid?' lg-cur':''}">${esc(x)}</span>`)
          .join('<span class="lg-arrow">→</span>') +
        `<span class="hint" style="margin-left:8px">（共 ${c.length} 代，最右为当前 run）</span>`
      : '<span class="hint">该 run 无谱系记录（无同配置前驱）</span>');
  }catch(e){
    window.VibeUtils.setHTML(box, '<span class="hint down">谱系查询失败：' + esc(e.message||'') + '</span>');
    if(!authFail(e)) toast('❌ 谱系查询失败：' + (e.message||''), true);
  }
}

async function loadVersions(){
  const st = $('#cmp-st').value.trim();
  if(!st){ toast('请输入 strategy_type', true); return; }
  try{
    const v = (await API.get('/api/backtest/versions?strategy_type=' + encodeURIComponent(st))).items || [];
    window.VibeUtils.setHTML($('#cmp-versions'), '<tr><th>run_id</th><th>created</th><th>parameter_hash</th><th>config_hash</th><th>parent_run_id</th></tr>' +
      (v.map(x => `<tr><td>${esc(x.run_id||'')}</td><td>${esc(x.created||'')}</td>` +
        `<td title="${esc(x.parameter_hash||'')}">${esc(String(x.parameter_hash||'').slice(0,12))}…</td>` +
        `<td title="${esc(x.config_hash||'')}">${esc(String(x.config_hash||'').slice(0,12))}…</td>` +
        `<td>${esc(x.parent_run_id||'（根）')}</td></tr>`).join('') ||
       '<tr><td colspan="5" class="hint">该策略类型暂无版本记录</td></tr>'));
  }catch(e){
    if(!authFail(e)) toast('❌ 版本查询失败：' + (e.message||''), true);
  }
}

$('#cmp-run').addEventListener('click', runDiff);
$('#cmp-lineage').addEventListener('click', loadLineage);
$('#cmp-st-btn').addEventListener('click', loadVersions);
$('#cmp-st').addEventListener('keydown', e => { if(e.key === 'Enter'){ e.preventDefault(); loadVersions(); } });
loadRuns();
