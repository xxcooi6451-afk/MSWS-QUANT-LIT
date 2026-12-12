// 股票池工作台：题材日池 / 连板日池 / 交叉分析 / 回测 / 预测（题材≠连板）
(function(){
  let POOLS = {backtest:[], predict:[], theme:[], lianban:[]};
  let FLAT = [];
  let CUR = null;
  let THEME_CYCLE = null;
  let THEME_META = null;
  let THEME_DIGEST = {};
  let WS = 'theme';
  let THEME_AXIS = 'life';
  let ASOF = '';
  let LADDER_DATES = [];
  let CROSS_SCORE = null;
  let CROSS_BUCKET = 'priority';

  const WS_META = {
    theme: {
      title: '题材日池',
      blurb: '按日投影：定位 / 周期 / 情绪 · 与连板名单分开',
      hint: '选日加载快照；三轴切换后点选；KPI 跳转情绪池',
      modePill: '题材日池',
      dateHint: '选交易日即加载该日题材投影与板块天梯',
    },
    lianban: {
      title: '连板日池',
      blurb: '每日涨停天梯名单 · 含距今/整跌幅度',
      hint: '选交易日查看当日连板成员',
      modePill: '连板日池',
      dateHint: '选交易日切换日池；可点「同步连板日池」刷新近2周',
    },
    cross: {
      title: '交叉分析',
      blurb: '题材×连板个股评分 · 相关结论落到名单',
      hint: '按桶筛选：观察优先 / 确认续航 / 资金减分 / 高换手',
      modePill: '交叉分析',
      dateHint: '选交易日生成当日连板个股交叉评分',
    },
    backtest: {
      title: '回测池',
      blurb: '二板/三板涨停持续观测 · N突破从二板池筛选 · 亦可自建策略池回测寻优',
      hint: '日更观测池：累加二板/三板；N突破=二板观测∩形态监控突破；选中可看进入日至今涨跌',
    },
    predict: { title: '预测池', blurb: '绑定回测池后同步优化成果', hint: '可从关联回测池一键同步' },
  };
  const CROSS_BUCKET_META = {
    priority: { name: '观察优先', hint: 'A 档 · 确认且无资金/回流减分' },
    confirm: { name: '确认续航', hint: '确认池成员' },
    fund_penalty: { name: '资金减分', hint: '资出 / 天梯回流' },
    hot_turnover: { name: '高换手风险', hint: '换手≥20%' },
    all: { name: '全部连板', hint: '当日连板名单全量' },
  };
  const AXIS_META = {
    height: { id: 'theme_height', title: '高度 · 板数分层', hint: '一板…九板+（题材投影用高度，≠连板日池）' },
    role: { id: 'theme_role', title: '角色 · 题材定位', hint: '龙头 / 中军 / 跟风' },
    life: { id: 'theme_life', title: '情绪 · 生命周期', hint: '等待 / 确认 / 观察 / 大面 / 退潮' },
    dynamics: { id: 'theme_dynamics', title: '变化 · 跨日差分', hint: '天梯：回流/掉出/衰减 · 资金：回流/转出' },
    monitor: { id: 'theme_monitor', title: '监控 · N型/老鸭头', hint: '只读题材宇宙 → 写入监控池；与题材投影数据隔离' },
  };
  const LANE_POOL = {
    waiting: 'theme_life_waiting',
    confirmed: 'theme_life_confirmed',
    watch: 'theme_life_watch',
    da_mian: 'theme_life_da_mian',
    fade: 'theme_life_fade',
  };
  const LIANBAN_ROOT = 'bt_lianban_2w';

  function byId(id){ return FLAT.find(p=>p.id===id) || null; }

  function dayPoolId(ymd){
    return 'bt_lianban_' + String(ymd || '').replace(/-/g, '').slice(0, 8);
  }

  function isLianbanPool(p){
    if(!p) return false;
    if(String(p.id || '').indexOf('bt_lianban') === 0) return true;
    return (p.tags || []).indexOf('lianban') >= 0;
  }

  function effectiveKind(p){
    if(!p) return null;
    if(isLianbanPool(p)) return 'lianban';
    return p.kind;
  }

  function fillAsofSelect(){
    const sel = $('#pool-asof');
    if(!sel) return;
    const cur = ASOF || (LADDER_DATES.length ? LADDER_DATES[LADDER_DATES.length - 1] : '');
    window.VibeUtils.setHTML(sel, (LADDER_DATES || []).map(d =>
      '<option value="' + esc(d) + '"' + (d === cur ? ' selected' : '') + '>' + esc(d) + '</option>'
    ).join('') || '<option value="">暂无天梯日期</option>');
    if(cur){
      ASOF = cur;
      sel.value = cur;
    }
  }

  async function loadLadderDates(){
    try{
      const r = await API.get('/api/pools/ladder_dates?limit=40');
      LADDER_DATES = r.dates || [];
      if(!ASOF && r.latest) ASOF = r.latest;
      else if(ASOF && LADDER_DATES.indexOf(ASOF) < 0 && r.latest) ASOF = r.latest;
      fillAsofSelect();
    }catch(_e){
      LADDER_DATES = [];
      fillAsofSelect();
    }
  }

  function shiftAsof(delta){
    if(!LADDER_DATES.length) return;
    let i = LADDER_DATES.indexOf(ASOF);
    if(i < 0) i = LADDER_DATES.length - 1;
    i = Math.max(0, Math.min(LADDER_DATES.length - 1, i + delta));
    setAsof(LADDER_DATES[i], true);
  }

  function setAsof(ymd, apply){
    ASOF = String(ymd || '').slice(0, 10);
    const sel = $('#pool-asof');
    if(sel && ASOF) sel.value = ASOF;
    updateStatusLine();
    if(apply) return applyAsofToWorkspace();
    return Promise.resolve();
  }

  async function applyAsofToWorkspace(){
    if(WS === 'lianban'){
      const pid = dayPoolId(ASOF);
      if(byId(pid)) select(pid);
      else if(byId(LIANBAN_ROOT)){
        select(LIANBAN_ROOT);
        toast('该日连板池未导入，可点「同步连板日池」', true);
      } else {
        toast('请先同步连板日池', true);
      }
      renderLianbanKpis();
      return;
    }
    if(WS === 'theme'){
      await loadThemeDay(ASOF, false);
      return;
    }
    if(WS === 'cross'){
      await loadCrossScore(ASOF, false);
    }
  }

  async function loadThemeDay(asof, force){
    const ymd = String(asof || ASOF || '').slice(0, 10);
    if(!ymd){
      toast('请先选择交易日', true);
      return;
    }
    const st = $('#pool-status');
    if(st) st.textContent = '正在加载题材/板块 · ' + ymd + '…';
    const btn = $('#pool-sync-theme');
    if(btn){ btn.disabled = true; btn.textContent = '加载中…'; }
    try{
      const r = await API.post('/api/pools', {
        action: 'load_theme_day',
        asof: ymd,
        force: !!force,
      }, { timeoutMs: 180000 });
      ASOF = r.asof || ymd;
      fillAsofSelect();
      const dc = (r.dynamics && r.dynamics.counts) || {};
      toast('题材日 ' + ASOF + ' · '
        + (r.source === 'snapshot' ? '快照' : '已日更')
        + ' · 板块' + (r.concept_n || 0)
        + ' · 票' + (r.n_stocks || (r.counts && r.counts.stocks) || '—')
        + (dc.reclaim != null
          ? (' · 回流' + (dc.reclaim || 0) + '/掉出' + (dc.exit || 0) + '/衰减' + (dc.decay || 0))
          : '')
        + (dc.fund_in != null
          ? (' · 资回' + (dc.fund_in || 0) + '/资出' + (dc.fund_out || 0))
          : ''));
      await reload(true);
      // 默认打开根池或当前情绪轴，刷新属性区
      if(!CUR || !byId(CUR) || (byId(CUR) && byId(CUR).kind !== 'theme')){
        const axisRoot = (AXIS_META[THEME_AXIS] || AXIS_META.life).id;
        if(byId(axisRoot)) select(axisRoot);
        else if(byId('theme_root')) select('theme_root');
      } else {
        select(CUR);
      }
    }catch(e){
      toast(e.message, true);
      if(st) st.textContent = e.message;
    }finally{
      if(btn){ btn.disabled = false; btn.textContent = '强制日更题材日池'; }
      updateStatusLine();
    }
  }

  function updateStatusLine(){
    const st = $('#pool-status');
    const pill = $('#pool-mode-pill');
    const hint = $('#pool-datebar-hint');
    const meta = WS_META[WS] || WS_META.theme;
    if(pill) pill.textContent = meta.modePill || meta.title;
    if(hint) hint.textContent = meta.dateHint || meta.hint || '';
    if(!st) return;
    if(WS === 'theme'){
      const synced = THEME_META && THEME_META.asof;
      st.textContent = '题材日池 · ' + (ASOF || '—')
        + (synced ? (' · 已投影 asof ' + THEME_META.asof) : ' · 尚未加载')
        + ' · 定位/周期/情绪 ≠ 连板名单';
    } else if(WS === 'lianban'){
      const pid = dayPoolId(ASOF);
      const p = byId(pid);
      const n = p ? ((p.resolved && p.resolved.member_rows) || p.members || []).length : 0;
      st.textContent = '连板日池 · ' + (ASOF || '—')
        + (p ? (' · 已导入 ' + n + ' 只') : ' · 未导入该日')
        + ' · 涨停天梯名单 ≠ 题材日池';
    } else if(WS === 'cross'){
      const n = CROSS_SCORE ? (CROSS_SCORE.n || 0) : 0;
      const g = (CROSS_SCORE && CROSS_SCORE.grades) || {};
      st.textContent = '交叉分析 · ' + (ASOF || '—')
        + (CROSS_SCORE
          ? (' · ' + n + ' 只 · A' + (g.A || 0) + '/B' + (g.B || 0) + '/C' + (g.C || 0) + '/D' + (g.D || 0))
          : ' · 尚未评分')
        + ' · NOT_REAL_INTENT';
    } else {
      st.textContent = meta.blurb;
    }
  }

  function setWorkspace(ws, keepSel){
    WS = WS_META[ws] ? ws : 'theme';
    const wb = $('#pool-workbench');
    if(wb) wb.setAttribute('data-ws', WS);
    $all('#pool-subnav .pool-nav-btn').forEach(b => {
      b.classList.toggle('active', b.getAttribute('data-pool-ws') === WS);
    });
    const meta = WS_META[WS];
    const title = $('#pool-ws-title');
    const blurb = $('#pool-ws-blurb');
    const hint = $('#pool-tree-hint');
    const heading = $('#pool-tree-heading');
    if(title) title.textContent = meta.title;
    if(blurb) blurb.textContent = meta.blurb;
    if(hint) hint.textContent = WS === 'theme'
      ? (AXIS_META[THEME_AXIS] || AXIS_META.life).hint
      : meta.hint;
    if(heading) heading.textContent = WS === 'theme'
      ? (AXIS_META[THEME_AXIS] || AXIS_META.life).title
      : (WS === 'cross' ? '评分分桶' : (meta.title + (WS === 'lianban' ? '' : '结构')));
    $all('[data-pool-tree]').forEach(el => {
      el.classList.toggle('hidden', el.getAttribute('data-pool-tree') !== WS);
    });
    const axisTabs = $('#pool-axis-tabs');
    if(axisTabs) axisTabs.style.display = WS === 'theme' ? '' : 'none';
    $all('#pool-axis-tabs .pool-axis-btn').forEach(b => {
      b.classList.toggle('active', b.getAttribute('data-pool-axis') === THEME_AXIS);
    });
    const datebar = $('#pool-datebar');
    if(datebar) datebar.style.display = (WS === 'theme' || WS === 'lianban' || WS === 'cross') ? '' : 'none';
    const syncTheme = $('#pool-sync-theme');
    const syncMon = $('#pool-sync-monitor');
    const calibMon = $('#pool-calib-monitor');
    const paperMon = $('#pool-paper-monitor');
    const syncLb = $('#pool-sync-lianban');
    const syncObs = $('#pool-sync-obs');
    const syncCross = $('#pool-sync-cross');
    const syncStats = $('#pool-refresh-member-stats');
    const onMonitor = WS === 'theme' && THEME_AXIS === 'monitor';
    if(syncTheme) syncTheme.classList.toggle('hidden', WS !== 'theme' || THEME_AXIS === 'monitor');
    if(syncMon) syncMon.classList.toggle('hidden', !onMonitor);
    if(calibMon) calibMon.classList.toggle('hidden', !onMonitor);
    if(paperMon) paperMon.classList.toggle('hidden', !onMonitor);
    if(syncLb) syncLb.classList.toggle('hidden', WS !== 'lianban');
    if(syncObs) syncObs.classList.toggle('hidden', WS !== 'backtest');
    if(syncCross) syncCross.classList.toggle('hidden', WS !== 'cross');
    // 各尺寸统一可日更：进入日价 → 今日价
    if(syncStats) syncStats.classList.toggle('hidden', false);
    const ovTheme = $('#pool-overview');
    const ovMon = $('#pool-overview-monitor');
    const ovLb = $('#pool-overview-lianban');
    const ovCross = $('#pool-overview-cross');
    const themeLife = WS === 'theme' && THEME_AXIS !== 'monitor';
    const themeMon = WS === 'theme' && THEME_AXIS === 'monitor';
    if(ovTheme) ovTheme.classList.toggle('hidden', !themeLife);
    if(ovMon) ovMon.classList.toggle('hidden', !themeMon);
    if(ovLb) ovLb.classList.toggle('hidden', WS !== 'lianban');
    if(ovCross) ovCross.classList.toggle('hidden', WS !== 'cross');
    if(themeMon) renderMonitorKpis();
    const identity = $('#pool-identity');
    if(identity) identity.style.display = WS === 'theme' ? '' : 'none';
    const ed = $('#pool-editor');
    if(ed) ed.classList.toggle('hidden', WS === 'cross' || (WS !== 'theme' && WS !== 'lianban' && !CUR));
    if(WS === 'cross' && ed) ed.classList.add('hidden');
    updateStatusLine();
    renderTrees();
    if(WS === 'lianban'){
      renderLianbanKpis();
      if(!keepSel) applyAsofToWorkspace();
    }
    if(WS === 'cross'){
      renderCrossTrees();
      renderCrossDetail();
      if(!keepSel || !CROSS_SCORE) applyAsofToWorkspace();
      else {
        renderCrossKpis();
        updateStatusLine();
      }
      return;
    }
    const kindOk = (p) => p && (effectiveKind(p) === WS || (WS === 'lianban' && isLianbanPool(p)));
    const afterStats = () => {
      if(keepSel && CUR && kindOk(byId(CUR))) select(CUR);
      else if(CUR && !kindOk(byId(CUR))){
        CUR = null;
        if(ed) ed.classList.add('hidden');
        const detail = $('#pool-detail');
        if(detail) window.VibeUtils.setHTML(detail, '<div class="hint">选择左侧池节点查看详情</div>');
      }
    };
    // 先立刻选中/渲染，日更统计放到后台，避免右侧长期空白
    afterStats();
    Promise.resolve(ensureDailyMemberStats()).then(afterStats).catch(() => {});
  }

  function renderKpis(){
    const lanes = (THEME_META && THEME_META.counts && THEME_META.counts.lanes) || {};
    ['waiting','confirmed','watch','da_mian','fade'].forEach(k => {
      const el = $('#pool-kpi-' + k);
      if(el) el.textContent = lanes[k] != null ? String(lanes[k]) : '—';
    });
    const asof = $('#pool-id-asof');
    const ladder = $('#pool-id-ladder');
    const stocks = $('#pool-id-stocks');
    if(asof) asof.textContent = '题材 asof ' + ((THEME_META && THEME_META.asof) || '—');
    if(ladder) ladder.textContent = '投影高度源 ' + ((THEME_META && THEME_META.counts && THEME_META.counts.ladder) != null ? THEME_META.counts.ladder : '—');
    if(stocks) stocks.textContent = '题材票 ' + ((THEME_META && THEME_META.counts && THEME_META.counts.stocks) != null ? THEME_META.counts.stocks : '—');
    if(THEME_AXIS === 'monitor') renderMonitorKpis();
  }

  function monitorKpisFromStore(){
    const p = byId('theme_monitor');
    const resolved = (p && p.resolved) || {};
    const k = resolved.kpis || {};
    if(k.n_hits != null) return k;
    const rows = memberRowsForPool(p || {});
    const counts = resolved.counts_raw || {};
    let nTrig = 0, nDual = 0;
    rows.forEach(r => {
      if(r && r.stage === 'triggered') nTrig += 1;
      if(r && r.alt_patterns && r.alt_patterns.length) nDual += 1;
    });
    return {
      n_hits: rows.length,
      n_triggered: nTrig,
      n_dual: nDual,
      n_setup: counts.theme_mon_n_setup != null ? counts.theme_mon_n_setup
        : rows.filter(r => r && r.pattern === 'n_setup' && !r.weak).length,
      duck_break: counts.theme_mon_duck_break != null ? counts.theme_mon_duck_break
        : rows.filter(r => r && r.pattern === 'duck_break').length,
      weak: counts.theme_mon_weak != null ? counts.theme_mon_weak
        : rows.filter(r => r && (r.weak || r.pattern === 'n_setup' && Number(r.confidence) <= 0.4)).length,
    };
  }

  function renderMonitorKpis(){
    const k = monitorKpisFromStore();
    const set = (id, v) => { const el = $(id); if(el) el.textContent = String(v != null ? v : '—'); };
    set('#pool-mon-kpi-hits', k.n_hits != null ? k.n_hits : '—');
    set('#pool-mon-kpi-triggered', k.n_triggered != null ? k.n_triggered : '—');
    set('#pool-mon-kpi-n_setup', k.n_setup != null ? k.n_setup : '—');
    set('#pool-mon-kpi-duck_break', k.duck_break != null ? k.duck_break : '—');
    set('#pool-mon-kpi-weak', k.weak != null ? k.weak : '—');
    $all('.pool-kpi[data-mon-kpi]').forEach(el => {
      const key = el.getAttribute('data-mon-kpi');
      const map = {
        hits: 'theme_monitor',
        triggered: 'theme_mon_n_trigger',
        n_setup: 'theme_mon_n_setup',
        duck_break: 'theme_mon_duck_break',
        weak: 'theme_mon_weak',
      };
      el.classList.toggle('active', !!(CUR && map[key] === CUR));
    });
  }

  function renderLianbanKpis(){
    const pid = dayPoolId(ASOF);
    const p = byId(pid) || byId(LIANBAN_ROOT);
    const rows = p ? memberRowsForPool(p) : [];
    // 若选中日池存在则用日池行，否则根池按 board_date 过滤
    let dayRows = rows;
    if(p && p.id === LIANBAN_ROOT && ASOF){
      dayRows = rows.filter(r => String(r.board_date || r.date || '').slice(0, 10) === ASOF);
      if(!dayRows.length) dayRows = rows;
    }
    if(byId(pid)) dayRows = memberRowsForPool(byId(pid));
    const zt = dayRows.length;
    let maxLb = 0, ge2 = 0, ge3 = 0, dumpN = 0;
    dayRows.forEach(r => {
      const lb = Number(r.lbts || 0);
      if(lb > maxLb) maxLb = lb;
      if(lb >= 2) ge2 += 1;
      if(lb >= 3) ge3 += 1;
      if(r.dump_pct != null && Number(r.dump_pct) < 0) dumpN += 1;
    });
    const set = (id, v) => { const el = $(id); if(el) el.textContent = String(v); };
    set('#pool-lb-kpi-zt', byId(pid) || dayRows.length ? zt : '—');
    set('#pool-lb-kpi-max', zt ? maxLb : '—');
    set('#pool-lb-kpi-ge2', zt ? ge2 : '—');
    set('#pool-lb-kpi-ge3', zt ? ge3 : '—');
    set('#pool-lb-kpi-dump', zt ? dumpN : '—');
  }

  function renderCrossKpis(){
    const g = (CROSS_SCORE && CROSS_SCORE.grades) || {};
    const c = (CROSS_SCORE && CROSS_SCORE.counts) || {};
    const set = (id, v) => { const el = $(id); if(el) el.textContent = String(v); };
    const ready = !!(CROSS_SCORE && CROSS_SCORE.n != null);
    set('#pool-cross-kpi-n', ready ? (CROSS_SCORE.n || 0) : '—');
    set('#pool-cross-kpi-a', ready ? (g.A || 0) : '—');
    set('#pool-cross-kpi-b', ready ? (g.B || 0) : '—');
    set('#pool-cross-kpi-pri', ready ? (c.priority || 0) : '—');
    set('#pool-cross-kpi-pen', ready ? (c.fund_penalty || 0) : '—');
    $all('.pool-kpi[data-cross-kpi]').forEach(k => {
      const id = k.getAttribute('data-cross-kpi');
      k.classList.toggle('active',
        (id === 'pri' && CROSS_BUCKET === 'priority')
        || (id === 'pen' && CROSS_BUCKET === 'fund_penalty')
        || (id === 'a' && CROSS_BUCKET === 'priority')
        || (id === 'n' && CROSS_BUCKET === 'all'));
    });
  }

  function crossRowsForBucket(bucket){
    const rows = (CROSS_SCORE && CROSS_SCORE.rows) || [];
    const b = bucket || CROSS_BUCKET || 'all';
    if(b === 'all') return rows;
    return rows.filter(r => r.bucket === b);
  }

  function renderCrossTrees(){
    const el = $('#pool-tree-cross');
    if(!el) return;
    const counts = (CROSS_SCORE && CROSS_SCORE.counts) || {};
    const keys = Object.keys(CROSS_BUCKET_META);
    window.VibeUtils.setHTML(el, keys.map(id => {
      const meta = CROSS_BUCKET_META[id];
      const n = counts[id] != null ? counts[id] : '—';
      return '<div class="pool-tree-node' + (CROSS_BUCKET === id ? ' active' : '')
        + '" data-cross-bucket="' + esc(id) + '" title="' + esc(meta.hint) + '">'
        + '<span>' + esc(meta.name) + '</span>'
        + '<span class="cnt">' + esc(String(n)) + '</span></div>';
    }).join(''));
    $all('[data-cross-bucket]').forEach(node => {
      node.addEventListener('click', () => {
        CROSS_BUCKET = node.getAttribute('data-cross-bucket') || 'all';
        renderCrossTrees();
        renderCrossKpis();
        renderCrossDetail();
      });
    });
  }

  function crossScoreTableHtml(rows){
    if(!rows || !rows.length){
      return '<div class="hint">该分桶暂无个股</div>';
    }
    let html = '<div class="table-wrap"><table class="pool-member-table pool-cross-table"><thead><tr>'
      + '<th>档</th><th>分</th><th>代码</th><th>名称</th><th>题材</th><th>板</th>'
      + '<th>进入日</th><th>进入价</th><th>至今涨跌%</th><th>最新价</th>'
      + '<th>情绪</th><th>换手%</th><th>整跌%</th><th>因子</th>'
      + '</tr></thead><tbody>';
    rows.forEach(r => {
      const grade = String(r.grade || 'C');
      const sinceEntry = sinceEntryOf(r);
      html += '<tr class="pool-cross-row grade-' + esc(grade.toLowerCase()) + '">'
        + '<td><span class="pool-grade grade-' + esc(grade.toLowerCase()) + '">' + esc(grade) + '</span></td>'
        + '<td class="mono">' + esc(r.score != null ? Number(r.score).toFixed(1) : '—') + '</td>'
        + '<td class="mono">' + esc(r.code || '') + '</td>'
        + '<td>' + esc(r.name || '') + '</td>'
        + '<td>' + esc(r.theme_name || '—') + '</td>'
        + '<td>' + esc(r.lbts != null ? String(r.lbts) : '—') + '</td>'
        + '<td class="mono">' + esc(entryDateOf(r) || '—') + '</td>'
        + '<td>' + esc(fmtPx(entryCloseOf(r))) + '</td>'
        + '<td class="' + pctCls(sinceEntry) + '">' + esc(fmtPct(sinceEntry)) + '</td>'
        + '<td>' + esc(fmtPx(r.last_close)) + '</td>'
        + '<td>' + esc(r.lane_zh || r.lane || '—') + '</td>'
        + '<td class="mono">' + esc(r.turnover_pct != null ? Number(r.turnover_pct).toFixed(1) : '—') + '</td>'
        + '<td class="' + pctCls(r.dump_pct) + '">'
        + esc(r.dump_pct != null ? Number(r.dump_pct).toFixed(2) : '—') + '</td>'
        + '<td class="hint">' + esc(r.factor_text || '—') + '</td>'
        + '</tr>';
    });
    html += '</tbody></table></div>';
    return html;
  }

  function renderCrossDetail(){
    const detail = $('#pool-detail');
    if(!detail || WS !== 'cross') return;
    const bucket = CROSS_BUCKET || 'all';
    const meta = CROSS_BUCKET_META[bucket] || CROSS_BUCKET_META.all;
    const rows = crossRowsForBucket(bucket);
    if(!CROSS_SCORE){
      window.VibeUtils.setHTML(detail, '<div class="hint">选交易日或点「刷新交叉评分」生成个股表</div>');
      return;
    }
    let head = '<div class="pool-pane-head"><h3>' + esc(meta.name) + '</h3>'
      + '<span class="hint">' + esc(String(rows.length)) + ' 只 · asof '
      + esc(CROSS_SCORE.asof || ASOF || '—') + '</span></div>';
    head += '<div class="hint" style="margin:4px 0 8px">'
      + esc(CROSS_SCORE.rule_note || meta.hint)
      + (CROSS_SCORE.lianban_ready ? '' : ' · <b class="down">连板日池未导入</b>')
      + (CROSS_SCORE.theme_ready ? '' : ' · <b class="down">题材快照缺失</b>')
      + '</div>';
    window.VibeUtils.setHTML(detail, head + crossScoreTableHtml(rows));
  }

  async function loadCrossScore(asof, forceEnsure){
    const ymd = String(asof || ASOF || '').slice(0, 10);
    if(!ymd){
      toast('请先选择交易日', true);
      return;
    }
    const st = $('#pool-status');
    if(st) st.textContent = '正在评分 · ' + ymd + '…';
    const btn = $('#pool-sync-cross');
    if(btn){ btn.disabled = true; btn.textContent = '评分中…'; }
    try{
      const r = await API.post('/api/pools', {
        action: 'theme_lianban_score',
        asof: ymd,
        ensure_theme: forceEnsure !== false,
      }, { timeoutMs: 180000 });
      CROSS_SCORE = r;
      ASOF = r.asof || ymd;
      fillAsofSelect();
      if(!CROSS_BUCKET_META[CROSS_BUCKET]) CROSS_BUCKET = 'priority';
      if(!(r.counts && r.counts[CROSS_BUCKET])) CROSS_BUCKET = 'all';
      renderCrossKpis();
      renderCrossTrees();
      renderCrossDetail();
      toast('交叉评分 ' + ASOF + ' · ' + (r.n || 0) + ' 只 · A'
        + ((r.grades && r.grades.A) || 0)
        + '/优先' + ((r.counts && r.counts.priority) || 0));
    }catch(e){
      toast(e.message, true);
      if(st) st.textContent = e.message;
    }finally{
      if(btn){ btn.disabled = false; btn.textContent = '刷新交叉评分'; }
      updateStatusLine();
    }
  }

  function buildLianbanTree(){
    const root = byId(LIANBAN_ROOT);
    if(!root) return [];
    const kids = FLAT.filter(p => p.parent_id === LIANBAN_ROOT && isLianbanPool(p))
      .sort((a, b) => String(a.name).localeCompare(String(b.name)));
    return [{
      id: root.id,
      name: root.name,
      kind: 'backtest',
      members: root.members,
      resolved: root.resolved,
      tags: root.tags,
      desc: root.desc,
      children: kids.map(k => ({
        id: k.id,
        name: k.name,
        kind: 'backtest',
        members: k.members,
        resolved: k.resolved,
        tags: k.tags,
        desc: k.desc,
        parent_id: k.parent_id,
        children: [],
      })),
    }];
  }

  function memberStatsAsof(p){
    if(!p) return '';
    const r = p.resolved || {};
    return String(r.member_stats_asof || '').slice(0, 10);
  }

  function needsMemberStatsRefresh(p){
    if(!p) return false;
    if(!(p.members || []).length) return false;
    const rows = ((p.resolved || {}).member_rows) || [];
    // 有成员但至今涨跌/最新价未算：强制日更（避免误标 asof 后一直显示空或连板日涨跌）
    if(rows.length){
      const missing = rows.some((r) => r && r.last_close == null && (r.since_entry_pct == null || r.since_entry_pct === ''));
      if(missing) return true;
    }
    const day = ASOF || (LADDER_DATES.length ? LADDER_DATES[LADDER_DATES.length - 1] : '');
    const asof = memberStatsAsof(p);
    // 无交易日锚点时：仅未算过才刷新，避免死循环
    if(!day) return !asof;
    return asof !== day;
  }

  function isObsPool(p){
    if(!p) return false;
    const id = String(p.id || '');
    if(id.indexOf('bt_obs') === 0) return true;
    return (p.tags || []).indexOf('obs') >= 0;
  }

  async function refreshMemberStats(opts){
    const force = !(opts && opts.force === false);
    const poolId = opts && opts.id;
    const st = $('#pool-status');
    const btn = $('#pool-refresh-member-stats');
    if(btn){ btn.disabled = true; btn.textContent = '日更中…'; }
    if(st) st.textContent = poolId
      ? ('正在刷新池成员至今涨跌 · ' + poolId + '…')
      : '正在日更全部回测/预测池进入日涨跌…';
    try{
      const body = {
        action: 'refresh_member_stats',
        force: force,
        asof: ASOF || undefined,
      };
      if(poolId) body.id = poolId;
      const r = await API.post('/api/pools', body, { timeoutMs: 300000 });
      if(poolId){
        toast('成员统计已刷新 · ' + (r.n || 0) + ' 只 · asof ' + (r.asof || '—'));
      } else {
        toast('日更完成 · ' + (r.n_pools || 0) + ' 池 · asof ' + (r.asof || '—'));
      }
      await reload(true);
      return r;
    }catch(e){
      toast(e.message, true);
      if(st) st.textContent = e.message;
      throw e;
    }finally{
      if(btn){ btn.disabled = false; btn.textContent = '日更进入涨跌'; }
      updateStatusLine();
    }
  }

  async function reload(keepSel){
    const r = await API.get('/api/pools');
    POOLS = {backtest: r.backtest||[], predict: r.predict||[], theme: r.theme||[], lianban: []};
    const flat = await API.get('/api/pools?flat=1');
    FLAT = flat.items || [];
    POOLS.lianban = buildLianbanTree();
    // 回测树去掉连板专用池，避免与「连板日池」混淆
    const stripLianban = (nodes) => (nodes || []).filter(n => !isLianbanPool(n)).map(n => ({
      ...n,
      children: stripLianban(n.children || []),
    }));
    POOLS.backtest = stripLianban(POOLS.backtest);
    const root = FLAT.find(p => p.id === 'theme_root');
    THEME_CYCLE = root && root.resolved && root.resolved.theme_cycle
      ? root.resolved.theme_cycle : null;
    THEME_META = root && root.resolved ? {
      asof: root.resolved.asof,
      counts: root.resolved.counts || {},
      dynamics: root.resolved.dynamics || null,
    } : null;
    THEME_DIGEST = (root && root.resolved && root.resolved.stock_digest)
      ? root.resolved.stock_digest : {};
    if(!ASOF && THEME_META && THEME_META.asof) ASOF = THEME_META.asof;
    await loadLadderDates();
    renderKpis();
    renderThemeCycle();
    setWorkspace(WS, keepSel);
    if(keepSel && CUR){ const p = byId(CUR); if(p) return select(p.id); }
    if(CUR && !byId(CUR)){ CUR = null; $('#pool-editor').classList.add('hidden'); }
  }

  async function ensureDailyMemberStats(){
    if(WS === 'cross') return;
    const stale = FLAT.some(p => needsMemberStatsRefresh(p));
    if(!stale) return;
    try{
      await API.post('/api/pools', {
        action: 'refresh_member_stats',
        force: true,
        asof: ASOF || undefined,
      }, { timeoutMs: 300000 });
      const flat = await API.get('/api/pools?flat=1');
      FLAT = flat.items || [];
      const tree = await API.get('/api/pools');
      const stripLianban = (nodes) => (nodes || []).filter(n => !isLianbanPool(n)).map(n => ({
        ...n,
        children: stripLianban(n.children || []),
      }));
      POOLS.backtest = stripLianban(tree.backtest || []);
      POOLS.predict = tree.predict || [];
      POOLS.lianban = buildLianbanTree();
      renderTrees();
      toast('已日更进入日/至今涨跌 · asof ' + (ASOF || '今日'));
    }catch(_e){ /* 不阻断工作台 */ }
  }

  function nodeHtml(p, depth){
    const cnt = (p.resolved && p.resolved.members) ? p.resolved.members.length : (p.members||[]).length;
    const rv = p.last_backtest && p.last_backtest.metrics ? p.last_backtest.metrics : null;
    const extra = rv ? ' · 收益 ' + fmt(rv.total_return*100,1) + '%' : '';
    const active = CUR===p.id ? ' active' : '';
    let s = '<div class="pool-tree-node' + active + '" style="padding-left:' + (8 + depth*14) + 'px" data-pool="' + esc(p.id) + '">'
      + '<span>' + esc(p.name) + '</span>'
      + '<span class="cnt">' + cnt + extra + '</span></div>';
    (p.children||[]).forEach(c=>{ s += nodeHtml(c, depth+1); });
    return s;
  }

  function renderThemeCycle(){
    const box = $('#pool-theme-cycle');
    if(!box) return;
    const root = FLAT.find(p => p.id === 'theme_root');
    const concepts = (root && root.resolved && root.resolved.concepts) || [];
    let html = '';
    if(THEME_CYCLE && Object.keys(THEME_CYCLE).length){
      html += '<div><b style="font-size:12px">题材周期</b> ';
      html += Object.keys(THEME_CYCLE).slice(0, 8).map(name => {
        const c = THEME_CYCLE[name] || {};
        return '<span class="pool-pill">' + esc(name) + ' · ' + esc(c.cycle_zh || c.cycle || '—')
          + (c.n != null ? ' (' + c.n + ')' : '') + '</span>';
      }).join(' ');
      html += '</div>';
    }
    if(concepts.length){
      html += '<div style="margin-top:6px"><b style="font-size:12px">板块天梯</b> ';
      html += concepts.slice(0, 10).map(c =>
        '<span class="pool-pill muted">' + esc(c.name)
          + (c.height != null ? ' · H' + esc(String(c.height)) : '')
          + (c.seal != null ? ' · 封' + esc(String(c.seal)) : '')
          + '</span>'
      ).join(' ');
      html += '</div>';
    }
    const dyn = (root && root.resolved && root.resolved.dynamics) || (THEME_META && THEME_META.dynamics);
    if(dyn && dyn.counts){
      html += '<div style="margin-top:6px"><b style="font-size:12px">跨日变化</b> ';
      html += '<span class="pool-pill">回流 ' + esc(String(dyn.counts.reclaim || 0)) + '</span> ';
      html += '<span class="pool-pill">掉出 ' + esc(String(dyn.counts.exit || 0)) + '</span> ';
      html += '<span class="pool-pill">衰减 ' + esc(String(dyn.counts.decay || 0)) + '</span> ';
      html += '<span class="pool-pill">资回 ' + esc(String(dyn.counts.fund_in || 0)) + '</span> ';
      html += '<span class="pool-pill">资出 ' + esc(String(dyn.counts.fund_out || 0)) + '</span>';
      if(dyn.prev_asof) html += ' <span class="hint">vs ' + esc(dyn.prev_asof) + '</span>';
      const reclaim = dyn.reclaim || [];
      if(reclaim.length){
        html += '<div class="hint" style="margin-top:4px">天梯回流：'
          + reclaim.slice(0, 6).map(esc).join('、') + '</div>';
      }
      const fundIn = dyn.fund_in || [];
      if(fundIn.length){
        html += '<div class="hint" style="margin-top:4px">资金回流：'
          + fundIn.slice(0, 6).map(esc).join('、') + '</div>';
      }
      html += '</div>';
    }
    if(!html){
      html = '选交易日将自动加载题材周期、板块天梯与跨日变化';
    }
    window.VibeUtils.setHTML(box, html);
  }

  function findPoolNode(nodes, id){
    for(const n of nodes || []){
      if(n.id === id) return n;
      const hit = findPoolNode(n.children || [], id);
      if(hit) return hit;
    }
    return null;
  }

  function themeAxisNodes(){
    const axis = AXIS_META[THEME_AXIS] || AXIS_META.life;
    const axisNode = findPoolNode(POOLS.theme, axis.id);
    if(axisNode && (axisNode.children || []).length){
      return axisNode.children;
    }
    if(axisNode) return [axisNode];
    return POOLS.theme || [];
  }

  function setThemeAxis(axis){
    if(!AXIS_META[axis]) return;
    THEME_AXIS = axis;
    $all('#pool-axis-tabs .pool-axis-btn').forEach(b => {
      b.classList.toggle('active', b.getAttribute('data-pool-axis') === THEME_AXIS);
    });
    if(WS === 'theme'){
      const heading = $('#pool-tree-heading');
      const hint = $('#pool-tree-hint');
      if(heading) heading.textContent = AXIS_META[THEME_AXIS].title;
      if(hint) hint.textContent = AXIS_META[THEME_AXIS].hint;
      const syncTheme = $('#pool-sync-theme');
      const syncMon = $('#pool-sync-monitor');
      const calibMon = $('#pool-calib-monitor');
      const paperMon = $('#pool-paper-monitor');
      if(syncTheme) syncTheme.classList.toggle('hidden', THEME_AXIS === 'monitor');
      if(syncMon) syncMon.classList.toggle('hidden', THEME_AXIS !== 'monitor');
      if(calibMon) calibMon.classList.toggle('hidden', THEME_AXIS !== 'monitor');
      if(paperMon) paperMon.classList.toggle('hidden', THEME_AXIS !== 'monitor');
      const ovTheme = $('#pool-overview');
      const ovMon = $('#pool-overview-monitor');
      if(ovTheme) ovTheme.classList.toggle('hidden', THEME_AXIS === 'monitor');
      if(ovMon) ovMon.classList.toggle('hidden', THEME_AXIS !== 'monitor');
      if(THEME_AXIS === 'monitor') renderMonitorKpis();
      else renderKpis();
    }
    renderTrees();
    const axisRoot = AXIS_META[THEME_AXIS].id;
    if(byId(axisRoot)) select(axisRoot);
  }

  function renderTrees(){
    if(WS === 'cross'){
      renderCrossTrees();
      return;
    }
    const themeNodes = themeAxisNodes();
    const map = {
      theme: {
        el: $('#pool-tree-theme'),
        data: themeNodes,
        empty: '尚未建立题材日池树，请选交易日加载',
      },
      lianban: {
        el: $('#pool-tree-lianban'),
        data: POOLS.lianban,
        empty: '尚未导入连板日池，请点「同步连板日池」',
      },
      backtest: {
        el: $('#pool-tree-backtest'),
        data: POOLS.backtest,
        empty: '还没有回测池。可点「日更观测池」生成二板/三板观测（N突破自二板筛选），或「新建回测池」。',
      },
      predict: { el: $('#pool-tree-predict'), data: POOLS.predict, empty: '还没有预测池' },
    };
    Object.keys(map).forEach(k => {
      const m = map[k];
      if(!m.el) return;
      window.VibeUtils.setHTML(m.el, m.data.length
        ? m.data.map(p => nodeHtml(p, 0)).join('')
        : '<div class="hint">' + m.empty + '</div>');
    });
    $all('[data-pool]').forEach(el => el.addEventListener('click', () => select(el.dataset.pool)));
  }

  function lookupDigest(code){
    if(!code) return null;
    if(THEME_DIGEST[code]) return THEME_DIGEST[code];
    const digits = String(code).replace(/\D/g, '').slice(-6);
    if(digits && THEME_DIGEST[digits]) return THEME_DIGEST[digits];
    return null;
  }

  function memberRowsForPool(p){
    const resolved = (p && p.resolved) || {};
    if(resolved.member_rows && resolved.member_rows.length){
      return resolved.member_rows;
    }
    return (p.members || []).map(c => lookupDigest(c) || { symbol: c, code: c, name: '', theme_name: '' });
  }

  async function syncThemeLanes(){
    // 强制按选中日补标签 + 日更 + 写快照
    WS = 'theme';
    await loadThemeDay(ASOF || ($('#pool-asof') && $('#pool-asof').value) || '', true);
  }

  async function syncThemeMonitor(){
    const btn = $('#pool-sync-monitor');
    const st = $('#pool-status');
    if(btn){ btn.disabled = true; btn.textContent = '扫描形态…'; }
    if(st) st.textContent = '正在扫描题材宇宙 · N型/老鸭头…';
    try{
      const r = await API.post('/api/pools', {
        action: 'sync_theme_monitor',
        asof: ASOF || undefined,
        refresh_entry: true,
        use_chan: true,
      }, { timeoutMs: 300000 });
      const k = r.kpis || {};
      toast('形态监控 ' + (r.asof || '') + ' · 命中 ' + (r.n_hits || 0)
        + ' / 宇宙 ' + (r.n_universe || 0)
        + (k.n_triggered != null ? (' · 触发' + k.n_triggered) : '')
        + (k.n_dual != null ? (' · 双标' + k.n_dual) : ''));
      THEME_AXIS = 'monitor';
      await reload(true);
      setThemeAxis('monitor');
      renderMonitorKpis();
    }catch(e){
      toast(e.message, true);
      if(st) st.textContent = e.message;
    }finally{
      if(btn){ btn.disabled = false; btn.textContent = '日更形态监控'; }
      updateStatusLine();
    }
  }

  async function calibrateThemeMonitor(){
    const btn = $('#pool-calib-monitor');
    if(btn){ btn.disabled = true; btn.textContent = '校准中…'; }
    try{
      const r = await API.post('/api/pools', {
        action: 'calibrate_theme_monitor',
        asof: ASOF || undefined,
        max_scan: 40,
      }, { timeoutMs: 300000 });
      const best = r.recommended || {};
      const st = (best.stats || {});
      const p = best.params || {};
      toast('校准推荐 score=' + (best.score != null ? best.score : '—')
        + ' · hit ' + (st.n_hits != null ? st.n_hits : '—')
        + '/' + (r.n_universe || '—')
        + ' · leg_min=' + (p.leg_min != null ? p.leg_min : '—')
        + '（不写回）');
    }catch(e){ toast(e.message, true); }
    finally{
      if(btn){ btn.disabled = false; btn.textContent = '参数校准'; }
    }
  }

  async function refreshMonitorPaper(){
    const btn = $('#pool-paper-monitor');
    if(btn){ btn.disabled = true; btn.textContent = '纸面…'; }
    try{
      const r = await API.post('/api/pools', {
        action: 'refresh_monitor_paper',
        asof: ASOF || undefined,
      }, { timeoutMs: 180000 });
      toast('T+1纸面 · 池进入 ' + (r.updated_rows || 0)
        + ' · 回放 ' + (r.replay_rows || 0)
        + ' · 待T+1 ' + (r.pending_rows || 0)
        + (r.data_asof ? (' · 数据止于 ' + r.data_asof) : '')
        + ' · 假阳 ' + (r.fake_bounce_n || 0));
      await reload(true);
      setThemeAxis('monitor');
    }catch(e){ toast(e.message, true); }
    finally{
      if(btn){ btn.disabled = false; btn.textContent = 'T+1纸面'; }
    }
  }

  async function syncLianbanPools(){
    const btn = $('#pool-sync-lianban');
    if(btn){ btn.disabled = true; btn.textContent = '同步中…'; }
    const st = $('#pool-status');
    if(st) st.textContent = '正在同步近2周连板日池…';
    try{
      const r = await API.post('/api/pools', {
        action: 'import_lianban_backtest',
        days: 14,
        asof: ASOF || undefined,
      }, { timeoutMs: 300000 });
      toast('连板日池已同步 · ' + (r.start || '') + '～' + (r.end || '')
        + ' · 并集' + (r.n_union || 0) + ' · ' + (r.n_days || 0) + '日');
      WS = 'lianban';
      await reload(false);
      applyAsofToWorkspace();
    }catch(e){ toast(e.message, true); if(st) st.textContent = e.message; }
    finally{
      if(btn){ btn.disabled = false; btn.textContent = '同步连板日池'; }
    }
  }

  async function syncObsBacktest(){
    const btn = $('#pool-sync-obs');
    const st = $('#pool-status');
    if(btn){ btn.disabled = true; btn.textContent = '观测日更中…'; }
    if(st) st.textContent = '正在累加二板/三板，并从二板池筛选N突破…';
    try{
      const r = await API.post('/api/pools', {
        action: 'sync_obs_backtest',
        days: 14,
        asof: ASOF || undefined,
        refresh_stats: true,
      }, { timeoutMs: 300000 });
      const er = r.erban || {};
      const sb = r.sanban || {};
      const nb = r.n_break_zt || {};
      toast(
        '观测池 ' + (r.start || '') + '～' + (r.end || '')
        + ' · 二板' + (er.n || 0) + '(+' + (er.n_new_window || 0) + ')'
        + ' · 三板' + (sb.n || 0) + '(+' + (sb.n_new_window || 0) + ')'
        + ' · N突破涨停' + (nb.n || 0) + '(+' + (nb.n_new_window || 0) + ')'
      );
      if((nb.n || 0) === 0 && r.hint) toast(r.hint, true);
      WS = 'backtest';
      await reload(true);
      setWorkspace('backtest', true);
      if(byId('bt_obs_erban')) select('bt_obs_erban');
      else if(byId('bt_obs_root')) select('bt_obs_root');
    }catch(e){
      toast(e.message, true);
      if(st) st.textContent = e.message;
    }finally{
      if(btn){ btn.disabled = false; btn.textContent = '日更观测池'; }
      updateStatusLine();
    }
  }

  function filterCard(f, i){
    const t = f.type;
    let body = '';
    if(t==='factor'){
      body = `<label>α因子(逗号分隔)<input data-f="alpha_ids" value="${esc((f.alpha_ids||[]).join(','))}"></label>`
        + `<label>TopN<input type="number" data-f="top_n" value="${f.top_n??''}"></label>`
        + `<label>方向<select data-f="ascending"><option value="false"${!f.ascending?' selected':''}>降序(越大越好)</option><option value="true"${f.ascending?' selected':''}>升序</option></select></label>`;
    }else if(t==='strategy'){
      body = `<label>策略<select data-f="strategy">${strategyOptions(f.strategy)}</select></label>`
        + `<label>参数(JSON)<input data-f="params" value='${esc(JSON.stringify(f.params||{}))}'></label>`
        + `<label>近N根内出现买点<input type="number" data-f="recent" value="${f.recent??3}"></label>`
        + `<label>模式<select data-f="mode"><option value="buy"${(f.mode||'buy')==='buy'?' selected':''}>出现买点保留</option><option value="no_buy"${f.mode==='no_buy'?' selected':''}>无买点保留</option></select></label>`;
    }else if(t==='news'||t==='negative_news'){
      const body_mode = t==='negative_news' ? (f.mode==='keep'?'negative_keep':(f.mode==='positive'?'positive':'negative')) : (f.mode||'hot');
      body = `<label>模式<select data-f="mode"><option value="hot"${body_mode==='hot'?' selected':''}>保留热点（评分≥阈值）</option><option value="positive"${body_mode==='positive'?' selected':''}>保留利好（利好公告分≥阈值）</option><option value="negative"${body_mode==='negative'?' selected':''}>排除利空（利空公告分≥阈值剔除）</option><option value="negative_keep"${body_mode==='negative_keep'?' selected':''}>保留利空（利空公告分≥阈值保留）</option></select></label>`
        + `<label>来源<select data-f="src" disabled><option>热点板块/概念领袖(hotspot)</option></select></label>`
        + `<label>评分阈值<input type="number" step="0.1" data-f="min_score" value="${f.min_score??(body_mode==='hot'?3.0:1.0)}"></label>`;
    }else if(t==='limit'){
      body = `<label>最多保留<input type="number" data-f="n" value="${f.n??20}"></label>`;
    }
    return `<div class="panel" style="padding:8px 10px;margin:6px 0" data-filter-idx="${i}">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <b style="font-size:13px">#${i+1} ${({factor:'🔢 因子',strategy:'📈 策略',news:'📰 新闻/热点',negative_news:'📉 利空',limit:'✂️ 截断'})[t]||t}</b>
        <span>
          <button class="btn" data-mv="-1" title="上移">↑</button>
          <button class="btn" data-mv="1" title="下移">↓</button>
          <button class="btn" data-del="1" title="删除">✕</button>
        </span></div>
      <div class="form-grid">${body}</div></div>`;
  }

  let FILTERS = [];
  function renderFilters(){
    window.VibeUtils.setHTML($('#pool-filters'), FILTERS.length
      ? FILTERS.map(filterCard).join('')
      : '<div class="hint" style="color:var(--muted)">无过滤器（该池直接使用上级/种子成员）</div>');
    $all('#pool-filters [data-del]').forEach(b=>b.addEventListener('click', ()=>{
      const i = +b.closest('[data-filter-idx]').dataset.filterIdx;
      FILTERS.splice(i,1); renderFilters();
    }));
    $all('#pool-filters [data-mv]').forEach(b=>b.addEventListener('click', ()=>{
      const i = +b.closest('[data-filter-idx]').dataset.filterIdx;
      const j = i + (+b.dataset.mv);
      if(j<0 || j>=FILTERS.length) return;
      collectFilters();
      [FILTERS[i],FILTERS[j]] = [FILTERS[j],FILTERS[i]];
      renderFilters();
    }));
    $all('#pool-filters [data-filter-idx]').forEach(card=>{
      const sel = card.querySelector('select[data-f="mode"]');
      if(!sel || FILTERS[+card.dataset.filterIdx].type !== 'news') return;
      sel.addEventListener('change', ()=>{
        const inp = card.querySelector('input[data-f="min_score"]');
        if(inp) inp.value = sel.value === 'hot' ? 3.0 : 1.0;
      });
    });
  }

  function collectFilters(){
    $all('#pool-filters [data-filter-idx]').forEach(card=>{
      const i = +card.dataset.filterIdx, f = FILTERS[i];
      card.querySelectorAll('[data-f]').forEach(inp=>{
        const k = inp.dataset.f; let v = inp.value;
        if(f.type==='factor' && k==='alpha_ids') f[k] = v.split(/[,，\s]+/).map(s=>s.trim()).filter(Boolean);
        else if(f.type==='factor' && k==='top_n') f[k] = v===''?null:+v;
        else if(f.type==='factor' && k==='ascending') f[k] = v==='true';
        else if(f.type==='strategy' && k==='params'){ try{ f[k]=JSON.parse(v||'{}'); }catch(e){ toast('策略参数 JSON 解析失败', true); } }
        else if(f.type==='strategy' && k==='recent') f[k]=+v||3;
        else if(f.type==='news' && k==='min_score') f[k]=+v||0;
        else if(f.type==='limit' && k==='n') f[k]=+v||20;
        else f[k]=v;
      });
    });
  }

  function strategyOptions(cur){
    const types = ['ma_cross','macd','rsi','kdj','boll','dual_ma','macd_zero','breakout','turtle','boll_squeeze','rsi_oversold'];
    return types.map(t=>`<option value="${t}"${t===cur?' selected':''}>${t}</option>`).join('');
  }

  function fillLinked(cur){
    const opts = FLAT.filter(p=>p.kind==='backtest')
      .map(p=>`<option value="${p.id}"${p.id===cur?' selected':''}>↩️ ${esc(p.name)}</option>`).join('');
    window.VibeUtils.setHTML($('#pool-ed-linked'), '<option value="">（不关联）</option>' + opts);
  }

  function fillStrategies(cur){
    const t = cur && cur.type;
    window.VibeUtils.setHTML($('#pool-strategy'), '<option value="">（无）</option>' + strategyOptions(t));
  }

  function fmtPct(v){
    if(v == null || v === '') return '—';
    const n = Number(v);
    if(!isFinite(n)) return '—';
    return n.toFixed(2) + '%';
  }

  function fmtPx(v){
    if(v == null || v === '') return '—';
    const n = Number(v);
    if(!isFinite(n)) return '—';
    return n.toFixed(2);
  }

  function entryDateOf(r){
    return String((r && (r.entered_at || r.entry_date || r.board_date || r.date)) || '').slice(0, 10);
  }

  function entryCloseOf(r){
    if(!r) return null;
    if(r.entry_close != null && r.entry_close !== '') return r.entry_close;
    if(r.board_close != null && r.board_close !== '') return r.board_close;
    return null;
  }

  function sinceEntryOf(r){
    if(!r) return null;
    if(r.since_entry_pct != null && r.since_entry_pct !== '') return Number(r.since_entry_pct);
    const entry = Number(entryCloseOf(r));
    const last = Number(r.last_close);
    if(isFinite(entry) && entry > 0 && isFinite(last)){
      return (last / entry - 1) * 100;
    }
    if(r.since_pct != null && r.since_pct !== '') return Number(r.since_pct);
    return null;
  }

  function memberTable(rows, opts){
    const list = rows || [];
    // 仅连板日池用「连板日涨跌/整跌」；观测池 board_close 不能触发 rich，否则至今涨跌像全是 +10%
    const rich = !!(opts && opts.lianban) || (
      !(opts && (opts.obs || opts.monitor))
      && list.some(r => r && r.dump_pct != null)
    );
    // 仅由调用方声明：禁止因脏字段把题材表渲成 N 型表
    const monitor = !!(opts && opts.monitor);
    const body = list.slice(0, 200).map((r, i) => {
      const sym = r.symbol || r.code || '';
      const pct = fmtPct(r.pct_chg);
      const lb = r.lbts != null ? r.lbts : '—';
      const entered = entryDateOf(r) || '—';
      const entryPx = entryCloseOf(r);
      const sinceEntry = sinceEntryOf(r);
      let cells = '<td>' + (i+1) + '</td>'
        + '<td class="mono">' + esc(sym) + '</td>'
        + '<td>' + esc(r.name || '—') + '</td>';
      const obs = !!(opts && opts.obs);
      if(monitor){
        const ctx = r.theme_ctx || {};
        const sinceAnchor = r.since_anchor_pct != null ? r.since_anchor_pct : null;
        const alts = (r.alt_patterns || []).filter(Boolean);
        const patternLabel = esc(r.pattern || '—')
          + (alts.length ? (' <span class="hint">+' + esc(alts.join(',')) + '</span>') : '');
        const chan = r.chan || {};
        const chanTxt = chan.stance
          ? (String(chan.stance) + (chan.pos ? '/' + chan.pos : ''))
          : '—';
        const paper = r.paper || {};
        const replay = paper.replay || {};
        let paperTxt = '—';
        let paperPct = paper.t1_ret_pct;
        if(paper.status === 'observed'){
          paperTxt = fmtPct(paper.t1_ret_pct)
            + (paper.t1_fake_bounce ? ' 假阳' : (paper.survived ? ' 存活' : ''));
        } else if(replay.status === 'observed'){
          paperPct = replay.t1_ret_pct;
          paperTxt = '回放 ' + fmtPct(replay.t1_ret_pct)
            + (replay.t1_fake_bounce ? ' 假阳' : (replay.survived ? ' 存活' : ''));
        } else if(paper.status === 'pending'){
          const cut = paper.data_asof ? String(paper.data_asof).slice(5) : '';
          paperTxt = '待T+1' + (cut ? ('@' + cut) : '');
        }
        cells += '<td>' + patternLabel + '</td>'
          + '<td>' + esc(r.stage || '—') + '</td>'
          + '<td class="mono">' + esc(String(r.confidence != null ? r.confidence : '—')) + '</td>'
          + '<td class="hint">' + esc(chanTxt) + '</td>'
          + '<td class="mono">' + esc(r.pattern_anchor_date || '—') + '</td>'
          + '<td>' + esc(fmtPx(r.pattern_anchor_price)) + '</td>'
          + '<td class="' + pctCls(sinceAnchor) + '">' + esc(fmtPct(sinceAnchor)) + '</td>'
          + '<td class="mono">' + esc(entered) + '</td>'
          + '<td>' + esc(fmtPx(entryPx)) + '</td>'
          + '<td class="' + pctCls(sinceEntry) + '">' + esc(fmtPct(sinceEntry)) + '</td>'
          + '<td>' + esc(fmtPx(r.last_close)) + '</td>'
          + '<td class="' + pctCls(paperPct) + '">' + esc(paperTxt) + '</td>'
          + '<td class="hint">' + esc(ctx.theme_name || '—') + '</td>';
      } else if(obs){
        // 观测池：只展示进入日→最新价的至今涨跌；不展示入池日涨停%（几乎全是约+10%，易误认）
        cells += '<td>' + esc(r.theme_name || '—') + '</td>'
          + '<td class="mono">' + esc(entered) + '</td>'
          + '<td>' + esc(fmtPx(entryPx)) + '</td>'
          + '<td class="' + pctCls(sinceEntry) + '"><b>' + esc(fmtPct(sinceEntry)) + '</b></td>'
          + '<td>' + esc(fmtPx(r.last_close)) + '</td>'
          + '<td class="mono">' + esc(String(lb)) + '</td>';
      } else {
        cells += '<td>' + esc(r.theme_name || '—') + '</td>'
          + '<td class="mono">' + esc(entered) + '</td>'
          + '<td>' + esc(fmtPx(entryPx)) + '</td>'
          + '<td class="' + pctCls(sinceEntry) + '">' + esc(fmtPct(sinceEntry)) + '</td>'
          + '<td>' + esc(fmtPx(r.last_close)) + '</td>';
        if(rich){
          cells += '<td>' + esc(String(lb)) + '</td>'
            + '<td class="' + pctCls(r.pct_chg) + '">' + esc(pct) + '</td>'
            + '<td class="' + pctCls(r.dump_pct) + '">' + esc(fmtPct(r.dump_pct)) + '</td>';
        } else {
          cells += '<td>' + esc(r.stock_role_zh || r.stock_role || '—') + '</td>'
            + '<td>' + esc(String(lb)) + '</td>'
            + '<td class="' + pctCls(r.pct_chg) + '">' + esc(pct) + '</td>';
        }
      }
      return '<tr>' + cells + '</tr>';
    }).join('');
    const more = list.length > 200
      ? '<div class="hint">另有 ' + (list.length - 200) + ' 只未展开</div>' : '';
    let head, cols;
    if(monitor){
      head = '<th>#</th><th>代码</th><th>名称</th><th>形态</th><th>阶段</th><th>置信</th>'
        + '<th>缠论</th><th>形态锚日</th><th>形态锚价</th><th>相对锚%</th>'
        + '<th>入监控池</th><th>入池价</th><th>至今涨跌%</th><th>最新价</th><th>T+1纸面</th><th>题材引用</th>';
      cols = 16;
    } else if(opts && opts.obs){
      head = '<th>#</th><th>代码</th><th>名称</th><th>题材</th><th>进入日</th><th>进入价</th>'
        + '<th>至今涨跌%</th><th>最新价</th><th>板</th>';
      cols = 9;
    } else if(rich){
      head = '<th>#</th><th>代码</th><th>名称</th><th>题材</th><th>进入日</th><th>进入价</th><th>至今涨跌%</th><th>最新价</th><th>板</th><th>连板日涨跌%</th><th>整跌幅度%</th>';
      cols = 11;
    } else {
      head = '<th>#</th><th>代码</th><th>名称</th><th>题材</th><th>进入日</th><th>进入价</th><th>至今涨跌%</th><th>最新价</th><th>角色</th><th>板</th><th>涨跌%</th>';
      cols = 11;
    }
    return '<div class="table-wrap"><table class="pool-member-table"><thead><tr>'
      + head
      + '</tr></thead><tbody>'
      + (body || '<tr><td colspan="' + cols + '" class="hint">暂无成员</td></tr>')
      + '</tbody></table></div>' + more;
  }

  function fmtYi(v){
    if(v == null || v === '') return '—';
    const n = Number(v);
    if(!isFinite(n)) return '—';
    const yi = n / 1e8;
    const s = (yi >= 0 ? '+' : '') + yi.toFixed(2) + '亿';
    return s;
  }

  function themeTrailHtml(trail){
    if(!trail || !trail.ok){
      return '<div class="hint">' + esc((trail && trail.error) || '轨迹暂不可用') + '</div>';
    }
    const pts = trail.points || [];
    const sum = trail.summary || {};
    let html = '<div class="pool-theme-trail">';
    html += '<div class="hint">近 ' + esc(String(pts.length)) + ' 日 · 在榜 '
      + esc(String(sum.ladder_days != null ? sum.ladder_days : '—'))
      + ' 天 · 末净流入 ' + esc(fmtYi(sum.last_net_inflow));
    if(sum.net_turn === 'fund_in') html += ' · <b>资金回流</b>';
    if(sum.net_turn === 'fund_out') html += ' · <b>资金转出</b>';
    html += '</div>';
    html += '<div class="table-wrap" style="margin-top:6px"><table class="pool-member-table"><thead><tr>'
      + '<th>日</th><th>天梯</th><th>高度</th><th>封板</th><th>净流入</th><th>涨幅%</th>'
      + '</tr></thead><tbody>';
    pts.forEach(p => {
      const on = p.on_ladder ? '在榜' : '—';
      const net = p.net_inflow;
      html += '<tr>'
        + '<td class="mono">' + esc(String(p.asof || '').slice(5)) + '</td>'
        + '<td>' + esc(on) + '</td>'
        + '<td>' + esc(p.height != null ? String(p.height) : '—') + '</td>'
        + '<td>' + esc(p.seal != null ? String(p.seal) : '—') + '</td>'
        + '<td class="' + (net != null ? pctCls(net) : '') + '">' + esc(fmtYi(net)) + '</td>'
        + '<td class="' + pctCls(p.pct) + '">' + esc(p.pct != null ? Number(p.pct).toFixed(2) : '—') + '</td>'
        + '</tr>';
    });
    html += '</tbody></table></div></div>';
    return html;
  }

  async function loadThemeTrail(themeName){
    const box = $('#pool-theme-trail');
    if(!box) return;
    const name = String(themeName || '').trim();
    if(!name){
      window.VibeUtils.setHTML(box, '<div class="hint">点上方题材查看近10日轨迹</div>');
      return;
    }
    window.VibeUtils.setHTML(box, '<div class="hint">加载「' + esc(name) + '」轨迹…</div>');
    try{
      const r = await API.post('/api/pools', {
        action: 'theme_trail',
        theme_name: name,
        asof: ASOF || (THEME_META && THEME_META.asof) || undefined,
        days: 10,
      }, { timeoutMs: 60000 });
      window.VibeUtils.setHTML(box, '<div class="pool-pane-head" style="margin-bottom:4px">'
        + '<h4 style="margin:0;font-size:13px">' + esc(name) + ' · 近十日</h4></div>'
        + themeTrailHtml(r));
    }catch(e){
      window.VibeUtils.setHTML(box, '<div class="hint">' + esc(e.message || e) + '</div>');
    }
  }

  function bindThemeTrailClicks(root){
    if(!root) return;
    root.querySelectorAll('[data-theme-trail]').forEach(el => {
      el.addEventListener('click', () => {
        const name = el.getAttribute('data-theme-trail');
        if(name) loadThemeTrail(name);
      });
    });
  }

  function themePoolSummaryHtml(p, rows){
    const resolved = p.resolved || {};
    const top = resolved.top_themes || [];
    const isDyn = String(p.id || '').indexOf('theme_dyn') === 0
      || String(p.id || '') === 'theme_dynamics'
      || !!(resolved.dyn_tag);
    const isMon = String(p.id || '').indexOf('theme_mon') === 0
      || String(p.id || '') === 'theme_monitor'
      || (p.tags || []).indexOf('monitor') >= 0;
    let html = '<div class="pool-theme-summary">';
    html += '<div class="hint">日更投影 · NOT_REAL_INTENT · '
      + esc(p.desc || p.name || '') + '</div>';
    if(THEME_META && THEME_META.asof){
      html += '<div class="hint" style="margin-top:4px">asof ' + esc(THEME_META.asof)
        + ' · 本池 ' + (rows.length) + ' 只</div>';
    }
    if(isMon){
      const kpis = resolved.kpis || {};
      html += '<div class="hint" style="margin-top:4px">规则 '
        + esc(resolved.rule_version || 'n_duck_v1')
        + ' · 研究≠买卖 · ranking_integration=disabled'
        + (kpis.n_hits != null
          ? (' · 命中' + kpis.n_hits + '/宇宙' + (kpis.n_universe != null ? kpis.n_universe : '—'))
          : '')
        + '</div>';
      const withEv = (rows || []).filter(r => r && r.evidence && r.evidence.length).slice(0, 5);
      if(withEv.length){
        html += '<div style="margin-top:8px"><b style="font-size:13px">证据样本</b>';
        withEv.forEach(r => {
          const chan = r.chan || {};
          const paper = r.paper || {};
          html += '<div class="hint" style="margin-top:6px"><span class="mono">'
            + esc(r.symbol || r.code || '') + '</span> '
            + esc(r.name || '') + ' · '
            + esc(r.pattern || '—') + '/' + esc(r.stage || '—')
            + ' · conf ' + esc(String(r.confidence != null ? r.confidence : '—'));
          if(chan.stance){
            html += ' · 缠论 ' + esc(String(chan.stance))
              + (chan.pos ? ('/' + esc(String(chan.pos))) : '');
          }
          if(paper.status === 'observed'){
            html += ' · T+1 ' + esc(fmtPct(paper.t1_ret_pct))
              + (paper.t1_fake_bounce ? ' 假阳' : (paper.survived ? ' 存活' : ''));
          } else if(paper.replay && paper.replay.status === 'observed'){
            html += ' · 回放 ' + esc(fmtPct(paper.replay.t1_ret_pct));
          } else if(paper.status === 'pending'){
            html += ' · 待T+1' + (paper.data_asof ? ('@' + esc(String(paper.data_asof))) : '');
          }
          html += '</div><ul style="margin:4px 0 0 18px;padding:0">';
          (r.evidence || []).slice(0, 5).forEach(ev => {
            html += '<li class="hint">' + esc(ev.layer || '') + ' · '
              + esc(ev.claim || '') + ' — ' + esc(ev.support || '') + '</li>';
          });
          html += '</ul>';
        });
        html += '</div>';
      }
    }
    if(resolved.theme_events && resolved.theme_events.length){
      html += '<div style="margin-top:8px"><b style="font-size:13px">'
        + esc(resolved.dyn_tag_zh || '变化题材') + '</b>'
        + '<div class="hint" style="margin-top:2px">点击题材查看近10日天梯+资金</div>'
        + '<div style="margin-top:6px">';
      resolved.theme_events.slice(0, 10).forEach(t => {
        const nm = t.name || t.theme_name || '';
        html += '<button type="button" class="pool-pill" data-theme-trail="' + esc(nm) + '" title="'
          + esc(t.reason || '查看轨迹') + '">'
          + esc(nm)
          + (t.height != null ? ' · H' + esc(String(t.height)) : '')
          + (t.net_inflow != null ? ' · ' + esc(fmtYi(t.net_inflow)) : '')
          + '</button> ';
      });
      html += '</div></div>';
    }
    if(top.length){
      html += '<div style="margin-top:8px"><b style="font-size:13px">主要题材</b>'
        + '<div style="margin-top:6px">';
      top.forEach(t => {
        const nm = t.theme_name || '';
        if(isDyn && nm){
          html += '<button type="button" class="pool-pill" data-theme-trail="' + esc(nm) + '">'
            + esc(nm) + ' · ' + esc(String(t.n)) + '</button> ';
        } else {
          html += '<span class="pool-pill">' + esc(nm) + ' · ' + esc(String(t.n)) + '</span> ';
        }
      });
      html += '</div></div>';
    } else {
      // 从成员行聚合
      const cnt = {};
      rows.forEach(r => {
        const ctx = (r && r.theme_ctx) || {};
        const tn = (r.theme_name || ctx.theme_name || '').trim() || (isMon ? '（无题材引用）' : '未归题材');
        cnt[tn] = (cnt[tn] || 0) + 1;
      });
      const keys = Object.keys(cnt).sort((a,b) => cnt[b]-cnt[a]).slice(0, 8);
      if(keys.length){
        html += '<div style="margin-top:8px"><b style="font-size:13px">主要题材</b>'
          + '<div style="margin-top:6px">';
        keys.forEach(tn => {
          if(isDyn){
            html += '<button type="button" class="pool-pill" data-theme-trail="' + esc(tn) + '">'
              + esc(tn) + ' · ' + cnt[tn] + '</button> ';
          } else {
            html += '<span class="pool-pill">' + esc(tn) + ' · ' + cnt[tn] + '</span> ';
          }
        });
        html += '</div></div>';
      }
    }
    // 周期对照
    if(THEME_CYCLE && top.length){
      html += '<div style="margin-top:8px"><b style="font-size:13px">题材周期</b><div style="margin-top:6px">';
      top.slice(0, 6).forEach(t => {
        const c = THEME_CYCLE[t.theme_name] || {};
        html += '<span class="pool-pill muted">' + esc(t.theme_name) + ' · '
          + esc(c.cycle_zh || c.cycle || '—') + '</span> ';
      });
      html += '</div></div>';
    }
    if(isDyn){
      html += '<div id="pool-theme-trail" style="margin-top:10px">'
        + '<div class="hint">点上方题材查看近10日轨迹</div></div>';
    }
    html += '</div>';
    return html;
  }

  function paintPoolDetail(p2){
    if(!p2) return;
    if(isLianbanPool(p2)){
      const day = (p2.resolved && p2.resolved.date)
        || (String(p2.id).match(/bt_lianban_(\d{8})/) || [])[1];
      if(day){
        const ymd = day.length === 8 ? (day.slice(0,4)+'-'+day.slice(4,6)+'-'+day.slice(6,8)) : day;
        if(ymd !== ASOF){
          ASOF = ymd;
          fillAsofSelect();
        }
      }
      renderLianbanKpis();
      updateStatusLine();
    }
    $('#pool-editor').classList.remove('hidden');
    const rows = memberRowsForPool(p2);
    const monitor = String(p2.id || '').indexOf('theme_mon') === 0
      || String(p2.id || '') === 'theme_monitor'
      || (p2.tags || []).indexOf('n_pattern') >= 0
      || (p2.resolved && p2.resolved.data_domain === 'n_pattern');
    const detail = $('#pool-detail');
    if(detail){
      let head = '<div class="pool-pane-head"><h3>' + esc(p2.name) + '</h3>'
        + '<span class="hint">' + esc(monitor ? 'n_pattern' : p2.kind)
        + (p2.parent_id ? ' · 子池' : ' · 根池')
        + ' · ' + rows.length + ' 只</span></div>';
      if(p2.kind === 'theme'){
        head += themePoolSummaryHtml(p2, rows);
      } else if(p2.desc){
        head += '<p class="hint">' + esc(p2.desc) + '</p>';
      }
      const obs = isObsPool(p2);
      const lianban = !monitor && !obs && p2.kind === 'backtest' && (
        (p2.tags || []).includes('lianban')
        || String(p2.id || '').indexOf('bt_lianban') === 0
        || rows.some(r => r && r.dump_pct != null)
      );
      const entry = !lianban && (obs || p2.kind === 'backtest' || p2.kind === 'predict'
        || rows.some(r => r && (r.entered_at || r.since_entry_pct != null)));
      const staleStats = rows.some((r) => r && r.last_close == null && (r.since_entry_pct == null || r.since_entry_pct === ''));
      if(obs && staleStats){
        head += '<p class="hint stale">至今涨跌尚未按最新价计算（勿把连板日约 +10% 当成至今涨跌）。正在/请点「日更进入涨跌」。</p>';
      }
      window.VibeUtils.setHTML(detail, head + memberTable(rows, {
        lianban: lianban,
        entry: entry,
        monitor: monitor,
        obs: obs,
      }));
      if(p2.kind === 'theme' && !monitor) bindThemeTrailClicks(detail);
    }
    $('#pool-ed-title').textContent = p2.name + (p2.parent_id ? '（子池）' : '（根池）');
    const kindHint = $('#pool-ed-kind-hint');
    if(kindHint){
      if(monitor) kindHint.textContent = 'N型/老鸭头监控 · 与题材投影分仓';
      else if(p2.kind === 'theme') kindHint.textContent = '题材日池投影 · 只读';
      else if(isLianbanPool(p2)) kindHint.textContent = '连板日池 · 天梯导入';
      else if(p2.kind === 'predict') kindHint.textContent = '预测池';
      else kindHint.textContent = '回测池';
    }
    $('#pool-ed-name').value = p2.name || '';
    $('#pool-ed-members').value = (p2.members||[]).join(', ');
    $('#pool-ed-members').disabled = !!p2.parent_id || p2.kind==='theme' || isLianbanPool(p2);
    fillLinked(p2.linked_pool_id || null);
    $('#pool-ed-linked').value = p2.linked_pool_id || '';
    FILTERS = JSON.parse(JSON.stringify(p2.filters||[])); renderFilters();
    const cfg = p2.backtest_cfg || {};
    $('#pool-cfg-start').value = cfg.start || '2023-01-01';
    $('#pool-cfg-end').value = cfg.end || new Date().toISOString().slice(0,10);
    $('#pool-cfg-mode').value = cfg.mode || 'equal_weight';
    $('#pool-cfg-topn').value = cfg.top_n || 5;
    $('#pool-cfg-alphas').value = (cfg.alpha_ids||[]).join(',');
    fillStrategies(p2.strategy);
    renderPoolStatus(p2);
    const themeMode = p2.kind === 'theme';
    const lbMode = isLianbanPool(p2);
    const readOnlyProj = themeMode || lbMode;
    const pipe = $('#pool-ed-pipeline');
    const basics = $('#pool-ed-basics');
    if(pipe) pipe.style.display = readOnlyProj ? 'none' : '';
    if(basics) basics.style.display = readOnlyProj ? 'none' : '';
    $('#pool-sync').style.display = p2.kind==='predict' ? '' : 'none';
    ['pool-backtest','pool-optimize','pool-save','pool-run','pool-delete'].forEach(aid => {
      const el = $('#'+aid); if(el) el.style.display = readOnlyProj ? 'none' : '';
    });
    if(lbMode){
      const bt = $('#pool-backtest');
      if(bt) bt.style.display = '';
    }
    $all('.pool-kpi').forEach(k => {
      const lane = k.getAttribute('data-lane');
      k.classList.toggle('active', LANE_POOL[lane] === p2.id);
    });
    renderTrees();
  }

  async function select(id){
    const p = byId(id); if(!p) return;
    const ek = effectiveKind(p);
    if(ek && ek !== WS) setWorkspace(ek, false);
    CUR = id;
    // 先画已有成员；日更统计改后台，避免点节点后右侧长时间空白
    paintPoolDetail(p);
    if(!needsMemberStatsRefresh(p)) return;
    const reqId = id;
    try{
      await API.post('/api/pools', {
        action: 'refresh_member_stats',
        id: p.id,
        force: true,
        asof: ASOF || undefined,
      }, { timeoutMs: 180000 });
      const flat = await API.get('/api/pools?flat=1');
      FLAT = flat.items || [];
      if(CUR === reqId){
        const p2 = byId(reqId);
        if(p2) paintPoolDetail(p2);
      }
    }catch(_e){ /* 保留已渲染旧数据 */ }
  }

  function renderPoolStatus(p){
    let s = '';
    if(p.kind === 'theme'){
      const rows = memberRowsForPool(p);
      s += themePoolSummaryHtml(p, rows);
      if(p.tags && p.tags.length){
        s += '<div style="margin:8px 0">' + p.tags.map(t => '<span class="pool-pill muted">' + esc(t) + '</span>').join(' ') + '</div>';
      }
      // 样本明细（前 5）
      if(rows.length){
        s += '<div style="margin-top:8px"><b style="font-size:13px">样本</b><div class="hint" style="margin-top:4px">';
        rows.slice(0, 5).forEach(r => {
          s += esc(r.name || r.symbol || r.code) + '/' + esc(r.theme_name || '—')
            + '/' + esc(r.stock_role_zh || '—') + '；';
        });
        s += '</div></div>';
      }
      window.VibeUtils.setHTML($('#pool-result'), s);
      return;
    }
    if(p.resolved){
      s += '<div class="hint">最近解析 ' + p.resolved.members.length + ' 只（'
        + new Date(p.resolved.ts*1000).toLocaleString() + '）</div>';
    }
    if(p.last_backtest && p.last_backtest.metrics){
      const m = p.last_backtest.metrics;
      s += '<div class="hint">最近回测：收益 <b class="' + pctCls(m.total_return) + '">'
        + fmt((m.total_return||0)*100,1) + '%</b> · 夏普 ' + fmt(m.sharpe,2)
        + ' · 回撤 ' + fmt((m.max_drawdown||0)*100,1) + '% '
        + '<a href="#" id="pool-open-run">查看报告</a></div>';
    }
    if(p.optimize_meta && p.optimize_meta.best){
      const b = p.optimize_meta.best;
      s += '<div class="hint">最优(' + esc(p.optimize_meta.metric) + ')：'
        + esc(JSON.stringify(b.candidate)) + ' → ' + fmt(b.metric,4) + '</div>';
    }
    window.VibeUtils.setHTML($('#pool-result'), s);
    const a = $('#pool-open-run');
    if(a && p.last_backtest && p.last_backtest.run_id){
      a.addEventListener('click', async e=>{
        e.preventDefault();
        try{
          const r = await API.get('/api/backtest/result?id='+encodeURIComponent(p.last_backtest.run_id));
          window.VibeUtils.setHTML($('#pool-result'), '<pre style="font-size:12px;max-height:320px;overflow:auto">'
            + esc(JSON.stringify(r, null, 1).slice(0, 6000)) + '</pre>');
        }catch(err){ toast(err.message, true); }
      });
    }
  }

  function collectPatch(){
    const p = byId(CUR); if(!p) return null;
    collectFilters();
    const patch = {
      name: $('#pool-ed-name').value.trim(),
      filters: FILTERS,
      backtest_cfg: {
        start: $('#pool-cfg-start').value,
        end: $('#pool-cfg-end').value,
        mode: $('#pool-cfg-mode').value,
        top_n: +$('#pool-cfg-topn').value || 5,
        alpha_ids: $('#pool-cfg-alphas').value.split(/[,，\s]+/).map(s=>s.trim()).filter(Boolean),
      },
    };
    const st = $('#pool-strategy').value;
    patch.strategy = st ? {type: st, params: (p.strategy&&p.strategy.type===st)?(p.strategy.params||{}):{}} : null;
    if(!p.parent_id){
      patch.members = $('#pool-ed-members').value.split(/[,，\s]+/).map(s=>s.trim()).filter(Boolean);
    }
    if(p.kind==='predict') patch.linked_pool_id = $('#pool-ed-linked').value || null;
    return patch;
  }

  async function save(){
    const patch = collectPatch(); if(!patch) return;
    try{
      await API.post('/api/pools', Object.assign({action:'update', id:CUR}, patch));
      toast('已保存');
      await reload(true);
    }catch(e){ toast(e.message, true); }
  }

  async function newPool(kind){
    const name = prompt(kind==='backtest' ? '新回测池名称：' : '新预测池名称：');
    if(!name) return;
    let parent_id = null;
    const same = FLAT.filter(p=>p.kind===kind);
    if(same.length && CUR && byId(CUR) && byId(CUR).kind===kind){
      if(confirm(`挂在当前选中池「${byId(CUR).name}」下面作为子池？\n（确定=子池 / 取消=根池）`)) parent_id = CUR;
    }
    let linked = null;
    if(kind==='predict' && FLAT.some(p=>p.kind==='backtest')){
      const bt = FLAT.filter(p=>p.kind==='backtest');
      const pick = prompt('关联哪个回测池？输入序号：\n' + bt.map((p,i)=>`${i+1}. ${p.name}`).join('\n'), '1');
      const idx = parseInt(pick, 10);
      if(idx>=1 && idx<=bt.length) linked = bt[idx-1].id;
    }
    try{
      const r = await API.post('/api/pools', {action:'create', kind, name, parent_id,
        linked_pool_id: linked});
      toast('已创建 ' + r.pool.name);
      await reload();
      select(r.pool.id);
    }catch(e){ toast(e.message, true); }
  }

  async function runResolve(){
    try{
      const r = await API.post('/api/pools', {action:'run', id:CUR});
      let html = `<h4>解析结果：${r.members.length} 只</h4>`;
      html += '<div class="table-wrap"><table><thead><tr><th>层级</th><th>池</th><th>输入</th><th>输出</th></tr></thead><tbody>'
        + r.timeline.map(t=>`<tr><td>-</td><td>${esc(t.name)}</td><td>${esc(t.in)}</td><td>${esc(t.out)}</td></tr>`).join('')
        + '</tbody></table></div>';
      html += `<div class="hint" style="font-size:12px;margin-top:6px">${r.members.slice(0,80).map(esc).join('，')}${r.members.length>80?' …':''}</div>`;
      window.VibeUtils.setHTML($('#pool-result'), html);
      await reload(true);
    }catch(e){ toast(e.message, true); }
  }

  async function runBacktest(){
    const btn = $('#pool-backtest'); btn.disabled = true; btn.textContent = '⏳ 回测中…';
    try{
      const r = await API.post('/api/pools', {action:'backtest', id:CUR});
      const m = (r.record && r.record.metrics) || {};
      window.VibeUtils.setHTML($('#pool-result'), `<h4>回测完成（${r.members} 只）</h4>
        <div class="table-wrap"><table><tbody>
        <tr><td>总收益</td><td class="${pctCls(m.total_return)}">${fmt((m.total_return||0)*100,2)}%</td></tr>
        <tr><td>年化</td><td>${fmt((m.annual_return||0)*100,2)}%</td></tr>
        <tr><td>夏普</td><td>${fmt(m.sharpe,2)}</td></tr>
        <tr><td>最大回撤</td><td>${fmt((m.max_drawdown||0)*100,2)}%</td></tr>
        <tr><td>胜率</td><td>${fmt((m.win_rate||0)*100,1)}%</td></tr>
        </tbody></table></div>
        <div class="hint" style="font-size:12px">run: ${esc(r.record.run_id||'')}</div>`);
      await reload(true);
    }catch(e){ toast(e.message, true); }
    btn.disabled = false; btn.textContent = '📊 回测池';
  }

  async function runOptimize(){
    let grid;
    try{ grid = JSON.parse($('#pool-opt-grid').value); }catch(e){ toast('网格 JSON 解析失败', true); return; }
    grid.kind = $('#pool-opt-kind').value;
    grid.metric = $('#pool-opt-metric').value;
    const apply = $('#pool-opt-apply').checked;
    const btn = $('#pool-opt-run'); btn.disabled = true; btn.textContent = '⏳ 寻优中…';
    try{
      const r = await API.post('/api/pools', {action:'optimize', id:CUR, grid, apply});
      let html = `<h4>寻优完成：${r.results.length} 组候选${r.best?'，最优已'+ (r.applied?'应用':'选定'):'，无有效结果'}</h4>`;
      if(r.best) html += `<div class="hint">🏆 ${esc(JSON.stringify(r.best.candidate))} → ${fmt(r.best.metric,4)}</div>`;
      const top = r.results.filter(x=>x.metric!=null && isFinite(x.metric)).slice(0,10);
      if(top.length){
        html += '<div class="table-wrap"><table><thead><tr><th>#</th><th>候选</th><th>指标</th><th>样本</th></tr></thead><tbody>'
          + top.map((x,i)=>`<tr><td>${i+1}</td><td style="font-size:11px">${esc(JSON.stringify(x.candidate))}</td><td>${fmt(x.metric,4)}</td><td>${x.n||''}</td></tr>`).join('')
          + '</tbody></table></div>';
      }
      window.VibeUtils.setHTML($('#pool-opt-result'), html);
      await reload(true);
    }catch(e){ toast(e.message, true); }
    btn.disabled = false; btn.textContent = '🚀 开始寻优';
  }

  async function runSync(){
    if(!confirm('从关联的回测池同步 策略/过滤器/α配置 到本预测池？')) return;
    try{
      const r = await API.post('/api/pools', {action:'sync', id:CUR});
      toast('已同步：' + (r.changed||[]).join('、'));
      await reload(true);
    }catch(e){ toast(e.message, true); }
  }

  async function del(){
    const p = byId(CUR); if(!p) return;
    const kids = FLAT.filter(x=>x.parent_id===CUR).length;
    if(!confirm(`删除「${p.name}」？${kids?`（含 ${kids} 个子池）`:''}`)) return;
    try{
      await API.post('/api/pools', {action:'delete', id:CUR, cascade:true});
      toast('已删除');
      CUR = null;
      $('#pool-editor').classList.add('hidden');
      await reload();
    }catch(e){ toast(e.message, true); }
  }

  function bind(){
    $all('#pool-subnav [data-pool-ws]').forEach(b => {
      b.addEventListener('click', () => setWorkspace(b.getAttribute('data-pool-ws'), true));
    });
    $all('#pool-axis-tabs [data-pool-axis]').forEach(b => {
      b.addEventListener('click', () => setThemeAxis(b.getAttribute('data-pool-axis')));
    });
    const asofSel = $('#pool-asof');
    if(asofSel) asofSel.addEventListener('change', () => setAsof(asofSel.value, true));
    const prev = $('#pool-asof-prev');
    const next = $('#pool-asof-next');
    if(prev) prev.addEventListener('click', () => shiftAsof(-1));
    if(next) next.addEventListener('click', () => shiftAsof(1));
    $all('.pool-kpi[data-lane]').forEach(k => {
      k.addEventListener('click', () => {
        const lane = k.getAttribute('data-lane');
        const pid = LANE_POOL[lane];
        if(!pid) return;
        THEME_AXIS = 'life';
        setWorkspace('theme', false);
        setThemeAxis('life');
        if(byId(pid)) select(pid);
        else toast('请先加载题材日池以生成情绪池', true);
      });
    });
    $all('.pool-kpi[data-mon-kpi]').forEach(k => {
      k.addEventListener('click', () => {
        const key = k.getAttribute('data-mon-kpi');
        const map = {
          hits: 'theme_monitor',
          triggered: 'theme_mon_n_trigger',
          n_setup: 'theme_mon_n_setup',
          duck_break: 'theme_mon_duck_break',
          weak: 'theme_mon_weak',
        };
        const pid = map[key];
        if(!pid) return;
        THEME_AXIS = 'monitor';
        setWorkspace('theme', false);
        setThemeAxis('monitor');
        if(byId(pid)) select(pid);
        else toast('请先日更形态监控以生成子池', true);
      });
    });
    $all('.pool-kpi[data-cross-kpi]').forEach(k => {
      k.addEventListener('click', () => {
        const id = k.getAttribute('data-cross-kpi');
        const map = { n: 'all', a: 'priority', b: 'confirm', pri: 'priority', pen: 'fund_penalty' };
        CROSS_BUCKET = map[id] || 'all';
        setWorkspace('cross', true);
        renderCrossTrees();
        renderCrossKpis();
        renderCrossDetail();
      });
    });
    $('#pool-new-backtest').addEventListener('click', ()=>{ setWorkspace('backtest', false); newPool('backtest'); });
    $('#pool-new-predict').addEventListener('click', ()=>{ setWorkspace('predict', false); newPool('predict'); });
    const syncThemeBtn = $('#pool-sync-theme');
    if(syncThemeBtn) syncThemeBtn.addEventListener('click', syncThemeLanes);
    const syncMonBtn = $('#pool-sync-monitor');
    if(syncMonBtn) syncMonBtn.addEventListener('click', syncThemeMonitor);
    const calibMonBtn = $('#pool-calib-monitor');
    if(calibMonBtn) calibMonBtn.addEventListener('click', calibrateThemeMonitor);
    const paperMonBtn = $('#pool-paper-monitor');
    if(paperMonBtn) paperMonBtn.addEventListener('click', refreshMonitorPaper);
    const syncLbBtn = $('#pool-sync-lianban');
    if(syncLbBtn) syncLbBtn.addEventListener('click', syncLianbanPools);
    const syncObsBtn = $('#pool-sync-obs');
    if(syncObsBtn) syncObsBtn.addEventListener('click', syncObsBacktest);
    const syncCrossBtn = $('#pool-sync-cross');
    if(syncCrossBtn) syncCrossBtn.addEventListener('click', () => loadCrossScore(ASOF, true));
    const syncStatsBtn = $('#pool-refresh-member-stats');
    if(syncStatsBtn) syncStatsBtn.addEventListener('click', () => refreshMemberStats({ force: true }));
    $('#pool-reload').addEventListener('click', ()=>{
      if(WS === 'cross') return loadCrossScore(ASOF, true);
      return reload(true);
    });
    $('#pool-save').addEventListener('click', save);
    $('#pool-run').addEventListener('click', runResolve);
    $('#pool-backtest').addEventListener('click', runBacktest);
    $('#pool-optimize').addEventListener('click', ()=>$('#pool-optimize-panel').classList.toggle('hidden'));
    $('#pool-opt-run').addEventListener('click', runOptimize);
    $('#pool-sync').addEventListener('click', runSync);
    $('#pool-delete').addEventListener('click', del);
    $all('[data-add-filter]').forEach(b=>b.addEventListener('click', ()=>{
      const t = b.dataset.addFilter;
      const tpl = {factor:{type:'factor',alpha_ids:['qlib158_roc20'],top_n:10},
                   strategy:{type:'strategy',strategy:'ma_cross',params:{short:5,long:20},recent:3,mode:'buy'},
                   news:{type:'news',mode:'hot',min_score:3.0},
                   limit:{type:'limit',n:20}}[t];
      FILTERS.push(tpl); renderFilters();
    }));
  }

  window.loadPools = async function(){
    bind._done = bind._done || (bind(), true);
    try{ await reload(); }catch(e){ toast(e.message, true); }
  };
})();
