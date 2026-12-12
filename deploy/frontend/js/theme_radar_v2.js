// 题材雷达 V3：六工作区研究台 + 统一详情抽屉（Legacy API 只展示，不自造评分）
(function () {
  const $ = (id) => document.getElementById(id);
  const U = window.VibeUtils;
  const esc = (U && U.esc) ? U.esc : (s) => String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

  const WORKSPACES = [
    { id: 'market', label: '市场总览', blurb: '环境 · 风险 · 监控' },
    { id: 'mainlines', label: '题材主线', blurb: '等级 · 生命周期' },
    { id: 'structure', label: '题材结构', blurb: '产业链 · 个股角色' },
    { id: 'candidates', label: '机会发现', blurb: '候选池 · 机会通道' },
    { id: 'events', label: '事件与审核', blurb: '事件树 · AI 审核' },
    { id: 'verify', label: '验证与复盘', blurb: '双轨 · 日报 · 告警' },
  ];

  let active = 'market';
  let cache = {};
  let loading = false;
  let loadSeq = 0;
  let pageBound = false;
  let embeddedBound = false;
  let eventTab = 'center';
  let candFilter = 'all';
  let structureThemeId = '';
  let drawer = { open: false, type: '', title: '', payload: null };

  function setHTML(el, html) {
    if (!el) return;
    if (U && typeof U.setHTML === 'function') U.setHTML(el, html);
    else el.innerHTML = html;
  }

  // core.js 里 API 是顶层 const，不在 window 上；必须用未限定名 API / authHeaders
  function apiGet(path, timeoutMs) {
    const ms = timeoutMs || 60000;
    if (typeof API !== 'undefined' && API && typeof API.get === 'function') {
      return API.get(path, { timeoutMs: ms });
    }
    const ctrl = new AbortController();
    const to = setTimeout(() => ctrl.abort(), ms);
    const hdrs = (typeof authHeaders === 'function') ? authHeaders() : {};
    return fetch(path, { headers: hdrs, credentials: 'same-origin', signal: ctrl.signal })
      .then((r) => (typeof chk === 'function' ? chk(r) : r.json()))
      .finally(() => clearTimeout(to));
  }

  function apiPost(path, body, timeoutMs) {
    const ms = timeoutMs || 60000;
    if (typeof API !== 'undefined' && API && typeof API.post === 'function') {
      return API.post(path, body, { timeoutMs: ms });
    }
    const ctrl = new AbortController();
    const to = setTimeout(() => ctrl.abort(), ms);
    const hdrs = (typeof authHeaders === 'function')
      ? authHeaders({ 'Content-Type': 'application/json' })
      : { 'Content-Type': 'application/json' };
    if (typeof csrfToken === 'function') {
      const csrf = csrfToken();
      if (csrf) hdrs['X-CSRF-Token'] = csrf;
    }
    return fetch(path, {
      method: 'POST',
      credentials: 'same-origin',
      headers: hdrs,
      body: JSON.stringify(body || {}),
      signal: ctrl.signal,
    })
      .then((r) => (typeof chk === 'function' ? chk(r) : r.json()))
      .finally(() => clearTimeout(to));
  }

  function envData(res) {
    if (!res || res.ok === false || res.error) return null;
    return res.data != null ? res.data : res;
  }

  function status(msg) {
    const a = $('trv2-status');
    const b = $('theme-v2-status');
    if (a) a.textContent = msg || '';
    if (b) b.textContent = msg || '';
  }

  function setAsof(text) {
    const el = $('trv2-asof');
    if (el) el.textContent = text || '基准日未加载';
  }

  function setHealth(text, ok) {
    const el = $('trv3-health');
    if (!el) return;
    el.textContent = text || '';
    el.classList.toggle('is-bad', ok === false);
    el.classList.toggle('is-ok', ok === true);
  }

  function setDataState(text, stale) {
    const el = $('trv3-data-state');
    if (!el) return;
    el.textContent = text || '数据状态 · —';
    el.classList.toggle('is-stale', !!stale);
  }

  function bodyEl() {
    return $('trv2-body') || $('theme-v2-body');
  }

  function navShow(view) {
    if (window.VibeNav && typeof window.VibeNav.show === 'function') window.VibeNav.show(view);
  }

  function dash(v) {
    return v == null || v === '' ? '—' : String(v);
  }

  function levelZh(row) {
    const raw = row && (row.mainline_level_zh || row.mainline_level || row.level);
    if (raw == null || raw === '') return '—';
    const s = String(raw);
    const u = s.toUpperCase();
    const map = {
      STRENGTHENING: '主线强化',
      CONFIRMED: '主线确认',
      CANDIDATE: '主线候选',
      DIVERGING: '主线分歧',
      DECLINING: '主线衰退',
      ENDED: '主线结束',
      POTENTIAL: '潜在主线',
      WEAK: '弱势题材',
      WATCH: '观察',
      NONE: '非主线',
    };
    return map[u] || s;
  }

  function lifeZh(row) {
    const raw = row && (row.lifecycle_zh || row.lifecycle);
    if (raw == null || raw === '') return '—';
    const s = String(raw);
    const u = s.toUpperCase();
    const map = {
      IGNITE: '启动',
      LAUNCH: '启动',
      FERMENT: '发酵',
      ACCELERATE: '加速',
      CLIMAX: '高潮',
      DIFFUSION: '扩散',
      DIVERGE: '分歧',
      FADE: '退潮',
      RECLAIM: '反核',
      RESTART: '再启动',
      DORMANT: '休眠',
    };
    return map[u] || s;
  }

  function roleZh(code) {
    const s = String(code || '').toUpperCase();
    const map = {
      LIMITUP_LEADER: '连板龙头',
      TREND_LEADER: '趋势龙头',
      CAPACITY_CORE: '容量中军',
      LOW_POSITION_START: '低位启动股',
      CATCHUP: '补涨股',
      CHAIN_CORE: '产业链核心股',
      FOLLOWER: '普通跟风股',
      WEAK_FOLLOWER: '弱势跟风股',
      BALANCED: '均衡',
      LEADER_STRONG_CORE_WEAK: '龙头强·中军弱',
      LEADER_WEAK_CORE_STRONG: '龙头弱·中军强',
      LEADER_CORE_SYNC: '龙头中军同步',
      CORE_WEAK_THEME_ACTIVE: '中军弱·题材仍活',
      HIGH_WEAK_LOW_ACTIVE: '高位弱·低位活',
      FOLLOWER_EXPAND: '跟风扩散',
      FOLLOWER_SHRINK: '跟风收缩',
    };
    if (!code && code !== 0) return '—';
    return map[s] || String(code);
  }

  function channelZh(code) {
    const s = String(code || '').toUpperCase();
    const map = {
      LIMITUP: '连板晋级',
      TREND: '趋势机会',
      INDUSTRY_CHAIN: '题材共振',
      LOW_POSITION: '新兴/低位',
    };
    if (!code && code !== 0) return '—';
    return map[s] || String(code);
  }

  function pipelineLists(pipe) {
    const p = pipe || {};
    const yjBlock = p.yijiner || {};
    const ejBlock = p.erjinsan || {};
    const pick = (block, extras) => {
      const rows = [];
      if (Array.isArray(block)) return block.concat(extras || []);
      if (block && typeof block === 'object') {
        rows.push(...(block.top || []), ...(block.watch || []), ...(block.all_tiered || []));
      }
      rows.push(...(extras || []));
      const seen = {};
      return rows.filter((r) => {
        if (!r || typeof r !== 'object') return false;
        const code = String(r.code || r.stock_code || '');
        if (code && seen[code]) return false;
        if (code) seen[code] = 1;
        return true;
      });
    };
    return {
      yj: pick(yjBlock, [].concat(p.yj_top || [], p.one_to_two || [], (p.picks && p.picks.yj) || [])),
      ej: pick(ejBlock, [].concat(p.ej_top || [], p.two_to_three || [], (p.picks && p.picks.ej) || [])),
      yjUniverse: Number((yjBlock && yjBlock.universe_n) || 0),
      ejUniverse: Number((ejBlock && ejBlock.universe_n) || (ejBlock && ejBlock.tiered_n) || 0),
    };
  }

  function nonemptyList(primary, fallback) {
    if (Array.isArray(primary) && primary.length) return primary;
    if (Array.isArray(fallback) && fallback.length) return fallback;
    return Array.isArray(primary) ? primary : (Array.isArray(fallback) ? fallback : []);
  }

  function riskLevelZh(code) {
    const s = String(code || '').toUpperCase();
    const map = {
      NORMAL: '正常',
      OK: '正常',
      LOW: '偏低',
      ELEVATED: '偏高',
      HIGH: '偏高',
      WARN: '警告',
      WARNING: '警告',
      CRITICAL: '严重',
      SEVERE: '严重',
      FAIL: '失败',
      BAD: '异常',
    };
    if (!code && code !== 0) return '—';
    return map[s] || String(code);
  }

  function healthZh(code) {
    const s = String(code || '').toUpperCase();
    const map = {
      OK: '正常',
      PASS: '正常',
      HEALTHY: '正常',
      WARN: '警告',
      DEGRADED: '降级',
      FAIL: '失败',
      ERROR: '异常',
      DOWN: '中断',
    };
    if (!code && code !== 0) return '—';
    return map[s] || String(code);
  }

  function _labelsOf(list) {
    return (list || []).map((x) => {
      if (x == null) return '';
      if (typeof x === 'string' || typeof x === 'number') return String(x);
      return String(x.label || x.name || x.theme_name || x.theme || '');
    }).filter(Boolean);
  }

  function _rankOf(list, name) {
    const arr = list || [];
    for (let i = 0; i < arr.length; i += 1) {
      if (String(arr[i]) === String(name)) return i + 1;
    }
    return null;
  }

  function _cellMeta(day, label) {
    const hit = ((day && day.cells) || []).find((c) => c && c.label === label);
    if (!hit) return null;
    return {
      rank_now: hit.rank,
      height: hit.max_lbts,
      max_lbts: hit.max_lbts,
      zt_count: hit.zt_count,
      height_score: hit.height_score,
    };
  }

  function _detailMap(rows) {
    const m = Object.create(null);
    (rows || []).forEach((r) => {
      if (r && r.label) m[r.label] = r;
    });
    return m;
  }

  function _shortName6(name) {
    const s = String(name || '');
    return s.length > 6 ? (s.slice(0, 6) + '…') : s;
  }

  /** Legacy 同款日切交接面板：标题计数 + 明细表 + 进出热力 + 名次热力 */
  function handoffPanelHtml(rot) {
    const stage = (rot && rot.stage) || {};
    const days = stage.days || rot.days || [];
    const handoff = stage.handoff || rot.handoff || {};
    const dates = stage.dates || [];
    if (!days.length) {
      return '<p class="hint stale">交接数据暂不可用（需近 N 日题材日榜）。可点刷新，或打开 Legacy 页强制重建。</p>'
        + '<p class="hint"><button type="button" class="btn" data-trv3-open-legacy-handoff>打开 Legacy 日切交接</button></p>';
    }
    const realDays = days.filter((d) => !d.missing && (d.top || []).length);
    const asofDay = realDays.length ? realDays[realDays.length - 1] : {};
    const prevDay = realDays.length >= 2 ? realDays[realDays.length - 2] : null;
    const asofDate = handoff.asof_date
      || (dates.length ? dates[dates.length - 1] : '')
      || (asofDay && asofDay.date)
      || rot.asof
      || '';
    const asofIdx = days.findIndex((d) => d.date === asofDate);
    const carryAll = nonemptyList(asofDay.stay, handoff.carry || []);
    const enterAll = nonemptyList(asofDay.enter, handoff.intrude || []);
    const exitAll = nonemptyList(asofDay.exit, handoff.drop || []);
    const carryMeta = _detailMap(handoff.carry_detail);
    const enterMeta = _detailMap(handoff.intrude_detail);
    const exitMeta = _detailMap(handoff.drop_detail);
    const fromDate = (days[0] && days[0].date) || '';
    const topK = Math.max(1, Number(stage.top_k || 10));
    const radarAsof = ((cache.radar || {}).trade_date) || '';
    const lag = radarAsof && asofDate
      && String(asofDate).slice(0, 10) !== String(radarAsof).slice(0, 10);

    const hint = esc(fromDate) + ' → ' + esc(asofDate)
      + ' · Top' + esc(String(topK))
      + ' · 承接 ' + esc(String(carryAll.length))
      + ' / 新进 ' + esc(String(enterAll.length))
      + ' / 掉出 ' + esc(String(exitAll.length))
      + ' · 高度=名次×连板 · 点击行打开题材'
      + (lag ? (' · <span class="stale">⚠交接基准落后热度榜 ' + esc(radarAsof) + '</span>') : '');

    const rows = [];
    function pushRole(list, metaMap, role, mark) {
      _labelsOf(list).forEach((n) => {
        let m = metaMap[n] || {};
        if (!m.label) {
          const fromAsof = _cellMeta(asofDay, n);
          const fromPrev = _cellMeta(prevDay, n);
          if (role === '掉出') {
            m = Object.assign({}, fromPrev || {}, {
              rank_prev: _rankOf(prevDay && prevDay.top, n),
              rank_now: null,
            });
          } else if (role === '新进') {
            m = Object.assign({}, fromAsof || {}, {
              rank_prev: null,
              rank_now: (fromAsof && fromAsof.rank_now) || _rankOf(asofDay.top, n),
            });
          } else {
            m = Object.assign({}, fromAsof || {}, {
              rank_prev: _rankOf(prevDay && prevDay.top, n),
              rank_now: (fromAsof && fromAsof.rank_now) || _rankOf(asofDay.top, n),
            });
          }
        }
        rows.push({
          role: role,
          mark: mark,
          name: n,
          prev: m.rank_prev != null ? m.rank_prev : _rankOf(prevDay && prevDay.top, n),
          now: m.rank_now != null ? m.rank_now : _rankOf(asofDay.top, n),
          height: m.height != null ? m.height : m.max_lbts,
          zt_count: m.zt_count,
          height_score: m.height_score,
        });
      });
    }
    pushRole(carryAll, carryMeta, '承接', '=');
    pushRole(enterAll, enterMeta, '新进', '↑');
    pushRole(exitAll, exitMeta, '掉出', '↓');

    let table = '<div class="table-wrap"><table class="trv3-table trv3-handoff-table"><thead><tr>'
      + '<th>角色</th><th>题材</th><th>昨名次</th><th>今名次</th><th>连板高</th><th>涨停数</th><th>高度分</th><th>名次变化</th>'
      + '</tr></thead><tbody>';
    if (!rows.length) {
      table += '<tr><td colspan="8" class="hint">无进出记录</td></tr>';
    } else {
      rows.forEach((r) => {
        let delta = '—';
        let dCls = '';
        if (r.prev != null && r.now != null) {
          const dlt = r.prev - r.now;
          if (dlt > 0) { delta = '↑' + dlt; dCls = 'up'; }
          else if (dlt < 0) { delta = '↓' + Math.abs(dlt); dCls = 'down'; }
          else delta = '0';
        } else if (r.prev == null && r.now != null) {
          delta = '新进'; dCls = 'up';
        } else if (r.prev != null && r.now == null) {
          delta = '掉出'; dCls = 'down';
        }
        const roleCls = r.role === '承接' ? 'flow-stay'
          : (r.role === '新进' ? 'flow-up' : 'flow-down');
        table += '<tr class="is-click" data-theme-open="" data-theme-name="' + esc(r.name) + '">'
          + '<td class="mono ' + roleCls + '">' + esc(r.mark) + ' ' + esc(r.role) + '</td>'
          + '<td>' + esc(r.name) + '</td>'
          + '<td class="mono">' + (r.prev != null ? ('#' + esc(String(r.prev))) : '—') + '</td>'
          + '<td class="mono">' + (r.now != null ? ('#' + esc(String(r.now))) : '—') + '</td>'
          + '<td class="mono">' + (r.height != null && Number(r.height) > 0 ? (esc(String(r.height)) + '板') : '—') + '</td>'
          + '<td class="mono">' + (r.zt_count != null ? esc(String(r.zt_count)) : '—') + '</td>'
          + '<td class="mono">' + (r.height_score != null ? esc(String(r.height_score)) : '—') + '</td>'
          + '<td class="mono ' + dCls + '">' + esc(delta) + '</td></tr>';
      });
    }
    table += '</tbody></table></div>';

    // 进出热力
    let flow = '<div class="table-wrap" style="margin-top:10px"><table class="trv3-table trv3-handoff-heat"><thead><tr><th>指标</th>';
    days.forEach((d, di) => {
      flow += '<th class="mono' + (di === asofIdx ? ' asof-col' : '') + '">'
        + esc((d.date || '').slice(5)) + (d.missing ? '*' : '') + '</th>';
    });
    flow += '<th>合计</th></tr></thead><tbody>';
    [
      { key: 'enter', label: '↑新进', cls: 'flow-up' },
      { key: 'stay', label: '=留守', cls: 'flow-stay' },
      { key: 'exit', label: '↓掉出', cls: 'flow-down' },
    ].forEach((m) => {
      let sum = 0;
      flow += '<tr><td class="' + m.cls + '">' + esc(m.label) + '</td>';
      days.forEach((d, di) => {
        const asofCls = di === asofIdx ? ' asof-col' : '';
        if (d.missing) {
          flow += '<td class="hint' + asofCls + '">·</td>';
          return;
        }
        const n = (d[m.key] || []).length;
        sum += n;
        flow += '<td class="mono ' + m.cls + asofCls + '">' + n + '</td>';
      });
      flow += '<td class="mono">' + sum + '</td></tr>';
    });
    flow += '</tbody></table></div>';

    // 逐日名次热力
    let stageTbl = '<div class="table-wrap" style="margin-top:10px"><table class="trv3-table trv3-handoff-heat"><thead><tr><th>名次</th>';
    days.forEach((d, di) => {
      stageTbl += '<th class="mono' + (di === asofIdx ? ' asof-col' : '') + '">'
        + esc((d.date || '').slice(5)) + (d.missing ? '*' : '') + '</th>';
    });
    stageTbl += '</tr></thead><tbody>';
    for (let rk = 1; rk <= topK; rk += 1) {
      stageTbl += '<tr><td class="mono">第' + rk + '</td>';
      days.forEach((d, di) => {
        const asofCls = di === asofIdx ? ' asof-col' : '';
        if (d.missing) {
          stageTbl += '<td class="hint' + asofCls + '">·</td>';
          return;
        }
        const lab = (d.top || [])[rk - 1];
        if (!lab) {
          stageTbl += '<td class="hint' + asofCls + '">·</td>';
          return;
        }
        const mark = (d.enter || []).indexOf(lab) >= 0 ? '↑'
          : ((d.stay || []).indexOf(lab) >= 0 ? '=' : '·');
        stageTbl += '<td class="is-click' + asofCls + '" data-theme-open="" data-theme-name="'
          + esc(lab) + '" title="' + esc((d.date || '') + ' #' + rk + ' ' + lab) + '">'
          + '<span class="mono">' + mark + '</span> ' + esc(_shortName6(lab)) + '</td>';
      });
      stageTbl += '</tr>';
    }
    stageTbl += '</tbody></table></div>';

    return '<p class="hint" style="margin-bottom:8px">' + hint + '</p>'
      + table
      + '<h4 class="trv3-subhead" style="margin-top:12px">日切进出热力（↑新进 / =留守 / ↓掉出）</h4>'
      + flow
      + '<h4 class="trv3-subhead" style="margin-top:12px">逐日名次热力（行=名次 · 列=交易日 · 格=题材）</h4>'
      + stageTbl
      + '<p class="hint" style="margin-top:8px">源 ' + esc(rot.source || '—')
      + ' · <button type="button" class="btn" data-trv3-open-legacy-handoff>在 Legacy 页打开原面板</button></p>';
  }

  function rotationBundle() {
    const radar = cache.radar || {};
    const persist = cache.persist || {};
    const dedicated = cache.rotation || {};

    // 优先专用 /api/theme/rotation，其次 radar.rotation.rotation_stage，再次 persist.rotation_stage
    let stage = null;
    let handoff = {};
    let dates = [];

    const dedicatedStage = dedicated.rotation_stage || (
      (dedicated.days || dedicated.handoff) ? dedicated : null
    );
    if (dedicatedStage) {
      stage = dedicatedStage.rotation_stage || dedicatedStage;
      handoff = stage.handoff || dedicated.handoff || {};
      dates = stage.dates || dedicated.dates || [];
    } else if (radar.rotation) {
      const rot = radar.rotation;
      stage = rot.rotation_stage || null;
      handoff = (stage && stage.handoff) || rot.handoff || {};
      dates = (stage && stage.dates) || rot.dates || [];
      if (!stage) stage = { days: [], handoff: handoff, dates: dates };
    } else if (persist.rotation_stage) {
      stage = persist.rotation_stage;
      handoff = stage.handoff || {};
      dates = stage.dates || persist.dates || [];
    } else {
      stage = { days: [], handoff: {}, dates: [] };
    }

    const days = stage.days || [];
    const realDays = days.filter((d) => !d.missing && (d.top || []).length);
    const asofDay = realDays.length ? realDays[realDays.length - 1] : {};

    // 空数组 [] 在 JS 里是 truthy，不能用 || 回退到 handoff
    let carry = _labelsOf(nonemptyList(asofDay.stay, handoff.carry || handoff.carry_detail));
    let enter = _labelsOf(nonemptyList(asofDay.enter, handoff.intrude || handoff.intrude_detail));
    let exit = _labelsOf(nonemptyList(asofDay.exit, handoff.drop || handoff.drop_detail));

    // 回退：用雷达题材上的 rotation_tag（连续/新晋/退潮/回流）
    if (!carry.length && !enter.length && !exit.length) {
      const themes = radar.themes || [];
      enter = themes.filter((t) => t.rotation_tag === '新晋' || t.rotation_tag === '回流')
        .map((t) => t.name || t.label).filter(Boolean);
      carry = themes.filter((t) => t.rotation_tag === '连续')
        .map((t) => t.name || t.label).filter(Boolean);
      exit = themes.filter((t) => t.rotation_tag === '退潮')
        .map((t) => t.name || t.label).filter(Boolean);
    }

    return {
      stage,
      handoff,
      days,
      carry,
      enter,
      exit,
      asof: handoff.asof_date
        || (dates.length ? dates[dates.length - 1] : '')
        || (asofDay && asofDay.date)
        || '',
      source: dedicatedStage ? 'rotation_api'
        : (radar.rotation ? 'radar' : (persist.rotation_stage ? 'persist' : 'tag_fallback')),
    };
  }

  function ladderTiers() {
    const groups = ((cache.lianban || {}).groups) || [];
    const map = { 1: 0, 2: 0, 3: 0, '4+': 0 };
    let maxLb = 0;
    groups.forEach((g) => {
      const n = Number(g.lbts) || 0;
      const c = Number(g.count) || ((g.stocks || []).length) || 0;
      if (n > maxLb) maxLb = n;
      if (n <= 1) map[1] += c;
      else if (n === 2) map[2] += c;
      else if (n === 3) map[3] += c;
      else if (n >= 4) map['4+'] += c;
    });
    return { map, maxLb, groups };
  }

  function openDrawer(type, title, payload) {
    drawer = { open: true, type: type || 'info', title: title || '详情', payload: payload || null };
    const root = $('trv3-drawer');
    const ws = root && root.closest('.trv3-workspace');
    if (!root) return;
    root.hidden = false;
    root.classList.add('is-open');
    if (ws) ws.classList.add('drawer-open');
    const kick = $('trv3-drawer-kicker');
    const ht = $('trv3-drawer-title');
    if (kick) kick.textContent = ({ theme: '题材详情', stock: '个股详情', event: '事件详情', run: '运行详情' }[type] || '详情');
    if (ht) ht.textContent = title || '—';
    renderDrawerBody();
  }

  function closeDrawer() {
    drawer.open = false;
    const root = $('trv3-drawer');
    const ws = root && root.closest('.trv3-workspace');
    if (!root) return;
    root.hidden = true;
    root.classList.remove('is-open');
    if (ws) ws.classList.remove('drawer-open');
  }

  function renderDrawerBody() {
    const body = $('trv3-drawer-body');
    if (!body) return;
    const p = drawer.payload || {};
    if (drawer.type === 'theme') {
      setHTML(body,
        kv([
          ['等级', esc(levelZh(p))],
          ['生命周期', esc(lifeZh(p))],
          ['热度', esc(dash(p.daily_heat != null ? p.daily_heat : p.score))],
          ['持续性', esc(dash(p.persistence != null ? p.persistence : p.streak))],
          ['结构', esc(dash(p.structure_quality))],
          ['theme_id', '<span class="mono">' + esc(dash(p.theme_id)) + '</span>'],
          ['证据', esc(((p.supporting_evidence || p.evidence || []).slice(0, 8) || []).join('；') || '—')],
        ]) +
        '<p class="hint" style="margin-top:12px">完整结构请切换到「题材结构」；历史甘特见主线页。</p>' +
        '<div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap">' +
        '<button type="button" class="btn" data-trv3-goto="structure" data-theme-id="' + esc(p.theme_id || '') + '">查看结构</button>' +
        '<button type="button" class="btn ghost" data-trv3-goto="mainlines">回到主线</button></div>'
      );
      body.querySelectorAll('[data-trv3-goto]').forEach((btn) => {
        btn.addEventListener('click', () => {
          const id = btn.getAttribute('data-theme-id');
          if (id) structureThemeId = id;
          switchWs(btn.getAttribute('data-trv3-goto') || 'mainlines');
        });
      });
      return;
    }
    if (drawer.type === 'stock') {
      setHTML(body,
        kv([
          ['代码', '<span class="mono">' + esc(dash(p.stock_code || p.code)) + '</span>'],
          ['名称', esc(dash(p.stock_name || p.name))],
          ['通道', esc(dash(p.candidate_channel || p.channel))],
          ['角色', esc(dash(p.stock_role || p.role))],
          ['状态', esc(dash(p.candidate_status || p.status))],
          ['置信', esc(dash(p.confidence))],
          ['题材', esc(dash(p.theme_name || p.theme || p.theme_id))],
          ['连板', esc(dash(p.lbts || p.max_lbts))],
        ]) +
        '<p class="hint" style="margin-top:12px">候选状态仅表示研究队列，不构成买入指令。</p>' +
        '<div style="margin-top:10px"><button type="button" class="btn" id="trv3-fill-mine">填入 AI 挖题材</button></div>'
      );
      const fill = $('trv3-fill-mine');
      if (fill) {
        fill.addEventListener('click', () => {
          const code = p.stock_code || p.code || '';
          switchWs('events');
          eventTab = 'mine';
          renderBody();
          setTimeout(() => {
            const inp = $('trv3-mine-code');
            if (inp && code) inp.value = String(code).replace(/\D/g, '').slice(0, 6);
          }, 0);
        });
      }
      return;
    }
    if (drawer.type === 'event') {
      setHTML(body,
        kv([
          ['标签', esc(dash(p.label))],
          ['theme_id', '<span class="mono">' + esc(dash(p.theme_id)) + '</span>'],
          ['家数', esc(dash(p.count))],
          ['最高连板', esc(dash(p.max_lbts))],
          ['状态', esc(dash(p.status || '观察'))],
        ]) +
        ((p.stocks || []).length
          ? ('<h4 class="trv3-subhead">关联个股</h4><div class="trv3-chip-row">' +
            (p.stocks || []).slice(0, 24).map((s) => (
              '<button type="button" class="trv3-chip" data-code="' + esc(s.code || s.stock_code || '') + '">' +
              esc(s.name || s.stock_name || s.code || '') + '</button>'
            )).join('') + '</div>')
          : '')
      );
      body.querySelectorAll('[data-code]').forEach((btn) => {
        btn.addEventListener('click', () => openDrawer('stock', btn.textContent, { code: btn.getAttribute('data-code') }));
      });
      return;
    }
    setHTML(body, '<pre class="trv3-pre">' + esc(JSON.stringify(p, null, 2)) + '</pre>');
  }

  function renderRail() {
    const rail = $('trv2-rail');
    if (rail) {
      setHTML(
        rail,
        WORKSPACES.map((w) => (
          '<button type="button" class="trv3-rail-item' + (w.id === active ? ' is-active' : '') +
          '" data-ws="' + esc(w.id) + '">' +
          '<span class="trv3-rail-label">' + esc(w.label) + '</span>' +
          '<span class="trv3-rail-blurb">' + esc(w.blurb) + '</span></button>'
        )).join('')
      );
      rail.querySelectorAll('[data-ws]').forEach((btn) => {
        btn.addEventListener('click', () => switchWs(btn.getAttribute('data-ws') || 'market'));
      });
    }
    renderEmbeddedTabs();
    const title = WORKSPACES.find((w) => w.id === active);
    const ht = $('trv2-stage-title');
    if (ht && title) ht.textContent = title.label;
  }

  function renderEmbeddedTabs() {
    const host = $('theme-v2-tabs');
    if (!host) return;
    setHTML(
      host,
      WORKSPACES.map((t) => (
        '<button type="button" class="btn theme-v2-tab' + (t.id === active ? ' primary' : '') +
        '" data-tab="' + esc(t.id) + '">' + esc(t.label) + '</button>'
      )).join('')
    );
    host.querySelectorAll('[data-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        active = btn.getAttribute('data-tab') || 'market';
        renderRail();
        renderBody();
      });
    });
  }

  function switchWs(id) {
    active = id || 'market';
    renderRail();
    renderBody();
    if (active === 'structure') ensureStructureLoaded();
    // 切到尚未加载的工作区时按需补齐，避免首屏把全部接口拖慢
    const asof = (cache.meta && cache.meta.asof)
      ? String(cache.meta.asof).replace(/-/g, '').slice(0, 8) : '';
    const q = asof ? ('?date=' + encodeURIComponent(asof)) : '';
    const missCand = (active === 'candidates' || active === 'verify') && !cache.candidates;
    const missEvents = (active === 'events' || active === 'verify') && !cache.events;
    const missVerify = active === 'verify' && !cache.dual && !cache.report;
    if (missCand || missEvents || missVerify || active === 'structure') {
      loadWorkspaceExtras(() => true, q, false).catch(() => {});
    }
  }

  function structureCacheMatches(themeId) {
    if (!themeId) return false;
    const s = cache.structure || {};
    return String(s.theme_id || '') === String(themeId)
      || (s.theme_name && String(s.theme_name) === String(themeId));
  }

  function pickStructureThemeId() {
    const mains = ((cache.mainlines || {}).mainlines) || [];
    if (!mains.length) return structureThemeId || '';
    if (structureThemeId && mains.some((r) => String(r.theme_id) === String(structureThemeId))) {
      return structureThemeId;
    }
    return mains[0].theme_id || '';
  }

  let structureLoadSeq = 0;
  function ensureStructureLoaded(force) {
    structureThemeId = pickStructureThemeId();
    if (!structureThemeId) return;
    if (!force && structureCacheMatches(structureThemeId)) return;
    loadStructure(structureThemeId);
  }

  function kv(rows) {
    return '<table class="trv3-kv"><tbody>' + rows.map((r) => (
      '<tr><th>' + esc(r[0]) + '</th><td>' + r[1] + '</td></tr>'
    )).join('') + '</tbody></table>';
  }

  function card(title, html, extraClass) {
    return '<section class="trv3-card' + (extraClass ? (' ' + extraClass) : '') + '"><h3>' + esc(title) + '</h3>' + html + '</section>';
  }

  function metricCard(label, value, sub, gotoWs, tag) {
    return (
      '<button type="button" class="trv3-metric" data-goto="' + esc(gotoWs || '') + '">' +
      '<div class="trv3-metric-lab">' + esc(label) +
      (tag ? (' <span class="trv3-tag">' + esc(tag) + '</span>') : '') + '</div>' +
      '<div class="trv3-metric-val">' + esc(dash(value)) + '</div>' +
      '<div class="trv3-metric-sub">' + esc(sub || '') + '</div></button>'
    );
  }

  function bindMetricJumps(root) {
    if (!root) return;
    root.querySelectorAll('[data-goto]').forEach((el) => {
      el.addEventListener('click', () => {
        const g = el.getAttribute('data-goto');
        if (g) switchWs(g);
      });
    });
  }

  function bindThemeRows(root) {
    if (!root) return;
    root.querySelectorAll('[data-theme-open]').forEach((el) => {
      el.addEventListener('click', () => {
        const tid = el.getAttribute('data-theme-open');
        const name = el.getAttribute('data-theme-name') || tid;
        const rows = ((cache.mainlines || {}).mainlines) || [];
        const hit = rows.find((r) => String(r.theme_id) === String(tid) || String(r.theme_name) === String(name))
          || ((cache.radar || {}).themes || []).find((t) => String(t.name) === String(name))
          || { theme_id: tid, theme_name: name };
        openDrawer('theme', hit.theme_name || hit.name || name, hit);
      });
    });
    root.querySelectorAll('[data-stock-open]').forEach((el) => {
      el.addEventListener('click', (ev) => {
        ev.stopPropagation();
        const code = el.getAttribute('data-stock-open');
        openDrawer('stock', el.getAttribute('data-stock-name') || code, {
          code,
          stock_code: code,
          stock_name: el.getAttribute('data-stock-name'),
          theme: el.getAttribute('data-theme-name'),
          lbts: el.getAttribute('data-lbts'),
        });
      });
    });
  }

  function applyMetaStatus(extraStatus) {
    const mon = cache.monitor || {};
    const healthOk = String(mon.health || '').toUpperCase() !== 'FAIL';
    setHealth(mon.health ? ('系统 · ' + healthZh(mon.health)) : '系统运行正常', healthOk);
    const asofTxt = cache.meta && cache.meta.asof
      ? ('市场基准日：' + String(cache.meta.asof).replace(/^(\d{4})(\d{2})(\d{2})$/, '$1-$2-$3'))
      : '基准日未加载';
    setAsof(asofTxt);
    const warnN = Number(mon.quality_warn_n || 0);
    const failN = Number(mon.fail_n || 0);
    const fundDate = (cache.radar && (cache.radar.fund_snapshot_date || cache.radar.fund_date)) || '';
    const radarAsof = (cache.radar && cache.radar.trade_date) || '';
    const fundAlign = !fundDate || !radarAsof || String(fundDate).slice(0, 10) === String(radarAsof).slice(0, 10);
    const stale = failN > 0 || warnN > 0 || !fundAlign;
    setDataState(
      '数据状态 · ' + (stale ? '需关注' : '已更新')
      + (failN ? (' · 失败' + failN) : '')
      + (warnN ? (' · 警告' + warnN) : '')
      + (fundAlign ? '' : ' · 资金未对齐'),
      stale
    );
    const mainN = (((cache.mainlines || {}).mainlines) || []).length;
    const candN = (((cache.candidates || {}).candidates) || []).length;
    const radarOk = !!(cache.radar && (cache.radar.themes || cache.radar.zt_count != null));
    if (extraStatus) {
      status(extraStatus);
    } else if (!mainN && !candN && !radarOk) {
      setDataState('数据状态 · 接口无有效载荷（请点刷新或检查鉴权）', true);
      status('已响应但无数据');
    } else {
      status((cache.meta && cache.meta.run_id ? ('run ' + cache.meta.run_id) : '已加载')
        + ' · 主线' + mainN + ' · 候选' + candN);
    }
  }

  /** 失败/超时时不把已有缓存打成 null，避免刷新后白屏 */
  function mergeCache(patch) {
    const next = Object.assign({}, cache);
    Object.keys(patch || {}).forEach((k) => {
      const v = patch[k];
      if (v == null) return;
      if (k === 'meta' && v && typeof v === 'object') {
        next.meta = Object.assign({}, next.meta || {}, v);
        return;
      }
      next[k] = v;
    });
    cache = next;
  }

  async function loadAll(opts) {
    // 快路径：首屏只拉市场必需；其余按当前工作区补齐，再后台慢慢填
    if (loading && !(opts && opts.force)) return;
    const seq = ++loadSeq;
    const alive = () => seq === loadSeq;
    loading = true;
    const hadData = !!(cache.radar || cache.mainlines || cache.market);
    const deep = !!(opts && opts.deep);
    status(hadData ? '刷新中…' : '加载中…');
    setDataState(hadData ? '数据状态 · 刷新中' : '数据状态 · 加载中', false);
    try {
      // —— 首屏：主线/市场(跳过持续度) + 雷达 + 天梯 + 监控 并行 ——
      status(hadData ? '刷新中 · 首屏' : '加载中 · 首屏');
      const fastQ = '?persist=0';
      const [mainlines, market, radar, lianban, monitor] = await Promise.all([
        apiGet('/api/theme/v2/mainlines' + fastQ, 45000).catch(() => null),
        apiGet('/api/theme/v2/market' + fastQ, 45000).catch(() => null),
        apiGet('/api/theme/radar?top_n=30', 45000).catch(() => null),
        apiGet('/api/theme/lianban', 20000).catch(() => null),
        apiGet('/api/theme/v2/monitor?limit=20', 15000).catch(() => null),
      ]);
      if (!alive()) return;

      let asof = '';
      if (radar && radar.trade_date) asof = String(radar.trade_date).replace(/-/g, '').slice(0, 8);
      if (lianban && lianban.trade_date) {
        const ladderAsof = String(lianban.trade_date).replace(/-/g, '').slice(0, 8);
        if (ladderAsof && (!asof || asof < ladderAsof)) asof = ladderAsof;
      }
      const q = asof ? ('?date=' + encodeURIComponent(asof)) : '';
      const qAmp = asof ? ('&date=' + encodeURIComponent(asof)) : '';

      mergeCache({
        market: envData(market),
        mainlines: envData(mainlines),
        monitor: envData(monitor),
        radar: radar || undefined,
        lianban: lianban || undefined,
        meta: {
          asof: (market && market.asof)
            || (mainlines && mainlines.asof)
            || ((radar && radar.trade_date) || '')
            || ((lianban && lianban.trade_date) || '')
            || ((cache.meta && cache.meta.asof) || ''),
          run_id: (market && market.run_id)
            || (mainlines && mainlines.run_id)
            || ((cache.meta && cache.meta.run_id) || ''),
        },
      });
      const first = ((cache.mainlines || {}).mainlines || [])[0];
      if (!structureThemeId && first && first.theme_id) structureThemeId = first.theme_id;

      const phase1Ok = !!(cache.radar || cache.mainlines || cache.market || cache.lianban);
      if (!phase1Ok) {
        applyMetaStatus('首屏加载失败，请再点刷新');
        setDataState('数据状态 · 首屏失败', true);
        if (!hadData) {
          setHTML(bodyEl(), '<p class="hint">市场总览加载失败（超时或鉴权）。请稍后点「刷新」重试。</p>');
        } else {
          renderBody();
        }
      } else {
        applyMetaStatus();
        renderBody();
        if (active === 'structure') ensureStructureLoaded(true);
        status((cache.meta && cache.meta.run_id ? ('run ' + cache.meta.run_id) : '首屏就绪')
          + ' · 后台补齐中');
      }

      // 轮动 / 流水线 / 持续度：后台，不挡首屏
      apiGet('/api/theme/rotation?n=5', 30000).then((rotation) => {
        if (!alive() || rotation == null) return;
        mergeCache({ rotation: rotation || undefined });
        if (active === 'market' || active === 'mainlines') renderBody();
      }).catch(() => {});
      apiGet('/api/theme/pipeline_v2' + q, 30000).then((pipeline) => {
        if (!alive() || pipeline == null) return;
        mergeCache({ pipeline: pipeline || undefined });
        if (active === 'market' || active === 'candidates') renderBody();
      }).catch(() => {});
      apiGet('/api/theme/persistence?n=30&top_n=10' + qAmp, 45000).then((persist) => {
        if (!alive() || persist == null) return;
        mergeCache({ persist: persist || undefined });
        if (active === 'market' || active === 'mainlines') renderBody();
      }).catch(() => {});

      // —— 按当前工作区优先补齐 ——
      await loadWorkspaceExtras(alive, q, deep);
      if (!alive()) return;
      applyMetaStatus();
      renderBody();
    } catch (e) {
      if (!alive()) return;
      status('加载失败');
      setHealth('系统异常', false);
      setDataState('数据状态 · 加载失败', true);
      if (!(cache.radar || cache.mainlines || cache.market)) {
        setHTML(bodyEl(), '<p class="hint">加载失败：' + esc(e && e.message) + '</p>');
      } else {
        renderBody();
      }
    } finally {
      if (alive()) loading = false;
    }
  }

  async function loadWorkspaceExtras(alive, q, deep) {
    const needCand = deep || active === 'candidates' || active === 'market' || active === 'verify';
    const needEvents = deep || active === 'events' || active === 'verify';
    const needVerify = deep || active === 'verify';
    const needStruct = deep || active === 'structure';

    if (needCand) {
      status('补齐 · 候选与风险');
      const [cands, risks] = await Promise.all([
        apiGet('/api/theme/v2/candidates?persist=0', 30000).catch(() => null),
        apiGet('/api/theme/v2/risks?persist=0', 30000).catch(() => null),
      ]);
      if (!alive()) return;
      mergeCache({ candidates: envData(cands), risks: envData(risks) });
      renderBody();
    } else {
      // 非当前页：后台预取
      Promise.all([
        apiGet('/api/theme/v2/candidates?persist=0', 30000).catch(() => null),
        apiGet('/api/theme/v2/risks?persist=0', 30000).catch(() => null),
      ]).then(([cands, risks]) => {
        if (!alive()) return;
        mergeCache({ candidates: envData(cands), risks: envData(risks) });
      });
    }

    if (needEvents) {
      status('补齐 · 事件');
      const [events, reviews] = await Promise.all([
        apiGet('/api/theme/v2/events', 30000).catch(() => null),
        apiGet('/api/theme/v2/reviews?limit=30', 20000).catch(() => null),
      ]);
      if (!alive()) return;
      mergeCache({ events: envData(events), reviews: envData(reviews) });
      renderBody();
    }

    if (needVerify) {
      status('补齐 · 验证复盘');
      const [dual, report, verification, eventVerify, alerts, sampleReport] = await Promise.all([
        apiGet('/api/theme/v2/dual_track', 30000).catch(() => null),
        apiGet('/api/theme/v2/report/daily', 30000).catch(() => null),
        apiGet('/api/theme/v2/verification?limit=15', 20000).catch(() => null),
        apiGet('/api/theme/v2/events/verify?source=auto&top_n=8', 20000).catch(() => null),
        apiGet('/api/theme/v2/monitor/alerts?limit=10', 15000).catch(() => null),
        apiGet('/api/theme/v2/verification/sample-report?limit=200&min_samples=5', 15000).catch(() => null),
      ]);
      if (!alive()) return;
      mergeCache({
        dual: envData(dual),
        report: envData(report),
        verification: envData(verification),
        eventVerify: envData(eventVerify),
        alerts: envData(alerts),
        sampleReport: envData(sampleReport),
      });
      renderBody();
    }

    if (needStruct) {
      status('补齐 · 路径共振');
      const missPath = !cache.pathVote
        || (!((cache.pathVote.themes || []).length) && !cache.pathVote.disabled);
      await loadPathVote(alive, q, { force: deep || missPath });
      if (!alive()) return;
      ensureStructureLoaded(false);
    }
  }

  async function loadPathVote(alive, q, opts) {
    const force = !!(opts && opts.force);
    if (!force && cache.pathVote && ((cache.pathVote.themes || []).length || cache.pathVote.degraded)) {
      return cache.pathVote;
    }
    const check = typeof alive === 'function' ? alive : () => true;
    try {
      // Legacy 用 90s；路径计算偏慢，30s 易被前端 abort 后静默空白
      const pv = await apiGet('/api/theme/path_vote' + (q || ''), 90000);
      if (!check()) return null;
      if (pv == null) {
        mergeCache({ pathVote: { ok: false, error: 'empty', themes: [] } });
      } else {
        mergeCache({ pathVote: pv });
      }
      if (active === 'structure') renderBody();
      return cache.pathVote;
    } catch (e) {
      if (!check()) return null;
      mergeCache({
        pathVote: {
          ok: false,
          error: String((e && e.message) || e || 'path_vote_failed'),
          themes: [],
          degraded: true,
          degraded_reason: '请求失败或超时',
        },
      });
      if (active === 'structure') renderBody();
      return cache.pathVote;
    }
  }

  function renderMarket() {
    const m = ((cache.market || {}).market) || cache.market || {};
    const risk = ((cache.risks || {}).risk) || cache.risks || {};
    const mon = cache.monitor || {};
    const radar = cache.radar || {};
    const mains = ((cache.mainlines || {}).mainlines) || [];
    const cands = ((cache.candidates || {}).candidates) || [];
    const tiers = ladderTiers();
    const rot = rotationBundle();
    const pipe = cache.pipeline || {};
    const lab = pipe.labels || pipe.label || {};
    const emotion = lab.emotion_stage || lab.stage || m.market_state_zh || m.market_state || '—';
    const html =
      '<div class="trv3-section">' +
      '<div class="trv3-metrics">' +
      metricCard('市场情绪', emotion, '点击进入主线', 'mainlines', '环境') +
      metricCard('涨停家数', radar.zt_count != null ? radar.zt_count : '—', '最高连板 ' + dash(radar.max_lbts || tiers.maxLb), 'market', '天梯') +
      metricCard('连板高度', tiers.maxLb || radar.max_lbts || '—', '四板+ ' + (tiers.map['4+'] || 0) + ' 只', 'market', '梯队') +
      metricCard('有效主线', mains.length, '主线榜条数', 'mainlines', '主线') +
      metricCard('机会候选', cands.length, '统一候选池', 'candidates', '候选') +
      metricCard('风险等级', riskLevelZh(risk.level), '失败运行 ' + dash(mon.fail_n), 'verify', '风险') +
      '</div></div>' +
      '<div class="trv3-split">' +
      card('市场情绪与涨停梯队',
        '<div class="trv3-tier-grid">' +
        ['1', '2', '3', '4+'].map((k) => (
          '<div class="trv3-tier"><div class="trv3-tier-h">' + (k === '4+' ? '四板及以上' : (k + '板')) +
          '</div><div class="trv3-tier-n">' + esc(String(tiers.map[k] || 0)) + '</div></div>'
        )).join('') +
        '</div>' +
        '<p class="hint" style="margin:10px 0 6px">最高标 ' + esc(dash(lab.dragon || lab.max_height_name || radar.max_lbts)) +
        ' · 情绪 ' + esc(dash(emotion)) + ' · 模式 ' + esc(dash(lab.trade_mode || lab.mode)) +
        (tiers.groups.length ? '' : ' · 天梯明细加载中') + '</p>' +
        '<div class="trv3-chip-row">' +
        (tiers.groups.slice(0, 6).flatMap((g) => (g.stocks || []).slice(0, 4).map((s) => (
          '<button type="button" class="trv3-chip" data-stock-open="' + esc(s.code || '') +
          '" data-stock-name="' + esc(s.name || '') + '" data-lbts="' + esc(g.lbts) +
          '" data-theme-name="' + esc(s.theme || '') + '">' +
          esc((s.name || s.code || '') + ' · ' + g.lbts + '板') + '</button>'
        )))).join('') + '</div>'
      ) +
      card('今日题材主线',
        mains.length
          ? ('<div class="trv3-theme-cards">' + mains.slice(0, 5).map((r) => (
            '<button type="button" class="trv3-theme-card" data-theme-open="' + esc(r.theme_id || '') +
            '" data-theme-name="' + esc(r.theme_name || '') + '">' +
            '<div class="trv3-theme-name">' + esc(r.theme_name || r.theme_id) + '</div>' +
            '<div class="trv3-theme-meta"><span class="trv3-pill">' + esc(levelZh(r)) + '</span> ' +
            esc(lifeZh(r)) + '</div>' +
            '<div class="trv3-theme-scores">热度 ' + esc(dash(r.daily_heat)) +
            ' · 持续 ' + esc(dash(r.persistence)) +
            ' · 结构 ' + esc(dash(r.structure_quality)) + '</div></button>'
          )).join('') + '</div>')
          : '<p class="hint">暂无 V2 主线；可查看下方轮动或打开 Legacy 热度榜。</p>'
      ) +
      '</div>' +
      '<div class="trv3-section">' +
      card('题材日切交接（承接 / 新进 / 掉出）', handoffPanelHtml(rot), 'trv3-handoff-card') +
      '</div>' +
      '<div class="trv3-section">' +
      card('数据健康状态',
        kv([
          ['行情基准日', esc(dash((cache.radar && cache.radar.trade_date) || cache.meta.asof))],
          ['资金快照', esc(dash((cache.radar && (cache.radar.fund_snapshot_date || cache.radar.fund_date)) || '—'))],
          ['监控健康', esc(healthZh(mon.health))],
          ['失败任务', esc(dash(mon.fail_n))],
          ['质量警告', esc(dash(mon.quality_warn_n))],
          ['风险层级', esc(riskLevelZh(risk.level))],
          ['市场证据', esc(((m.evidence || []).slice(0, 4) || []).join('；') || '—')],
        ])
      ) +
      '</div>';
    return html;
  }

  function countBy(rows, keyFn) {
    const m = {};
    (rows || []).forEach((r) => {
      const k = keyFn(r) || '其他';
      m[k] = (m[k] || 0) + 1;
    });
    return m;
  }

  function renderMainlines() {
    const rows = ((cache.mainlines || {}).mainlines) || [];
    const byLevel = countBy(rows, (r) => levelZh(r));
    const byLife = countBy(rows, (r) => lifeZh(r));
    const rot = rotationBundle();
    const persistRows = ((cache.persist || {}).themes) || ((cache.persist || {}).items) || [];
    const stats = [
      ['主线强化/确认', (byLevel['主线强化'] || 0) + (byLevel['主线确认'] || 0)],
      ['主线候选', byLevel['主线候选'] || 0],
      ['潜在主线', byLevel['潜在主线'] || 0],
      ['分歧/衰退', (byLevel['主线分歧'] || 0) + (byLevel['主线衰退'] || 0)],
      ['启动/发酵', (byLife['启动'] || 0) + (byLife['发酵'] || 0)],
      ['分歧/退潮', (byLife['分歧'] || 0) + (byLife['退潮'] || 0) + (byLife['反核'] || 0)],
    ];
    return (
      '<div class="trv3-metrics">' + stats.map((s) => (
        '<div class="trv3-metric static"><div class="trv3-metric-lab">' + esc(s[0]) +
        '</div><div class="trv3-metric-val">' + esc(String(s[1])) + '</div></div>'
      )).join('') + '</div>' +
      card('主线排行榜',
        rows.length
          ? ('<div class="table-wrap"><table class="trv3-table"><thead><tr>' +
            '<th>题材</th><th>级别</th><th>生命周期</th><th>热度</th><th>持续性</th><th>结构</th><th>证据</th></tr></thead><tbody>' +
            rows.slice(0, 40).map((r) => (
              '<tr class="is-click" data-theme-open="' + esc(r.theme_id || '') +
              '" data-theme-name="' + esc(r.theme_name || '') + '">' +
              '<td>' + esc(r.theme_name || r.theme_id) + '</td>' +
              '<td><span class="trv3-pill">' + esc(levelZh(r)) + '</span></td>' +
              '<td>' + esc(lifeZh(r)) + '</td>' +
              '<td class="mono">' + esc(dash(r.daily_heat)) + '</td>' +
              '<td class="mono">' + esc(dash(r.persistence)) + '</td>' +
              '<td class="mono">' + esc(dash(r.structure_quality)) + '</td>' +
              '<td class="hint">' + esc(((r.supporting_evidence || r.evidence || []).slice(0, 2) || []).join('；') || '—') + '</td></tr>'
            )).join('') + '</tbody></table></div>')
          : '<p class="hint">暂无主线数据</p>'
      ) +
      '<div class="trv3-split" style="margin-top:14px">' +
      card('题材生命周期 / 持续度',
        persistRows.length
          ? ('<div class="table-wrap"><table class="trv3-table"><thead><tr><th>题材</th><th>连续</th><th>最长</th></tr></thead><tbody>' +
            persistRows.slice(0, 15).map((r) => (
              '<tr class="is-click" data-theme-open="" data-theme-name="' + esc(r.name || r.theme || r.label || '') + '">' +
              '<td>' + esc(r.name || r.theme || r.label) + '</td>' +
              '<td class="mono">' + esc(dash(r.streak)) + '</td>' +
              '<td class="mono">' + esc(dash(r.max_streak)) + '</td></tr>'
            )).join('') + '</tbody></table></div>' +
            '<p class="hint" style="margin-top:8px"><a href="/api/theme/persistence/page?n=30&top_n=10" target="_blank" rel="noopener">打开近一月甘特图</a></p>')
          : '<p class="hint">持续度暂不可用</p>'
      ) +
      '</div>' +
      '<div class="trv3-section" style="margin-top:14px">' +
      card('题材日切交接（承接 / 新进 / 掉出）', handoffPanelHtml(rot), 'trv3-handoff-card') +
      '</div>'
    );
  }

  async function loadStructure(themeId) {
    if (!themeId) return;
    structureThemeId = themeId;
    const seq = ++structureLoadSeq;
    status('加载结构…');
    try {
      const st = await apiGet(
        '/api/theme/v2/structure/' + encodeURIComponent(themeId),
        45000
      );
      if (seq !== structureLoadSeq) return;
      const parsed = envData(st);
      if (!parsed) {
        status('结构加载失败');
        return;
      }
      cache.structure = parsed;
      if (active === 'structure') renderBody();
      status('结构已更新 · ' + (parsed.theme_name || themeId));
    } catch (e) {
      if (seq !== structureLoadSeq) return;
      status('结构加载失败');
    }
  }

  function renderStructure() {
    const mains = ((cache.mainlines || {}).mainlines) || [];
    structureThemeId = pickStructureThemeId();
    const s = cache.structure || {};
    const matched = structureCacheMatches(structureThemeId);
    const by = ((s.roles || {}).by_role) || s.by_role || {};
    const keys = Object.keys(by);
    const concepts = (cache.radar && (cache.radar.concept_ladder_top || [])) || [];
    const path = cache.pathVote || {};
    const pathRows = path.themes || path.items || path.rows || [];
    const asofHint = (cache.meta && cache.meta.asof) || (cache.radar && cache.radar.trade_date) || '';
    const pathHint = path.disabled
      ? '路径共振已关闭（环境变量）'
      : (path.degraded || path.error)
        ? ('路径共振降级：' + (path.degraded_reason || path.error || '未知'))
        : (!Object.keys(path).length ? '路径共振加载中…' : '暂无投票题材');
    return (
      '<div class="trv3-toolbar">' +
      '<label>研究题材 <select id="trv3-structure-select">' +
      (mains.length
        ? mains.map((r) => (
          '<option value="' + esc(r.theme_id || '') + '"' +
          (String(r.theme_id) === String(structureThemeId) ? ' selected' : '') + '>' +
          esc(r.theme_name || r.theme_id) + ' · ' + esc(levelZh(r)) + '</option>'
        )).join('')
        : '<option value="">暂无主线，请先刷新</option>') +
      '</select></label>' +
      '<button type="button" class="btn" id="trv3-structure-reload">重新加载</button>' +
      '<span class="hint">共 ' + esc(String(mains.length)) + ' 条主线' +
      (asofHint ? (' · 基准 ' + esc(String(asofHint).slice(0, 10))) : '') +
      ' · 切换即刷新结构/路径</span></div>' +
      '<div class="trv3-split">' +
      card('结构摘要', kv([
        ['题材', esc(s.theme_name || s.theme_id || '—')],
        ['状态', esc(roleZh(s.structure_state))],
        ['标签', esc(((s.structure_tags || []).map(roleZh).join('、')) || '—')],
        ['证据', esc(((s.evidence || []).slice(0, 6) || []).join('；') || '—')],
      ])) +
      card('个股角色',
        keys.length
          ? ('<div class="table-wrap"><table class="trv3-table"><thead><tr><th>角色</th><th>个股</th></tr></thead><tbody>' +
            keys.map((k) => (
              '<tr><td>' + esc(roleZh(k)) + '</td><td>' +
              (by[k] || []).slice(0, 12).map((x) => (
                '<button type="button" class="trv3-link" data-stock-open="' + esc(x.stock_code || x.code || '') +
                '" data-stock-name="' + esc(x.stock_name || x.name || '') + '">' +
                esc(x.stock_name || x.stock_code || x.code) + '</button>'
              )).join('、') + '</td></tr>'
            )).join('') + '</tbody></table></div>')
          : ('<p class="hint">' + (matched
            ? '暂无角色明细（题材缺成分股；可换有涨停重合的题材，或到 Legacy 查看连板重叠）'
            : '正在按所选题材加载结构…') + '</p>')
      ) +
      '</div>' +
      '<div class="trv3-split" style="margin-top:14px">' +
      card('板块连板天梯（对照）',
        concepts.length
          ? ('<p class="hint" style="margin:0 0 8px">来源雷达 concept_ladder_top（东财概念天梯），与左侧主线/结构榜口径不同：高度=连板高，封板=当日涨停家数</p>' +
            '<div class="table-wrap"><table class="trv3-table"><thead><tr><th>板块</th><th>高度</th><th>封板</th></tr></thead><tbody>' +
            concepts.slice(0, 12).map((c) => (
              '<tr class="is-click" data-theme-open="" data-theme-name="' +
              esc(c.name || c.concept || c.label || '') + '">' +
              '<td>' + esc(c.name || c.concept || c.label) + '</td>' +
              '<td class="mono">' + esc(dash(c.max_lbts || c.height || c.lbts)) + '</td>' +
              '<td class="mono">' + esc(dash(
                c.seal != null ? c.seal : (c.count != null ? c.count : c.zt_count)
              )) + '</td></tr>'
            )).join('') + '</tbody></table></div>')
          : '<p class="hint">暂无板块天梯</p>'
      ) +
      card('路径共振（对照）',
        pathRows.length
          ? ('<p class="hint" style="margin:0 0 8px">最强 ' +
            esc((path.strongest && (path.strongest.theme || path.strongest.name)) || '—') +
            ' · 票 ' + esc(dash(path.strongest && path.strongest.votes)) +
            (path.trade_date ? (' · ' + esc(String(path.trade_date).slice(0, 10))) : '') +
            '</p><div class="table-wrap"><table class="trv3-table"><thead><tr><th>题材</th><th>票数</th><th>股数</th></tr></thead><tbody>' +
            pathRows.slice(0, 12).map((r) => (
              '<tr class="is-click" data-theme-open="" data-theme-name="' + esc(r.name || r.theme || '') + '">' +
              '<td>' + esc(r.name || r.theme) + '</td>' +
              '<td class="mono">' + esc(dash(r.score != null ? r.score : r.votes)) + '</td>' +
              '<td class="mono">' + esc(dash(r.n_stocks)) + '</td></tr>'
            )).join('') + '</tbody></table></div>')
          : ('<p class="hint">' + esc(pathHint) + '</p>' +
            '<button type="button" class="btn" id="trv3-path-reload" style="margin-top:8px">重新拉取路径共振</button>')
      ) +
      '</div>'
    );
  }

  function renderCandidates() {
    const rows = ((cache.candidates || {}).candidates) || [];
    const byCh = ((cache.candidates || {}).by_channel) || {};
    const pipe = cache.pipeline || {};
    const filters = [
      ['all', '全部候选'],
      ['LIMITUP', '连板晋级'],
      ['TREND', '趋势机会'],
      ['INDUSTRY_CHAIN', '题材共振'],
      ['LOW_POSITION', '新兴/低位'],
      ['risk', '高风险'],
    ];
    const filtered = rows.filter((r) => {
      if (candFilter === 'all') return true;
      if (candFilter === 'risk') {
        const st = String(r.candidate_status || '').toUpperCase();
        return st.includes('RISK') || st.includes('EXCLUDE') || st.includes('VETO');
      }
      return String(r.candidate_channel || '').toUpperCase().includes(candFilter);
    });
    const lists = pipelineLists(pipe);
    const yj = lists.yj;
    const ej = lists.ej;
    const byChZh = Object.keys(byCh || {}).length
      ? Object.keys(byCh).map((k) => channelZh(k) + ':' + byCh[k]).join(' · ')
      : '—';
    return (
      '<div class="trv3-toolbar">' +
      filters.map((f) => (
        '<button type="button" class="btn trv3-filter' + (candFilter === f[0] ? ' primary' : '') +
        '" data-cand-filter="' + esc(f[0]) + '">' + esc(f[1]) + '</button>'
      )).join('') +
      '<span class="hint">通道计数 ' + esc(byChZh) + ' · 候选≠买入</span></div>' +
      '<div class="trv3-split">' +
      card('连板晋级通道（流水线 V2）',
        '<p class="hint">一进二精选 ' + esc(String(yj.length)) +
        (lists.yjUniverse ? (' / 宇宙 ' + esc(String(lists.yjUniverse))) : '') +
        ' · 二进三 ' + esc(String(ej.length)) +
        (lists.ejUniverse ? (' / 宇宙 ' + esc(String(lists.ejUniverse))) : '') + '</p>' +
        '<div class="trv3-chip-row" style="margin-top:8px">' +
        [].concat(yj || [], ej || []).slice(0, 16).map((r) => {
          const code = r.code || r.stock_code || '';
          const name = r.name || r.stock_name || code;
          return '<button type="button" class="trv3-chip" data-stock-open="' + esc(code) +
            '" data-stock-name="' + esc(name) + '">' + esc(name) + '</button>';
        }).join('') +
        ((!yj.length && !ej.length)
          ? '<span class="hint">今日精选为空（情绪门控或分档未放行）；宇宙数仅供对照</span>'
          : '') +
        '</div>'
      ) +
      card('通道说明',
        '<ul class="trv3-list">' +
        '<li>连板晋级：Legacy 流水线 + 连板通道</li>' +
        '<li>趋势机会：趋势通道（无数据则空）</li>' +
        '<li>题材共振：产业链 / 路径共振对照</li>' +
        '<li>新兴机会：低位 / 新进题材</li>' +
        '</ul><p class="hint">界面不虚构计算结果；空通道表示后端暂无输出。</p>'
      ) +
      '</div>' +
      card('统一候选池',
        filtered.length
          ? ('<div class="table-wrap"><table class="trv3-table"><thead><tr>' +
            '<th>股票</th><th>关联题材</th><th>机会通道</th><th>个股角色</th><th>置信度</th><th>状态</th></tr></thead><tbody>' +
            filtered.slice(0, 50).map((r) => (
              '<tr class="is-click" data-stock-open="' + esc(r.stock_code || '') +
              '" data-stock-name="' + esc(r.stock_name || '') + '">' +
              '<td class="mono">' + esc(r.stock_code) + (r.stock_name ? (' · ' + esc(r.stock_name)) : '') + '</td>' +
              '<td>' + esc(r.theme_name || r.theme_id || '—') + '</td>' +
              '<td>' + esc(channelZh(r.candidate_channel)) + '</td>' +
              '<td>' + esc(r.stock_role_zh || roleZh(r.stock_role) || '—') + '</td>' +
              '<td class="mono">' + esc(dash(r.confidence)) + '</td>' +
              '<td><span class="trv3-pill">' + esc(r.candidate_status || '—') + '</span></td></tr>'
            )).join('') + '</tbody></table></div>' +
            (rows.length > filtered.length
              ? '<p class="hint" style="margin-top:8px">本筛 ' + esc(String(filtered.length)) +
                ' / 池内 ' + esc(String(rows.length)) + ' · 可切「全部候选」查看其余通道</p>'
              : ''))
          : (rows.length
            ? ('<p class="hint">「' + esc(((filters.find((f) => f[0] === candFilter) || [])[1]) || candFilter) +
              '」下暂无命中；池内共 ' + esc(String(rows.length)) +
              ' 条（见上方通道计数）。请点「全部候选」或「连板晋级」。</p>' +
              '<div class="trv3-toolbar" style="margin-top:8px">' +
              '<button type="button" class="btn primary" data-cand-filter="all">全部候选</button>' +
              '<button type="button" class="btn" data-cand-filter="LIMITUP">连板晋级</button></div>')
            : '<p class="hint">候选池尚未加载或接口无返回；请点刷新。</p>')
      )
    );
  }

  function renderEvents() {
    const tabs = [
      ['center', '事件中心'],
      ['mine', 'AI 题材挖掘与审核'],
      ['verify', '行情验证'],
    ];
    const tabBar = '<div class="trv3-tabs">' + tabs.map((t) => (
      '<button type="button" class="btn' + (eventTab === t[0] ? ' primary' : '') +
      '" data-event-tab="' + esc(t[0]) + '">' + esc(t[1]) + '</button>'
    )).join('') + '</div>';
    if (eventTab === 'mine') {
      const reviews = ((cache.reviews || {}).reviews) || [];
      return tabBar +
        card('公司题材挖掘',
          '<div class="trv3-toolbar">' +
          '<label>股票代码 <input id="trv3-mine-code" maxlength="6" placeholder="000521"></label>' +
          '<button type="button" class="btn" id="trv3-mine-base">加载 TDX 基座</button>' +
          '<button type="button" class="btn primary" id="trv3-mine-run">AI 挖掘</button>' +
          '<span class="hint" id="trv3-mine-msg"></span></div>' +
          '<div id="trv3-mine-out" class="trv3-mine-out"></div>'
        ) +
        card('AI 待审',
          reviews.length
            ? ('<div class="table-wrap"><table class="trv3-table"><thead><tr><th>relation</th><th>题材</th><th>代码</th><th>状态</th></tr></thead><tbody>' +
              reviews.slice(0, 20).map((r) => (
                '<tr><td class="mono">' + esc(r.relation_id) + '</td><td>' + esc(r.theme_id) +
                '</td><td class="mono">' + esc(r.stock_code) + '</td><td>' + esc(r.review_status) + '</td></tr>'
              )).join('') + '</tbody></table></div>')
            : '<p class="hint">无待审</p>'
        );
    }
    if (eventTab === 'verify') {
      const ver = cache.eventVerify || {};
      const vsum = (ver.verify || {}).summary || ver.summary || {};
      const ds = ver.data_source || (ver.verify || {}).data_source || {};
      return tabBar +
        card('行情验证',
          '<div class="trv3-toolbar">' +
          '<label>行情源 <select id="trv3-ev-source"><option value="auto">自动</option>' +
          '<option value="online">在线</option><option value="local">仅本地</option></select></label>' +
          '<button type="button" class="btn" id="trv3-ev-run">重新验证</button>' +
          '<span class="hint" id="trv3-ev-msg"></span></div>' +
          kv([
            ['状态', esc((ver.verify || {}).status || '—')],
            ['源模式', esc(ds.mode || '—')],
            ['providers', esc((ds.providers || []).join(',') || '—')],
            ['命中/缺失', esc(String(ds.kline_hits != null ? ds.kline_hits : '—') + '/' + String(ds.misses != null ? ds.misses : '—'))],
            ['开→收正占比', esc(vsum.hit_otc_rate != null ? vsum.hit_otc_rate : (vsum.node_otc_pos_rate != null ? vsum.node_otc_pos_rate : '—'))],
          ])
        );
    }
    const ev = cache.events || {};
    const nodes = ev.nodes || [];
    return tabBar +
      card('事件列表',
        nodes.length
          ? ('<div class="table-wrap"><table class="trv3-table"><thead><tr>' +
            '<th>事件</th><th>题材</th><th>家数</th><th>高度</th><th>状态</th></tr></thead><tbody>' +
            nodes.slice(0, 30).map((n) => (
              '<tr class="is-click" data-event-open="1">' +
              '<td>' + esc(n.label) + '</td>' +
              '<td>' + esc(n.theme_name || n.label || '—') +
              (n.theme_id
                ? ('<div class="mono hint">' + esc(n.theme_id) + '</div>')
                : '<div class="hint">未映射主数据</div>') +
              '</td>' +
              '<td class="mono">' + esc(dash(n.count)) + '</td>' +
              '<td class="mono">' + esc(dash(n.max_lbts)) + '</td>' +
              '<td>' + esc(dash((ev.quality || {}).status || '观察')) + '</td></tr>'
            )).join('') + '</tbody></table></div>')
          : '<p class="hint">暂无事件节点</p>'
      ) +
      '<p class="hint">覆盖率 ' + esc(dash(ev.reason_coverage)) +
      ' · 节点 ' + esc(dash(ev.node_count != null ? ev.node_count : nodes.length)) +
      ' · 涨停原因标签若未入库会自动建档并分配 theme_id</p>';
  }

  function renderSampleReport() {
    const sr = cache.sampleReport || {};
    if (!sr || sr.sample_n == null) {
      return card('长样本对账', '<p class="hint">暂无验证样本账本；跑 verification/run 后会自动追加。</p>');
    }
    const ready = sr.ready ? '就绪' : '样本不足';
    const hc = sr.horizon_coverage || {};
    const bh = sr.by_horizon || {};
    const horizonRows = ['1', '3', '5', '10'].map((h) => {
      const cov = hc[h] || {};
      const rate = bh[h] || {};
      return '<tr><td>H' + h + '</td><td>' +
        esc(String(cov.coverage_pct != null ? cov.coverage_pct : '—')) + '%</td><td>' +
        esc(rate.pass_rate != null ? rate.pass_rate : '—') + '</td><td>' +
        esc(String(rate.done != null ? rate.done : '—')) + '</td></tr>';
    }).join('');
    return card(
      '长样本验证',
      kv([
        ['状态', esc(ready)],
        ['样本 / asof / 题材', esc(String(sr.sample_n) + ' / ' + String(sr.asof_n) + ' / ' + String(sr.theme_n))],
        ['整体通过率', esc(sr.overall_pass_rate != null ? sr.overall_pass_rate : '—')],
      ]) +
      '<div class="table-wrap"><table class="trv3-table"><thead><tr><th>窗口</th><th>覆盖%</th><th>通过率</th><th>DONE</th></tr></thead><tbody>' +
      horizonRows + '</tbody></table></div>' +
      '<p class="hint">' + esc(sr.note || '仅评价研究判断可复核性，不是交易胜率。') + '</p>'
    );
  }

  function renderVerify() {
    const dual = cache.dual || {};
    const report = cache.report || {};
    const ver = cache.verification || {};
    const alerts = ((cache.alerts || {}).alerts) || [];
    const dualRows = dual.themes || [];
    const runs = ver.runs || [];
    const mains = ((cache.mainlines || {}).mainlines) || [];
    const heatThemes = ((cache.radar || {}).themes) || [];
    const dualDim = [
      ['主线识别', dualRows.slice(0, 3).map((r) => r.theme_name || r.theme_id).join('、') || '—',
        mains.slice(0, 3).map((r) => r.theme_name || r.theme_id).join('、') || '—'],
      ['题材热度', heatThemes[0] ? (heatThemes[0].name + ' / ' + dash(heatThemes[0].score)) : '—',
        mains[0] ? (mains[0].theme_name + ' / 热度 ' + dash(mains[0].daily_heat)) : '—'],
      ['持续性判断', '见 Legacy 持续主线', mains[0] ? dash(mains[0].persistence) : '—'],
      ['个股候选', '流水线/验证页', String((((cache.candidates || {}).candidates) || []).length) + ' 条'],
      ['生命周期', '—', mains[0] ? lifeZh(mains[0]) : '—'],
    ];
    return (
      '<div class="trv3-split">' +
      card('每日复盘', kv([
        ['主线数', esc(String(((report.summary || {}).mainline_n) || mains.length || 0))],
        ['候选数', esc(String(((report.summary || {}).candidate_n) || (((cache.candidates || {}).candidates) || []).length))],
        ['风险', esc(riskLevelZh(((report.summary || {}).risk_level) || (((cache.risks || {}).risk) || {}).level))],
      ]) + '<p class="hint">' + esc(report.disclaimer || dual.disclaimer || '候选≠买入') + '</p>') +
      renderSampleReport() +
      '</div>' +
      card('双轨对照（维度）',
        '<div class="table-wrap"><table class="trv3-table"><thead><tr><th>对照维度</th><th>Legacy</th><th>V2</th></tr></thead><tbody>' +
        dualDim.map((r) => (
          '<tr><td>' + esc(r[0]) + '</td><td>' + esc(r[1]) + '</td><td>' + esc(r[2]) + '</td></tr>'
        )).join('') + '</tbody></table></div>' +
        (dualRows.length
          ? ('<h4 class="trv3-subhead">题材级对照</h4><div class="table-wrap"><table class="trv3-table"><thead><tr>' +
            '<th>题材</th><th>Legacy</th><th>热度</th><th>持续</th><th>主线</th></tr></thead><tbody>' +
            dualRows.slice(0, 16).map((r) => (
              '<tr class="is-click" data-theme-open="' + esc(r.theme_id || '') +
              '" data-theme-name="' + esc(r.theme_name || '') + '">' +
              '<td>' + esc(r.theme_name || r.theme_id) + '</td>' +
              '<td class="mono">' + esc(dash(r.legacy_score)) + '</td>' +
              '<td class="mono">' + esc(dash(r.daily_heat_score)) + '</td>' +
              '<td class="mono">' + esc(dash(r.persistence_score)) + '</td>' +
              '<td>' + esc(levelZh(r)) + '</td></tr>'
            )).join('') + '</tbody></table></div>')
          : '<p class="hint">暂无题材级双轨行</p>')
      ) +
      '<div class="trv3-split" style="margin-top:14px">' +
      card('告警与运行',
        '<div class="table-wrap"><table class="trv3-table"><thead><tr><th>run_id</th><th>asof</th><th>status</th><th>pipeline</th></tr></thead><tbody>' +
        (runs.slice(0, 8).map((r) => {
          const man = r.manifest || {};
          return '<tr class="is-click" data-run-open="1" data-run=\'' + esc(JSON.stringify({
            run_id: r.run_id, asof: r.asof, status: r.status, pipeline: man.pipeline,
          })) + '\'><td class="mono">' + esc(r.run_id) + '</td><td>' + esc(r.asof) +
            '</td><td>' + esc(r.status) + '</td><td>' + esc(man.pipeline || '') + '</td></tr>';
        }).join('') || '<tr><td colspan="4">暂无运行</td></tr>') +
        '</tbody></table></div>' +
        '<h4 class="trv3-subhead">告警历史</h4>' +
        (alerts.length
          ? ('<ul class="trv3-list">' + alerts.slice(0, 6).map((a) => (
            '<li><span class="mono">' + esc(a.at || '') + '</span> · health=' +
            esc(a.health || '') + ' · msgs=' + esc(String(a.n_messages != null ? a.n_messages : 0)) + '</li>'
          )).join('') + '</ul>')
          : '<p class="hint">暂无告警推送记录</p>')
      ) +
      card('Legacy 明日验证',
        '<p class="hint">完整对账/导出仍在 Legacy 页，避免重复破坏原流程。</p>' +
        '<button type="button" class="btn" id="trv3-open-legacy-verify">打开 Legacy 验证区</button>'
      ) +
      '</div>'
    );
  }

  function renderBody() {
    const body = bodyEl();
    if (!body) return;
    if (!cache || !Object.keys(cache).length) {
      setHTML(body, '<p class="hint">点击刷新加载数据</p>');
      return;
    }
    let html = '';
    if (active === 'market') html = renderMarket();
    else if (active === 'mainlines') html = renderMainlines();
    else if (active === 'structure') html = renderStructure();
    else if (active === 'candidates') html = renderCandidates();
    else if (active === 'events') html = renderEvents();
    else html = renderVerify();
    setHTML(body, html);
    bindMetricJumps(body);
    bindThemeRows(body);
    bindWorkspaceExtras(body);
  }

  function bindWorkspaceExtras(root) {
    if (!root) return;
    const sel = $('trv3-structure-select');
    const reload = $('trv3-structure-reload');
    if (reload) {
      reload.addEventListener('click', () => {
        const id = (sel && sel.value) || pickStructureThemeId();
        loadStructure(id);
        const asof = (cache.meta && cache.meta.asof)
          ? String(cache.meta.asof).replace(/-/g, '').slice(0, 8) : '';
        const q = asof ? ('?date=' + encodeURIComponent(asof)) : '';
        status('刷新路径共振…');
        loadPathVote(() => true, q, { force: true }).then(() => {
          status('结构/路径已刷新');
        }).catch(() => status('路径共振刷新失败'));
      });
    }
    const pathReload = $('trv3-path-reload');
    if (pathReload) {
      pathReload.addEventListener('click', () => {
        const asof = (cache.meta && cache.meta.asof)
          ? String(cache.meta.asof).replace(/-/g, '').slice(0, 8) : '';
        const q = asof ? ('?date=' + encodeURIComponent(asof)) : '';
        status('刷新路径共振…');
        loadPathVote(() => true, q, { force: true }).then((pv) => {
          status((pv && (pv.themes || []).length)
            ? ('路径共振 ' + (pv.themes || []).length + ' 条')
            : '路径共振无列表');
        }).catch(() => status('路径共振刷新失败'));
      });
    }
    if (sel) {
      sel.addEventListener('change', () => {
        structureThemeId = sel.value || '';
        if (structureThemeId) loadStructure(structureThemeId);
      });
    }
    root.querySelectorAll('[data-cand-filter]').forEach((btn) => {
      btn.addEventListener('click', () => {
        candFilter = btn.getAttribute('data-cand-filter') || 'all';
        renderBody();
      });
    });
    root.querySelectorAll('[data-event-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        eventTab = btn.getAttribute('data-event-tab') || 'center';
        renderBody();
      });
    });
    root.querySelectorAll('[data-event-open]').forEach((tr, idx) => {
      tr.addEventListener('click', () => {
        const n = (((cache.events || {}).nodes) || [])[idx];
        if (n) openDrawer('event', n.label || '事件', n);
      });
    });
    root.querySelectorAll('[data-run-open]').forEach((tr) => {
      tr.addEventListener('click', () => {
        let payload = {};
        try { payload = JSON.parse(tr.getAttribute('data-run') || '{}'); } catch (_) { payload = {}; }
        openDrawer('run', payload.run_id || '运行', payload);
      });
    });
    root.querySelectorAll('[data-trv3-open-legacy-handoff]').forEach((btn) => {
      btn.addEventListener('click', () => {
        navShow('theme_radar');
        setTimeout(() => {
          const panel = document.getElementById('theme-rotation-stage-panel')
            || document.getElementById('theme-rotation-detail-table')
            || document.getElementById('theme-rotation-stage-table');
          if (panel && panel.scrollIntoView) {
            panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
          }
        }, 80);
      });
    });
    const legacyVerify = $('trv3-open-legacy-verify');
    if (legacyVerify) {
      legacyVerify.addEventListener('click', () => {
        navShow('theme_radar');
        setTimeout(() => {
          const panel = document.getElementById('theme-verify-stats')
            || document.getElementById('theme-verify-table')
            || document.getElementById('theme-verify-run');
          if (panel && panel.scrollIntoView) {
            panel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
          }
          if (window.ThemeRadar && typeof window.ThemeRadar.loadVerifyPanel === 'function') {
            window.ThemeRadar.loadVerifyPanel();
          }
        }, 80);
      });
    }
    const mineBase = $('trv3-mine-base');
    const mineRun = $('trv3-mine-run');
    if (mineBase) mineBase.addEventListener('click', () => runMine(false));
    if (mineRun) mineRun.addEventListener('click', () => runMine(true));
    const evRun = $('trv3-ev-run');
    if (evRun) {
      evRun.addEventListener('click', async () => {
        const src = ($('trv3-ev-source') && $('trv3-ev-source').value) || 'auto';
        const msg = $('trv3-ev-msg');
        if (msg) msg.textContent = '验证中…';
        try {
          const res = await apiGet('/api/theme/v2/events/verify?source=' + encodeURIComponent(src) + '&top_n=8');
          cache.eventVerify = envData(res);
          if (msg) msg.textContent = '完成';
          renderBody();
        } catch (e) {
          if (msg) msg.textContent = '失败';
        }
      });
    }
  }

  async function runMine(withAi) {
    const inp = $('trv3-mine-code');
    const msg = $('trv3-mine-msg');
    const out = $('trv3-mine-out');
    const code = ((inp && inp.value) || '').replace(/\D/g, '').slice(0, 6);
    if (!code || code.length !== 6) {
      if (msg) msg.textContent = '请输入 6 位代码';
      return;
    }
    if (msg) msg.textContent = withAi ? 'AI 挖掘中…' : '加载基座…';
    try {
      if (withAi) {
        // 深模型挖题材常 >60s；与后端 chat_completion(timeout=90) 对齐并留余量
        const res = await apiPost('/api/theme/mine', { code }, 120000);
        setHTML(out, '<pre class="trv3-pre">' + esc(JSON.stringify(res, null, 2)) + '</pre>');
      } else {
        const res = await apiGet('/api/theme/stock?code=' + encodeURIComponent(code));
        setHTML(out, '<pre class="trv3-pre">' + esc(JSON.stringify(res, null, 2)) + '</pre>');
      }
      if (msg) msg.textContent = '完成';
    } catch (e) {
      const raw = String((e && e.message) || e || '');
      if (withAi && /超时|aborted|timeout/i.test(raw)) {
        if (msg) {
          msg.textContent = '失败：大模型未在时限内返回。请到「设置」用「测试大模型」验连通，或换更快模型/检查 Base URL；也可先「加载 TDX 基座」看本地结果。';
        }
      } else if (msg) {
        msg.textContent = '失败：' + raw;
      }
    }
  }

  async function alertDryRun() {
    status('告警预览…');
    try {
      const res = await apiPost('/api/theme/v2/monitor/alert', { dry_run: true, force: true });
      const data = envData(res) || res || {};
      const n = (data.messages || []).length;
      status('告警预览 ' + n + ' 条' + (data.health ? (' · health=' + data.health) : ''));
      if ($('trv2-body') && active === 'verify') {
        cache.alerts = { alerts: [{ at: 'dry_run', health: data.health, n_messages: n }] };
        renderBody();
      }
    } catch (e) {
      status('告警预览失败');
    }
  }

  function bindPage() {
    if (pageBound) return;
    const refresh = $('trv2-refresh');
    if (refresh) {
      refresh.addEventListener('click', () => loadAll({ force: true }));
      pageBound = true;
    }
    const dry = $('trv2-alert-dry');
    if (dry) dry.addEventListener('click', () => alertDryRun());
    const legacy = $('trv2-to-legacy');
    if (legacy) legacy.addEventListener('click', () => navShow('theme_radar'));
    const close = $('trv3-drawer-close');
    if (close) close.addEventListener('click', () => closeDrawer());
    const mon = $('trv3-goto-monitor');
    if (mon) mon.addEventListener('click', () => navShow('monitor'));
    const audit = $('trv3-goto-audit');
    if (audit) audit.addEventListener('click', () => navShow('audit'));
    const settings = $('trv3-goto-settings');
    if (settings) settings.addEventListener('click', () => navShow('settings'));
  }

  function bindEmbedded() {
    if (embeddedBound) return;
    const btn = $('theme-v2-refresh');
    if (btn) {
      btn.addEventListener('click', () => loadAll({ force: true }));
      embeddedBound = true;
    }
    const openWb = $('theme-v2-open-workbench');
    if (openWb) openWb.addEventListener('click', () => navShow('theme_v2'));
  }

  function initPage() {
    if (!$('view-theme_v2')) return;
    bindPage();
    renderRail();
    if (!cache || !Object.keys(cache).length) loadAll();
    else renderBody();
  }

  function initEmbedded() {
    if (!$('theme-v2-workspace-panel')) return;
    bindEmbedded();
    renderEmbeddedTabs();
  }

  function init() {
    initEmbedded();
    if ($('view-theme_v2') && $('view-theme_v2').classList.contains('active')) initPage();
  }

  window.ThemeRadarV2 = {
    init,
    initPage,
    initEmbedded,
    loadAll,
    refresh: loadAll,
    openDrawer,
    closeDrawer,
  };

  document.addEventListener('DOMContentLoaded', init);
  document.addEventListener('view:change', (e) => {
    if (!e.detail) return;
    if (e.detail.view === 'theme_v2') initPage();
    if (e.detail.view === 'theme_radar') initEmbedded();
  });
})();
