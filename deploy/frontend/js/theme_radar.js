// 题材雷达：连板天梯梯度 + TDX 概念重合 + AI 挖题材
(function () {
  const $ = (id) => document.getElementById(id);
  const U = window.VibeUtils;
  const esc = (U && U.esc) ? U.esc : (s) => String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
  const fmtYi = (U && U.fmtAmount) ? U.fmtAmount : (v) => {
    if (v == null || Number.isNaN(Number(v))) return '—';
    const yi = Number(v) / 1e8;
    const sign = yi > 0 ? '+' : '';
    return sign + yi.toFixed(2) + '亿';
  };

  let radarData = null;
  let lianbanData = null;
  let eventTreeData = null;
  let eventTreeVerify = null;
  let pathVoteData = null;
  let persistData = null;
  let pipelineV2Data = null;
  let selectedTheme = null;
  let selectedPathTheme = null;
  let selectedPersist = null;
  let _themeLoading = false;

  function _ymd10(v) {
    const s = String(v || '').replace(/-/g, '');
    if (s.length < 8) return '';
    return s.slice(0, 4) + '-' + s.slice(4, 6) + '-' + s.slice(6, 8);
  }

  function _asofLagging(cached, ladder) {
    const a = _ymd10(cached);
    const b = _ymd10(ladder);
    return !!(a && b && a < b);
  }

  function setHTML(el, html) {
    if (!el) return;
    if (!U || typeof U.setHTML !== 'function') {
      throw new Error('VibeUtils.setHTML is required for safe HTML rendering');
    }
    U.setHTML(el, html);
  }

  function fmtPct(v) {
    if (v == null || Number.isNaN(Number(v))) return '—';
    const n = Number(v);
    const sign = n > 0 ? '+' : '';
    return sign + n.toFixed(2) + '%';
  }

  function fmtPrem(v) {
    if (v == null || Number.isNaN(Number(v))) return '—';
    const n = Number(v) * 100;
    const sign = n > 0 ? '+' : '';
    return sign + n.toFixed(2) + '%';
  }

  function premCls(v) {
    if (v == null || Number.isNaN(Number(v))) return 'neutral';
    const n = Number(v);
    if (n > 0) return 'positive';
    if (n < 0) return 'negative';
    return 'neutral';
  }

  const HIDDEN_TAGS = new Set(['入局', 'enter', 'intrude']);
  const SOURCE_LABEL = {
    tdx_overlap: '通达信重合',
    tdx_ladder: '通达信天梯',
    fund_snapshot: '资金快照',
    tdx: '通达信',
    event_tree: '事件树',
    ladder_fallback: '天梯回退',
    heat: '热度榜',
    persist: '持续度',
    path_vote: '路径共振',
    mainline: '主线卡',
    pipeline_v2: '连板流水线',
  };
  const LIFECYCLE_ZH = {
    ignite: '启动', ferment: '发酵', diverge: '分歧', fade: '退潮', reclaim: '反核',
  };
  const PROMOTE_REASON_ZH = {
    promote: '晋级成功',
    no_promote: '未晋级',
    asof_not_on_ladder: '假设日不在天梯',
    not_on_next_ladder: '次日不在天梯',
  };

  // 表头手动排序（热度榜 / 天梯 / 持续度 / 路径 / 验证 / 流水线）
  const _sortState = Object.create(null);
  let _conceptLadderRows = [];
  let _verifyListItems = [];
  const VERDICT_ORDER = {
    '主线发酵': 5,
    '延续优先': 4,
    '试探': 3,
    '一日游': 2,
    '假回流/退潮': 1,
  };
  const ROTATION_ORDER = {
    '连续': 4, '回流': 3, '新晋': 2, '退潮': 1, '平淡': 0,
  };
  const LIFECYCLE_ORDER = {
    ignite: 5, ferment: 4, diverge: 3, reclaim: 2, fade: 1,
  };
  const PRIORITY_ORDER = { P0: 4, P1: 3, P2: 2, P3: 1 };

  function getSortState(tableId) {
    return _sortState[tableId] || null;
  }

  function toggleSort(tableId, key, type) {
    const prev = _sortState[tableId];
    let dir = (type === 'str') ? 1 : -1;
    if (prev && prev.key === key) dir = -prev.dir;
    _sortState[tableId] = { key: key, dir: dir, type: type || 'num' };
  }

  function sortHeaderCell(tableId, label, key, type) {
    const st = getSortState(tableId);
    const on = !!(st && st.key === key);
    const mark = on ? (st.dir > 0 ? ' ↑' : ' ↓') : '';
    return '<th class="theme-sortable'
      + (on ? ' is-sorted' : '')
      + '" role="columnheader" tabindex="0" data-sort-key="'
      + esc(key) + '" data-sort-type="' + esc(type || 'num')
      + '" title="点击按此列排序">'
      + esc(label) + mark + '</th>';
  }

  function bindTableSort(tbl, tableId, onChange) {
    if (!tbl) return;
    const run = (th) => {
      const key = th.getAttribute('data-sort-key');
      const type = th.getAttribute('data-sort-type') || 'num';
      if (!key) return;
      toggleSort(tableId, key, type);
      onChange();
    };
    tbl.querySelectorAll('th.theme-sortable').forEach((th) => {
      th.addEventListener('click', (e) => {
        e.preventDefault();
        e.stopPropagation();
        run(th);
      });
      th.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          run(th);
        }
      });
    });
  }

  function rowSortValue(row, key, type) {
    if (type === 'verdict') {
      return VERDICT_ORDER[visibleTag(row.continuation_verdict || row.verdict)] || 0;
    }
    if (type === 'rotation') {
      return ROTATION_ORDER[visibleTag(row.rotation_tag || row.tag)] || 0;
    }
    if (type === 'lifecycle') {
      return LIFECYCLE_ORDER[String(row.lifecycle || '')] || 0;
    }
    if (type === 'priority') {
      return PRIORITY_ORDER[String(row.priority || '')] || 0;
    }
    let cur = row;
    String(key).split('.').forEach((p) => {
      if (cur == null) return;
      cur = cur[p];
    });
    if (type === 'str') {
      if (key === 'theme') {
        return String(row.theme || row.best_concept || '').toLowerCase();
      }
      return String(cur == null ? '' : cur).toLowerCase();
    }
    if (type === 'hit_rate') {
      const r = row.result || {};
      const n = Number(r.hit_rate);
      return Number.isFinite(n) ? n : null;
    }
    if (type === 'hits') {
      const r = row.result || {};
      const n = Number(r.n_hits);
      return Number.isFinite(n) ? n : null;
    }
    if (key === 'mean_turnover') {
      const a = Number(row.mean_turnover);
      const b = Number(row.avg_turnover);
      if (Number.isFinite(a) && a > 0) return a;
      if (Number.isFinite(b) && b > 0) return b;
      return null;
    }
    if (key === 'total_height') {
      const th = Number(row.total_height);
      const h = Number(row.height);
      if (Number.isFinite(th) && th > 0) return th;
      return Number.isFinite(h) ? h : null;
    }
    const n = Number(cur);
    return Number.isFinite(n) ? n : null;
  }

  function sortedCopy(rows, tableId) {
    const st = getSortState(tableId);
    const list = (rows || []).slice();
    if (!st || !st.key) return list;
    const key = st.key;
    const type = st.type || 'num';
    const dir = st.dir || -1;
    list.sort((a, b) => {
      const va = rowSortValue(a, key, type);
      const vb = rowSortValue(b, key, type);
      const aNull = va == null || va === '';
      const bNull = vb == null || vb === '';
      if (aNull && bNull) return 0;
      if (aNull) return 1;
      if (bNull) return -1;
      if (typeof va === 'string' || typeof vb === 'string') {
        return String(va).localeCompare(String(vb), 'zh') * dir;
      }
      if (va === vb) return 0;
      return (va > vb ? 1 : -1) * dir;
    });
    return list;
  }

  function visibleTag(tag) {
    const t = String(tag || '').trim();
    if (!t || HIDDEN_TAGS.has(t) || HIDDEN_TAGS.has(t.toLowerCase())) return '';
    return t;
  }

  function sourceLabel(raw) {
    const s = String(raw || '').trim();
    if (!s) return '—';
    return s.split(/[·+,|/]/).map((p) => {
      const k = p.trim();
      return SOURCE_LABEL[k] || SOURCE_LABEL[k.toLowerCase()] || k;
    }).filter(Boolean).join(' · ') || '—';
  }

  function lifecycleZh(lc, zh) {
    if (zh && !/^[a-z_]+$/i.test(zh)) return zh;
    const k = String(lc || zh || '').trim();
    return LIFECYCLE_ZH[k] || visibleTag(k) || '—';
  }

  function promoteStagePair(lbts) {
    const n = Math.max(0, Number(lbts) || 0);
    if (n <= 0) {
      return {
        asof_stage: '首板观察',
        next_stage: '一进二（次日成二板）',
        short: '观察→一进二',
      };
    }
    if (n === 1) {
      return {
        asof_stage: '一进二（首板→二板）',
        next_stage: '二进三（二板→三板）',
        short: '一进二→验二进三',
      };
    }
    if (n === 2) {
      return {
        asof_stage: '二进三（二板→三板）',
        next_stage: '三进四（默认不追）',
        short: '二进三→验三进四',
      };
    }
    return {
      asof_stage: n + '进' + (n + 1),
      next_stage: (n + 1) + '进' + (n + 2),
      short: n + '进' + (n + 1) + '→验下板',
    };
  }

  function maxLbtsFromRows(rows) {
    let m = 0;
    (rows || []).forEach((r) => {
      const n = Number(r && (r.lbts != null ? r.lbts : r.asof_lbts));
      if (n > m) m = n;
    });
    return m;
  }

  function stockChipHtml(row, theme) {
    const code = String((row && row.code) || '');
    const name = String((row && row.name) || '');
    const lb = row && row.lbts != null ? String(row.lbts) : '';
    return `<button type="button" class="theme-struct-chip" data-code="${esc(code)}"
      data-theme="${esc(theme || '')}" title="${esc((name || code) + ' · Ctrl+单击进研究')}">
      <strong>${esc(lb ? (lb + '板 ') : '')}${esc(name || code || '—')}</strong>
      ${name && code ? `<span class="mono">${esc(code)}</span>` : ''}
    </button>`;
  }

  function todayYmdLocal() {
    const d = new Date();
    const m = String(d.getMonth() + 1).padStart(2, '0');
    const day = String(d.getDate()).padStart(2, '0');
    return d.getFullYear() + '-' + m + '-' + day;
  }

  function paintAsofBanner(asof, radar) {
    const el = $('theme-asof-banner');
    if (!el) return;
    const a = String(asof || '').slice(0, 10);
    const today = todayYmdLocal();
    const stale = a && a !== today;
    const fundDate = String((radar && radar.fund_snapshot_date) || '').slice(0, 10);
    const fundAligned = !!(radar && radar.fund_aligned);
    const fundMiss = !fundDate;
    const fundNote = fundMiss
      ? ' · <span class="stale">热度榜缺资金快照（涨幅/净流入）</span>'
      : (fundAligned
        ? (' · 资金快照 <b class="mono">' + esc(fundDate) + '</b>')
        : (' · <span class="stale">资金快照 ' + esc(fundDate) + ' 未对齐基准日</span>'));
    setHTML(el,
      '全页统一基准日 <b class="mono">' + esc(a || '—') + '</b>'
      + '（天梯最新可用日）'
      + ' · 日历今日 <b class="mono">' + esc(today) + '</b>'
      + (stale
        ? ' · <span class="stale">天梯未更新到今日，热度/流水线/持续度均对齐基准日，勿混用日历日</span>'
        : ' · 已与日历日对齐')
      + fundNote
      + ' · 晋级验证：假设日板高 → 次日验「再晋一板」（一进二之次日看二进三）'
    );
  }

  async function postLong(url, body, timeoutMs) {
    const ctrl = new AbortController();
    const to = setTimeout(() => ctrl.abort(), timeoutMs || 90000);
    try {
      const hdrs = authHeaders({ 'Content-Type': 'application/json' });
      const csrf = typeof csrfToken === 'function' ? csrfToken() : '';
      if (csrf) hdrs['X-CSRF-Token'] = csrf;
      const r = await fetch(url, {
        method: 'POST',
        headers: hdrs,
        body: JSON.stringify(body || {}),
        signal: ctrl.signal,
        credentials: 'same-origin',
      });
      return chk(r);
    } finally {
      clearTimeout(to);
    }
  }

  /** 慢接口（持续度/路径共振）用更长超时；默认 API.get=15s 会被 abort */
  async function getSlow(url, timeoutMs) {
    const ctrl = new AbortController();
    const to = setTimeout(() => ctrl.abort(), timeoutMs || 60000);
    try {
      const r = await fetch(url, {
        headers: authHeaders(),
        signal: ctrl.signal,
        credentials: 'same-origin',
      });
      return chk(r);
    } finally {
      clearTimeout(to);
    }
  }

  function paintDateLine(radar, lianban, tree, pathVote, persist, pipelineV2) {
    const dateEl = $('theme-date');
    if (!dateEl) return;
    const cov = tree && tree.reason_hit != null
      ? (' · 原因 ' + tree.reason_hit + '/' + (tree.zt_total || 0))
      : '';
    const deg = tree && tree.degraded ? ' · 原因未入库' : '';
    const ps = persist && persist.strongest && persist.strongest.label
      ? (' · 持续最长 ' + persist.strongest.label + '×' + (persist.strongest.max_streak || 0)
        + (persist.active_leader && persist.active_leader.label
          ? (' / 当前 ' + persist.active_leader.label + '×' + (persist.active_leader.streak || 0))
          : ''))
      : '';
    const pv = pathVote && pathVote.strongest && pathVote.strongest.theme
      ? (' · 路径 ' + pathVote.strongest.theme)
      : (pathVote && pathVote.degraded ? ' · 路径降级' : '');
    const v2date = pipelineV2 && pipelineV2.trade_date;
    const v2y = pipelineV2 && pipelineV2.yijiner && (pipelineV2.yijiner.top || []).length;
    const v2e = pipelineV2 && pipelineV2.erjinsan && (pipelineV2.erjinsan.top || []).length;
    const v2s = pipelineV2 && pipelineV2.ok
      ? (' · V2 ' + (v2date || '') + ' 一进二' + (v2y || 0) + '/二进三' + (v2e || 0))
      : '';
    dateEl.textContent = '交易日 ' + ((radar && radar.trade_date) || (lianban && lianban.trade_date) || v2date || '—')
      + ' · 涨停 ' + ((radar && radar.zt_count) || 0)
      + ' · 最高 ' + ((radar && radar.max_lbts) || 0) + ' 板'
      + cov + deg + ps + pv + v2s;
  }

  async function refreshLianbanCsv({ force } = { force: false }) {
    const dateEl = $('theme-date');
    const banner = $('theme-asof-banner');
    if (dateEl) dateEl.textContent = force ? '正在更新天梯…' : '检查天梯是否过期…';
    if (banner) {
      setHTML(banner, force
        ? '正在重跑 <code>scripts/tdx_lianban.py</code> 更新天梯 CSV…'
        : '刷新前检查天梯：若基准日落后今日将自动重跑…');
    }
    try {
      const res = await postLong('/api/theme/lianban/refresh', {
        force: !!force,
        mode: 'auto',
      }, 200000);
      if (banner) {
        if (res && res.busy) {
          setHTML(banner, '<span class="stale">天梯更新进行中，先用现有 CSV 加载</span>');
        } else if (res && res.skipped) {
          setHTML(banner, '今日天梯已更新过（跳过）· 日历日 <b class="mono">'
            + esc((res.refresh_day || '—')) + '</b>'
            + ' · 基准日 <b class="mono">' + esc((res.trade_date || '—')) + '</b>');
        } else if (res && res.ok) {
          setHTML(banner, (res.force ? '天梯已更新' : '今日首次更新天梯完成')
            + ' · 基准日 <b class="mono">'
            + esc((res.trade_date || '—')) + '</b>'
            + (res.elapsed_ms != null ? (' · 耗时 ' + esc(String(Math.round(res.elapsed_ms / 1000))) + 's') : ''));
        } else {
          setHTML(banner, '<span class="stale">天梯更新失败：'
            + esc((res && (res.message || res.error)) || 'unknown')
            + ' · 将继续用现有 CSV</span>');
        }
      }
      return res;
    } catch (e) {
      if (banner) {
        setHTML(banner, '<span class="stale">天梯更新异常：'
          + esc((e && e.message) || e)
          + ' · 将继续用现有 CSV</span>');
      }
      return { ok: false, error: String((e && e.message) || e) };
    }
  }

  async function refreshThemeFund({ force } = { force: false }) {
    const dateEl = $('theme-date');
    const banner = $('theme-asof-banner');
    if (dateEl) dateEl.textContent = force ? '正在更新热度资金…' : '检查热度资金快照…';
    if (banner) {
      setHTML(banner, force
        ? '正在重跑 <code>home/update_sectors.py</code> 更新涨幅/净流入…'
        : '检查概念资金：若基准日缺涨幅/净流入将自动重拉…');
    }
    try {
      const res = await postLong('/api/theme/fund/refresh', {
        force: !!force,
      }, 200000);
      if (banner) {
        if (res && res.busy) {
          setHTML(banner, '<span class="stale">概念资金更新进行中，先用现有快照加载</span>');
        } else if (res && res.skipped) {
          setHTML(banner, '资金快照已就绪（跳过）· 基准日 <b class="mono">'
            + esc((res.fund_snapshot_date || res.trade_date || '—')) + '</b>');
        } else if (res && res.ok) {
          setHTML(banner, (res.force ? '热度资金已更新' : '热度资金更新完成')
            + ' · 快照日 <b class="mono">'
            + esc((res.fund_snapshot_date || '—')) + '</b>'
            + (res.item_n != null ? (' · ' + esc(String(res.item_n)) + ' 条') : '')
            + (res.elapsed_ms != null ? (' · 耗时 ' + esc(String(Math.round(res.elapsed_ms / 1000))) + 's') : ''));
        } else {
          setHTML(banner, '<span class="stale">热度资金更新失败：'
            + esc((res && (res.message || res.error)) || 'unknown')
            + ' · 将继续用现有快照</span>');
        }
      }
      return res;
    } catch (e) {
      if (banner) {
        setHTML(banner, '<span class="stale">热度资金更新异常：'
          + esc((e && e.message) || e)
          + ' · 将继续用现有快照</span>');
      }
      return { ok: false, error: String((e && e.message) || e) };
    }
  }

  async function refreshThemeBundle({ force } = { force: true }) {
    const dateEl = $('theme-date');
    const banner = $('theme-asof-banner');
    if (dateEl) dateEl.textContent = '正在全量刷新题材数据…';
    if (banner) {
      setHTML(banner, '强制更新天梯 / 题材标签 / 涨幅净流入 / 行业日榜…');
    }
    try {
      const res = await postLong('/api/theme/refresh', {
        force: force !== false,
      }, 360000);
      if (banner) {
        if (res && res.ok) {
          const te = res.theme_ensure || {};
          const fund = res.fund || {};
          const ladder = res.ladder || {};
          const em = res.em_fill || ladder.em_fill || {};
          const today = todayYmdLocal();
          const td = String(res.trade_date || ladder.trade_date || '').slice(0, 10);
          const stillStale = td && td < today;
          setHTML(banner,
            '全量刷新完成 · 基准日 <b class="mono">' + esc(td || '—') + '</b>'
            + (ladder.skipped ? ' · 天梯跳过' : ' · 天梯已强制重跑')
            + (em && em.ok && !em.skipped ? (' · 东财补窗 ' + esc(String(em.zt_n != null ? em.zt_n : '')) + '只') : '')
            + ' · 标签 ' + esc(String(te.theme_filled != null ? te.theme_filled : '—'))
            + '/' + esc(String(te.ladder_rows != null ? te.ladder_rows : '—'))
            + ' · 资金 <b class="mono">' + esc((fund.fund_snapshot_date || '—')) + '</b>'
            + (res.elapsed_ms != null ? (' · 耗时 ' + esc(String(Math.round(res.elapsed_ms / 1000))) + 's') : '')
            + (stillStale
              ? ' · <span class="stale">仍落后日历日（通达信/东财尚未提供更新完整日线）</span>'
              : '')
          );
        } else {
          setHTML(banner, '<span class="stale">全量刷新失败：'
            + esc((res && (res.message || res.error)) || 'unknown')
            + ' · 将继续用现有数据</span>');
        }
      }
      return res;
    } catch (e) {
      if (banner) {
        setHTML(banner, '<span class="stale">全量刷新异常：'
          + esc((e && e.message) || e)
          + ' · 将继续用现有数据</span>');
      }
      return { ok: false, error: String((e && e.message) || e) };
    }
  }

  async function loadAll({ refreshLadder, forceLadder } = {}) {
    if (_themeLoading) return;
    _themeLoading = true;
    const dateEl = $('theme-date');
    const persistSum = $('theme-persist-summary');
    if (dateEl) dateEl.textContent = '加载中…';
    if (persistSum) setHTML(persistSum, '持续主线加载中…');
    try {
      // 点刷新：全量强制；进入页：缺啥补啥（天梯/资金过期自动重跑）
      if (refreshLadder !== false) {
        if (forceLadder) {
          await refreshThemeBundle({ force: true });
        } else {
          await refreshLianbanCsv({ force: false });
          await refreshThemeFund({ force: false });
        }
      }
      // 快路径：先拿雷达基准日，再对齐拉天梯/流水线/事件树
      const radar = await getSlow('/api/theme/radar?top_n=30', 45000);
      radarData = radar;
      // 持续主线口径：每日榜 Top10 连续上榜（与标题一致；勿用 30）
      let asof = (radar && radar.trade_date) ? String(radar.trade_date).replace(/-/g, '').slice(0, 8) : '';
      // 天梯若已更新到更新日，强制持续度跟随天梯，避免雷达缓存日拖后
      try {
        const lb0 = await getSlow('/api/theme/lianban', 20000);
        const ladderAsof = (lb0 && lb0.trade_date)
          ? String(lb0.trade_date).replace(/-/g, '').slice(0, 8) : '';
        if (ladderAsof && (!asof || asof < ladderAsof)) {
          asof = ladderAsof;
        }
      } catch (_) { /* ignore */ }
      const q = asof ? ('&date=' + encodeURIComponent(asof)) : '';
      paintAsofBanner(radar && radar.trade_date, radar);
      const [lianban, tree, pipelineV2] = await Promise.all([
        getSlow('/api/theme/lianban' + (asof ? ('?date=' + encodeURIComponent(asof)) : ''), 45000),
        getSlow('/api/theme/event_tree' + (asof ? ('?date=' + encodeURIComponent(asof)) : ''), 45000).catch(() => null),
        getSlow('/api/theme/pipeline_v2' + (asof ? ('?date=' + encodeURIComponent(asof)) : ''), 45000).catch(() => null),
      ]);
      lianbanData = lianban;
      eventTreeData = tree;
      eventTreeVerify = null;
      pipelineV2Data = pipelineV2;
      paintDateLine(radar, lianban, tree, pathVoteData, persistData, pipelineV2);
      renderSummary(radar);
      renderLadder(lianban);
      renderThemes(radar.themes || []);
      renderConceptLadder(radar.concept_ladder_top || lianban.concept_ladder || []);
      renderEventTree(tree, null);
      renderPipelineV2(pipelineV2);
      if ((radar.themes || []).length) selectTheme(radar.themes[0]);
      loadVerifyPanel();

      // 慢路径：持续度 / 路径共振（强制同天梯基准日；Top10 口径）
      const [pathVote, persist] = await Promise.all([
        getSlow('/api/theme/path_vote' + (asof ? ('?date=' + encodeURIComponent(asof)) : ''), 90000).catch(() => null),
        getSlow('/api/theme/persistence?n=30&top_n=10' + q, 90000).catch((err) => {
          console.error('theme persistence load error:', err);
          return { ok: false, error: String((err && err.message) || err || 'load_failed') };
        }),
      ]);
      pathVoteData = pathVote;
      persistData = persist;
      paintDateLine(radar, lianban, tree, pathVote, persist, pipelineV2);
      renderRotationStage(radar.rotation || (persist && persist.rotation_stage));
      renderMainlineCard(persist);
      renderPersistence(persist);
      renderPathVote(pathVote);
    } catch (e) {
      if (dateEl) dateEl.textContent = '加载失败：' + e.message;
      if (persistSum) setHTML(persistSum, '持续主线加载失败：' + esc(e.message || e));
      console.error('theme radar load error:', e);
    } finally {
      _themeLoading = false;
    }
  }

  async function ensureThemeRadarFresh() {
    // 进页：若内存缓存落后天梯，自动重拉（解决「持续主线未刷新」）
    if (_themeLoading) return;
    if (!radarData && !persistData) {
      await loadAll({ refreshLadder: true, forceLadder: false });
      return;
    }
    let ladderDate = '';
    try {
      const lb = await getSlow('/api/theme/lianban', 20000);
      ladderDate = _ymd10(lb && lb.trade_date);
    } catch (_) { /* ignore */ }
    const persistAsof = _ymd10(persistData && persistData.trade_date);
    const radarAsof = _ymd10(radarData && radarData.trade_date);
    if (
      _asofLagging(persistAsof, ladderDate)
      || _asofLagging(radarAsof, ladderDate)
      || !persistData
      || !persistData.ok
    ) {
      const sum = $('theme-persist-summary');
      if (sum) {
        setHTML(
          sum,
          '持续主线 asof ' + esc(persistAsof || '—')
          + ' 落后天梯 ' + esc(ladderDate || '—') + '，自动重拉…'
        );
      }
      await loadAll({ refreshLadder: true, forceLadder: false });
    }
  }

  function matchEventNodes(themeName) {
    const nodes = (eventTreeData && eventTreeData.nodes) || [];
    if (!themeName) return [];
    const key = String(themeName).replace(/概念$/, '');
    return nodes.filter((n) => {
      const lab = String(n.label || '');
      return lab === themeName || lab === key
        || lab.includes(key) || key.includes(lab);
    });
  }

  function renderEventTreeVerifySummary(verify) {
    const box = $('theme-event-verify-summary');
    if (!box) return;
    if (!verify) {
      setHTML(box, '');
      return;
    }
    if (!verify.ok) {
      setHTML(box, '<span class="error">' + esc(verify.message || verify.error || '验证失败') + '</span>');
      return;
    }
    const s = verify.summary || {};
    const st = verify.status === 'incomplete' ? '样本缺行情' : '已对账';
    const ds = verify.data_source || {};
    const modeMap = { online: '在线', local: '本地', auto: '自动' };
    const srcBits = [];
    if (ds.mode) srcBits.push(modeMap[ds.mode] || ds.mode);
    if ((ds.providers || []).length) srcBits.push((ds.providers || []).join('+'));
    if (ds.quote_fills) srcBits.push('实时补' + ds.quote_fills);
    setHTML(box,
      'asof ' + esc(verify.asof || '—')
      + ' → 次日 ' + esc(verify.next_date || '—')
      + ' · ' + esc(st)
      + (srcBits.length ? (' · 数据 ' + esc(srcBits.join('/'))) : '')
      + ' · 票 ' + esc(String(s.n_scored || 0)) + '/' + esc(String(s.n || 0))
      + ' · 开溢价 ' + '<b class="' + premCls(s.avg_open_premium) + '">' + esc(fmtPrem(s.avg_open_premium)) + '</b>'
      + ' · 收溢价 ' + '<b class="' + premCls(s.avg_close_premium) + '">' + esc(fmtPrem(s.avg_close_premium)) + '</b>'
      + ' · 开→收 ' + '<b class="' + premCls(s.avg_open_to_close) + '">' + esc(fmtPrem(s.avg_open_to_close)) + '</b>'
      + ' · 题材开→收为正 ' + esc(fmtPct((s.node_otc_pos_rate != null ? s.node_otc_pos_rate * 100 : null)))
    );
  }

  function eventVerifyByLabel(verify) {
    const map = {};
    (verify && verify.nodes || []).forEach((n) => {
      if (n && n.label) map[n.label] = n;
    });
    return map;
  }

  function renderEventTree(tree, verifyOpt) {
    const box = $('theme-event-tree');
    if (!box) return;
    const verify = verifyOpt !== undefined ? verifyOpt : eventTreeVerify;
    renderEventTreeVerifySummary(verify);
    if (!tree || !tree.ok) {
      setHTML(box, '<p class="hint">事件树暂不可用</p>');
      return;
    }
    if (tree.degraded || !(tree.nodes || []).length) {
      setHTML(box, `<p class="hint">原因未入库：覆盖 ${esc(String(tree.reason_hit || 0))}/${esc(String(tree.zt_total || 0))}。`
        + '请放置 <code>outputs/lianban/zt_reason_YYYYMMDD.csv</code> 后运行 '
        + '<code>python scripts/theme_reason_ingest.py --date YYYYMMDD</code></p>');
      return;
    }
    const vMap = eventVerifyByLabel(verify);
    let html = `<p class="hint" style="margin-bottom:8px">节点 ${esc(String(tree.node_count || 0))} · 覆盖 `
      + `${esc(String(tree.reason_hit || 0))}/${esc(String(tree.zt_total || 0))} · 来源 `
      + `${esc((tree.reason_sources || []).join('+') || '—')}</p>`;
    (tree.nodes || []).slice(0, 12).forEach((n) => {
      const vn = vMap[n.label];
      const vv = (vn && vn.verify) || null;
      let vBadge = '';
      if (vv) {
        vBadge = '<span class="theme-et-verify hint">'
          + '开 ' + '<b class="' + premCls(vv.avg_open_premium) + '">' + esc(fmtPrem(vv.avg_open_premium)) + '</b>'
          + ' · 收 ' + '<b class="' + premCls(vv.avg_close_premium) + '">' + esc(fmtPrem(vv.avg_close_premium)) + '</b>'
          + ' · 开→收 ' + '<b class="' + premCls(vv.avg_open_to_close) + '">' + esc(fmtPrem(vv.avg_open_to_close)) + '</b>'
          + ' · 样本 ' + esc(String(vv.n_scored || 0)) + '/' + esc(String(vv.n || 0))
          + '</span>';
      }
      const stockVerify = {};
      ((vv && vv.stocks) || []).forEach((r) => { if (r && r.code) stockVerify[r.code] = r; });
      html += `<div class="theme-tree-node">
        <div class="theme-lb-h">${esc(n.label)} · ${esc(String(n.count))} 只 · 最高 ${esc(String(n.max_lbts))} 板`
        + vBadge + `</div>
        <div class="theme-lb-stocks">`;
      (n.stocks || []).slice(0, 8).forEach((s) => {
        const theme = s.theme || n.label || '';
        const sv = stockVerify[s.code];
        let pathHint = s.reason || theme || '';
        if (sv && !sv.missing) {
          pathHint = '开' + fmtPrem(sv.open_premium)
            + ' · 收' + fmtPrem(sv.close_premium)
            + ' · 开→收' + fmtPrem(sv.open_to_close);
        } else if (sv && sv.missing) {
          pathHint = '次日行情缺失';
        }
        html += `<button type="button" class="theme-stock-chip" data-code="${esc(s.code)}"
          data-theme="${esc(theme)}" title="${esc(pathHint)}（Ctrl+单击进研究）">
          <strong>${esc(String(s.lbts || ''))}板 ${esc(s.name || s.code)}</strong>
          <span class="hint">${esc(pathHint)}</span>
        </button>`;
      });
      html += '</div></div>';
    });
    setHTML(box, html);
    box.querySelectorAll('[data-code]').forEach((btn) => {
      btn.addEventListener('click', (ev) => {
        const code = btn.getAttribute('data-code');
        if (ev.ctrlKey || ev.metaKey) {
          openResearch(code, {
            theme_name: btn.getAttribute('data-theme') || '',
            source: 'event_tree',
          });
          return;
        }
        if ($('theme-mine-code')) $('theme-mine-code').value = code;
        loadStockBase(code);
      });
    });
  }

  async function runEventTreeVerify() {
    const msg = $('theme-event-verify-msg');
    const btn = $('theme-event-verify-run');
    if (msg) msg.textContent = '验证中…';
    if (btn) btn.disabled = true;
    try {
      const asof = (eventTreeData && eventTreeData.trade_date) || '';
      const srcEl = $('theme-event-verify-source');
      const source = (srcEl && srcEl.value) || 'online';
      let qs = '/api/theme/event_tree/verify?top_n=12&source=' + encodeURIComponent(source);
      if (asof) qs += '&date=' + encodeURIComponent(asof);
      const res = await getSlow(qs, 90000);
      eventTreeVerify = res;
      if (msg) {
        msg.textContent = res && res.ok
          ? ('完成 · ' + (res.next_date || '') + (res.status === 'incomplete' ? ' · 缺行情' : ''))
          : ('失败：' + ((res && (res.message || res.error)) || 'unknown'));
      }
      renderEventTree(eventTreeData, eventTreeVerify);
    } catch (e) {
      if (msg) msg.textContent = '失败：' + ((e && e.message) || e);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function renderSummary(data) {
    const cards = $('theme-summary-cards');
    if (!cards) return;
    const themes = data.themes || [];
    const top = themes[0];
    setHTML(cards, `
      <div class="card">
        <div class="label">涨停家数</div>
        <div class="value">${esc(String(data.zt_count || 0))}</div>
        <div class="sub">最高连板 ${esc(String(data.max_lbts || 0))} 板</div>
      </div>
      <div class="card">
        <div class="label">题材热榜</div>
        <div class="value">${esc(String(themes.length))}</div>
        <div class="sub">TDX 重合 × 天梯梯度</div>
      </div>
      <div class="card">
        <div class="label">最热题材</div>
        <div class="value" style="font-size:16px">${esc(top ? top.name : '—')}</div>
        <div class="sub">热度分 ${esc(top ? String(top.score) : '—')}</div>
      </div>
      <div class="card">
        <div class="label">板块天梯</div>
        <div class="value">${esc(String((data.concept_ladder_top || []).length))}</div>
        <div class="sub">通达信连板梯度</div>
      </div>
    `);
  }

  function renderLadder(data) {
    const wrap = $('theme-ladder-groups');
    if (!wrap) return;
    const groups = (data && data.groups) || [];
    if (!groups.length) {
      setHTML(wrap, '<p class="hint">暂无连板天梯数据。请先运行 scripts/tdx_lianban.py</p>');
      return;
    }
    let html = '';
    groups.forEach((g) => {
      const stocks = g.stocks || [];
      html += `<div class="theme-lb-tier">
        <div class="theme-lb-h">${esc(String(g.lbts))} 板 · ${esc(String(g.count))} 只</div>
        <div class="theme-lb-stocks">`;
      stocks.forEach((s) => {
        const code = s.code || '';
        const themeName = s.theme || '';
        const theme = themeName ? `<span class="tag">${esc(themeName)}</span>` : '';
        html += `<button type="button" class="theme-stock-chip" data-code="${esc(code)}"
          data-theme="${esc(themeName)}" title="单击挖题材 · Ctrl+单击研究 ${esc(code)}">
          <strong>${esc(s.name || code)}</strong>
          <span class="mono">${esc(code)}</span>
          ${theme}
        </button>`;
      });
      html += '</div></div>';
    });
    setHTML(wrap, html);
    wrap.querySelectorAll('[data-code]').forEach((btn) => {
      btn.addEventListener('click', (ev) => {
        const code = btn.getAttribute('data-code');
        if (ev.ctrlKey || ev.metaKey) {
          openResearch(code, {
            theme_name: btn.getAttribute('data-theme') || '',
            source: 'ladder',
          });
          return;
        }
        if ($('theme-mine-code')) $('theme-mine-code').value = code;
        loadStockBase(code);
      });
    });
  }

  function rotationTagClass(tag) {
    if (tag === '连续') return 'theme-rot-continuous';
    if (tag === '新晋') return 'theme-rot-new';
    if (tag === '回流') return 'theme-rot-return';
    if (tag === '退潮') return 'theme-rot-fade';
    return '';
  }

  function continuationTagClass(v) {
    if (v === '主线发酵') return 'theme-cont-mainline';
    if (v === '延续优先') return 'theme-cont-continue';
    if (v === '试探') return 'theme-cont-probe';
    if (v === '一日游') return 'theme-cont-daytrip';
    if (v === '假回流/退潮') return 'theme-cont-false';
    return '';
  }

  function shortName6(name) {
    const s = String(name || '');
    return s.length > 6 ? s.slice(0, 6) : s;
  }

  function rankOf(labels, name) {
    const i = (labels || []).indexOf(name);
    return i >= 0 ? i + 1 : null;
  }

  const rotNameColorMap = Object.create(null);
  function colorForThemeName(name) {
    const n = String(name || '');
    if (rotNameColorMap[n]) return rotNameColorMap[n];
    let h = 0;
    for (let i = 0; i < n.length; i++) h = (h * 33 + n.charCodeAt(i)) >>> 0;
    const hue = h % 360;
    // 饱和适中、明度偏低，保证色块上白字在亮/暗主题都可读
    rotNameColorMap[n] = 'hsl(' + hue + ', 55%, 36%)';
    return rotNameColorMap[n];
  }

  function opacityForRotRank(r) {
    const n = Number(r) || 1;
    return Math.max(0.55, 1 - (n - 1) * 0.035);
  }

  function pickThemeByName(name) {
    const themes = (radarData && radarData.themes) || [];
    return themes.find((x) => x.name === name)
      || themes.find((x) => String(x.name || '').includes(name));
  }

  function focusThemeByName(name) {
    const t = pickThemeByName(name);
    if (t) {
      selectTheme(t);
      return;
    }
    const detail = $('theme-detail');
    if (detail) setHTML(detail, `<p class="hint">交接题材 <b>${esc(name)}</b>（当日热度榜未收录）</p>`);
  }

  function bindRotThemeClicks(root, sel) {
    if (!root) return;
    root.querySelectorAll(sel).forEach((node) => {
      node.addEventListener('click', () => {
        const name = node.getAttribute('data-theme');
        if (name) focusThemeByName(name);
      });
    });
  }

  function renderRotationStage(rotOrStage) {
    const handoffEl = $('theme-rotation-handoff');
    const flowTbl = $('theme-rotation-flow-table');
    const tbl = $('theme-rotation-stage-table');
    const hintEl = $('theme-rotation-hint');
    if (!handoffEl || !tbl) return;
    const stage = (rotOrStage && rotOrStage.rotation_stage)
      ? rotOrStage.rotation_stage
      : (rotOrStage || {});
    const days = stage.days || [];
    const handoff = stage.handoff || (rotOrStage && rotOrStage.handoff) || {};
    if (!days.length) {
      setHTML(handoffEl, '<p class="hint">交接数据暂不可用（需近 N 日题材日榜）</p>');
      if (flowTbl) setHTML(flowTbl, '');
      setHTML(tbl, '');
      return;
    }

    const asofDate = handoff.asof_date
      || (stage.dates && stage.dates[stage.dates.length - 1])
      || '';
    const asofIdx = days.findIndex((d) => d.date === asofDate);
    const realDays = days.filter((d) => !d.missing && (d.top || []).length);
    const asofDay = realDays.length ? realDays[realDays.length - 1] : {};
    const prevDay = realDays.length >= 2 ? realDays[realDays.length - 2] : null;
    // 表格列出全日切题材（完整 stay/enter/exit）；接力卡 TopN 仍保留在 handoff.* 供其他模块
    const carryAll = asofDay.stay || handoff.carry || [];
    const intrudeAll = asofDay.enter || handoff.intrude || [];
    const dropAll = asofDay.exit || handoff.drop || [];
    const detailByRole = {
      carry: handoff.carry_detail || [],
      intrude: handoff.intrude_detail || [],
      drop: handoff.drop_detail || [],
    };
    function detailMap(rows) {
      const m = Object.create(null);
      (rows || []).forEach((r) => {
        if (r && r.label) m[r.label] = r;
      });
      return m;
    }
    const carryMeta = detailMap(detailByRole.carry);
    const intrudeMeta = detailMap(detailByRole.intrude);
    const dropMeta = detailMap(detailByRole.drop);
    // 从 cells 补全不在 TopN detail 内的题材高度
    function cellMeta(day, label) {
      const hit = ((day && day.cells) || []).find((c) => c && c.label === label);
      if (!hit) return null;
      return {
        rank_now: hit.rank,
        rank_prev: null,
        height: hit.max_lbts,
        max_lbts: hit.max_lbts,
        zt_count: hit.zt_count,
        height_score: hit.height_score,
      };
    }

    days.forEach((d) => (d.top || []).forEach((n) => colorForThemeName(n)));
    carryAll.concat(intrudeAll, dropAll).forEach((n) => colorForThemeName(n));

    if (hintEl) {
      const radarAsof = (radarData && radarData.trade_date) || '';
      const handoffLag = radarAsof && asofDate && String(asofDate).slice(0, 10) !== String(radarAsof).slice(0, 10);
      hintEl.textContent =
        ((days[0] && days[0].date) || '') + ' → ' + (asofDate || '') +
        ' · Top' + (stage.top_k || 10) +
        ' · 承接 ' + carryAll.length + ' / 新进 ' + intrudeAll.length + ' / 掉出 ' + dropAll.length +
        ' · 高度=名次×连板 · 点击行定位热度榜'
        + (handoffLag ? (' · ⚠交接基准日落后热度榜 ' + radarAsof + '，请点刷新') : '');
    }

    const tableRows = [];
    function pushRole(list, metaMap, role, mark) {
      (list || []).filter((n) => visibleTag(n)).forEach((n) => {
        let m = metaMap[n] || {};
        if (!m.label) {
          const fromAsof = cellMeta(asofDay, n);
          const fromPrev = cellMeta(prevDay, n);
          if (role === '掉出') {
            m = Object.assign({}, fromPrev || {}, {
              rank_prev: rankOf(prevDay && prevDay.top, n),
              rank_now: null,
            });
          } else {
            m = Object.assign({}, fromAsof || {}, {
              rank_now: rankOf(asofDay.top, n),
              rank_prev: rankOf(prevDay && prevDay.top, n),
            });
          }
        }
        tableRows.push({
          name: n,
          role: role,
          mark: mark,
          prev: m.rank_prev != null ? m.rank_prev : rankOf(prevDay && prevDay.top, n),
          now: m.rank_now != null ? m.rank_now : rankOf(asofDay.top, n),
          height: m.height != null ? m.height : m.max_lbts,
          height_score: m.height_score,
          zt_count: m.zt_count,
        });
      });
    }
    pushRole(carryAll, carryMeta, '承接', '=');
    pushRole(intrudeAll, intrudeMeta, '新进', '↑');
    pushRole(dropAll, dropMeta, '掉出', '↓');

    let handoffHtml = `<div class="theme-rot-summary hint">
        基准日 <b class="mono">${esc(asofDate || '—')}</b>
        · 对比 <b class="mono">${esc((prevDay && prevDay.date) || '—')}</b>
        · 承接 <b>${esc(String(carryAll.length))}</b>
        · 新进 <b>${esc(String(intrudeAll.length))}</b>
        · 掉出 <b>${esc(String(dropAll.length))}</b>
        · 点表头可排序
      </div>
      <div class="table-wrap"><table id="theme-rotation-handoff-table" class="theme-rot-heat">`;
    handoffHtml += '<thead><tr>'
      + sortHeaderCell('theme-handoff', '角色', 'role', 'str')
      + sortHeaderCell('theme-handoff', '题材', 'name', 'str')
      + sortHeaderCell('theme-handoff', '昨名次', 'prev', 'num')
      + sortHeaderCell('theme-handoff', '今名次', 'now', 'num')
      + sortHeaderCell('theme-handoff', '连板高', 'height', 'num')
      + sortHeaderCell('theme-handoff', '涨停数', 'zt_count', 'num')
      + sortHeaderCell('theme-handoff', '高度分', 'height_score', 'num')
      + sortHeaderCell('theme-handoff', '名次变化', 'delta_sort', 'num')
      + '</tr></thead><tbody>';

    const sortedHandoff = sortedCopy(tableRows.map((r) => {
      let deltaSort = null;
      if (r.prev != null && r.now != null) deltaSort = r.prev - r.now;
      else if (r.prev == null && r.now != null) deltaSort = 100;
      else if (r.prev != null && r.now == null) deltaSort = -100;
      return Object.assign({}, r, { delta_sort: deltaSort });
    }), 'theme-handoff');

    if (!sortedHandoff.length) {
      handoffHtml += '<tr><td colspan="8" class="hint">无进出记录</td></tr>';
    } else {
      sortedHandoff.forEach((r) => {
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
        const color = colorForThemeName(r.name);
        handoffHtml += `<tr data-theme="${esc(r.name)}" style="cursor:pointer">
          <td class="mono ${roleCls}">${esc(r.mark)} ${esc(r.role)}</td>
          <td class="name-cell" data-theme="${esc(r.name)}" style="background:${color}">${esc(r.name)}</td>
          <td class="mono">${r.prev != null ? '#' + esc(String(r.prev)) : '—'}</td>
          <td class="mono">${r.now != null ? '#' + esc(String(r.now)) : '—'}</td>
          <td class="mono">${r.height != null && Number(r.height) > 0 ? esc(String(r.height)) + '板' : '—'}</td>
          <td class="mono">${r.zt_count != null ? esc(String(r.zt_count)) : '—'}</td>
          <td class="mono">${r.height_score != null ? esc(String(r.height_score)) : '—'}</td>
          <td class="mono ${dCls}">${esc(delta)}</td>
        </tr>`;
      });
    }
    handoffHtml += '</tbody></table></div>';
    setHTML(handoffEl, handoffHtml);
    const handoffTbl = $('theme-rotation-handoff-table');
    if (handoffTbl) {
      bindTableSort(handoffTbl, 'theme-handoff', () => renderRotationStage(rotOrStage));
      handoffTbl.querySelectorAll('tr[data-theme]').forEach((tr) => {
        tr.addEventListener('click', () => focusThemeByName(tr.getAttribute('data-theme')));
      });
    }

    if (flowTbl) {
      let fhtml = '<thead><tr><th class="lab">指标</th>';
      days.forEach((d, di) => {
        fhtml += `<th class="day${di === asofIdx ? ' asof-col' : ''}">${esc((d.date || '').slice(5))}${d.missing ? '*' : ''}</th>`;
      });
      fhtml += '<th class="sum">合计</th></tr></thead><tbody>';
      [
        { key: 'enter', label: '↑新进', cls: 'flow-up' },
        { key: 'stay', label: '=留守', cls: 'flow-stay' },
        { key: 'exit', label: '↓掉出', cls: 'flow-down' },
      ].forEach((m) => {
        let sum = 0;
        fhtml += `<tr><td class="lab">${esc(m.label)}</td>`;
        days.forEach((d, di) => {
          const asofCls = di === asofIdx ? ' asof-col' : '';
          if (d.missing) {
            fhtml += `<td class="empty${asofCls}">·</td>`;
            return;
          }
          const n = (d[m.key] || []).length;
          sum += n;
          fhtml += `<td class="flow-cell ${m.cls}${asofCls}">${n}</td>`;
        });
        fhtml += `<td class="sum mono">${sum}</td></tr>`;
      });
      fhtml += '</tbody>';
      setHTML(flowTbl, fhtml);
    }

    const topK = Math.max(1, Number(stage.top_k || 10));
    let html = '<thead><tr><th class="lab">名次</th>';
    days.forEach((d, di) => {
      html += `<th class="day${di === asofIdx ? ' asof-col' : ''}">${esc((d.date || '').slice(5))}${d.missing ? '*' : ''}</th>`;
    });
    html += '</tr></thead><tbody>';
    for (let rk = 1; rk <= topK; rk++) {
      html += `<tr><td class="lab mono">第${rk}</td>`;
      days.forEach((d, di) => {
        const asofCls = di === asofIdx ? ' asof-col' : '';
        if (d.missing) {
          html += `<td class="empty${asofCls}">·</td>`;
          return;
        }
        const lab = (d.top || [])[rk - 1];
        if (!lab) {
          html += `<td class="empty${asofCls}">·</td>`;
          return;
        }
        const mark = (d.enter || []).indexOf(lab) >= 0 ? '↑'
          : ((d.stay || []).indexOf(lab) >= 0 ? '=' : '新');
        const color = colorForThemeName(lab);
        const tip = (d.date || '') + ' #' + rk + ' ' + lab + ' · ' + mark;
        html += `<td class="name-cell${asofCls}" data-theme="${esc(lab)}"
          style="background:${color};opacity:${opacityForRotRank(rk)}" title="${esc(tip)}">
          <span class="mk">${mark}</span>${esc(shortName6(lab))}</td>`;
      });
      html += '</tr>';
    }
    html += '</tbody>';
    setHTML(tbl, html);
    bindRotThemeClicks(tbl, 'td.name-cell[data-theme]');
  }

  const DIM_LABELS = {
    msg: '消息', fund: '资金', seal: '封板', resonance: '共振', board: '板位', path: '路径',
  };

  function renderDimBars(dims, dominant) {
    if (!dims || typeof dims !== 'object') return '';
    const keys = ['msg', 'fund', 'seal', 'resonance', 'board'];
    if (dims.path != null) keys.push('path');
    let html = '<div class="theme-dim-bars">';
    keys.forEach((k) => {
      const v = Number(dims[k] || 0);
      const w = Math.max(0, Math.min(100, v));
      const dom = dominant && dominant === k ? ' theme-dim-dominant' : '';
      html += `<div class="theme-dim-row${dom}">
        <span class="theme-dim-lab">${esc(DIM_LABELS[k] || k)}</span>
        <span class="theme-dim-track"><i style="width:${w}%"></i></span>
        <span class="theme-dim-val mono">${esc(v.toFixed(0))}</span>
      </div>`;
    });
    html += '</div>';
    return html;
  }

  function lifecycleTagClass(lc) {
    if (lc === 'ferment') return 'theme-verify-ok';
    if (lc === 'ignite' || lc === 'reclaim') return 'theme-verify-partial';
    if (lc === 'diverge') return 'theme-verify-bad';
    if (lc === 'fade') return 'theme-verify-skip';
    return '';
  }

  function renderMainlineCard(persist) {
    const box = $('theme-mainline-card');
    if (!box) return;
    const main = (persist && persist.mainline) || null;
    const primary = (main && main.primary) || (persist && persist.active_leader)
      || (persist && persist.strongest);
    if (!persist || !persist.ok || !primary) {
      setHTML(box, '<p class="hint">暂无主线结论（窗口内无连续上榜题材）</p>');
      return;
    }
    const leader = (main && main.leader) || (primary.structure && primary.structure.leader) || null;
    const runner = (main && main.runner_up) || null;
    const market = (main && main.market) || persist.market || {};
    const lifeZh = (main && main.lifecycle_zh) || primary.lifecycle_zh || primary.lifecycle || '—';
    const life = (main && main.lifecycle) || primary.lifecycle || '';
    const wide = (main && main.wide_concept) || primary.wide_concept;
    const roleZh = (main && main.turnover_role_zh) || primary.turnover_role_zh || '';
    const src = (main && main.board_source) || primary.board_source || '';
    setHTML(box, `
      <div class="theme-mainline-grid">
        <div>
          <div class="hint">主线</div>
          <div style="font-size:20px;font-weight:600">${esc(primary.label || '—')}
            <span class="tag ${lifecycleTagClass(life)}">${esc(lifeZh)}</span>
            ${wide ? '<span class="tag">宽概念降级</span>' : ''}
          </div>
          <div class="hint" style="margin-top:4px">连续×${esc(String(primary.streak || 0))}
            · 最长×${esc(String(primary.max_streak || 0))}
            · 换手${esc(roleZh || '—')}
            ${src ? ' · 源 ' + esc(src) : ''}
          </div>
        </div>
        <div>
          <div class="hint">龙头</div>
          <div class="mono" style="font-size:16px">${leader
            ? (esc(leader.code) + ' ' + esc(leader.name || '') + ' · ' + esc(String(leader.lbts || 0)) + '板'
              + ` <button type="button" class="btn theme-go-research" data-code="${esc(leader.code)}"
                  data-theme="${esc(primary.label || '')}" data-role="龙头" data-source="mainline"
                  data-structure-role="leader" data-lifecycle="${esc(life)}"
                  data-leader="${esc(leader.code || '')}"
                  data-universe="${esc((main && main.universe_tradeable || primary.structure && primary.structure.universe_tradeable || []).join(','))}"
                  data-core="${esc(((main && main.universe_tradeable) || (primary.structure && primary.structure.universe_tradeable) || []).slice(1).join(','))}"
                  data-fund-streak="${esc(String((primary.fund_pos_streak != null ? primary.fund_pos_streak : (persist.themes && persist.themes[0] && persist.themes[0].fund_pos_streak)) || ''))}"
                  data-fund-score="${esc(String(primary.fund_score != null ? primary.fund_score : ''))}"
                  data-continuation="${esc(String(primary.continuation_verdict || ''))}"
                  data-one-day="${esc(String(primary.one_day_tour ? '1' : ((persist.themes && persist.themes[0] && persist.themes[0].one_day_tour) ? '1' : '')))}"
                  title="多角色研究（策略剧本）">研</button>`)
            : '—'}</div>
          <div class="hint" style="margin-top:4px">亚军 ${runner && runner.label
            ? esc(runner.label) + '×' + esc(String(runner.max_streak || runner.streak || 0))
            : '—'}</div>
        </div>
        <div>
          <div class="hint">市场情绪</div>
          <div class="mono">涨停 ${esc(String(market.zt_count || 0))}
            ${market.ladder_n != null && market.ladder_n !== market.zt_count
              ? ('· 连板池 ' + esc(String(market.ladder_n))) : ''}
            · 最高 ${esc(String(market.max_lbts || 0))}板
            · 晋级≈${market.promote_proxy != null ? esc((Number(market.promote_proxy) * 100).toFixed(0) + '%') : '—'}</div>
        </div>
      </div>
      <div style="margin-top:10px">
        <button type="button" class="btn" id="theme-mainline-gantt">打开近一月甘特图</button>
        <button type="button" class="btn" id="theme-mainline-verify">写入主线验证</button>
        <span class="hint" id="theme-mainline-msg" style="margin-left:8px"></span>
      </div>
    `);
    const ganttBtn = $('theme-mainline-gantt');
    if (ganttBtn) {
      ganttBtn.addEventListener('click', () => {
        const openBtn = $('theme-persist-page-open');
        if (openBtn) openBtn.click();
        else window.open('/api/theme/persistence/page?n=30&top_n=10', '_blank');
      });
    }
    bindResearchButtons(box);
    const vBtn = $('theme-mainline-verify');
    if (vBtn) {
      vBtn.addEventListener('click', async () => {
        const msg = $('theme-mainline-msg');
        if (msg) msg.textContent = '写入中…';
        try {
          const res = await postLong('/api/theme/mainline/verify', {
            metric: 'promote',
          }, 20000);
          if (msg) {
            msg.textContent = res.ok
              ? ('已写入 ' + ((res.hypothesis && res.hypothesis.id) || '')
                + ' · 池 ' + ((res.mainline && res.mainline.universe) || []).length + ' 只')
              : ('失败：' + (res.error || 'unknown'));
          }
          loadVerifyPanel();
        } catch (e) {
          if (msg) msg.textContent = '失败：' + e.message;
        }
      });
    }
  }

  function fillMineCode(code) {
    const c = String(code || '').replace(/\D/g, '').slice(-6);
    if (!c || c.length !== 6) return;
    if ($('theme-mine-code')) $('theme-mine-code').value = c;
    const minePanel = $('theme-mine-code') && $('theme-mine-code').closest('.panel');
    if (minePanel && minePanel.scrollIntoView) {
      minePanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }

  function openResearch(code, ctx) {
    const c = String(code || '').replace(/\D/g, '').slice(-6);
    if (!c || c.length !== 6) return;
    const payload = Object.assign({
      symbol: c,
      theme_name: '',
      theme_id: '',
      role_zh: '',
      source: 'theme_radar',
    }, ctx || {});
    payload.symbol = c;
    if (window.VibeResearch && typeof window.VibeResearch.writeCtx === 'function') {
      window.VibeResearch.writeCtx(payload);
    } else {
      try {
        sessionStorage.setItem('vibe_research_ctx', JSON.stringify(payload));
      } catch (e) { /* ignore */ }
    }
    if (window.VibeNav && typeof window.VibeNav.show === 'function') {
      window.VibeNav.show('research');
    } else {
      const nav = document.querySelector('[data-view="research"]');
      if (nav) nav.click();
    }
  }

  function bindResearchButtons(root) {
    if (!root) return;
    root.querySelectorAll('.theme-go-research').forEach((btn) => {
      btn.addEventListener('click', (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        const coreRaw = btn.getAttribute('data-core') || '';
        const uniRaw = btn.getAttribute('data-universe') || '';
        openResearch(btn.getAttribute('data-code'), {
          theme_name: btn.getAttribute('data-theme') || '',
          theme_id: btn.getAttribute('data-theme-id') || '',
          role_zh: btn.getAttribute('data-role') || '',
          structure_role: btn.getAttribute('data-structure-role')
            || (btn.getAttribute('data-role') === '龙头' ? 'leader' : ''),
          lifecycle: btn.getAttribute('data-lifecycle') || '',
          leader_code: btn.getAttribute('data-leader') || btn.getAttribute('data-code') || '',
          core: coreRaw ? coreRaw.split(',').filter(Boolean) : [],
          universe_tradeable: uniRaw ? uniRaw.split(',').filter(Boolean) : [],
          fund_pos_streak: btn.getAttribute('data-fund-streak') || '',
          fund_score: btn.getAttribute('data-fund-score') || '',
          continuation_verdict: btn.getAttribute('data-continuation') || '',
          one_day_tour: btn.getAttribute('data-one-day') === '1',
          source: btn.getAttribute('data-source') || 'theme_radar',
        });
      });
    });
  }

  function bindStockChipClicks(root, source, defaultTheme) {
    if (!root) return;
    root.querySelectorAll('.theme-stock-chip[data-code], .theme-struct-chip[data-code]').forEach((btn) => {
      btn.addEventListener('click', (ev) => {
        const code = btn.getAttribute('data-code');
        if (ev.ctrlKey || ev.metaKey) {
          openResearch(code, {
            theme_name: btn.getAttribute('data-theme') || defaultTheme || '',
            source: source || 'theme_radar',
          });
          return;
        }
        if ($('theme-mine-code')) $('theme-mine-code').value = code;
        loadStockBase(code);
      });
    });
  }

  function priorityTag(p) {
    const k = String(p || 'P3');
    const cls = 'tag theme-v2-' + k.toLowerCase();
    return `<span class="${cls}">${esc(k)}</span>`;
  }

  function stageTagClass(stage) {
    if (stage === '主升') return 'theme-v2-stage-up';
    if (stage === '主跌' || stage === '恐慌') return 'theme-v2-stage-down';
    if (stage === '低位试错' || stage === '切换') return 'theme-v2-stage-try';
    return 'theme-v2-stage-mid';
  }

  function renderStockBtn(row) {
    const code = esc(row.code || '');
    const theme = esc(row.theme || row.best_concept || '');
    const role = esc(row.role_zh || row.turnover_role_zh || row.identity || '');
    return `<span class="theme-v2-stock-wrap">`
      + `<button type="button" class="theme-v2-stock mono" data-code="${code}" title="填入挖题材">${code}</button>`
      + `<button type="button" class="btn theme-go-research" data-code="${code}" data-theme="${theme}"`
      + ` data-role="${role}" data-source="pipeline_v2" title="多角色研究">研</button>`
      + `</span>`;
  }

  function themeCell(row) {
    const t = row.theme || row.best_concept || '';
    return t ? esc(t) : '<span class="hint">—</span>';
  }

  function flagBits(row, kind) {
    const bits = [];
    if (kind === 'yijiner') {
      if (row.is_mainline) bits.push('<span class="tag">主线</span>');
      if (row.is_isolated) bits.push('<span class="tag">孤立</span>');
      if (row.mv_missing) bits.push('<span class="tag">缺市值</span>');
      if (row.is_new_theme) bits.push('<span class="tag">新题材</span>');
      if (row.is_old_theme) bits.push('<span class="tag">旧题材</span>');
    } else {
      if (row.is_max_height) bits.push('<span class="tag theme-v2-p0">最高标</span>');
      if (row.is_theme_earliest_lb2) bits.push('<span class="tag theme-v2-p0">龙1</span>');
      if (row.is_follower) bits.push('<span class="tag theme-v2-p2">跟风</span>');
      const mv = Number(row.float_mv_yi);
      if (!(mv > 0)) bits.push('<span class="tag">缺市值</span>');
    }
    return bits.length ? bits.join(' ') : '<span class="hint">—</span>';
  }

  function renderCandTable(rows, kind, { compact } = {}) {
    if (!rows || !rows.length) {
      return '<p class="hint">今日无过门可打（空仓日或质量门未过）</p>';
    }
    const tableId = 'theme-v2-' + kind + (compact ? '-watch' : '-top');
    const sorted = sortedCopy(rows, tableId);
    const list = compact ? sorted.slice(0, 8) : sorted;
    let html = '<div class="table-wrap"><table class="theme-v2-table" id="'
      + esc(tableId) + '"><thead><tr>';
    html += '<th>#</th>'
      + sortHeaderCell(tableId, '代码', 'code', 'str')
      + sortHeaderCell(tableId, '名称', 'name', 'str')
      + sortHeaderCell(tableId, '题材', 'theme', 'str');
    if (kind === 'yijiner') {
      html += sortHeaderCell(tableId, '分', 'score', 'num')
        + sortHeaderCell(tableId, '仓', 'suggest_cheng', 'num')
        + '<th>标记</th>';
    } else {
      html += sortHeaderCell(tableId, '档', 'priority', 'priority')
        + sortHeaderCell(tableId, '仓', 'suggest_cheng', 'num')
        + '<th>身份</th>';
    }
    html += '</tr></thead><tbody>';
    list.forEach((r) => {
      html += '<tr>';
      html += '<td class="mono">' + esc(String(r.pick_rank != null ? r.pick_rank : (compact ? '·' : '—'))) + '</td>';
      html += '<td>' + renderStockBtn(r) + '</td>';
      html += '<td>' + esc(r.name || '') + '</td>';
      html += '<td class="hint">' + themeCell(r) + '</td>';
      if (kind === 'yijiner') {
        html += '<td class="mono">' + esc(String(r.score != null ? r.score : '—')) + '</td>';
        html += '<td class="mono">' + esc(String(r.suggest_cheng != null ? r.suggest_cheng : '—')) + '</td>';
        html += '<td>' + flagBits(r, kind) + '</td>';
      } else {
        html += '<td>' + priorityTag(r.priority) + '</td>';
        html += '<td class="mono">' + esc(String(r.suggest_cheng != null ? r.suggest_cheng : '—')) + '</td>';
        html += '<td>' + flagBits(r, kind) + '</td>';
      }
      html += '</tr>';
    });
    html += '</tbody></table></div>';
    return html;
  }

  function bindPipelineStockClicks(root) {
    if (!root) return;
    root.querySelectorAll('.theme-v2-stock').forEach((btn) => {
      btn.addEventListener('click', () => fillMineCode(btn.getAttribute('data-code')));
    });
    bindResearchButtons(root);
    ['theme-v2-yijiner-top', 'theme-v2-yijiner-watch',
      'theme-v2-erjinsan-top', 'theme-v2-erjinsan-watch',
      'theme-v2-concept-role'].forEach((tid) => {
      const t = root.querySelector('#' + tid) || document.getElementById(tid);
      if (!t) return;
      bindTableSort(t, tid, () => renderPipelineV2(pipelineV2Data));
    });
  }

  function overlapTierClass(tier) {
    if (tier === '高重合') return 'theme-v2-overlap-hi';
    if (tier === '中重合') return 'theme-v2-overlap-mid';
    if (tier === '低重合') return 'theme-v2-overlap-lo';
    return 'theme-v2-overlap-iso';
  }

  function conceptLevelClass(level) {
    if (level === '细概念') return 'theme-v2-concept-fine';
    if (level === '中概念') return 'theme-v2-concept-mid';
    if (level === '宽概念') return 'theme-v2-concept-wide';
    if (level === '行业') return 'theme-v2-concept-hy';
    return '';
  }

  function renderOwnedConcepts(r) {
    const list = r.tdx_concepts || [];
    if (list.length) {
      return list.map((c) => (
        '<span class="tag ' + conceptLevelClass(c.level) + '" title="'
        + esc((c.level || '') + ' · 成员' + (c.member_count != null ? c.member_count : '—')) + '">'
        + esc(c.name)
        + (c.level ? (' · ' + esc(c.level)) : '')
        + '</span>'
      )).join(' ');
    }
    const names = r.tdx_concept_names || [];
    if (!names.length) return '<span class="hint">—</span>';
    return names.map((n) => '<span class="tag">' + esc(n) + '</span>').join(' ');
  }

  function roleTagClass(role) {
    if (role === '龙头') return 'theme-v2-role-leader';
    if (role === '中军') return 'theme-v2-role-core';
    return 'theme-v2-role-other';
  }

  function renderConceptRoleTable(ov) {
    const rows = ov.concept_role_rows || [];
    const cnt = ov.concept_role_counts || {};
    const summaryBits = ['细:龙头', '细:中军', '细:其他', '中:龙头', '中:中军', '中:其他']
      .filter((k) => cnt[k])
      .map((k) => k + ' ' + cnt[k])
      .join(' · ') || '无';
    const tableId = 'theme-v2-concept-role';
    const sorted = sortedCopy(rows, tableId);
    let body = '';
    if (!sorted.length) {
      body = '<p class="hint">暂无细分/中级概念角色表</p>';
    } else {
      body = '<div class="table-wrap"><table class="theme-v2-table" id="' + tableId + '">'
        + '<thead><tr>'
        + sortHeaderCell(tableId, '序号', 'seq', 'num')
        + sortHeaderCell(tableId, '细分概念', 'fine_concept', 'str')
        + sortHeaderCell(tableId, '股票代码', 'code', 'str')
        + sortHeaderCell(tableId, '股票名称', 'name', 'str')
        + sortHeaderCell(tableId, '中级概念角色', 'mid_role', 'str')
        + sortHeaderCell(tableId, '细分概念角色', 'fine_role', 'str')
        + '</tr></thead><tbody>';
      sorted.forEach((r, i) => {
        const seq = r.seq != null ? r.seq : (i + 1);
        body += '<tr>'
          + '<td class="mono">' + esc(String(seq)) + '</td>'
          + '<td class="name-cell">' + esc(r.fine_concept || '—')
          + (r.fine_level ? (' <span class="tag ' + conceptLevelClass(r.fine_level) + '">'
            + esc(r.fine_level) + '</span>') : '')
          + '</td>'
          + '<td>' + renderStockBtn(r) + '</td>'
          + '<td>' + esc(r.name || '') + '</td>'
          + '<td><span class="tag ' + roleTagClass(r.mid_role) + '" title="'
          + esc((r.mid_concept || (r.mid_concepts || []).join('、') || '无中级概念')) + '">'
          + esc(r.mid_role || '其他') + '</span>'
          + (r.mid_concept ? (' <span class="hint">' + esc(r.mid_concept) + '</span>') : '')
          + '</td>'
          + '<td><span class="tag ' + roleTagClass(r.fine_role) + '">'
          + esc(r.fine_role || '其他') + '</span></td>'
          + '</tr>';
      });
      body += '</tbody></table></div>';
    }
    return '<details class="theme-v2-stock-rank" id="theme-v2-concept-role-wrap">'
      + '<summary class="hint">细分/中级概念 · 龙头中军分档 · ' + esc(summaryBits)
      + ' · 点击展开/折叠 · 点表头排序</summary>'
      + '<p class="hint" style="margin:8px 0">列：序号 / 细分概念 / 代码 / 名称 / 中级概念内角色 / 细分概念内角色'
      + '（池内按板高·评分定龙头/中军/其他）</p>'
      + body
      + '</details>';
  }

  function renderStockOverlapRank(ov) {
    return renderConceptRoleTable(ov);
  }

  function renderThemeOverlap(overlap) {
    const ov = overlap || {};
    const tags = ov.tags || [];
    const themes = ov.themes || [];
    if (!themes.length) {
      return '<div class="theme-v2-overlap"><p class="hint">暂无题材重合统计（流水线池为空）</p></div>';
    }
    let tagHtml = tags.length
      ? tags.map((t) => (
        '<span class="tag theme-v2-overlap-tag ' + conceptLevelClass(t.concept_level) + '" data-theme="' + esc(t.theme) + '" title="点击定位表格">'
        + esc(t.theme)
        + (t.concept_level ? (' · ' + esc(t.concept_level)) : '')
        + ' · ' + esc(String(t.stock_n)) + '只'
        + (t.max_lbts ? (' · ' + esc(String(t.max_lbts)) + '板') : '')
        + '</span>'
      )).join(' ')
      : '<span class="hint">无≥2只重合概念</span>';
    const note = ov.note || (ov.tdx_attached
      ? '通达信中级概念重合'
      : '中级概念重合');
    let html = '<div class="theme-v2-overlap">'
      + '<h4 class="theme-subhead">重合题材统计 · 仅中级概念'
      + '<span class="hint">池内 ' + esc(String(ov.stock_n || 0)) + ' 只 · 中概念 '
      + esc(String(ov.theme_n || 0)) + ' · 重合 ' + esc(String(ov.overlap_n || 0))
      + (ov.tdx_concept_code_n != null ? (' · TDX覆盖 ' + esc(String(ov.tdx_concept_code_n))) : '')
      + ' · ' + esc(note) + '</span></h4>'
      + '<div class="theme-v2-overlap-tags">' + tagHtml + '</div>'
      + '<div class="table-wrap"><table class="theme-v2-table" id="theme-v2-overlap-table">'
      + '<thead><tr>'
      + '<th>#</th><th>中级概念</th><th>层级</th><th>成分</th><th>重合</th><th>最高板</th><th>涨停个股</th>'
      + '</tr></thead><tbody>';
    themes.forEach((t, i) => {
      const stocks = (t.stocks || []).map((s) => {
        const bits = [];
        if (s.priority) bits.push(s.priority);
        if (s.score != null) bits.push('分' + s.score);
        if (s.lbts) bits.push(s.lbts + '板');
        (s.pools || []).forEach((p) => bits.push(p));
        const code = String(s.code || '');
        return '<span class="theme-v2-overlap-stock" data-code="' + esc(code) + '" title="点击高亮同代码跨概念">'
          + renderStockBtn(s)
          + ' ' + esc(s.name || '')
          + (bits.length ? (' <span class="hint">' + esc(bits.join(' · ')) + '</span>') : '')
          + '</span>';
      }).join(' ');
      html += '<tr data-theme="' + esc(t.theme) + '">'
        + '<td class="mono">' + esc(String(i + 1)) + '</td>'
        + '<td class="name-cell">' + esc(t.theme) + '</td>'
        + '<td><span class="tag ' + conceptLevelClass(t.concept_level) + '">'
        + esc(t.concept_level || '—') + '</span></td>'
        + '<td class="mono">' + esc(t.member_count ? String(t.member_count) : '—') + '</td>'
        + '<td class="mono">' + esc(String(t.stock_n || 0)) + '</td>'
        + '<td class="mono">' + esc(String(t.max_lbts || '—')) + '</td>'
        + '<td class="theme-v2-overlap-stocks">' + (stocks || '<span class="hint">—</span>') + '</td>'
        + '</tr>';
    });
    html += '</tbody></table></div>'
      + renderStockOverlapRank(ov)
      + '</div>';
    return html;
  }

  let _overlapHighlightCode = '';
  function bindOverlapStockCrossHighlight(root) {
    if (!root) return;
    const scope = root.querySelector('.theme-v2-overlap') || root;
    function clear() {
      scope.querySelectorAll('.theme-v2-overlap-stock.is-linked').forEach((el) => {
        el.classList.remove('is-linked');
        el.style.removeProperty('--link-color');
        el.style.removeProperty('background');
        el.style.removeProperty('box-shadow');
      });
      scope.querySelectorAll('tr.stock-link-hit').forEach((tr) => {
        tr.classList.remove('stock-link-hit');
        tr.style.removeProperty('--link-color');
      });
      scope.querySelectorAll('.theme-v2-stock.is-linked').forEach((el) => {
        el.classList.remove('is-linked');
        el.style.removeProperty('background');
        el.style.removeProperty('color');
      });
    }
    function paint(code) {
      if (!code) return;
      const color = colorForThemeName('code:' + code);
      const hits = scope.querySelectorAll(
        '.theme-v2-overlap-stock[data-code="' + code + '"]'
      );
      hits.forEach((el) => {
        el.classList.add('is-linked');
        el.style.setProperty('--link-color', color);
        el.style.background = color;
        el.style.boxShadow = '0 0 0 1px ' + color;
        const tr = el.closest('tr');
        if (tr) {
          tr.classList.add('stock-link-hit');
          tr.style.setProperty('--link-color', color);
        }
      });
      // 角色表同行高亮
      scope.querySelectorAll('#theme-v2-concept-role tr').forEach((tr) => {
        const btn = tr.querySelector('.theme-v2-stock[data-code="' + code + '"]');
        if (!btn) return;
        tr.classList.add('stock-link-hit');
        tr.style.setProperty('--link-color', color);
        btn.classList.add('is-linked');
        btn.style.background = color;
        btn.style.color = '#fff';
      });
    }
    scope.querySelectorAll('.theme-v2-overlap-stock[data-code]').forEach((el) => {
      el.addEventListener('click', (ev) => {
        const code = el.getAttribute('data-code') || '';
        if (!code) return;
        // 不拦代码按钮的填入挖题材；仅额外做跨概念同色
        if (_overlapHighlightCode === code) {
          _overlapHighlightCode = '';
          clear();
          return;
        }
        _overlapHighlightCode = code;
        clear();
        paint(code);
      });
    });
    // 恢复上次选中（排序重绘后）
    if (_overlapHighlightCode) paint(_overlapHighlightCode);
  }

  function renderPipelineV2(data) {
    const box = $('theme-pipeline-v2');
    if (!box) return;
    if (!data || data.ok === false) {
      setHTML(box, '<p class="hint">'
        + esc((data && (data.error || data.hint)) || '流水线 V2 暂不可用（需天梯 CSV）')
        + '</p>');
      return;
    }
    const lab = data.labels || data.combat_card || {};
    const dragon = lab.dragon_id || (data.combat_card && data.combat_card.dragon) || {};
    const yj = data.yijiner || {};
    const ej = data.erjinsan || {};
    const mode = lab.trade_mode || '';
    const stage = lab.emotion_stage || '';
    const effect = lab.effect || '';
    const flat = mode === '空仓' || stage === '主跌' || effect === '恐慌';
    const climate = (data.day_climate && data.day_climate.day_climate_gate) || lab.day_climate_gate || '';
    const explain = lab.label_explain || (data.day_climate && data.day_climate.reason) || '';
    const dragonTxt = (dragon.code
      ? (String(dragon.code) + ' ' + (dragon.name || '') + ' · ' + (dragon.lbts || 0) + '板'
        + (dragon.unique === false ? ' · 并列' : '')
        + (dragon.theme ? (' · ' + dragon.theme) : ''))
      : '—');
    const tiered = ej.all_tiered || [];
    const tierCnt = {};
    tiered.forEach((x) => {
      const p = x.priority || 'P3';
      tierCnt[p] = (tierCnt[p] || 0) + 1;
    });
    const tierHint = ['P0', 'P1', 'P2', 'P3']
      .filter((k) => tierCnt[k])
      .map((k) => k + '=' + tierCnt[k])
      .join(' · ') || '—';

    const asof = data.trade_date || lab.date || (radarData && radarData.trade_date) || '—';
    const radarAsof = (radarData && radarData.trade_date) || '';
    const alignHint = (radarAsof && asof && String(radarAsof).slice(0, 10) !== String(asof).slice(0, 10))
      ? (' · <span class="stale">与热度榜基准日不一致</span>')
      : ' · 已对齐题材雷达基准日';
    let html = `
      <div class="theme-v2-meta hint">
        基准日 <b class="mono">${esc(asof)}</b>
        · 涨停 ${esc(String(lab.zt_count != null ? lab.zt_count : '—'))}
        · 最高板 ${esc(String(lab.max_lbts != null ? lab.max_lbts : '—'))}
        ${climate ? (' · 日气候 <b>' + esc(climate) + '</b>') : ''}
        ${flat ? ' · <span class="tag theme-v2-stage-down">空仓/防守日</span>' : ''}
        ${alignHint}
      </div>
      <div class="theme-v2-labels">
        <div class="theme-v2-lab">
          <div class="hint">情绪周期</div>
          <div class="val"><span class="tag ${stageTagClass(stage)}">${esc(stage || '—')}</span></div>
        </div>
        <div class="theme-v2-lab">
          <div class="hint">交易模式</div>
          <div class="val"><span class="tag ${stageTagClass(mode)}">${esc(mode || '—')}</span></div>
        </div>
        <div class="theme-v2-lab">
          <div class="hint">市场效应</div>
          <div class="val"><span class="tag ${stageTagClass(effect === '恐慌' ? '主跌' : effect)}">${esc(effect || '—')}</span></div>
        </div>
        <div class="theme-v2-lab">
          <div class="hint">仓位上限 / 最高标</div>
          <div class="val mono">${esc(String(lab.position_cap_cheng != null ? lab.position_cap_cheng : '—'))} 成</div>
          <div class="hint" style="margin-top:4px">${esc(dragonTxt)}</div>
        </div>
      </div>
      ${explain ? ('<p class="hint theme-v2-explain">' + esc(explain) + '</p>') : ''}
      <div class="theme-v2-cols">
        <div>
          <h4 class="theme-subhead">一进二 · 可打 Top≤3
            <span class="hint">假设日首板池 ${esc(String(yj.universe_n || 0))} · 过门 ${esc(String(yj.kept_n || 0))}
              · 次日验证口径：二进三</span>
          </h4>
          ${renderCandTable(yj.top || [], 'yijiner')}
          ${(yj.watch || []).length ? (
            '<details class="theme-v2-watch" style="margin-top:8px">'
            + '<summary class="hint">观察池 ' + esc(String((yj.watch || []).length)) + ' 只</summary>'
            + renderCandTable(yj.watch || [], 'yijiner', { compact: true })
            + '</details>'
          ) : ''}
        </div>
        <div>
          <h4 class="theme-subhead">二进三 · 身份分档
            <span class="hint">假设日真二板 ${esc(String(ej.universe_n || 0))} · ${esc(tierHint)}
              · 次日验证口径：三进四（默认不追）</span>
          </h4>
          ${renderCandTable(ej.top || [], 'erjinsan')}
          ${(ej.watch || []).length ? (
            '<details class="theme-v2-watch" style="margin-top:8px">'
            + '<summary class="hint">观察池 ' + esc(String((ej.watch || []).length)) + ' 只</summary>'
            + renderCandTable(ej.watch || [], 'erjinsan', { compact: true })
            + '</details>'
          ) : ''}
        </div>
      </div>
      ${renderThemeOverlap(data.theme_overlap)}
      <p class="hint theme-v2-exec" style="margin-top:12px">
        执行纪律：弱开/砸开开盘卖 · 未晋级不隔夜 · 澄清/梯队崩/均线死叉逻辑出 · 禁默认真三进四 · 缺市值仅作观察
      </p>
    `;
    setHTML(box, html);
    bindPipelineStockClicks(box);
    bindOverlapStockCrossHighlight(box);
    box.querySelectorAll('.theme-v2-overlap-tag').forEach((tag) => {
      tag.addEventListener('click', () => {
        const name = tag.getAttribute('data-theme');
        const rows = box.querySelectorAll('#theme-v2-overlap-table tr[data-theme]');
        let hit = null;
        rows.forEach((r) => {
          if (r.getAttribute('data-theme') === name) hit = r;
        });
        if (!hit) return;
        rows.forEach((x) => x.classList.remove('row-active'));
        hit.classList.add('row-active');
        hit.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      });
    });
  }

  function renderPersistence(data, { autoSelect } = { autoSelect: true }) {
    const sum = $('theme-persist-summary');
    const tbl = $('theme-persist-table');
    if (!sum || !tbl) return;
    if (!data || !data.ok) {
      setHTML(sum, '持续度暂不可用'
        + (data && data.error ? ('：' + esc(data.error)) : '')
        + (data && data.degraded_reason ? (' · ' + esc(data.degraded_reason)) : ''));
      setHTML(tbl, '');
      return;
    }
    const st = data.strongest || {};
    const al = data.active_leader || {};
    const fund = data.fund || {};
    const fundTag = fund.fund_stale
      ? (' · <span class="tag">资金过期 ' + esc(fund.fund_date || '') + '</span>')
      : (fund.fund_date
        ? (' · 资金 ' + esc(fund.fund_date) + (fund.fund_fresh ? '' : '≈'))
        : ' · <span class="tag">无资金快照</span>');
    setHTML(sum,
      `基准日 <b class="mono">${esc(data.trade_date || '—')}</b>`
      + ` · 窗口 ${esc(String(data.n || 0))} 日 · 每日 Top${esc(String(data.top_n || 10))}`
      + (data.degraded ? ' · <span class="tag">降级</span>' : '')
      + fundTag
      + (st.label
        ? ` · 窗口最长 <b>${esc(st.label)}</b>×${esc(String(st.max_streak || 0))}`
        : '')
      + (al.label
        ? ` · 当前连续 <b>${esc(al.label)}</b>×${esc(String(al.streak || 0))}`
        : ''));
    const rows = data.themes || [];
    if (!rows.length) {
      setHTML(tbl, '<tr><td class="hint">无题材</td></tr>');
      return;
    }
    const selName = (selectedPersist && selectedPersist.label)
      || (autoSelect && st.label)
      || '';
    // 若 persistence 自带交接，雷达未带时补渲
    if (data.rotation_stage && data.rotation_stage.ok
        && !(radarData && radarData.rotation && radarData.rotation.rotation_stage)) {
      renderRotationStage(data.rotation_stage);
    }
    const sorted = sortedCopy(rows, 'theme-persist').slice(0, 30);
    let html = '<thead><tr>'
      + sortHeaderCell('theme-persist', '题材', 'label', 'str')
      + sortHeaderCell('theme-persist', '生命周期', 'lifecycle', 'lifecycle')
      + sortHeaderCell('theme-persist', '裁决', 'continuation_verdict', 'verdict')
      + '<th>龙头</th>'
      + sortHeaderCell('theme-persist', '连续', 'streak', 'num')
      + sortHeaderCell('theme-persist', '最长', 'max_streak', 'num')
      + sortHeaderCell('theme-persist', '上榜天', 'days_in_top', 'num')
      + '<th>换手角色</th>'
      + sortHeaderCell('theme-persist', '均换手%', 'mean_turnover', 'num')
      + sortHeaderCell('theme-persist', '净流入', 'net_inflow', 'num')
      + sortHeaderCell('theme-persist', '今排名', 'rank', 'num')
      + sortHeaderCell('theme-persist', '标签', 'tag', 'rotation')
      + '</tr></thead><tbody>';
    sorted.forEach((t) => {
      const sel = selName && t.label === selName ? ' class="is-selected"' : '';
      const turnRaw = (t.mean_turnover != null && Number(t.mean_turnover) > 0)
        ? Number(t.mean_turnover)
        : ((t.avg_turnover != null && Number(t.avg_turnover) > 0) ? Number(t.avg_turnover) : null);
      const turn = turnRaw != null ? turnRaw.toFixed(2) : '—';
      const roleZh = (t.turnover_role_zh && t.turnover_role_zh !== '未知')
        ? t.turnover_role_zh : '—';
      const netCls = (t.net_inflow || 0) >= 0 ? 'up' : 'down';
      const ld = (t.structure && t.structure.leader) || null;
      const cv = visibleTag(t.continuation_verdict);
      const rot = visibleTag(t.tag);
      const cvTip = t.continuation_reason
        ? String(t.continuation_reason).replace(/"/g, '&quot;')
        : '';
      const hasFund = t.fund_hit && t.net_inflow != null;
      const ldTxt = ld
        ? (esc(ld.name || '') + (ld.name ? ' ' : '') + '<span class="mono">' + esc(ld.code || '') + '</span>')
        : '—';
      html += `<tr data-persist="${esc(t.label)}"${sel} style="cursor:pointer">
        <td>${esc(t.label)}${t.active ? '' : ' <span class="hint">离榜</span>'}
          ${t.wide_concept ? ' <span class="tag">宽</span>' : ''}
          ${t.one_day_tour || (Number(t.fund_pos_streak) === 1 && (t.net_inflow || 0) > 0)
            ? ' <span class="tag" title="资金一日游，默认不进可交易主链">一日游</span>' : ''}</td>
        <td><span class="tag ${lifecycleTagClass(t.lifecycle || '')}">${esc(lifecycleZh(t.lifecycle, t.lifecycle_zh))}</span></td>
        <td title="${cvTip}">${cv
          ? `<span class="tag ${continuationTagClass(cv)}">${esc(cv)}</span>`
          : '<span class="hint">—</span>'}</td>
        <td>${ldTxt}</td>
        <td class="mono">${esc(String(t.streak || 0))}</td>
        <td class="mono">${esc(String(t.max_streak || 0))}</td>
        <td class="mono">${esc(String(t.days_in_top || 0))}</td>
        <td>${esc(roleZh)}</td>
        <td class="mono">${esc(turn)}</td>
        <td class="mono ${netCls}">${hasFund ? fmtYi(t.net_inflow) : '—'}</td>
        <td class="mono">${esc(t.rank != null ? String(t.rank) : '—')}</td>
        <td>${rot
          ? `<span class="tag ${rotationTagClass(rot)}">${esc(rot)}</span>`
          : '<span class="hint">—</span>'}</td>
      </tr>`;
    });
    html += '</tbody>';
    setHTML(tbl, html);
    bindTableSort(tbl, 'theme-persist', () => {
      renderPersistence(persistData, { autoSelect: false });
    });
    tbl.querySelectorAll('[data-persist]').forEach((tr) => {
      tr.addEventListener('click', () => {
        const name = tr.getAttribute('data-persist');
        const hit = (persistData.themes || []).find((x) => x.label === name);
        if (hit) selectPersist(hit);
      });
    });
    if (autoSelect && st.label) {
      const hit = rows.find((x) => x.label === st.label) || st;
      selectPersist(hit, { refreshTable: false });
    }
  }

  function selectPersist(t, { refreshTable } = { refreshTable: true }) {
    selectedPersist = t;
    if (refreshTable) renderPersistence(persistData, { autoSelect: false });
    else {
      const tbl = $('theme-persist-table');
      if (tbl) {
        tbl.querySelectorAll('[data-persist]').forEach((tr) => {
          if (tr.getAttribute('data-persist') === (t && t.label)) tr.classList.add('is-selected');
          else tr.classList.remove('is-selected');
        });
      }
    }
    const box = $('theme-persist-detail');
    if (!box || !t) return;
    const dates = (persistData && persistData.dates) || [];
    const present = t.present_hist || [];
    const ranks = t.rank_hist || [];
    let traj = '';
    dates.forEach((d, i) => {
      const on = present[i];
      const rk = ranks[i];
      traj += `<span class="tag" style="margin:2px;opacity:${on ? 1 : 0.35}">${esc(String(d).slice(5))} ${
        on ? ('#' + esc(String(rk || '—'))) : '—'
      }</span>`;
    });
    const struct = t.structure || {};
    const ld = struct.leader || null;
    const nameByCode = {};
    [ld].concat(struct.core || [], struct.followers || []).forEach((r) => {
      if (r && r.code) nameByCode[String(r.code)] = r.name || '';
    });
    const rotTag = visibleTag(t.tag);
    const contV = visibleTag(t.continuation_verdict);
    const contTag = contV
      ? `<span class="tag ${continuationTagClass(contV)}" title="${esc(t.continuation_reason || '')}">${esc(contV)}${
          t.continuation_score != null ? ' ' + esc(String(t.continuation_score)) : ''
        }</span>`
      : '';
    const coreHtml = (struct.core || []).length
      ? (struct.core || []).map((c) => stockChipHtml(c, t.label)).join('')
      : '<span class="hint">—</span>';
    const uniHtml = (struct.universe_tradeable || []).length
      ? (struct.universe_tradeable || []).map((code) => stockChipHtml({
          code,
          name: nameByCode[String(code)] || '',
          lbts: (ld && String(ld.code) === String(code)) ? ld.lbts
            : ((struct.core || []).find((x) => String(x.code) === String(code)) || {}).lbts,
        }, t.label)).join('')
      : '<span class="hint">—</span>';
    setHTML(box, `
      <div class="theme-detail-head" style="flex-wrap:wrap">
        <h3>${esc(t.label)}</h3>
        <span class="tag ${lifecycleTagClass(t.lifecycle || '')}">${esc(lifecycleZh(t.lifecycle, t.lifecycle_zh))}</span>
        ${rotTag ? `<span class="tag ${rotationTagClass(rotTag)}">${esc(rotTag)}</span>` : ''}
        ${contTag}
        <span class="tag">连续 ${esc(String(t.streak || 0))}</span>
        <span class="tag">最长 ${esc(String(t.max_streak || 0))}</span>
        ${t.wide_concept ? '<span class="tag">宽概念降级</span>' : ''}
      </div>
      ${t.continuation_reason
        ? `<p class="hint">延续裁决：${esc(t.continuation_reason)}</p>` : ''}
      <p class="hint">近窗上榜 ${esc(String(t.days_in_top || 0))} / ${esc(String(dates.length || 0))} 日
        · 今日排名 ${esc(t.rank != null ? String(t.rank) : '离榜')}
        · 涨停 ${esc(String(t.zt_count || 0))}
        · 换手角色 ${esc(t.turnover_role_zh || '—')}
        · 窗均换手 ${esc(t.mean_turnover != null ? Number(t.mean_turnover).toFixed(2) + '%' : '—')}
        · 今日换手 ${esc(t.avg_turnover != null ? Number(t.avg_turnover).toFixed(2) + '%' : '—')}
        ${t.hsl_board_n ? (' · 换手板 ' + esc(String(t.hsl_board_n))) : ''}</p>
      <div style="margin-top:8px"><div class="hint" style="margin-bottom:4px">龙头</div>
        ${ld ? stockChipHtml(ld, t.label) : '<span class="hint">—</span>'}</div>
      <div style="margin-top:8px"><div class="hint" style="margin-bottom:4px">中军</div>${coreHtml}</div>
      <div style="margin-top:8px"><div class="hint" style="margin-bottom:4px">可交易池</div>${uniHtml}</div>
      <p class="hint" style="margin-top:10px">资金确认
        · 净流入 <span class="${(t.net_inflow || 0) >= 0 ? 'up' : 'down'}">${t.fund_hit ? fmtYi(t.net_inflow) : '—'}</span>
        · 超大单 ${t.fund_hit ? fmtYi(t.super_inflow) : '—'}
        · 大单 ${t.fund_hit ? fmtYi(t.big_inflow) : '—'}
        · 超大+大 <span class="${(t.large_force_inflow || 0) >= 0 ? 'up' : 'down'}">${t.fund_hit ? fmtYi(t.large_force_inflow) : '—'}</span>
      </p>
      <div style="margin-top:8px">${traj || '<span class="hint">无轨迹</span>'}</div>
    `);
    bindStockChipClicks(box, 'persist_detail', t.label || '');
  }

  function matchPathTheme(themeName) {
    const themes = (pathVoteData && pathVoteData.themes) || [];
    if (!themeName) return null;
    const key = String(themeName).replace(/概念$/, '');
    return themes.find((t) => {
      const lab = String(t.theme || '');
      return lab === themeName || lab === key
        || lab.includes(key) || key.includes(lab);
    }) || null;
  }

  function renderPathVote(data, { autoSelect } = { autoSelect: true }) {
    const sum = $('theme-path-vote-summary');
    const tbl = $('theme-path-vote-table');
    if (!sum || !tbl) return;
    if (!data || data.disabled) {
      setHTML(sum, '路径共振已关闭（VIBE_THEME_PATH_SIM=0）');
      setHTML(tbl, '');
      return;
    }
    if (!data.ok) {
      setHTML(sum, '路径共振暂不可用');
      setHTML(tbl, '');
      return;
    }
    const st = data.strongest || {};
    setHTML(sum,
      `归属 ${esc(String(data.n_assigned || 0))}/${esc(String(data.zt_count || 0))}`
      + ` · 题材路径 ${esc(String(data.theme_paths_ready || 0))}/${esc(String(data.universe_size || 0))}`
      + ` · 模式 ${esc(String(data.mode || '评分'))} · 窗口 ${esc(String(data.window || 10))} 日`
      + (data.degraded ? ` · <span class="tag">降级 ${esc(data.degraded_reason || '')}</span>` : '')
      + (st.theme ? ` · 最强 <b>${esc(st.theme)}</b> 票 ${esc(String(st.votes || 0))}` : '')
      + ' · <span class="hint">未并入五维（门禁未过）</span>');

    const rows = data.themes || [];
    if (!rows.length) {
      setHTML(tbl, '<tr><td class="hint">无有效归属</td></tr>');
      return;
    }
    const selName = (selectedPathTheme && selectedPathTheme.theme)
      || (autoSelect && st.theme)
      || '';
    const sorted = sortedCopy(rows, 'theme-path').slice(0, 20);
    let html = '<thead><tr>'
      + sortHeaderCell('theme-path', '题材', 'theme', 'str')
      + sortHeaderCell('theme-path', '票数', 'votes', 'num')
      + sortHeaderCell('theme-path', '只数', 'n_stocks', 'num')
      + sortHeaderCell('theme-path', '均sim', 'avg_sim', 'num')
      + '</tr></thead><tbody>';
    sorted.forEach((t) => {
      const sel = selName && t.theme === selName ? ' class="is-selected"' : '';
      const votes = t.votes != null ? Number(t.votes).toFixed(2) : '—';
      html += `<tr data-path-theme="${esc(t.theme)}"${sel} style="cursor:pointer">
        <td>${esc(t.theme)}</td>
        <td class="mono">${esc(votes)}</td>
        <td class="mono">${esc(String(t.n_stocks || 0))}</td>
        <td class="mono">${esc(t.avg_sim != null ? Number(t.avg_sim).toFixed(3) : '—')}</td>
      </tr>`;
    });
    html += '</tbody>';
    setHTML(tbl, html);
    bindTableSort(tbl, 'theme-path', () => {
      renderPathVote(pathVoteData, { autoSelect: false });
    });
    tbl.querySelectorAll('[data-path-theme]').forEach((tr) => {
      tr.addEventListener('click', () => {
        const name = tr.getAttribute('data-path-theme');
        const hit = (pathVoteData.themes || []).find((x) => x.theme === name);
        if (hit) selectPathTheme(hit);
      });
    });
    if (autoSelect && st.theme) {
      const hit = rows.find((x) => x.theme === st.theme) || st;
      selectPathTheme(hit, { refreshTable: false });
    }
  }

  function selectPathTheme(t, { refreshTable } = { refreshTable: true }) {
    selectedPathTheme = t;
    if (refreshTable) renderPathVote(pathVoteData, { autoSelect: false });
    else {
      const tbl = $('theme-path-vote-table');
      if (tbl) {
        tbl.querySelectorAll('[data-path-theme]').forEach((tr) => {
          if (tr.getAttribute('data-path-theme') === (t && t.theme)) tr.classList.add('is-selected');
          else tr.classList.remove('is-selected');
        });
      }
    }
    const box = $('theme-path-vote-detail');
    if (!box || !t) return;
    const stocks = t.stocks || [];
    setHTML(box, `
      <div class="theme-detail-head">
        <h3>${esc(t.theme)}</h3>
        <span class="tag">票 ${esc(String(t.votes != null ? Number(t.votes).toFixed(2) : '—'))}</span>
        <span class="tag">${esc(String(t.n_stocks || 0))} 只</span>
        <span class="tag">均sim ${esc(t.avg_sim != null ? Number(t.avg_sim).toFixed(3) : '—')}</span>
      </div>
      <p class="hint">路径相似归属涨停股（单击挖题材 · Ctrl+单击研究）</p>
      <div style="margin:8px 0">
        <button type="button" class="btn" id="theme-path-verify-write">写入明日验证（路径归属）</button>
        <span class="hint" id="theme-path-verify-msg" style="margin-left:8px"></span>
      </div>
      <div class="theme-detail-chips">
        ${stocks.slice(0, 16).map((s) =>
          `<button type="button" class="theme-stock-chip" data-code="${esc(s.code)}" data-theme="${esc(t.theme || '')}"
            title="单击挖题材 · Ctrl+单击研究">
            ${esc(String(s.lbts || ''))}板 ${esc(s.name || s.code)}
            <span class="hint">sim ${esc(s.sim != null ? Number(s.sim).toFixed(3) : '—')}</span>
          </button>`).join('') || '<span class="hint">无归属股</span>'}
      </div>
    `);
    bindStockChipClicks(box, 'path_vote', t.theme || '');
    const pvBtn = $('theme-path-verify-write');
    if (pvBtn) {
      pvBtn.addEventListener('click', async () => {
        const msg = $('theme-path-verify-msg');
        if (msg) msg.textContent = '写入中…';
        try {
          const res = await postLong('/api/theme/path_vote/verify', {
            theme: t.theme,
            date: (pathVoteData && pathVoteData.trade_date) || undefined,
            metric: 'promote',
          }, 35000);
          if (msg) {
            msg.textContent = res.ok
              ? ('已写入 · ' + ((res.hypothesis && res.hypothesis.id) || res.path_theme || ''))
              : ('失败：' + (res.error || 'unknown'));
          }
          loadVerifyPanel();
        } catch (e) {
          if (msg) msg.textContent = '失败：' + e.message;
        }
      });
    }
  }

  function miniHistBars(hist) {
    const arr = Array.isArray(hist) ? hist : [];
    if (!arr.length) return '';
    const nums = arr.map((v) => (v == null ? 0 : Number(v)));
    const max = Math.max(1, ...nums);
    return `<span class="theme-mini-bars" title="${esc(arr.map((v) => v == null ? '—' : String(v)).join(','))}">${
      nums.map((v) => {
        const h = Math.max(2, Math.round((v / max) * 14));
        const mute = v <= 0 ? ' theme-mini-bar-mute' : '';
        return `<i class="theme-mini-bar${mute}" style="height:${h}px"></i>`;
      }).join('')
    }</span>`;
  }

  function renderThemes(themes) {
    const tbl = $('theme-rank-table');
    if (!tbl) return;
    const raw = themes || [];
    if (!raw.length) {
      setHTML(tbl, '<tr><td colspan="11" style="padding:20px;color:var(--muted)">暂无题材数据</td></tr>');
      return;
    }
    const sorted = sortedCopy(raw, 'theme-rank');
    const rot = (radarData && radarData.rotation) || {};
    const rotHint = rot.missing_dates && rot.missing_dates.length
      ? ` · 缺日 ${rot.missing_dates.join(',')}`
      : (rot.degraded ? ' · 轮动样本不足' : '');
    let html = '';
    if (rot.tag_summary) {
      const ts = rot.tag_summary;
      html += `<caption class="hint" style="caption-side:top;text-align:left;padding:0 0 8px">
        轮动 ${esc(String(rot.n || ''))} 日：连续 ${esc(String(ts['连续']||0))}
        · 新晋 ${esc(String(ts['新晋']||0))}
        · 回流 ${esc(String(ts['回流']||0))}
        · 退潮 ${esc(String(ts['退潮']||0))}${esc(rotHint)}
        · <span class="hint">点表头排序（裁决/热度/封板等）</span>
      </caption>`;
    }
    html += '<thead><tr>'
      + '<th>#</th>'
      + sortHeaderCell('theme-rank', '题材', 'name', 'str')
      + sortHeaderCell('theme-rank', '轮动', 'rotation_tag', 'rotation')
      + sortHeaderCell('theme-rank', '裁决', 'continuation_verdict', 'verdict')
      + sortHeaderCell('theme-rank', '热度', 'score', 'num')
      + sortHeaderCell('theme-rank', '涨停重合', 'overlap_count', 'num')
      + sortHeaderCell('theme-rank', '天梯高度', 'total_height', 'num')
      + sortHeaderCell('theme-rank', '封板', 'seal', 'num')
      + sortHeaderCell('theme-rank', '涨幅', 'pct', 'num')
      + sortHeaderCell('theme-rank', '净流入', 'net_inflow', 'num')
      + '<th>来源</th>'
      + '</tr></thead><tbody>';
    sorted.forEach((t, i) => {
      const active = selectedTheme && selectedTheme.name === t.name ? 'theme-row-active' : '';
      const pctCls = (t.pct || 0) >= 0 ? 'up' : 'down';
      const tag = visibleTag(t.rotation_tag);
      const tagCls = rotationTagClass(tag);
      const cv = visibleTag(t.continuation_verdict);
      const cvCls = continuationTagClass(cv);
      const cvTip = t.continuation_reason
        ? String(t.continuation_reason).replace(/"/g, '&quot;')
        : '';
      html += `<tr class="${active}" data-theme="${esc(t.name)}">
        <td>${i + 1}</td>
        <td><strong>${esc(t.name)}</strong></td>
        <td>${tag
          ? `<span class="tag ${tagCls}">${esc(tag)}${t.rotation_streak > 1 ? '×' + esc(String(t.rotation_streak)) : ''}</span>${miniHistBars(t.zt_count_hist)}`
          : '<span class="hint">—</span>'}</td>
        <td title="${cvTip}">${cv
          ? `<span class="tag ${cvCls}">${esc(cv)}</span>`
            + (t.continuation_score != null
              ? `<div class="hint mono">${esc(String(t.continuation_score))}</div>` : '')
          : '<span class="hint">—</span>'}</td>
        <td title="${t.dominant_label ? ('主因 ' + t.dominant_label) : ''}">
          <strong>${esc(String(t.score || 0))}</strong>
          ${t.dominant_label ? `<div class="hint">${esc(t.dominant_label)}</div>` : ''}
        </td>
        <td>${esc(String(t.overlap_count || 0))}/${esc(String(t.zt_total || 0))}
          <span class="hint">(${((t.overlap_ratio || 0) * 100).toFixed(0)}%)</span></td>
        <td>${esc(String(t.total_height || t.height || 0))}</td>
        <td>${esc(String(t.seal || 0))}</td>
        <td class="${pctCls}">${fmtPct(t.pct)}</td>
        <td class="${(t.net_inflow || 0) >= 0 ? 'up' : 'down'}">${fmtYi(t.net_inflow)}</td>
        <td class="hint">${esc(sourceLabel((t.sources || []).join(' · ')))}</td>
      </tr>`;
    });
    html += '</tbody>';
    setHTML(tbl, html);
    bindTableSort(tbl, 'theme-rank', () => {
      renderThemes((radarData && radarData.themes) || []);
    });
    tbl.querySelectorAll('tr[data-theme]').forEach((row) => {
      row.addEventListener('click', () => {
        const name = row.getAttribute('data-theme');
        const t = (radarData.themes || []).find((x) => x.name === name);
        if (t) selectTheme(t);
      });
    });
  }

  function renderConceptLadder(rows) {
    const tbl = $('theme-concept-ladder-table');
    if (!tbl) return;
    if (rows && rows.length) _conceptLadderRows = rows.slice();
    const raw = _conceptLadderRows || [];
    if (!raw.length) {
      setHTML(tbl, '<tr><td colspan="7" style="padding:16px;color:var(--muted)">暂无板块天梯</td></tr>');
      return;
    }
    const sorted = sortedCopy(raw, 'theme-concept').slice(0, 30);
    let html = '<thead><tr>'
      + '<th>#</th>'
      + sortHeaderCell('theme-concept', '板块', 'name', 'str')
      + sortHeaderCell('theme-concept', '总高度', 'total_height', 'num')
      + sortHeaderCell('theme-concept', '连板高度', 'height', 'num')
      + sortHeaderCell('theme-concept', '封板', 'seal', 'num')
      + sortHeaderCell('theme-concept', '炸板', 'break', 'num')
      + sortHeaderCell('theme-concept', '晋级率', 'promote_rate', 'num')
      + '</tr></thead><tbody>';
    sorted.forEach((r, i) => {
      html += `<tr>
        <td>${i + 1}</td>
        <td><strong>${esc(r.name)}</strong></td>
        <td><strong>${esc(String(r.total_height || 0))}</strong></td>
        <td>${esc(String(r.height || 0))}</td>
        <td>${esc(String(r.seal || 0))}</td>
        <td>${esc(String(r.break || 0))}</td>
        <td>${r.promote_rate != null ? Number(r.promote_rate).toFixed(1) + '%' : '—'}</td>
      </tr>`;
    });
    html += '</tbody>';
    setHTML(tbl, html);
    bindTableSort(tbl, 'theme-concept', () => renderConceptLadder(_conceptLadderRows));
  }

  function selectTheme(t) {
    selectedTheme = t;
    renderThemes((radarData && radarData.themes) || []);
    const box = $('theme-detail');
    if (!box) return;
    const members = [];
    const groups = (lianbanData && lianbanData.groups) || (radarData && radarData.ladder_groups) || [];
    groups.forEach((g) => {
      (g.stocks || []).forEach((s) => {
        if (s.theme && t.name && String(s.theme).includes(t.name)) {
          members.push({ ...s, lbts: g.lbts || s.lbts });
        }
      });
    });
    const matched = matchEventNodes(t.name);
    let treeHtml = '';
    if (eventTreeData && eventTreeData.degraded) {
      treeHtml = '<p class="hint" style="margin-top:10px">原因未入库 — 事件树暂无节点可展开</p>';
    } else if (matched.length) {
      treeHtml = '<div style="margin-top:12px"><h4 style="margin:0 0 6px">事件树匹配</h4>';
      matched.forEach((n) => {
        treeHtml += `<div class="theme-tree-node"><div class="hint">${esc(n.label)} · ${esc(String(n.count))} 只</div>
          <div class="theme-detail-chips">`;
        (n.stocks || []).slice(0, 10).forEach((s) => {
          treeHtml += `<button type="button" class="theme-stock-chip" data-code="${esc(s.code)}"
            data-theme="${esc(t.name || n.label || '')}" title="${esc(s.reason || '')}（Ctrl+单击进研究）">
            ${esc(String(s.lbts || ''))}板 ${esc(s.name || s.code)}
            <span class="hint">${esc(s.reason || s.theme || '')}</span>
          </button>`;
        });
        treeHtml += '</div></div>';
      });
      treeHtml += '</div>';
    } else {
      treeHtml = '<p class="hint" style="margin-top:10px">无匹配事件树节点（原因标签与 TDX 概念名可能不一致）</p>';
    }
    const rotV = visibleTag(t.rotation_tag);
    const rotTag = rotV
      ? `<span class="tag ${rotationTagClass(rotV)}">${esc(rotV)}${
          t.rotation_streak > 1 ? ' ×' + esc(String(t.rotation_streak)) : ''
        }</span>`
      : '';
    const contV = visibleTag(t.continuation_verdict);
    const contTag = contV
      ? `<span class="tag ${continuationTagClass(contV)}" title="${esc(t.continuation_reason || '')}">${esc(contV)}${
          t.continuation_score != null ? ' ' + esc(String(t.continuation_score)) : ''
        }</span>`
      : '';
    const stage = promoteStagePair(maxLbtsFromRows(members));
    const histLine = (t.zt_count_hist && t.zt_count_hist.length)
      ? `<p class="hint">近窗涨停数 ${miniHistBars(t.zt_count_hist)}
          <span class="mono">${esc(t.zt_count_hist.map((v) => v == null ? '—' : String(v)).join(' / '))}</span></p>`
      : '';
    const dimBlock = t.dims
      ? `<div style="margin-top:10px"><h4 style="margin:0 0 6px">五维评分${
          t.dominant_label ? ` · 主因 ${esc(t.dominant_label)}` : ''
        }</h4>${renderDimBars(t.dims, t.dominant)}</div>`
      : '';
    const pathHit = matchPathTheme(t.name);
    const pathBlock = pathHit
      ? `<div style="margin-top:10px"><h4 style="margin:0 0 6px">路径共振</h4>
          <p class="hint">票 ${esc(String(pathHit.votes != null ? Number(pathHit.votes).toFixed(2) : '—'))}
            · ${esc(String(pathHit.n_stocks || 0))} 只
            · 均相似度 ${esc(pathHit.avg_sim != null ? Number(pathHit.avg_sim).toFixed(3) : '—')}</p>
          <div class="theme-detail-chips">
            ${(pathHit.stocks || []).slice(0, 8).map((s) =>
              `<button type="button" class="theme-stock-chip" data-code="${esc(s.code)}" data-theme="${esc(t.name || '')}"
                title="单击挖题材 · Ctrl+单击研究">
                ${esc(String(s.lbts || ''))}板 ${esc(s.name || s.code)}
                <span class="hint">相似 ${esc(s.sim != null ? Number(s.sim).toFixed(3) : '—')}</span>
              </button>`).join('')}
          </div></div>`
      : '<p class="hint" style="margin-top:10px">当日路径共振榜无同名题材</p>';
    setHTML(box, `
      <div class="theme-detail-head" style="flex-wrap:wrap">
        <h3>${esc(t.name)}</h3>
        <span class="tag">热度 ${esc(String(t.score || 0))}</span>
        ${rotTag}
        ${contTag}
        <span class="theme-stage-pill" title="假设日口径 → 次日验证口径">${esc(stage.short)}</span>
      </div>
      <p class="hint">来源 ${esc(sourceLabel((t.sources || []).join(' · ')))}
        · 重合 ${esc(String(t.overlap_count || 0))}/${esc(String(t.zt_total || 0))}
        · 天梯高度 ${esc(String(t.total_height || 0))}
        · 封板 ${esc(String(t.seal || 0))}
        · 龙头 ${esc(t.lead_stock || '—')} ${fmtPct(t.lead_pct)}</p>
      <p class="hint">晋级标注：假设日 <b>${esc(stage.asof_stage)}</b>
        → 次日验证 <b>${esc(stage.next_stage)}</b></p>
      ${t.continuation_reason
        ? `<p class="hint">延续裁决：${esc(t.continuation_reason)}</p>` : ''}
      ${histLine}
      ${dimBlock}
      ${pathBlock}
      <div style="margin-top:10px">
        <button type="button" class="btn" id="theme-verify-write">写入明日验证（${esc(stage.asof_stage)}）</button>
      </div>
      <div class="theme-detail-chips">
        ${members.slice(0, 12).map((s) => stockChipHtml(s, t.name)).join('')
          || '<span class="hint">当日天梯未标注同名题材个股，可在下方输入代码挖掘</span>'}
      </div>
      ${treeHtml}
    `);
    bindStockChipClicks(box, 'heat_detail', t.name || '');
    const writeBtn = $('theme-verify-write');
    if (writeBtn) {
      writeBtn.addEventListener('click', () => writeVerifyFromTheme(t, members, matched));
    }
  }

  async function writeVerifyFromTheme(t, members, matched) {
    const msg = $('theme-verify-msg');
    const codes = [];
    (matched || []).forEach((n) => {
      (n.stocks || []).forEach((s) => { if (s.code) codes.push(s.code); });
    });
    (members || []).forEach((s) => { if (s.code) codes.push(s.code); });
    const universe = [...new Set(codes)];
    if (!universe.length) {
      if (msg) msg.textContent = '无可用成分代码，请先补原因/天梯 theme';
      return;
    }
    if (msg) msg.textContent = '写入验证假设…';
    try {
      const stage = promoteStagePair(maxLbtsFromRows(members));
      const body = {
        asof: (radarData && radarData.trade_date) || undefined,
        theme_id: t.concept_id || t.name,
        theme_name: t.name,
        hypothesis: (t.name || '') + ' · ' + stage.asof_stage + ' → 次日验 ' + stage.next_stage,
        universe,
        metric: 'promote',
        track: 'heat',
        prefer_structure: true,
        meta: {
          score: t.score,
          dominant: t.dominant || null,
          dims: t.dims || null,
          rotation_tag: t.rotation_tag || null,
          source: 'heat',
          asof_stage: stage.asof_stage,
          next_stage: stage.next_stage,
          stage_short: stage.short,
        },
      };
      const res = await postLong('/api/theme/verify', body, 15000);
      if (msg) {
        msg.textContent = '已写入 · ' + ((res.hypothesis && res.hypothesis.id) || '')
          + ' · ' + stage.short;
      }
      loadVerifyPanel();
    } catch (e) {
      if (msg) msg.textContent = '写入失败：' + e.message;
    }
  }

  const VERIFY_TRACK_LABEL = {
    persist: '持续',
    heat: '热度',
    path: '路径',
  };
  const VERIFY_METRIC_LABEL = {
    promote: '晋级',
    next_open_premium: '次日开溢价',
    next_close_premium: '次日收溢价',
  };
  const VERIFY_STATUS_LABEL = {
    pending: '待验证',
    done: '已对账',
    incomplete: '缺行情',
    error: '失败',
  };

  function verifyTrackLabel(k) {
    return VERIFY_TRACK_LABEL[k] || k || '—';
  }
  function verifyMetricLabel(k) {
    return VERIFY_METRIC_LABEL[k] || k || '—';
  }
  function verifyStatusLabel(k) {
    return VERIFY_STATUS_LABEL[k] || k || '—';
  }

  function isStockCode(raw) {
    return /^\d{6}$/.test(String(raw || '').trim());
  }

  function looksLikeStageText(raw) {
    const s = String(raw || '');
    return /进/.test(s) && /(验|→|->|板)/.test(s);
  }

  /** 统一拆：题材验证 vs 个股验证，避免代码/题材/晋级口径挤在同一列 */
  function verifySubject(h) {
    const meta = (h && h.meta) || {};
    const name = String((h && h.theme_name) || '').trim();
    const id = String((h && h.theme_id) || '').replace(/^GN:/, '').trim();
    const uni = (h && h.universe) || [];
    const src = String(meta.source || meta.track || '').toLowerCase();

    let code = '';
    if (isStockCode(name)) code = name;
    else if (isStockCode(id)) code = id;
    else if (uni.length === 1 && isStockCode(uni[0]) && (src === 'research' || !name || name === uni[0])) {
      code = String(uni[0]);
    } else if (uni.length === 1 && isStockCode(uni[0]) && looksLikeStageText(name)) {
      code = String(uni[0]);
    }

    if (code) {
      const stockName = String(meta.stock_name || meta.name || '').trim();
      return {
        kind: 'stock',
        kind_zh: '个股',
        code: code,
        theme: '',
        display: stockName ? (stockName + ' ' + code) : code,
      };
    }

    let theme = name || id || '';
    if (looksLikeStageText(theme)) theme = '';
    if (!theme && meta.theme_name) theme = String(meta.theme_name);
    return {
      kind: 'theme',
      kind_zh: '题材',
      code: '',
      theme: theme || '—',
      display: theme || '—',
      sample_n: uni.length,
    };
  }

  function verifyStageFromHyp(h) {
    const meta = (h && h.meta) || {};
    const sub = verifySubject(h);
    if (meta.asof_stage || meta.next_stage || meta.stage_short) {
      return {
        asof_stage: meta.asof_stage || '—',
        next_stage: meta.next_stage || '—',
        short: meta.stage_short || ((meta.asof_stage || '') + '→' + (meta.next_stage || '')),
      };
    }
    const metric = (h && h.metric) || 'promote';
    if (metric === 'promote' && sub.kind === 'theme') {
      const det = ((h.result || {}).details) || [];
      const lb = maxLbtsFromRows(det);
      // 无板高明细时不瞎标「一进二」，只标题材晋级
      if (!lb && !(det && det.length)) {
        return {
          asof_stage: '题材样本晋级',
          next_stage: '次日连板数+1',
          short: '题材晋级',
        };
      }
      return promoteStagePair(lb || 1);
    }
    if (metric === 'promote' && sub.kind === 'stock') {
      const det = ((h.result || {}).details) || [];
      const lb = maxLbtsFromRows(det);
      if (lb > 0) return promoteStagePair(lb);
      return {
        asof_stage: '个股假设日板高',
        next_stage: '次日再晋一板',
        short: '个股晋级',
      };
    }
    return {
      asof_stage: '—',
      next_stage: '—',
      short: verifyMetricLabel(metric),
    };
  }

  function renderVerifyProcess(items) {
    const box = $('theme-verify-process');
    if (!box) return;
    const pending = (items || []).filter((h) => h.status === 'pending' || h.status === 'incomplete').length;
    const done = (items || []).filter((h) => h.status === 'done').length;
    const err = (items || []).filter((h) => h.status === 'error').length;
    const nTheme = (items || []).filter((h) => verifySubject(h).kind === 'theme').length;
    const nStock = (items || []).filter((h) => verifySubject(h).kind === 'stock').length;
    setHTML(box,
      '<b>验证过程</b>：① 写入假设（题材 或 个股，分列展示）'
      + ' → ② 点「对账待验证」'
      + ' → ③ 点行看样本明细'
      + ' · 题材晋级：一进二之次日按二进三验'
      + `<div style="margin-top:4px">队列：题材 ${esc(String(nTheme))} · 个股 ${esc(String(nStock))}`
      + ` · 待验 ${esc(String(pending))} · 已对账 ${esc(String(done))} · 失败 ${esc(String(err))}</div>`
    );
  }

  function renderVerifyDetail(h) {
    const box = $('theme-verify-detail');
    if (!box) return;
    if (!h) {
      setHTML(box, '');
      return;
    }
    const sub = verifySubject(h);
    const stage = verifyStageFromHyp(h);
    const r = h.result || {};
    const details = r.details || [];
    const uni = h.universe || [];
    let rows = '';
    if (!details.length) {
      if (uni.length) {
        rows = '<p class="hint">样本 '
          + esc(String(uni.length)) + ' 只：'
          + esc(uni.slice(0, 12).join('、'))
          + (uni.length > 12 ? '…' : '')
          + ' · 状态为「待验证」时请先点对账，再看晋级明细。</p>';
      } else {
        rows = '<p class="hint">尚无样本。请重新从题材详情写入假设。</p>';
      }
    } else {
      rows = `<div class="table-wrap"><table><thead><tr>
        <th>代码</th><th>假设日板</th><th>次日板</th><th>结果</th><th>说明</th>
      </tr></thead><tbody>`;
      details.slice(0, 40).forEach((d) => {
        const reason = PROMOTE_REASON_ZH[d.reason] || d.reason || (d.missing ? '缺数据' : '—');
        const hitTxt = d.missing ? '缺' : (d.hit ? '命中' : '未中');
        rows += `<tr>
          <td class="mono">${esc(d.code || '')}</td>
          <td class="mono">${esc(d.asof_lbts != null ? String(d.asof_lbts) : '—')}</td>
          <td class="mono">${esc(d.next_lbts != null ? String(d.next_lbts) : '—')}</td>
          <td>${esc(hitTxt)}</td>
          <td class="hint">${esc(reason)}</td>
        </tr>`;
      });
      rows += '</tbody></table></div>';
    }
    const objectLine = sub.kind === 'stock'
      ? ('个股 <b>' + esc(sub.display) + '</b>')
      : ('题材 <b>' + esc(sub.display) + '</b>'
        + (sub.sample_n ? (' · 样本 ' + esc(String(sub.sample_n)) + ' 只') : ''));
    setHTML(box, `
      <div class="theme-detail-head" style="flex-wrap:wrap">
        <h3 style="font-size:15px">${esc(sub.display)}</h3>
        <span class="tag">${esc(sub.kind_zh)}</span>
        <span class="theme-stage-pill">${esc(stage.short)}</span>
        <span class="tag">${esc(verifyStatusLabel(h.status))}</span>
      </div>
      <p class="hint">${objectLine}</p>
      <p class="hint">假设日 ${esc(h.asof || '—')} · ${esc(stage.asof_stage)}
        → 验证日 ${esc((r.next_date || h.next_date || '次日'))} · ${esc(stage.next_stage)}</p>
      <p class="hint">指标 ${esc(verifyMetricLabel(h.metric))}
        · 命中 ${esc(String(r.n_hits != null ? r.n_hits : '—'))}/${esc(String(r.n_scored != null ? r.n_scored : '—'))}
        · 胜率 ${esc(r.hit_rate != null ? ((Number(r.hit_rate) * 100).toFixed(0) + '%') : '—')}
        · 缺行情 ${esc(String(r.n_missing != null ? r.n_missing : 0))}</p>
      ${h.hypothesis ? ('<p class="hint">假设：' + esc(h.hypothesis) + '</p>') : ''}
      ${rows}
    `);
  }

  async function loadVerifyPanel() {
    const statsBox = $('theme-verify-stats');
    const tbl = $('theme-verify-table');
    try {
      const [stats, list] = await Promise.all([
        API.get('/api/theme/verify/stats?days=20'),
        API.get('/api/theme/verify/list?limit=20'),
      ]);
      if (statsBox) {
        const o = stats.overall || {};
        const byTrack = stats.by_track || {};
        const trackBits = ['persist', 'heat', 'path'].map((k) => {
          const a = byTrack[k] || {};
          const rate = a.avg_hit_rate != null ? ((a.avg_hit_rate * 100).toFixed(0) + '%') : '—';
          return `${verifyTrackLabel(k)} ${rate}(n=${a.n || 0})`;
        }).join(' · ');
        setHTML(statsBox, `<p class="hint">近窗假设 ${esc(String(stats.n_hypotheses || 0))}
          · 均胜率 ${o.avg_hit_rate != null ? esc((o.avg_hit_rate * 100).toFixed(1) + '%') : '—'}
          · 分轨 ${esc(trackBits)}
          · 样本日 ${(stats.days || []).slice(0, 5).map(esc).join(' / ') || '—'}</p>`);
      }
      if (!tbl) return;
      const items = list.items || [];
      _verifyListItems = items.slice();
      renderVerifyProcess(items);
      paintVerifyTable();
    } catch (e) {
      if (statsBox) setHTML(statsBox, `<p class="hint" style="color:var(--red)">${esc(e.message)}</p>`);
    }
  }

  function paintVerifyTable() {
    const tbl = $('theme-verify-table');
    if (!tbl) return;
    const items = _verifyListItems || [];
    if (!items.length) {
      setHTML(tbl, '<tr><td class="hint" style="padding:12px">暂无验证假设。在题材详情点「写入明日验证」</td></tr>');
      renderVerifyDetail(null);
      return;
    }
    const sorted = sortedCopy(items, 'theme-verify');
    let html = '<thead><tr>'
      + sortHeaderCell('theme-verify', '假设日', 'asof', 'str')
      + '<th>类型</th>'
      + '<th>对象</th>'
      + '<th>验证口径</th>'
      + sortHeaderCell('theme-verify', '状态', 'status', 'str')
      + sortHeaderCell('theme-verify', '命中', 'hits', 'hits')
      + sortHeaderCell('theme-verify', '胜率', 'hit_rate', 'hit_rate')
      + '</tr></thead><tbody>';
    sorted.forEach((h, idx) => {
      const r = h.result || {};
      const rate = r.hit_rate != null ? (Number(r.hit_rate) * 100).toFixed(0) + '%' : '—';
      const sub = verifySubject(h);
      const stage = verifyStageFromHyp(h);
      const objectCell = sub.kind === 'stock'
        ? (`<span class="mono">${esc(sub.code)}</span>`
          + (sub.display !== sub.code ? (` <span class="hint">${esc(sub.display.replace(sub.code, '').trim())}</span>`) : ''))
        : (`<strong>${esc(sub.display)}</strong>`
          + (sub.sample_n ? (` <span class="hint">${esc(String(sub.sample_n))}只</span>`) : ''));
      html += `<tr data-verify-idx="${idx}" style="cursor:pointer">
        <td class="mono">${esc(h.asof || '')}</td>
        <td><span class="tag">${esc(sub.kind_zh)}</span></td>
        <td>${objectCell}</td>
        <td><span class="theme-stage-pill">${esc(stage.short)}</span>
          <div class="hint">${esc(verifyMetricLabel(h.metric))}</div></td>
        <td>${esc(verifyStatusLabel(h.status))}</td>
        <td>${esc(String(r.n_hits != null ? r.n_hits : '—'))}/${esc(String(r.n_scored != null ? r.n_scored : '—'))}</td>
        <td>${esc(rate)}</td>
      </tr>`;
    });
    html += '</tbody>';
    setHTML(tbl, html);
    bindTableSort(tbl, 'theme-verify', () => paintVerifyTable());
    tbl.querySelectorAll('tr[data-verify-idx]').forEach((tr) => {
      tr.addEventListener('click', () => {
        const i = Number(tr.getAttribute('data-verify-idx'));
        renderVerifyDetail(sorted[i]);
      });
    });
    renderVerifyDetail(sorted[0]);
  }

  async function runVerifyJob() {
    const msg = $('theme-verify-msg');
    if (msg) msg.textContent = '对账中…';
    try {
      const res = await postLong('/api/theme/verify/run', {
        asof: (radarData && radarData.trade_date) || undefined,
      }, 30000);
      if (msg) {
        msg.textContent = '对账完成 · ' + (res.n || 0) + ' 条'
          + '（一进二假设 → 次日按二进三口径看是否再晋一板）';
      }
      loadVerifyPanel();
    } catch (e) {
      if (msg) msg.textContent = '对账失败：' + e.message;
    }
  }

  async function exportVerifyPool(toPool) {
    const msg = $('theme-verify-msg');
    if (msg) msg.textContent = toPool ? '导出并写入股票池…' : '导出中…';
    try {
      const res = await postLong('/api/theme/verify/export', {
        asof: (radarData && radarData.trade_date) || undefined,
        to_pool: !!toPool,
        pool_kind: 'backtest',
      }, 15000);
      let text = '已导出 ' + (res.n || 0) + ' 只';
      if (res.sample_path) text += ' · 样本 ' + res.sample_path;
      else if (res.path) text += ' · ' + res.path;
      if (res.pool && res.pool.id) text += ' · 池 ' + res.pool.name + '(' + res.pool.id + ')';
      if (res.pool_error) text += ' · 入池失败';
      if (msg) msg.textContent = text;
    } catch (e) {
      if (msg) msg.textContent = '导出失败：' + e.message;
    }
  }

  async function loadStockBase(code) {
    const out = $('theme-mine-base');
    const aiOut = $('theme-mine-ai');
    if (!code) return;
    if (out) setHTML(out, '<p class="hint">加载 TDX 题材基座…</p>');
    if (aiOut) setHTML(aiOut, '');
    try {
      const data = await API.get('/api/theme/stock?code=' + encodeURIComponent(code));
      if (!data.ok) {
        setHTML(out, `<p class="hint" style="color:var(--red)">${esc(data.error || '失败')}</p>`);
        return;
      }
      const concepts = (data.tdx_concepts || []).filter((c) => c.kind === 'GN' || c.kind === 'HY').slice(0, 20);
      const zt = data.zt_history || [];
      const ladder = data.on_ladder;
      setHTML(out, `
        <div class="theme-mine-meta">
          <strong>${esc(data.name || '')}</strong>
          <span class="mono">${esc(data.code)}</span>
          ${ladder ? `<span class="tag">${esc(String(ladder.lbts))} 板</span>` : ''}
        </div>
        <div class="theme-tag-cloud">
          ${concepts.map((c) =>
            `<span class="tag" title="${esc(c.kind)} · 成员 ${esc(String(c.member_count || 0))}">${esc(c.name)}</span>`
          ).join('') || '<span class="hint">无 GN/HY 题材标签</span>'}
        </div>
        <p class="hint" style="margin-top:8px">近端涨停：${
          zt.length
            ? zt.slice(0, 6).map((z) => `${esc(z.date)}${z.lbts ? '(' + z.lbts + '板)' : ''}`).join(' · ')
            : '无'
        }</p>
      `);
    } catch (e) {
      setHTML(out, `<p class="hint" style="color:var(--red)">${esc(e.message)}</p>`);
    }
  }

  function verifyTierClass(tier) {
    if (tier === 'verified') return 'theme-verify-ok';
    if (tier === 'partial') return 'theme-verify-partial';
    if (tier === 'skipped') return 'theme-verify-skip';
    return 'theme-verify-bad';
  }

  function verifyTierLabel(tier) {
    if (tier === 'verified') return '已核对';
    if (tier === 'partial') return '部分核对';
    if (tier === 'skipped') return '核对关闭';
    return '未核对';
  }

  function renderThemeEvidence(t) {
    const tier = t.verify_tier || 'unverified';
    const ids = (t.valid_ids && t.valid_ids.length) ? t.valid_ids : (t.evidence_ids || []);
    const bad = t.invalid_ids || [];
    return `<span class="tag ${verifyTierClass(tier)}">${esc(verifyTierLabel(tier))}</span>
      ${ids.length ? `<div class="hint mono">证据 ${esc(ids.join(' · '))}</div>` : '<div class="hint" style="color:var(--bull,#f04438)">无有效证据 ID</div>'}
      ${bad.length ? `<div class="hint" style="color:var(--bull,#f04438)">无效 ${esc(bad.join(' · '))}</div>` : ''}`;
  }

  function renderMineTiers(tiers) {
    const t = tiers || {};
    const l1 = t.l1 || [];
    const l2 = t.l2 || [];
    const l3 = t.l3 || [];
    function chips(rows, cls) {
      if (!rows.length) return '<span class="hint">—</span>';
      return rows.map((r) => (
        '<span class="tag ' + cls + '" title="' + esc((r.kind || r.role || '') + (r.catalyst ? (' · ' + r.catalyst) : '')) + '">'
        + esc(r.name)
        + (r.confidence ? (' · ' + Math.round(Number(r.confidence) * 100) + '%') : '')
        + '</span>'
      )).join(' ');
    }
    return '<div class="theme-mine-tiers theme-mine-lock-box">'
      + '<h4>细化三级题材'
      + '<span class="hint"> L1 赛道 · L2 概念 · L3 交易细题材</span></h4>'
      + (!l1.length && !l2.length && !l3.length
        ? '<p class="hint">暂无可用标签（TDX/AI 皆空）</p>'
        : (
          '<div class="theme-mine-tier-row"><span class="mono">L1</span> ' + chips(l1, 'theme-tier-l1') + '</div>'
          + '<div class="theme-mine-tier-row"><span class="mono">L2</span> ' + chips(l2, 'theme-tier-l2') + '</div>'
          + '<div class="theme-mine-tier-row"><span class="mono">L3</span> ' + chips(l3, 'theme-tier-l3') + '</div>'
        ))
      + '</div>';
  }

  function renderMineLock(lock) {
    const ov = lock || {};
    const tags = ov.tags || [];
    const themes = ov.themes || [];
    const tagHtml = tags.length
      ? tags.map((t) => (
        '<span class="tag theme-mine-lock-tag" data-theme="' + esc(t.theme) + '">'
        + esc(t.level || '') + ' ' + esc(t.theme)
        + ' · ' + esc(t.lock_kind || '')
        + ' · ' + esc(String(t.stock_n || 0)) + '只'
        + '</span>'
      )).join(' ')
      : '<span class="hint">无双源以上锁定（可看下方未锁重合）</span>';
    let html = '<div class="theme-mine-lock theme-mine-lock-box">'
      + '<h4>重合锁定'
      + '<span class="hint"> TDX×AI×市场涨停 · 锁定 '
      + esc(String(ov.locked_n != null ? ov.locked_n : 0))
      + ' / 题材 ' + esc(String(ov.theme_n != null ? ov.theme_n : themes.length))
      + '</span></h4>'
      + '<p class="hint">' + esc(ov.note || '程序锁，不改 AI 叙事') + '</p>'
      + '<div class="theme-mine-lock-tags">' + tagHtml + '</div>';
    if (!themes.length) {
      html += '<p class="hint">尚无重合表行：请确认当日事件树/天梯有题材，或 AI 主线与 TDX 未交叉</p></div>';
      return html;
    }
    html += '<div class="table-wrap"><table class="theme-v2-table" id="theme-mine-lock-table">'
      + '<thead><tr><th>#</th><th>级</th><th>题材</th><th>锁定</th><th>源</th><th>重合</th><th>最高板</th><th>涨停个股</th></tr></thead><tbody>';
    themes.forEach((t, i) => {
      const stocks = (t.stocks || []).map((s) => (
        '<span class="theme-v2-overlap-stock">'
        + renderStockBtn(s)
        + ' ' + esc(s.name || '')
        + (s.lbts ? (' <span class="hint">' + esc(String(s.lbts)) + '板</span>') : '')
        + '</span>'
      )).join(' ');
      html += '<tr data-theme="' + esc(t.theme) + '">'
        + '<td class="mono">' + esc(String(i + 1)) + '</td>'
        + '<td class="mono">' + esc(t.level || '') + '</td>'
        + '<td class="name-cell">' + esc(t.theme) + '</td>'
        + '<td>' + esc(t.lock_kind || (t.locked ? '锁定' : '未锁')) + '</td>'
        + '<td class="hint">' + esc((t.sources || []).join('+') || '—') + '</td>'
        + '<td class="mono">' + esc(String(t.stock_n || 0)) + '</td>'
        + '<td class="mono">' + esc(String(t.max_lbts || '—')) + '</td>'
        + '<td class="theme-v2-overlap-stocks">' + (stocks || '<span class="hint">—</span>') + '</td>'
        + '</tr>';
    });
    html += '</tbody></table></div></div>';
    return html;
  }

  function fallbackMineTiers(mine) {
    const tdx = mine.tdx_base || [];
    const ai = mine.ai || {};
    const l1 = tdx.filter((c) => c.kind === 'HY').slice(0, 8).map((c) => ({
      name: c.name, kind: c.kind, member_count: c.member_count,
    }));
    const l2 = tdx.filter((c) => c.kind === 'GN' || c.kind === 'FG').slice(0, 12).map((c) => ({
      name: c.name, kind: c.kind, member_count: c.member_count,
    }));
    const l3 = []
      .concat(ai.primary_themes || [])
      .concat(ai.secondary_themes || [])
      .filter((t) => t && t.name)
      .slice(0, 8)
      .map((t) => ({
        name: t.name,
        role: t.role || 'primary',
        confidence: t.confidence,
        catalyst: t.catalyst || '',
      }));
    return { l1: l1, l2: l2, l3: l3, counts: { l1: l1.length, l2: l2.length, l3: l3.length } };
  }

  async function runMine() {
    const code = (($('theme-mine-code') && $('theme-mine-code').value) || '').trim();
    const msg = $('theme-mine-msg');
    const aiOut = $('theme-mine-ai');
    if (!code) {
      if (msg) msg.textContent = '请输入 6 位股票代码';
      return;
    }
    if (msg) msg.textContent = 'AI 研判中（可能需要数十秒）…';
    if (aiOut) setHTML(aiOut, '');
    await loadStockBase(code);
    try {
      const res = await postLong('/api/theme/mine', { code }, 90000);
      const mine = res.mine || {};
      const ai = mine.ai || {};
      const tier = mine.verify_tier || 'unverified';
      if (msg) {
        msg.textContent = '完成 · ' + (mine.id || '') + ' · ' + verifyTierLabel(tier);
      }
      const prim = ai.primary_themes || [];
      const sec = ai.secondary_themes || [];
      const tiers = (mine.theme_tiers && ((mine.theme_tiers.l3 || []).length
        || (mine.theme_tiers.l2 || []).length
        || (mine.theme_tiers.l1 || []).length))
        ? mine.theme_tiers
        : fallbackMineTiers(mine);
      const lock = mine.theme_lock || {
        tags: [], themes: [], locked_n: 0, theme_n: 0,
        note: '服务端未返回 theme_lock（请硬刷新后重挖；已显示三级兜底）',
      };
      setHTML(aiOut, `
        <div class="panel" style="margin:0">
          <h3>AI 外部研判
            <span class="tag ${verifyTierClass(tier)}">${esc(verifyTierLabel(tier))}</span>
          </h3>
          <p class="hint">热度分由程序五维卡计算；此处只展示叙事与证据核对
            ${mine.evidence && mine.evidence.snapshot_hash
              ? ` · 证据快照 ${esc(mine.evidence.snapshot_hash)}`
              : ''}
          </p>
          ${renderMineTiers(tiers)}
          ${renderMineLock(lock)}
          <p><strong>主线叙事：</strong>${esc(ai.narrative || '—')}</p>
          <p class="hint">拥挤度 ${esc(ai.crowd_risk || '—')} · ${esc(ai.vs_tdx || '')}</p>
          <h4 style="margin:12px 0 6px">主线题材</h4>
          <ul class="theme-ai-list">
            ${prim.map((t) => `<li class="${verifyTierClass(t.verify_tier || tier)}">
              <strong>${esc(t.name)}</strong>
              <span class="hint">置信 ${(Number(t.confidence || 0) * 100).toFixed(0)}%</span>
              ${t.continuation_verdict
                ? `<span class="tag ${continuationTagClass(t.continuation_verdict)}" title="${esc(t.continuation_reason || '')}">${esc(t.continuation_verdict)}${
                    t.continuation_score != null ? ' ' + esc(String(t.continuation_score)) : ''
                  }</span>`
                : (t.continuation_matched === false
                  ? '<span class="hint">市场裁决未命中</span>' : '')}
              ${renderThemeEvidence(t)}
              <div>${esc(t.why || '')}</div>
              ${t.catalyst ? `<div class="hint">催化：${esc(t.catalyst)}</div>` : ''}
              ${t.continuation_reason
                ? `<div class="hint">市场裁决：${esc(t.continuation_reason)}</div>` : ''}
            </li>`).join('') || '<li class="hint">无</li>'}
          </ul>
          <h4 style="margin:12px 0 6px">支线题材</h4>
          <ul class="theme-ai-list">
            ${sec.map((t) => `<li class="${verifyTierClass(t.verify_tier || '')}">
              <strong>${esc(t.name)}</strong>
              ${t.continuation_verdict
                ? `<span class="tag ${continuationTagClass(t.continuation_verdict)}">${esc(t.continuation_verdict)}</span>`
                : ''}
              <span class="hint">${esc(t.why || '')}</span>
              ${t.evidence_ids && t.evidence_ids.length ? renderThemeEvidence(t) : ''}
            </li>`).join('') || '<li class="hint">无</li>'}
          </ul>
          ${mine.continuation_attach && mine.continuation_attach.note
            ? `<p class="hint" style="margin-top:8px">${esc(mine.continuation_attach.note)}
                · 命中 ${esc(String(mine.continuation_attach.n || 0))}</p>`
            : ''}
          ${(ai.actionable_notes || []).length
            ? `<h4 style="margin:12px 0 6px">可执行备注</h4><ul class="theme-ai-list">${
                ai.actionable_notes.map((n) => `<li>${esc(n)}</li>`).join('')
              }</ul>`
            : ''}
          ${(ai.discarded_tdx_tags || []).length
            ? `<p class="hint" style="margin-top:8px">过滤噪声标签：${
                ai.discarded_tdx_tags.map(esc).join('、')
              }</p>`
            : ''}
          ${ai.parse_error
            ? `<pre class="hint" style="white-space:pre-wrap;margin-top:8px">${esc(ai.raw || ai.parse_error)}</pre>`
            : ''}
        </div>
      `);
      bindPipelineStockClicks(aiOut);
      if (aiOut) {
        aiOut.querySelectorAll('.theme-mine-lock-tag').forEach((tag) => {
          tag.addEventListener('click', () => {
            const name = tag.getAttribute('data-theme');
            const rows = aiOut.querySelectorAll('#theme-mine-lock-table tr[data-theme]');
            let hit = null;
            rows.forEach((r) => {
              if (r.getAttribute('data-theme') === name) hit = r;
            });
            if (!hit) return;
            rows.forEach((x) => x.classList.remove('row-active'));
            hit.classList.add('row-active');
            hit.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
          });
        });
      }
    } catch (e) {
      if (msg) msg.textContent = '失败：' + e.message;
    }
  }

  document.addEventListener('view:change', (e) => {
    if (e.detail && e.detail.view === 'theme_radar') {
      ensureThemeRadarFresh();
    }
  });

  const refreshBtn = $('theme-refresh');
  if (refreshBtn) {
    refreshBtn.addEventListener('click', () => {
      radarData = null;
      lianbanData = null;
      eventTreeData = null;
      eventTreeVerify = null;
      pathVoteData = null;
      persistData = null;
      pipelineV2Data = null;
      const etMsg = $('theme-event-verify-msg');
      if (etMsg) etMsg.textContent = '';
      // 点刷新：强制重跑天梯 + 概念资金（涨幅/净流入），再对齐热度/流水线/持续度
      loadAll({ refreshLadder: true, forceLadder: true });
    });
  }
  const persistPageBtn = $('theme-persist-page-open');
  if (persistPageBtn) {
    persistPageBtn.addEventListener('click', () => {
      const msg = $('theme-persist-page-msg');
      if (msg) msg.textContent = '生成中…';
      const asof = (radarData && radarData.trade_date)
        ? String(radarData.trade_date).replace(/-/g, '').slice(0, 8)
        : '';
      let url = '/api/theme/persistence/page?n=30&top_n=10';
      if (asof) url += '&date=' + encodeURIComponent(asof);
      // 新标签打开 HTML；auth cookie 同源携带；页内可再切换交易日整页刷新
      const w = window.open(url, '_blank');
      if (!w) {
        if (msg) msg.textContent = '弹窗被拦截，请允许后重试';
        return;
      }
      if (msg) msg.textContent = '已打开';
    });
  }
  const mineBtn = $('theme-mine-run');
  if (mineBtn) mineBtn.addEventListener('click', runMine);
  const codeInput = $('theme-mine-code');
  if (codeInput) {
    codeInput.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') runMine();
    });
  }
  const loadBaseBtn = $('theme-mine-load');
  if (loadBaseBtn) {
    loadBaseBtn.addEventListener('click', () => {
      const code = (($('theme-mine-code') && $('theme-mine-code').value) || '').trim();
      loadStockBase(code);
    });
  }
  const vRun = $('theme-verify-run');
  if (vRun) vRun.addEventListener('click', runVerifyJob);
  const vExp = $('theme-verify-export');
  if (vExp) vExp.addEventListener('click', () => exportVerifyPool(false));
  const vPool = $('theme-verify-to-pool');
  if (vPool) vPool.addEventListener('click', () => exportVerifyPool(true));
  const vRef = $('theme-verify-refresh');
  if (vRef) vRef.addEventListener('click', loadVerifyPanel);
  const etVerify = $('theme-event-verify-run');
  if (etVerify) etVerify.addEventListener('click', runEventTreeVerify);

  window.ThemeRadar = {
    fillMineCode,
    loadVerifyPanel,
    openResearch,
    init: function () {
      ensureThemeRadarFresh();
    },
  };
})();
