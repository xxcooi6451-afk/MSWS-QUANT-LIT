// ============================================================
// 多角色研究作战台 — Ops Desk
// GET /api/research?symbol=xxx → 标的卡 + 证据条 + 折叠角色 + 动作
// ============================================================

(function() {
  'use strict';

  const $ = (sel) => document.querySelector(sel);
  const esc = window.VibeUtils ? window.VibeUtils.esc : String;
    const setHTML = window.VibeUtils ? window.VibeUtils.setHTML : null;
  const CTX_KEY = 'vibe_research_ctx';

  let _bound = false;
  let _dailyBound = false;
  let _dailyLoading = false;
  let _lastData = null;
  let _lastCtx = null;
  let _lastDailyBoard = null;
  let _autoRunPending = false;

  // 中文映射权威源：deploy/data/research/ui_labels.json（/api/research/ui_labels）
  let DIM_ZH = {};
  const DIM_ORDER = ['price', 'fundamentals', 'event', 'macro', 'theme', 'playbook'];
  let SOURCE_ZH = {};
  let ROLE_ZH = {};
  let TAG_ZH = {};
  let METRIC_ZH = {};
  let GATE_ZH = {};
  let FUND_REASON_ZH = {};
  let AUCTION_MODE_ZH = {};
  let LIFECYCLE_ZH = {};
  let TRACK_NAME_ZH = {};
  let DQ_STATUS_ZH = {};
  let DQ_ERR_ZH = {};
  let CASE_ZH = {};
  let STRUCT_ZH = {};
  let TRACK_ZH = {};
  let STANCE_ZH = {};
  let ACTION_ZH = {};
  let STRATEGY_ZH = {};
  let BT_FIT_ZH = {};
  let FACTOR_ZH = {};
  let BT_Q_ZH = {};
  let ACCEPT_LEG_ZH = {};
  let ACCEPT_CH_ZH = {};
  let UPGRADE_ID_ZH = {};
  let PRIMARY_ACC_ZH = {};
  let _uiLabelsReady = false;

  function applyUiLabels(labels) {
    const L = labels || {};
    DIM_ZH = Object.assign({}, L.dim || {});
    SOURCE_ZH = Object.assign({}, L.source || {});
    ROLE_ZH = Object.assign({}, L.analyst_role || {});
    TAG_ZH = Object.assign({}, L.tag || {});
    METRIC_ZH = Object.assign({}, L.metric || {});
    GATE_ZH = Object.assign({}, L.gate || {});
    FUND_REASON_ZH = Object.assign({}, L.fund_reason || {});
    AUCTION_MODE_ZH = Object.assign({}, L.auction_mode || {});
    LIFECYCLE_ZH = Object.assign({}, L.lifecycle || {});
    TRACK_NAME_ZH = Object.assign({}, L.track_name || {});
    DQ_STATUS_ZH = Object.assign({}, L.dq_status || {});
    DQ_ERR_ZH = Object.assign({}, L.dq_err || {});
    CASE_ZH = Object.assign({}, L.case || {});
    STRUCT_ZH = Object.assign({}, L.structure || {});
    TRACK_ZH = Object.assign({}, L.track || {});
    STANCE_ZH = Object.assign({}, L.stance || {});
    ACTION_ZH = Object.assign({}, L.action || {});
    STRATEGY_ZH = Object.assign({}, L.strategy || {});
    BT_FIT_ZH = Object.assign({}, L.backtest_fit || {});
    FACTOR_ZH = Object.assign({}, L.factor || {});
    BT_Q_ZH = Object.assign({}, L.bt_question || {});
    ACCEPT_LEG_ZH = Object.assign({}, L.acceptance_leg || {});
    ACCEPT_CH_ZH = Object.assign({}, L.acceptance_channel || {});
    UPGRADE_ID_ZH = Object.assign({}, L.upgrade_id || {});
    PRIMARY_ACC_ZH = Object.assign({}, L.primary_acceptance || {});
    _uiLabelsReady = Object.keys(ROLE_ZH).length > 0;
  }

  async function loadUiLabels() {
    try {
      const data = await API.get('/api/research/ui_labels', { timeoutMs: 8000 });
      if (data && data.ok && data.labels) applyUiLabels(data.labels);
    } catch (e) {
      /* 映射缺失时展示原始枚举键，不阻断研究 */
    }
  }
  const ROLE_DQ_KEY = {
    market: 'bars',
    fundamentals: 'fundamentals',
    news: 'news',
    macro: 'macro',
    risk: 'bars',
  };
  const DQ_KEYS = [
    { key: 'bars', label: '行情' },
    { key: 'fundamentals', label: '基本面' },
    { key: 'news', label: '新闻' },
    { key: 'macro', label: '宏观' },
    { key: 'factors', label: '因子' },
  ];

  function zhRole(role) {
    return ROLE_ZH[role] || role;
  }

  function zhTag(code) {
    if (!code) return '';
    const raw = String(code);
    if (TAG_ZH[raw]) return TAG_ZH[raw];
    // shareholder:某某公司：控股股东已减持…
    const sh = raw.match(/^shareholder[:：](.+)$/i);
    if (sh) return '股东事件：' + sh[1];
    const ev = raw.match(/^event_(.+)$/i);
    if (ev && TAG_ZH['event_' + ev[1]]) return TAG_ZH['event_' + ev[1]];
    if (ev) return '事件·' + ev[1];
    const m = raw.match(/^factor_(.+)_positive$/);
    if (m) return '因子' + m[1] + '偏多';
    const n = raw.match(/^factor_(.+)_negative$/);
    if (n) return '因子' + n[1] + '偏空';
    return raw;
  }

  function zhMetric(m) {
    return METRIC_ZH[m] || m || '';
  }

  function zhGateName(name) {
    return GATE_ZH[name] || TAG_ZH[name] || name || '';
  }

  function zhFundReason(reason) {
    if (!reason) return '';
    if (FUND_REASON_ZH[reason]) return FUND_REASON_ZH[reason];
    const hard = String(reason).match(/^fund_outflow<(-?\d+)yi$/);
    if (hard) return '资金大幅流出（<' + hard[1] + '亿）·跳过';
    const streak = String(reason).match(/^fund_outflow_streak≥(\d+)$/);
    if (streak) return '资金连续流出≥' + streak[1] + '日·跳过';
    const pos = String(reason).match(/^fund_pos_streak=(\d+)$/);
    if (pos) return '正流入连续' + pos[1] + '日';
    const score = String(reason).match(/^fund_score=([\d.]+)$/);
    if (score) return '资金分' + score[1];
    return reason;
  }

  function fundAlignHint(fa) {
    const a = fa || {};
    const bits = [];
    if (a.fund_pos_streak != null && a.fund_pos_streak !== '') {
      bits.push('正流入连续' + a.fund_pos_streak + '日');
    }
    if (a.fund_score != null && a.fund_score !== '') {
      const fs = Number(a.fund_score);
      bits.push('资金分' + (Number.isFinite(fs) ? String(Math.round(fs)) : String(a.fund_score)));
    }
    if (a.net_inflow_yi != null && a.net_inflow_yi !== '') {
      const yi = Number(a.net_inflow_yi);
      const sign = yi > 0 ? '+' : '';
      bits.push('净流入' + sign + (Number.isFinite(yi) ? yi.toFixed(2) : a.net_inflow_yi) + '亿');
    }
    if (bits.length) return bits.join(' · ');
    return zhFundReason(a.reason || '');
  }

  function auctionHint(exec) {
    const e = exec || {};
    const sweetLo = e.auction_sweet_lo != null
      ? (Number(e.auction_sweet_lo) * 100).toFixed(0) : '-1';
    const sweetHi = e.auction_sweet_hi != null
      ? (Number(e.auction_sweet_hi) * 100).toFixed(0) : '4';
    const extreme = e.auction_extreme != null
      ? (Number(e.auction_extreme) * 100).toFixed(0) : '7';
    const band = '甜区[' + sweetLo + '%,' + sweetHi + '%] · 强开('
      + sweetHi + '%,' + extreme + '%] · 极端>' + extreme + '% · 弱开<' + sweetLo + '%';
    const last = e.last_open_premium;
    const mode = AUCTION_MODE_ZH[e.auction_mode] || '';
    if (last != null && last !== '' && Number.isFinite(Number(last))) {
      const pct = (Number(last) * 100).toFixed(1);
      const sign = Number(last) > 0 ? '+' : '';
      const dt = e.last_bar_date ? (String(e.last_bar_date).slice(0, 10) + ' ') : '';
      return dt + '开盘' + sign + pct + '%'
        + (mode ? (' · ' + mode) : '')
        + ' · ' + band;
    }
    return '次日竞价 · ' + band;
  }

  function zhTrackId(track) {
    if (!track) return '';
    if (TRACK_NAME_ZH[track]) return TRACK_NAME_ZH[track];
    const m = String(track).match(/^research_(.+)$/);
    if (m) return '研究·' + (CASE_ZH[m[1]] || m[1]);
    return track;
  }

  function zhLifecycle(v) {
    return LIFECYCLE_ZH[v] || v || '';
  }

  /** 把句中英文枚举替换为中文（身份/立场/轨名等） */
  function zhProse(text) {
    if (!text) return '';
    let s = String(text);
    const pairs = [
      [/risk_off/g, '风险回避'],
      [/theme_beta/g, '主题β'],
      [/mean_revert/g, '均值回归'],
      [/standalone/g, '独立'],
      [/follower/g, '跟风'],
      [/leader/g, '龙头'],
      [/core(?![a-z])/g, '中军'],
      [/not_ready/g, '未就绪'],
      [/conflict/g, '冲突'],
      [/negative/g, '偏空'],
      [/positive/g, '偏多'],
      [/neutral/g, '中性'],
      [/fundamentals/g, '基本面'],
      [/macro/g, '宏观'],
      [/event/g, '事件'],
      [/price/g, '行情'],
      [/reduce/g, '降仓'],
      [/enter/g, '开仓'],
      [/veto/g, '否决'],
      [/watch/g, '观望'],
      [/fund_unknown/g, '资金未知'],
      [/fund_aligned/g, '资金对齐'],
      [/fund_soft_outflow/g, '资金轻度流出'],
      [/fund_pos_streak=(\d+)/g, '正流入连续$1日'],
      [/fund_score=([\d.]+)/g, '资金分$1'],
      [/next_open_premium/g, '次日开盘溢价'],
      [/next_close_premium/g, '次日收盘溢价'],
      [/path_pnl/g, '路径收益'],
    ];
    pairs.forEach(([re, zh]) => { s = s.replace(re, zh); });
    return s;
  }

  function readCtx() {
    try {
      const raw = sessionStorage.getItem(CTX_KEY);
      if (!raw) return null;
      return JSON.parse(raw);
      } catch (e) {
      return null;
    }
  }

  function clearCtx() {
    try { sessionStorage.removeItem(CTX_KEY); } catch (e) { /* ignore */ }
  }

  function writeCtx(ctx) {
    try {
      sessionStorage.setItem(CTX_KEY, JSON.stringify(ctx || {}));
    } catch (e) { /* ignore */ }
  }

  function ensureModeSelect(button) {
    const existing = $('#research-mode');
    if (existing) return existing;
    const label = document.createElement('label');
    label.className = 'research-mode-select';
    label.style.marginRight = '8px';
    const text = document.createElement('span');
    text.textContent = '模式 ';
    const select = document.createElement('select');
    select.id = 'research-mode';
    [
      ['quick', '快速'],
      ['standard', '标准'],
      ['deep', '深度'],
    ].forEach(([val, zh]) => {
      const opt = document.createElement('option');
      opt.value = val;
      opt.textContent = zh;
      if (val === 'standard') opt.selected = true;
      select.appendChild(opt);
    });
    label.appendChild(text);
    label.appendChild(select);
    const container = button.parentElement;
    if (container) container.insertBefore(label, button);
    return select;
  }

  function ensureLLMToggle(button) {
    ensureModeSelect(button);
    const existing = $('#research-llm');
    if (existing) return existing;

    const label = document.createElement('label');
    label.className = 'research-llm-toggle';
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.id = 'research-llm';
    const text = document.createElement('span');
    text.textContent = 'LLM 增强';
    label.appendChild(input);
    label.appendChild(text);

    const container = button.parentElement;
    if (container) container.insertBefore(label, button);
    return input;
  }

  function dqHint(role, quality) {
    const key = ROLE_DQ_KEY[role];
    if (!key || !quality || !quality[key]) return '';
    const q = quality[key];
    if (q.status === 'ok') return '';
    const st = DQ_STATUS_ZH[q.status] || q.status;
    const err = q.error ? (' · ' + (DQ_ERR_ZH[q.error] || q.error)) : '';
    return '<div class="hint" style="margin-top:6px">数据质量：' + esc(st + err) + '</div>';
  }

  function recLabel(data) {
    const notReady = data.status === 'insufficient_evidence'
      || data.recommendation === 'not_ready';
    if (notReady) return { cls: 'neutral', text: '证据不足' };
    if (data.recommendation === 'positive') return { cls: 'positive', text: '看多' };
    if (data.recommendation === 'negative') return { cls: 'negative', text: '看空' };
    if (data.recommendation === 'conflict') return { cls: 'neutral', text: '分轨冲突' };
    return { cls: 'neutral', text: '中性' };
  }

  function managerLine(data) {
    const syn = (data.report && data.report.synthesis) || {};
    if (syn.base_case) {
      return zhProse(syn.base_case)
        + (syn.bull_case ? ('｜多：' + zhProse(syn.bull_case)) : '')
        + (syn.bear_case ? ('｜空：' + zhProse(syn.bear_case)) : '');
    }
    if (syn.bull_signals != null || syn.bear_signals != null) {
      return '多头轨 ' + (syn.bull_signals || 0)
        + ' · 空头轨 ' + (syn.bear_signals || 0)
        + ' · 风险点 ' + (syn.risk_count || 0);
    }
    return '多角色研究已完成';
  }

  function renderCaseCard(caseObj) {
    const c = caseObj || {};
    if (!c.case_type) return '';
    const q = (c.questions || []).slice(0, 3).map((x) => esc(zhProse(x))).join(' · ');
    return '<div class="research-case-card">'
      + '<span class="tag">' + esc(CASE_ZH[c.case_type] || c.case_type) + '</span>'
      + '<span class="tag">' + esc(STRUCT_ZH[c.structure_role] || c.structure_role || '') + '</span>'
      + (c.theme_label ? '<span class="tag">' + esc(c.theme_label) + '</span>' : '')
      + (c.lifecycle ? '<span class="hint">' + esc(zhLifecycle(c.lifecycle)) + '</span>' : '')
      + '<span class="hint">持有窗 ' + esc(String(c.holding_horizon_days || '')) + ' 日</span>'
      + (c.kill_criteria ? '<div class="hint">失效：' + esc(zhProse(c.kill_criteria)) + '</div>' : '')
      + (q ? '<div class="hint">问题清单：' + q + '</div>' : '')
      + '</div>';
  }

  function renderTracks(tracks, conflicts) {
    const t = tracks || {};
    const keys = ['price', 'fundamentals', 'event', 'macro'];
    const chips = keys.map((k) => {
      const row = t[k] || {};
      const st = row.stance || 'not_ready';
      const cls = st === 'positive' ? 'ok' : (st === 'negative' || st === 'not_ready' ? 'bad' : '');
      return '<span class="research-dq-chip ' + cls + '" title="' + esc(zhProse(row.summary || '')) + '">'
        + esc(TRACK_ZH[k] || k) + ' '
        + '<span class="research-dq-st">' + esc(STANCE_ZH[st] || st)
        + (row.weight != null ? (' · 权重=' + Number(row.weight).toFixed(2)) : '')
        + '</span></span>';
    }).join('');
    const conflictHtml = (conflicts || []).length
      ? '<div class="hint research-conflicts">冲突：'
        + conflicts.map((c) => esc(zhProse(c.detail || ((TRACK_ZH[c.a] || c.a) + ' 对 ' + (TRACK_ZH[c.b] || c.b))))).join('；')
        + '</div>'
      : '';
    return '<div class="research-tracks"><div class="research-evidence-bar">' + chips
      + '</div>' + conflictHtml + '</div>';
  }

  function renderHypothesis(hyp) {
    const h = hyp || {};
    if (!h.thesis && !h.metric) return '';
    return '<div class="research-hypothesis">'
      + '<strong>可证伪假说</strong>'
      + '<div class="hint">' + esc(zhProse(h.thesis || '')) + '</div>'
      + '<div class="hint">指标=' + esc(zhMetric(h.metric))
      + ' · 持有=' + esc(String(h.horizon_days || ''))
      + '日 · 轨道=' + esc(zhTrackId(h.track))
      + '</div>'
      + (h.kill ? '<div class="hint">失效：' + esc(zhProse(h.kill)) + '</div>' : '')
      + '</div>';
  }

  function factText(f) {
    if (f && typeof f === 'object') return String(f.text || f.label || '');
    return String(f || '');
  }

  function renderFinalVerdict(data) {
    const syn = (data && data.report && data.report.synthesis) || {};
    const v = (data && data.final_verdict) || syn.final_verdict || {};
    const snap = (data && data.stock_snapshot) || v.snapshot || syn.stock_snapshot || {};
    if (!v.headline && snap.current == null && snap.ma20 == null) return '';
    const facts = (v.facts && v.facts.length)
      ? v.facts
      : [
          snap.current != null ? ('现价 ' + Number(snap.current).toFixed(2)) : '',
          snap.ma20 != null ? ('MA20 ' + Number(snap.ma20).toFixed(2)) : '',
          snap.ret5 != null ? ('近5日 ' + (Number(snap.ret5) * 100).toFixed(1) + '%') : '',
          snap.vol_ratio != null ? ('量比 ' + Number(snap.vol_ratio).toFixed(2)) : '',
          snap.pe != null ? ('PE ' + Number(snap.pe).toFixed(1)) : '',
        ].filter(Boolean);
    const gaps = (v.data_gaps && v.data_gaps.length) ? v.data_gaps : [];
    const dossier = v.dossier || {};
    const keyFacts = (dossier.key_facts && dossier.key_facts.length)
      ? dossier.key_facts
      : facts.slice(0, 3);
    const counters = (dossier.counter_evidence && dossier.counter_evidence.length)
      ? dossier.counter_evidence
      : (v.counter_evidence || []);
    const watchVars = (dossier.watch_vars && dossier.watch_vars.length)
      ? dossier.watch_vars
      : (v.watch_vars || []);
    const coreConflict = dossier.core_conflict || v.core_conflict || '';
    const tradeBoundary = dossier.trade_boundary || v.trade_boundary || '';
    const killTxt = dossier.invalidation || v.kill || '';
    const badgeCls = v.tradeable ? 'positive' : 'negative';
    return '<div class="research-final-verdict">'
      + '<div class="research-symbol-head">'
      + '<strong>个股结论</strong>'
      + '<span class="badge ' + badgeCls + '">' + esc(v.headline || '结论') + '</span>'
      + (v.action_zh ? '<span class="tag">' + esc(v.action_zh) + '</span>' : '')
      + (v.confidence != null ? '<span class="hint">置信 '
        + esc(String(Math.round(Number(v.confidence) * 100))) + '%</span>' : '')
      + '</div>'
      + (coreConflict
        ? ('<div class="research-core-conflict"><strong>核心矛盾</strong> '
          + esc(zhProse(coreConflict)) + '</div>')
        : '')
      + (keyFacts.length
        ? ('<div class="research-verdict-facts">'
          + keyFacts.map((f) => {
              const t = factText(f);
              if (!t) return '';
              const eid = (f && typeof f === 'object' && f.evidence_id)
                ? String(f.evidence_id) : '';
              return '<span class="tag mono"'
                + (eid ? (' title="' + esc(eid) + '"') : '')
                + '>' + esc(t) + '</span>';
            }).join(' ')
          + '</div>')
        : '')
      + (counters.length
        ? ('<div class="hint">反向：' + esc(counters.map(String).join('；')) + '</div>')
        : '')
      + (killTxt
        ? ('<div class="hint">失效：' + esc(zhProse(killTxt)) + '</div>')
        : '')
      + (watchVars.length
        ? ('<div class="hint">跟踪：' + esc(watchVars.map((w) => {
            if (w && typeof w === 'object') {
              return String(w.label || '') + ' → ' + String(w.trigger || '');
            }
            return String(w);
          }).join(' · ')) + '</div>')
        : '')
      + (tradeBoundary
        ? ('<div class="hint research-trade-boundary">边界：'
          + esc(tradeBoundary) + '</div>')
        : '')
      + (gaps.length
        ? ('<div class="hint">缺口：' + esc(gaps.map(String).join('；')) + '</div>')
        : '')
      + (v.theme_skip_reason
        ? ('<div class="hint">题材：' + esc(String(v.theme_skip_reason)) + '</div>')
        : '')
      + (function () {
          const rt = v.research_type || {};
          const act = (v.activated_roles || []).slice(0, 6);
          const skipped = (v.skipped_roles || []).slice(0, 4);
          const bits = [];
          if (rt.primary) bits.push('主驱动 ' + rt.primary);
          if (rt.secondary) bits.push('角色 ' + rt.secondary);
          if (act.length) bits.push('激活 ' + act.join('/'));
          if (skipped.length) {
            bits.push('跳过 ' + skipped.map((s) => {
              if (s && typeof s === 'object') {
                return String(s.role || '') + ':' + String(s.skip_reason || '');
              }
              return String(s);
            }).join(', '));
          }
          if (v.hypothesis_status) bits.push('假说 ' + v.hypothesis_status);
          return bits.length
            ? ('<div class="hint">路由：' + esc(bits.join(' · ')) + '</div>')
            : '';
        })()
      + (v.why ? '<div class="hint">依据：' + esc(zhProse(v.why)) + '</div>' : '')
      + (function () {
          const tfs = v.main_force_timeframes || {};
          const keys = Object.keys(tfs);
          if (!keys.length) return '';
          const order = ['1d', '60m', '30m', '15m', '5m'];
          const bits = order.filter((k) => tfs[k]).map((k) => k + ':' + tfs[k]);
          keys.forEach((k) => {
            if (order.indexOf(k) < 0) bits.push(k + ':' + tfs[k]);
          });
          return bits.length
            ? ('<div class="hint">分周期：' + esc(bits.join(' / ')) + '</div>')
            : '';
        })()
      + (function () {
          const dig = v.main_force_layer_digest || {};
          const bits = [];
          if (dig.capital) bits.push('资金 ' + dig.capital);
          if (dig.turnover) bits.push('换手 ' + dig.turnover);
          if (dig.context) bits.push(dig.context);
          if (dig.micro) bits.push('微观 ' + dig.micro);
          return bits.length
            ? ('<div class="hint">证据层：' + esc(bits.join(' · ')) + '</div>')
            : '';
        })()
      + (function () {
          const layers = v.main_force_layers || {};
          const keys = Object.keys(layers);
          if (!keys.length) return '';
          return '<div class="hint">层状态：'
            + esc(keys.map((k) => k + '=' + layers[k]).join(' / '))
            + '</div>';
        })()
      + (v.main_force_conflict
        ? ('<div class="hint">主力冲突：' + esc(zhProse(v.main_force_conflict)) + '</div>')
        : '')
      + (v.main_force_trajectory
        ? ('<div class="hint">主力轨迹：' + esc(zhProse(v.main_force_trajectory)) + '</div>')
        : '')
      + '</div>';
  }

  function renderSireExpand(data) {
    const ri = (data && data.research_intelligence) || {};
    const bundle = (data && data.evidence_bundle) || {};
    const items = (bundle.items || []).slice(0, 20);
    const cards = ((ri.routing || {}).role_cards) || [];
    const hyp = ri.stock_hypothesis || {};
    const quality = (data && data.research_quality) || {};
    const metrics = quality.metrics || {};
    const evHtml = items.length
      ? items.map((e) => {
          const q = esc(String(e.quality_status || ''));
          const lab = esc(String(e.label || e.asset_id || ''));
          const eid = esc(String(e.evidence_id || ''));
          const src = esc(String(e.source_module || ''));
          return '<li><span class="tag mono">' + lab + '</span> '
            + '<span class="hint">' + q + ' · ' + src + '</span> '
            + '<span class="hint" title="evidence_id">' + eid + '</span></li>';
        }).join('')
      : '<li class="hint">暂无证据投影</li>';
    const roleHtml = cards.length
      ? cards.map((c) => {
          const role = esc(String(c.role || ''));
          const st = esc(String(c.execution_status || c.skip_reason || ''));
          const supp = (c.supporting_evidence_ids || []).length;
          const opp = (c.opposing_evidence_ids || []).length;
          const conc = esc(zhProse(String(c.core_conclusion || '').slice(0, 80)));
          return '<li><strong>' + role + '</strong> '
            + '<span class="tag">' + st + '</span> '
            + '<span class="hint">支持' + supp + ' / 反向' + opp + '</span>'
            + (conc ? ('<div class="hint">' + conc + '</div>') : '')
            + '</li>';
        }).join('')
      : '<li class="hint">暂无角色卡</li>';
    const hypHtml = hyp.hypothesis_id
      ? ('<div class="hint">状态 <span class="tag">' + esc(String(hyp.status || ''))
        + '</span></div>'
        + '<div class="hint">论题：' + esc(zhProse(hyp.thesis || '')) + '</div>'
        + '<div class="hint">失效：' + esc(zhProse(hyp.invalidation || '')) + '</div>'
        + (hyp.reconcile
          ? ('<div class="hint">对账 as_of='
            + esc(String((hyp.reconcile && hyp.reconcile.as_of) || ''))
            + ' · checks='
            + esc(String(((hyp.reconcile && hyp.reconcile.checks) || []).length))
            + '</div>')
          : ''))
      : '<div class="hint">暂无个股假说</div>';
    const hist = (data && data.hypothesis_history) || [];
    const histHtml = hist.length
      ? ('<ul class="research-hyp-history">' + hist.slice(0, 8).map((h) => {
          const st = esc(String(h.status || ''));
          const ver = esc(String(h.version || ''));
          const when = esc(String(h.created_at || (h.reconcile && h.reconcile.as_of) || ''));
          const inv = esc(zhProse(String(h.invalidation || '').slice(0, 60)));
          return '<li><span class="tag">' + st + '</span> v' + ver
            + ' <span class="hint">' + when + '</span>'
            + (inv ? (' · ' + inv) : '')
            + '</li>';
        }).join('') + '</ul>')
      : '<div class="hint">暂无对账历史</div>';
    const qHtml = metrics.fact_traceability_rate != null
      ? ('<div class="hint">可追溯率 '
        + esc(String(Math.round(Number(metrics.fact_traceability_rate) * 100)))
        + '% · PIT违规 ' + esc(String(metrics.pit_violation_count || 0))
        + ' · 无证据拦截 ' + esc(String(metrics.no_evidence_block_count || 0))
        + ' · LLM ' + esc(String(metrics.llm_mode || 'rule_only'))
        + '</div>')
      : '';
    return '<details class="research-sire-expand">'
      + '<summary>证据 / 角色 / 假说 / 质量</summary>'
      + '<div class="research-sire-panels">'
      + '<section><h4>证据</h4><ul>' + evHtml + '</ul></section>'
      + '<section><h4>角色</h4><ul>' + roleHtml + '</ul></section>'
      + '<section><h4>假说</h4>' + hypHtml
      + '<h4>对账历史</h4>' + histHtml + '</section>'
      + (qHtml ? ('<section><h4>质量</h4>' + qHtml + '</section>') : '')
      + '</div></details>';
  }

  async function attachHypothesisHistory(data) {
    const symbol = String((data && data.symbol) || '').replace(/\D/g, '').slice(-6);
    if (!symbol || symbol.length !== 6) return data;
    try {
      const resp = await API.get(
        '/api/research/hypotheses?symbol=' + encodeURIComponent(symbol) + '&limit=8',
        { timeoutMs: 8000 },
      );
      const items = (resp && resp.hypotheses) || [];
      const next = Object.assign({}, data, { hypothesis_history: items });
      if (_lastData && String(_lastData.symbol || '').replace(/\D/g, '').slice(-6) === symbol) {
        renderResult(next);
      }
      return next;
    } catch (e) {
      return data;
    }
  }

  function resolveUniverseName(code, playbook) {
    const c = String(code || '').replace(/\D/g, '').slice(-6);
    if (!c) return '';
    const fromPb = (playbook && playbook.universe_names && playbook.universe_names[c])
      || (playbook && playbook.universe_names && playbook.universe_names[code]);
    if (fromPb) return String(fromPb);
    const ctx = _lastCtx || {};
    const maps = [ctx.stock_names, ctx.universe_names, ctx.name_map];
    for (let i = 0; i < maps.length; i++) {
      const m = maps[i];
      if (m && (m[c] || m[code])) return String(m[c] || m[code]);
    }
    if (ctx.stock_name && String(ctx.symbol || '').replace(/\D/g, '').slice(-6) === c) {
      return String(ctx.stock_name);
    }
    const items = (_lastDailyBoard && _lastDailyBoard.items) || [];
    const row = items.find((x) => String(x.symbol || '').replace(/\D/g, '').slice(-6) === c);
    if (row) {
      return String(row.name || (row.theme_ctx && row.theme_ctx.stock_name) || '');
    }
    return '';
  }

  function renderGateList(gates) {
    return (gates || []).map((g) => {
      const ok = !!g.ok;
      const sev = g.severity === 'hard' ? '硬' : '软';
      return '<li class="' + (ok ? 'gate-ok' : 'gate-bad') + '">'
        + '<span class="mono">' + esc(sev) + '</span> '
        + esc(zhGateName(g.name)) + '：' + esc(zhProse(g.detail || ''))
        + '</li>';
    }).join('');
  }

  function renderStrategyPlaybook(pb) {
    const p = pb || {};
    if (!p.action && !p.gates && !p.eligibility) return '';
    const action = p.action || 'watch';
    const tradeable = !!p.tradeable;
    const badgeCls = tradeable
      ? (action === 'enter' ? 'positive' : 'neutral')
      : 'negative';
    const elig = p.eligibility || {};
    const scale = p.research_scale || {};
    const exec = p.execution || {};
    const eligOk = elig.ok !== false;
    const eligCls = eligOk ? 'positive' : 'negative';
    const sizeMult = (scale.combined_size_mult != null
      ? scale.combined_size_mult
      : (scale.size_mult != null ? scale.size_mult : p.size_mult));
    const scaleZh = ({
      full: '满仓系数', reduce: '冲突降仓', light: '偏空缩放', watch: '观望', veto: '否决',
    })[scale.scale_action] || (scale.scale_action || '—');
    const eligGates = renderGateList(elig.gates || []);
    const scaleGates = renderGateList(scale.gates || []);
    const gates = (!elig.gates && !scale.gates) ? renderGateList(p.gates) : '';
    const universe = (p.universe || []).map((c) => {
      const role = (p.universe_roles && p.universe_roles[c]) || '';
      const roleZh = STRUCT_ZH[role] || role;
      const name = resolveUniverseName(c, p);
      return '<span class="tag mono">' + esc(c)
        + (name ? (' ' + esc(name)) : '')
        + (roleZh ? (' · ' + esc(roleZh)) : '') + '</span>';
    }).join(' ');
    const entries = (p.entry_rules || exec.entry_rules || [])
      .map((x) => '<li>' + esc(zhProse(x)) + '</li>').join('');
    const exits = (p.exit_rules || exec.exit_rules || [])
      .map((x) => '<li>' + esc(zhProse(x)) + '</li>').join('');
    const metrics = (p.metrics || exec.metrics || [])
      .map((m) => '<span class="tag">' + esc(zhMetric(m)) + '</span>').join(' ');
    const tier = elig.tier || exec.tier || '';
    const fundAlign = fundAlignHint(elig.fund_align || exec.fund_align || {});
    const fundOk = !(elig.fund_align && elig.fund_align.skip);
    const auctionTxt = auctionHint(exec);
    const aMode = exec.auction_mode || '';
    const auctionCls = (aMode === 'extreme' || (aMode === 'weak' && exec.auction_ok === false))
      ? 'negative'
      : (aMode === 'strong' ? 'neutral' : (aMode === 'sweet' ? 'positive' : 'neutral'));
    return '<div class="research-strategy">'
      + '<div class="research-symbol-head">'
      + '<strong>策略剧本</strong>'
      + '<span class="badge ' + badgeCls + '">' + esc(ACTION_ZH[action] || action) + '</span>'
      + '<span class="hint">仓位≤' + esc(String(((p.max_position_pct || 0) * 100).toFixed(0))) + '%'
      + ' · 持有≤' + esc(String(p.holding_horizon_days || '')) + '日'
      + (sizeMult != null ? (' · 合成×' + esc(String(sizeMult))) : '')
      + '</span>'
      + '</div>'
      + '<div class="research-playbook-layers">'
      + '<div class="research-layer">'
      + '<span class="badge ' + (tier === 'A' ? 'positive' : (tier === 'C' ? 'negative' : 'neutral')) + '">'
      + '主线档位 ' + esc(tier || '—') + '</span>'
      + '<span class="badge ' + (fundOk ? 'positive' : 'negative') + '">资金对齐</span>'
      + (fundAlign ? '<span class="hint">' + esc(fundAlign) + '</span>' : '')
      + '<span class="badge ' + auctionCls + '">竞价甜区</span>'
      + '<span class="hint">' + esc(auctionTxt) + '</span>'
      + '</div>'
      + '<div class="research-layer">'
      + '<span class="badge ' + eligCls + '">选题资格</span>'
      + (p.one_day_tour ? '<span class="tag">一日游·禁入</span>' : '')
      + (elig.leader_only ? '<span class="tag">只做龙头</span>' : '')
      + (elig.failed && elig.failed.length
        ? '<span class="hint">失败：' + esc(elig.failed.map(zhGateName).join('、')) + '</span>'
        : '<span class="hint">' + (eligOk ? '通过' : '未通过') + '</span>')
      + (eligGates ? '<ul class="research-gates">' + eligGates + '</ul>' : '')
      + '</div>'
      + '<div class="research-layer">'
      + '<span class="badge neutral">研究缩放</span>'
      + '<span class="hint">' + esc(scaleZh)
      + (sizeMult != null ? (' · ×' + esc(String(sizeMult))) : '')
      + '</span>'
      + (scaleGates ? '<ul class="research-gates">' + scaleGates + '</ul>' : '')
      + '</div>'
      + '<div class="research-layer research-layer-t1">'
      + '<span class="badge neutral">T+1 执行</span>'
      + '<span class="hint">' + esc(zhProse((exec.t1_ops && exec.t1_ops.headline)
        || '浮盈≥5%兑现 · 浮亏≤-6%止损 · 半日转弱清仓')) + '</span>'
      + renderT1Ops(exec.t1_ops)
      + '</div>'
      + '</div>'
      + (universe ? '<div class="research-ctx-tags">结构池 ' + universe + '</div>' : '')
      + (gates ? '<ul class="research-gates">' + gates + '</ul>' : '')
      + (entries ? '<div class="hint"><b>入场</b></div><ul class="research-rules">' + entries + '</ul>' : '')
      + (exits ? '<div class="hint"><b>退出</b></div><ul class="research-rules">' + exits + '</ul>' : '')
      + (metrics ? '<div class="hint">评估指标 ' + metrics + '</div>' : '')
      + (p.kill_criteria ? '<div class="hint">失效：' + esc(zhProse(p.kill_criteria)) + '</div>' : '')
      + '</div>';
  }

  function renderT1Ops(ops) {
    const o = ops || {};
    const phases = o.phases || [];
    if (!phases.length) return '';
    const checklist = (o.checklist || [])
      .map((x) => '<li>' + esc(zhProse(x)) + '</li>').join('');
    const body = phases.map((ph) => {
      const steps = (ph.steps || [])
        .map((s) => '<li>' + esc(zhProse(s)) + '</li>').join('');
      return '<details class="research-t1-phase" open>'
        + '<summary>' + esc(zhProse(ph.title || ph.id || '')) + '</summary>'
        + '<ul class="research-rules">' + steps + '</ul>'
        + '</details>';
    }).join('');
    return '<div class="research-t1-ops">'
      + body
      + (checklist
        ? '<div class="hint"><b>当日清单</b></div><ul class="research-rules research-t1-check">'
          + checklist + '</ul>'
        : '')
      + '</div>';
  }

  function auditBadgeClass(grade, readiness) {
    if (grade === 'F' || readiness === 'blocked') return 'negative';
    if (grade === 'C' || grade === 'B') return 'neutral';
    return 'positive';
  }

  function renderBacktestConfig(cfg) {
    const config = cfg || {};
    const a = config.analysis || {};
    const meta = config.meta || {};
    if (!config.strategy_type && !a.verdict && !a.grade) return '';
    const grade = a.grade || a.fit || '';
    const gradeZh = a.grade_zh || a.fit_zh || BT_FIT_ZH[grade] || grade;
    const readyZh = a.readiness_zh || '';
    const stratZh = a.strategy_zh || STRATEGY_ZH[config.strategy_type] || config.strategy_type || '无执行引擎';
    const badgeCls = auditBadgeClass(grade, a.readiness);
    const scorePct = (a.score != null && a.score !== '')
      ? (Math.round(Number(a.score) * 100) + '%')
      : '';
    const action = String((config.risk_constraints || {}).action || '');
    const actionZh = ACTION_ZH[action] || zhProse(action) || '—';
    const btQ = meta.bt_question || '';
    const btQZh = BT_Q_ZH[btQ] || btQ;
    const observe = !!meta.observe_only || action === 'watch' || a.executable === false;
    const primaryZh = PRIMARY_ACC_ZH[meta.primary_acceptance] || meta.primary_acceptance || '';
    const gate = meta.horizon_engine_gate || {};
    const applied = (meta.upgrades_applied || []).map((id) => (
      '<span class="tag bt-applied">' + esc(UPGRADE_ID_ZH[id] || id) + '</span>'
    )).join(' ');
    const legs = meta.acceptance_legs || {};
    const legRows = Object.keys(legs).map((k) => (
      '<div class="bt-leg">'
      + '<span class="bt-leg-k">' + esc(ACCEPT_LEG_ZH[k] || k) + '</span>'
      + '<span class="bt-leg-v">' + esc(ACCEPT_CH_ZH[legs[k]] || legs[k]) + '</span>'
      + '</div>'
    )).join('');
    const killRules = (meta.kill_rules || []).map((r) => {
      const id = r.id || '';
      const op = r.op || '';
      const extra = r.window != null ? (' · N=' + r.window)
        : (r.value != null ? (' · ' + r.value)
          : (r.values ? (' · ' + (r.values || []).slice(0, 3).join('/')) : ''));
      return '<li><span class="mono">' + esc(id) + '</span> '
        + esc(op) + esc(String(extra)) + '</li>';
    }).join('');
    const dimRows = (a.dims || a.layers || []).map((d) => {
      const ok = d.ok !== false && d.score !== 0;
      return '<div class="bt-dim ' + (ok ? 'ok' : 'bad') + '">'
        + '<div class="bt-dim-head">'
        + '<span class="bt-dim-mark">' + (ok ? '过' : '缺') + '</span>'
        + '<strong>' + esc(zhProse(d.label || d.title || d.id || '')) + '</strong>'
        + '</div>'
        + '<p>' + esc(zhProse(d.detail || d.body || '')) + '</p>'
        + '</div>';
    }).join('');
    const remaining = (a.upgrades || []).filter((u) => {
      const appliedSet = meta.upgrades_applied || [];
      return !appliedSet.includes(u.id);
    });
    const upgrades = remaining.map((u, i) => (
      '<li class="bt-upgrade">'
      + '<span class="mono">P' + esc(String(u.priority != null ? u.priority : (i + 1))) + '</span> '
      + '<strong>' + esc(zhProse(u.title || '')) + '</strong>'
      + (u.owner ? '<span class="hint"> · ' + esc(u.owner) + '</span>' : '')
      + '<p>' + esc(zhProse(u.body || '')) + '</p>'
      + '</li>'
    )).join('');
    const machine = '<details class="bt-machine">'
      + '<summary>机读参数（带入回测用）</summary>'
      + '<p class="hint">' + esc(zhProse(a.machine_hint || '观察态或等级未到 A/B 前，勿用曲线改仓位。')) + '</p>'
      + '<dl>'
      + '<dt>策略键</dt><dd><code>' + esc(config.strategy_type || '') + '</code></dd>'
      + '<dt>参数</dt><dd><code>' + esc(JSON.stringify(config.strategy_params || {})) + '</code></dd>'
      + (config.factor_weights && Object.keys(config.factor_weights).length
        ? '<dt>因子</dt><dd><code>' + esc(JSON.stringify(config.factor_weights)) + '</code></dd>'
        : '')
      + (config.risk_constraints
        ? '<dt>风控</dt><dd><code>' + esc(JSON.stringify(config.risk_constraints)) + '</code></dd>'
        : '')
      + (meta.factor_meta && Object.keys(meta.factor_meta).length
        ? '<dt>因子层</dt><dd><code>' + esc(JSON.stringify(meta.factor_meta)) + '</code></dd>'
        : '')
      + '</dl></details>';
    return '<div class="backtest-config">'
      + '<div class="research-symbol-head">'
      + '<strong>回测台审计</strong>'
      + '<span class="badge ' + badgeCls + '">' + esc(grade || '—')
      + (gradeZh ? (' · ' + esc(gradeZh)) : '') + '</span>'
      + (readyZh ? '<span class="badge neutral">' + esc(readyZh) + '</span>' : '')
      + (observe
        ? '<span class="badge negative">观察态·不下单</span>'
        : '<span class="badge positive">可执行导出</span>')
      + (scorePct ? '<span class="hint">就绪 ' + esc(scorePct) + '</span>' : '')
      + '</div>'
      + '<p class="hint">用「能不能做成可证伪回测」反过来评价多角色研究；已落地升级见下方标签，剩余清单才是下一轮改代码的方向。</p>'
      + (a.verdict
        ? '<div class="bt-audit-verdict"><p>' + esc(zhProse(a.verdict)) + '</p></div>'
        : '')
      + '<div class="bt-audit-meta">'
      + '<div class="hint">引擎 <b>' + esc(stratZh) + '</b>'
      + ' · 动作 <b>' + esc(actionZh) + '</b>'
      + (btQZh ? (' · 回测问题 <b>' + esc(btQZh) + '</b>') : '')
      + (primaryZh ? (' · ' + esc(primaryZh)) : '')
      + '</div>'
      + (gate.triggered
        ? '<div class="hint bt-gate-note">门禁：' + esc(zhProse(gate.reason || (gate.from + '→' + gate.to))) + '</div>'
        : '')
      + '</div>'
      + (applied
        ? '<div class="research-ctx-tags bt-applied-row"><span class="hint">已落地</span> ' + applied + '</div>'
        : '')
      + (legRows ? '<div class="bt-legs"><div class="hint"><b>验收分轨</b></div>' + legRows + '</div>' : '')
      + (killRules
        ? '<details class="bt-kill" open><summary>可执行停机规则</summary>'
          + '<ul class="research-rules">' + killRules + '</ul></details>'
        : '')
      + (dimRows ? '<div class="bt-dims">' + dimRows + '</div>' : '')
      + (upgrades
        ? '<div class="bt-upgrades"><div class="hint"><b>仍待升级</b>（未落地）</div>'
          + '<ol class="bt-upgrade-list">' + upgrades + '</ol></div>'
        : '<div class="hint bt-upgrades-done">审计清单项已全部落地或无需再改。</div>')
      + machine
      + '</div>';
  }

  function pePbHint(analysts) {
    const fund = (analysts || []).find((a) => a.role === 'fundamentals');
    if (!fund) return '';
    const d = fund.data || {};
    if (d.valuation_missing || d.field_anomaly) {
      const bits = [];
      if (d.pe == null || !(Number(d.pe) > 0)) bits.push('市盈率不可用');
      if (d.pb == null || !(Number(d.pb) > 0)) bits.push('市净率不可用');
      if (!bits.length) return '';
      return '<span class="hint research-field-warn" title="亏损股常无市盈率；已跳过绝对估值判断">'
        + '估值提示：' + esc(bits.join(' · ')) + '</span>';
    }
    return '';
  }

  function renderEvidenceBar(quality) {
    return '<div class="research-evidence-bar" role="list" aria-label="证据质量">'
      + DQ_KEYS.map(({ key, label }) => {
        const q = (quality && quality[key]) || {};
        const st = q.status || 'unknown';
        const ok = st === 'ok';
        const stZh = DQ_STATUS_ZH[st] || st || '未知';
        const err = q.error ? (DQ_ERR_ZH[q.error] || q.error) : '';
        const title = label + '：' + stZh + (err ? (' · ' + err) : '');
        return '<span class="research-dq-chip ' + (ok ? 'ok' : 'bad') + '" role="listitem" title="'
          + esc(title) + '">'
          + '<i class="research-dq-dot" aria-hidden="true"></i>'
          + esc(label)
          + '<span class="research-dq-st">' + esc(stZh) + '</span>'
          + '</span>';
      }).join('')
      + '</div>';
  }

  function renderCtxTags(ctx) {
    if (!ctx) return '';
    const bits = [];
    if (ctx.theme_name) bits.push('<span class="tag">' + esc(ctx.theme_name) + '</span>');
    if (ctx.role_zh) bits.push('<span class="tag">' + esc(ctx.role_zh) + '</span>');
    if (ctx.source) bits.push('<span class="hint">' + esc(ctx.source) + '</span>');
    if (!bits.length) return '';
    return '<div class="research-ctx-tags">' + bits.join(' ') + '</div>';
  }

  function renderRoles(analysts, quality) {
    const list = analysts || [];
    if (!list.length) return '<p class="hint">暂无角色结论</p>';
    return '<div class="research-roles">'
      + list.map((a) => {
        // 角色结论默认展开，四段判断才能直接看见。
        const open = ' open';
        const verdict = (a.data && a.data.verdict) ? zhProse(a.data.verdict) : '';
        const body = esc(zhProse(a.summary || '')).replace(/\n/g, '<br>');
        return '<details class="research-role"' + open + '>'
          + '<summary><span class="analyst-role">' + esc(zhRole(a.role)) + '</span>'
          + '<span class="hint">' + esc(((a.confidence || 0) * 100).toFixed(0) + '%') + '</span>'
          + (verdict ? '<span class="analyst-verdict">' + esc(verdict) + '</span>' : '')
          + '</summary>'
          + '<div class="analyst-summary">' + body + '</div>'
          + '<div class="analyst-signals">'
          + (a.signals || []).map((s) => '<span class="signal">' + esc(zhTag(s)) + '</span>').join('')
          + '</div>'
          + (a.risks && a.risks.length
            ? '<div class="analyst-risks">' + a.risks.map((r) => '<span class="risk">' + esc(zhTag(r)) + '</span>').join('') + '</div>'
            : '')
          + dqHint(a.role, quality)
          + '</details>';
      }).join('')
      + '</div>';
  }

  function renderActions(data) {
    const cfg = data.backtest_config || {};
    const a = cfg.analysis || {};
    const meta = cfg.meta || {};
    const hasBt = !!cfg.strategy_type;
    const canTradeBt = hasBt && a.executable !== false && !meta.observe_only
      && !['watch', 'veto'].includes(String((cfg.risk_constraints || {}).action || ''));
    const btTitle = !hasBt
      ? '暂无可回测配置'
      : (canTradeBt ? '' : '观察态/不可执行：只审计不带入下单回测');
    return '<div class="research-actions">'
      + '<button type="button" class="btn primary" id="research-act-verify">写入明日验证</button>'
      + '<button type="button" class="btn" id="research-act-theme">跳转题材雷达</button>'
      + '<button type="button" class="btn" id="research-act-backtest"'
      + (canTradeBt ? '' : (' disabled title="' + esc(btTitle) + '"'))
      + '>带入回测</button>'
      + '<button type="button" class="btn" id="research-act-export-md">导出 MD</button>'
      + '<button type="button" class="btn" id="research-act-export-json">导出 JSON</button>'
      + '<span class="hint" id="research-act-msg" role="status"></span>'
      + '</div>';
  }

  function bindActionButtons() {
    const verifyBtn = $('#research-act-verify');
    const themeBtn = $('#research-act-theme');
    const btBtn = $('#research-act-backtest');
    const mdBtn = $('#research-act-export-md');
    const jsonBtn = $('#research-act-export-json');
    if (verifyBtn) verifyBtn.addEventListener('click', writeVerify);
    if (themeBtn) themeBtn.addEventListener('click', jumpTheme);
    if (btBtn) btBtn.addEventListener('click', jumpBacktest);
    if (mdBtn) mdBtn.addEventListener('click', () => { exportResearchSummary('markdown'); });
    if (jsonBtn) jsonBtn.addEventListener('click', () => { exportResearchSummary('json'); });
  }

  function downloadText(filename, text, mime) {
    try {
      const blob = new Blob([text], { type: mime || 'text/plain;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => { try { URL.revokeObjectURL(url); } catch (e) { /* ignore */ } }, 500);
      return true;
    } catch (e) {
      return false;
    }
  }

  async function exportResearchSummary(format) {
    const data = _lastData || {};
    const symbol = String(data.symbol || ($('#research-symbol') && $('#research-symbol').value) || '')
      .replace(/\D/g, '').slice(-6);
    if (!symbol || symbol.length !== 6) {
      setActMsg('请先完成一次研究', true);
      return;
    }
    const fmt = format === 'json' ? 'json' : 'markdown';
    setActMsg('导出中…');
    try {
      let qs = '/api/research/export?symbol=' + encodeURIComponent(symbol)
        + '&format=' + encodeURIComponent(fmt);
      const ctx = _lastCtx || {};
      if (ctx.theme_name) qs += '&theme_name=' + encodeURIComponent(ctx.theme_name);
      if (ctx.structure_role) qs += '&structure_role=' + encodeURIComponent(ctx.structure_role);
      const resp = await API.get(qs, { timeoutMs: 60000 });
      if (!resp || resp.error || resp.ok === false) {
        setActMsg((resp && resp.error) || '导出失败', true);
        return;
      }
      if (fmt === 'json') {
        const body = JSON.stringify(resp.export || resp, null, 2);
        if (!downloadText('research_' + symbol + '.json', body, 'application/json;charset=utf-8')) {
          setActMsg('浏览器下载失败', true);
          return;
        }
      } else {
        const md = String(resp.markdown || '');
        if (!md) {
          setActMsg('空 Markdown', true);
          return;
        }
        if (!downloadText('research_' + symbol + '.md', md, 'text/markdown;charset=utf-8')) {
          setActMsg('浏览器下载失败', true);
          return;
        }
      }
      setActMsg('已导出 ' + fmt);
    } catch (e) {
      setActMsg('导出失败: ' + String((e && e.message) || e), true);
    }
  }

  function setActMsg(text, bad) {
    const el = $('#research-act-msg');
    if (!el) return;
    el.textContent = text || '';
    el.classList.toggle('error', !!bad);
  }

  async function writeVerify() {
    const data = _lastData;
    if (!data || !data.symbol) {
      setActMsg('请先完成一次研究', true);
      return;
    }
    const draft = data.hypothesis_draft;
    let body;
    if (draft && draft.universe) {
      body = Object.assign({}, draft);
    } else {
      const symbol = String(data.symbol).replace(/\D/g, '').slice(-6) || data.symbol;
      const ctx = _lastCtx || {};
      const caseObj = data.case || {};
      const hyp = data.hypothesis || {};
      const rec = data.recommendation || 'neutral';
      body = {
        theme_id: caseObj.theme_id || ctx.theme_id || ctx.theme_name || symbol,
        theme_name: caseObj.theme_label || ctx.theme_name || symbol,
        hypothesis: hyp.thesis || (symbol + ' 研究结论=' + rec + ' → 可证伪验证'),
        universe: [symbol],
        metric: hyp.metric === 'next_close_premium' || hyp.metric === 'next_open_premium' || hyp.metric === 'promote'
          ? hyp.metric : 'next_close_premium',
        track: hyp.track || ('research_' + (caseObj.case_type || 'trend')),
        prefer_structure: false,
        meta: {
          source: 'research',
          recommendation: rec,
          confidence: data.confidence,
          case_type: caseObj.case_type,
          structure_role: caseObj.structure_role,
          horizon_days: hyp.horizon_days || caseObj.holding_horizon_days,
          kill: hyp.kill || caseObj.kill_criteria,
          theme: ctx,
        },
      };
    }
    setActMsg('写入验证假设…');
    try {
      const res = await API.post('/api/theme/verify', body, { timeoutMs: 15000 });
      const id = (res.hypothesis && res.hypothesis.id) || '';
      setActMsg('已写入 · ' + (id || 'ok') + ' · ' + (body.track || ''));
      if (typeof toast === 'function') toast('已写入研究验证' + (id ? ' ' + id : ''));
      if (window.ThemeRadar && typeof window.ThemeRadar.loadVerifyPanel === 'function') {
        window.ThemeRadar.loadVerifyPanel();
      }
    } catch (e) {
      setActMsg('写入失败：' + ((e && e.message) || e), true);
    }
  }

  function jumpTheme() {
    const ctx = _lastCtx || {};
    const symbol = (_lastData && _lastData.symbol) || ($('#research-symbol') && $('#research-symbol').value) || '';
    const code = String(symbol).replace(/\D/g, '').slice(-6);
    if (window.VibeNav && typeof window.VibeNav.show === 'function') {
      window.VibeNav.show('theme_radar');
    } else {
      const nav = document.querySelector('[data-view="theme_radar"]');
      if (nav) nav.click();
    }
    setTimeout(() => {
      if (code && window.ThemeRadar && typeof window.ThemeRadar.fillMineCode === 'function') {
        window.ThemeRadar.fillMineCode(code);
      } else if (code) {
        const mine = document.getElementById('theme-mine-code');
        if (mine) mine.value = code;
      }
      if (ctx.theme_name) {
        const themeInput = document.getElementById('theme-verify-theme')
          || document.getElementById('theme-mine-theme');
        if (themeInput && !themeInput.value) themeInput.value = ctx.theme_name;
      }
      const verifyPanel = document.getElementById('theme-verify-stats')
        || document.getElementById('theme-verify-table');
      if (verifyPanel && verifyPanel.scrollIntoView) {
        verifyPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
      if (window.ThemeRadar && typeof window.ThemeRadar.loadVerifyPanel === 'function') {
        window.ThemeRadar.loadVerifyPanel();
      }
    }, 80);
  }

  function jumpBacktest() {
    const data = _lastData;
    const cfg = (data && data.backtest_config) || {};
    const symbol = (cfg.symbol || (data && data.symbol) || '').toString();
    if (window.VibeNav && typeof window.VibeNav.show === 'function') {
      window.VibeNav.show('backtest');
    } else {
      const nav = document.querySelector('[data-view="backtest"]');
      if (nav) nav.click();
    }
    setTimeout(() => {
      const codeEl = document.getElementById('bt-code');
      if (codeEl && symbol) codeEl.value = String(symbol).replace(/\D/g, '').slice(-6) || symbol;
      if (cfg.strategy_type) {
        const st = document.getElementById('bt-strategy') || document.getElementById('bt-strategy-type');
        if (st) st.value = cfg.strategy_type;
      }
      if (cfg.strategy_params && typeof cfg.strategy_params === 'object') {
        const paramsEl = document.getElementById('bt-params');
        if (paramsEl) {
          try { paramsEl.value = JSON.stringify(cfg.strategy_params); } catch (e) { /* ignore */ }
        }
      }
      setActMsg('已带入回测表单');
    }, 80);
  }

  function renderResult(data) {
    const result = $('#research-result');
    if (!result) return;
    _lastData = data;
    if (data && data.theme_ctx && typeof data.theme_ctx === 'object') {
      _lastCtx = Object.assign({}, _lastCtx || {}, data.theme_ctx, {
        symbol: data.symbol || (_lastCtx && _lastCtx.symbol) || '',
      });
    }
    const quality = data.data_quality || {};
    const rec = recLabel(data);
    const conf = ((data.confidence || 0) * 100).toFixed(0);
    const configHtml = renderBacktestConfig(data.backtest_config);

    setHTML(result, `
      <div class="research-ops">
        <div class="research-symbol-card">
          <div class="research-symbol-head">
            <span class="research-symbol-code mono">${esc(data.symbol || '')}</span>
            <span class="badge ${esc(rec.cls)}">${esc(rec.text)}</span>
            <span class="confidence">置信度 ${esc(conf)}%</span>
            ${pePbHint(data.analysts)}
          </div>
          ${renderFinalVerdict(data)}
          ${renderSireExpand(data)}
          ${renderCaseCard(data.case)}
          ${renderCtxTags(_lastCtx)}
          <p class="research-manager-line">${esc(managerLine(data))}</p>
        </div>
        ${renderEvidenceBar(quality)}
        ${renderTracks(data.tracks, data.conflicts)}
        ${renderStrategyPlaybook(data.strategy_playbook)}
        ${renderHypothesis(data.hypothesis)}
        ${configHtml}
        ${renderActions(data)}
        <h3 class="research-roles-title">角色结论</h3>
        ${renderRoles(data.analysts, quality)}
      </div>
    `);
    bindActionButtons();
  }

  async function runResearch(symbolOpt) {
    const btn = $('#research-run');
    const input = $('#research-symbol');
    const result = $('#research-result');
    if (!btn || !input || !result) return;

    const symbol = (symbolOpt || input.value || '').trim();
    if (!symbol) {
      setHTML(result, '<p class="hint">请输入股票代码</p>');
      return;
    }
    input.value = symbol;

    const llmToggle = ensureLLMToggle(btn);
    const modeEl = ensureModeSelect(btn);
    const mode = (modeEl && modeEl.value) || 'standard';
    const llmEnabled = llmToggle.checked ? '1' : '0';
    const asyncDeep = mode === 'deep';
    btn.disabled = true;
    btn.textContent = '分析中…';
    const waitHint = asyncDeep
      ? '正在提交深度研究任务…'
      : (llmEnabled === '1'
        ? '正在执行多角色研究（已开 LLM 增强，通常 20–90 秒）…'
        : '正在执行多角色研究（规则引擎，通常数秒）…');
    setHTML(result, '<p class="hint">' + waitHint + '</p>');

    try {
      const timeoutMs = llmEnabled === '1' || asyncDeep ? 120000 : 45000;
      let ctx = _lastCtx || {};
      const code6 = String(symbol).replace(/\D/g, '').slice(-6);
      if ((!ctx.theme_name && !ctx.lifecycle) && _lastDailyBoard && _lastDailyBoard.items) {
        const row = _lastDailyBoard.items.find((x) => x.symbol === code6 || x.symbol === symbol);
        if (row && row.theme_ctx) {
          ctx = Object.assign({}, row.theme_ctx, {
            symbol: symbol,
            theme_name: row.theme_name || row.theme_ctx.theme_name,
            role_zh: row.role_zh || ctx.role_zh,
            structure_role: row.structure_role || ctx.structure_role,
            source: row.source || ctx.source,
          });
          _lastCtx = ctx;
        }
      }
      let qs = '/api/research?symbol=' + encodeURIComponent(symbol)
        + '&llm=' + llmEnabled
        + '&mode=' + encodeURIComponent(mode);
      if (asyncDeep) qs += '&async=1';
      if (ctx.theme_name) qs += '&theme_name=' + encodeURIComponent(ctx.theme_name);
      if (ctx.theme_id) qs += '&theme_id=' + encodeURIComponent(ctx.theme_id);
      if (ctx.role_zh) qs += '&role_zh=' + encodeURIComponent(ctx.role_zh);
      if (ctx.structure_role) qs += '&structure_role=' + encodeURIComponent(ctx.structure_role);
      if (ctx.lifecycle) qs += '&lifecycle=' + encodeURIComponent(ctx.lifecycle);
      if (ctx.source && ctx.source !== 'api') qs += '&source=' + encodeURIComponent(ctx.source);
      if (ctx.leader_code) qs += '&leader_code=' + encodeURIComponent(ctx.leader_code);
      if (ctx.core) {
        const core = Array.isArray(ctx.core) ? ctx.core.join(',') : String(ctx.core);
        if (core) qs += '&core=' + encodeURIComponent(core);
      }
      if (ctx.universe_tradeable) {
        const uni = Array.isArray(ctx.universe_tradeable)
          ? ctx.universe_tradeable.join(',')
          : String(ctx.universe_tradeable);
        if (uni) qs += '&universe_tradeable=' + encodeURIComponent(uni);
      }
      if (ctx.fund_pos_streak != null && ctx.fund_pos_streak !== '') {
        qs += '&fund_pos_streak=' + encodeURIComponent(String(ctx.fund_pos_streak));
      }
      if (ctx.fund_score != null && ctx.fund_score !== '') {
        qs += '&fund_score=' + encodeURIComponent(String(ctx.fund_score));
      }
      if (ctx.streak != null && ctx.streak !== '') {
        qs += '&streak=' + encodeURIComponent(String(ctx.streak));
      }
      if (ctx.present_streak != null && ctx.present_streak !== '') {
        qs += '&present_streak=' + encodeURIComponent(String(ctx.present_streak));
      }
      if (ctx.persist_score != null && ctx.persist_score !== '') {
        qs += '&persist_score=' + encodeURIComponent(String(ctx.persist_score));
      }
      if (ctx.asof) qs += '&asof=' + encodeURIComponent(String(ctx.asof));
      if (ctx.continuation_verdict) {
        qs += '&continuation_verdict=' + encodeURIComponent(ctx.continuation_verdict);
      }
      if (ctx.one_day_tour === true || ctx.one_day_tour === '1') {
        qs += '&one_day_tour=1';
      }
      if (ctx.structure_role === 'core' || ctx.role_zh === '中军') {
        qs += '&leader_only=0';
      }
      const data = await API.get(qs, { timeoutMs });
      if (data.error) {
        setHTML(result, '<p class="error">' + esc(data.error) + '</p>');
        return;
      }
      // deep + async：轮询任务直到完成
      if (data.async && data.task_id) {
        const taskId = String(data.task_id);
        setHTML(result, '<p class="hint">深度研究任务已提交：'
          + esc(taskId) + '，正在等待…</p>');
        let finalPayload = null;
        for (let i = 0; i < 60; i++) {
          await new Promise((r) => setTimeout(r, 1500));
          const st = await API.get(
            '/api/research/task?task_id=' + encodeURIComponent(taskId),
            { timeoutMs: 15000 },
          );
          const task = (st && st.task) || {};
          const status = String(task.status || '');
          if (status === 'completed' && task.result) {
            finalPayload = task.result.research || task.result;
            break;
          }
          if (status === 'failed' || status === 'cancelled' || status === 'interrupted') {
            setHTML(result, '<p class="error">深度研究'
              + esc(status) + ': ' + esc(String(task.error || '')) + '</p>');
            return;
          }
          setHTML(result, '<p class="hint">深度研究进行中… '
            + esc(status || 'running') + ' · '
            + esc(String(Math.round(Number(task.progress || 0) * 100))) + '%</p>');
        }
        if (!finalPayload) {
          setHTML(result, '<p class="error">深度研究超时，可稍后用任务 ID 查询：'
            + esc(taskId) + '</p>');
          return;
        }
        renderResult(finalPayload);
        attachHypothesisHistory(finalPayload);
        return;
      }
      renderResult(data);
      attachHypothesisHistory(data);
    } catch (e) {
      const raw = String((e && e.message) || e || '');
      const msg = (/aborted|超时/i.test(raw))
        ? '研究超时：可先关闭「LLM 增强」用规则分析，或检查设置页大模型连通'
        : raw;
      setHTML(result, '<p class="error">研究请求失败: ' + esc(msg) + '</p>');
    } finally {
      btn.disabled = false;
      btn.textContent = '开始研究';
    }
  }

  function consumeIncomingCtx() {
    const ctx = readCtx();
    if (!ctx || !ctx.symbol) return false;
    _lastCtx = ctx;
    clearCtx();
    const input = $('#research-symbol');
    if (input) input.value = String(ctx.symbol).replace(/\D/g, '').slice(-6) || ctx.symbol;
    const tagBox = $('#research-ctx-banner');
    if (tagBox) {
      const bits = [];
      if (ctx.theme_name) bits.push(ctx.theme_name);
      if (ctx.role_zh) bits.push(ctx.role_zh);
      setHTML(tagBox, bits.length
        ? '<span class="hint">来自题材：</span> ' + bits.map((b) => '<span class="tag">' + esc(b) + '</span>').join(' ')
        : '');
    }
    return true;
  }

  function setDailyMsg(text, isErr) {
    const el = $('#research-daily-msg');
    if (!el) return;
    el.className = isErr ? 'error' : 'hint';
    el.textContent = text || '';
  }

  function _dailyBoardModeZh(mode) {
    if (mode === 'focus_streak3') return '焦点池·连3优先';
    if (mode === 'focus_streak3_untradeable') return '焦点·连3·今日无可交易';
    if (mode === 'focus') return '焦点池·连≥3';
    if (mode === 'focus_untradeable') return '焦点池·今日无可交易';
    if (mode === 'watch_untradeable') return '观察池·今日无可交易';
    if (mode === 'watch') return '观察池·连<3';
    return '评分板';
  }

  function _dimTitle(dims) {
    const d = dims || {};
    return DIM_ORDER.map((k) => (DIM_ZH[k] || k) + ':' + (d[k] != null ? Number(d[k]).toFixed(0) : '—')).join(' ');
  }

  function renderDailyBoard(board) {
    const tbl = $('#research-daily-table');
    const meta = $('#research-daily-meta');
    const summary = $('#research-daily-summary');
    if (!tbl) return;
    _lastDailyBoard = board || null;
    const items = (board && board.items) || [];
    const uni = (board && board.universe) || {};
    const rel = (board && board.reliability) || {};
    const mode = rel.board_mode || (items[0] && items[0].board_mode) || '';
    if (meta) {
      const bits = [];
      if (board && board.asof) bits.push('asof ' + board.asof);
      if (board && board.ladder_asof) bits.push('天梯 ' + board.ladder_asof);
      if (board && board.stale) bits.push('落后天梯');
      bits.push((board && board.cached) ? '缓存' : '新跑');
      if (board && board.elapsed_sec != null) bits.push(board.elapsed_sec + 's');
      bits.push(items.length + ' 只');
      if (rel.tradeable_n != null) bits.push('可做' + rel.tradeable_n);
      meta.textContent = bits.join(' · ');
    }
    if (summary) {
      const src = uni.sources || {};
      const enter = (uni.enter_labels || []).slice(0, 3).join('、') || '—';
      const drop = (uni.exit_labels || []).slice(0, 3).join('、') || '—';
      const handoff = (uni.handoff_labels || []).slice(0, 4).join('、') || '—';
      const deepN = rel.deep_ok_n != null
        ? rel.deep_ok_n
        : items.filter((x) => x.deep_digest || x.deep_report).length;
      const modeZh = _dailyBoardModeZh(mode);
      summary.textContent = modeZh
        + ' · 主线 ' + (uni.mainline_label || '—')
        + ' · 交接 ' + handoff
        + ' · 新进 ' + enter
        + ' · 退出 ' + drop
        + ' · 来源 主线' + (src.mainline || 0)
        + '/交接' + (src.handoff || 0)
        + '/持续' + (src.persist || 0)
        + ' · 深报' + deepN + '/' + items.length
        + ' · v6:连3优先·甜区开·T+1开/收卖 · 强开/极端不追 · 点行看六维与深报';
    }
    if (!items.length) {
      setHTML(tbl, '<tbody><tr><td class="hint">暂无评分行</td></tr></tbody>');
      return;
    }
    // 排布审计落地：首屏只留决策列；六维进 title，点行看深报
    const head = '<thead><tr>'
      + '<th>代码</th><th>名称</th><th>题材</th><th>角色</th><th>来源</th>'
      + '<th>连续</th><th>可做</th><th>题材</th><th>策略</th><th>综合</th>'
      + '<th>动作</th><th>深报</th>'
      + '</tr></thead>';
    const body = '<tbody>' + items.map((row) => {
      const dims = row.dimensions || {};
      const action = ACTION_ZH[row.strategy_action] || row.strategy_action || '—';
      const name = row.name || (row.theme_ctx && row.theme_ctx.stock_name) || '';
      const dig = row.deep_digest || {};
      let deepCell = '—';
      if (dig.ok || dig.summary) {
        const bits = [];
        if (dig.chip_phase) bits.push('CYQ:' + dig.chip_phase);
        if (dig.resonance_zh) bits.push(String(dig.resonance_zh).slice(0, 8));
        else if (dig.recent20_net_yi != null) bits.push('近20日' + dig.recent20_net_yi);
        deepCell = bits.length ? bits.join('/') : '有';
      }
      const streak = row.hitrate_streak != null
        ? row.hitrate_streak
        : ((row.theme_ctx && (row.theme_ctx.streak || row.theme_ctx.present_streak)) || '—');
      const focus = row.hitrate_streak3_sweet
        ? ' <span class="tag" title="校准：连续第3日命中更高">连3</span>'
        : (row.hitrate_focus
          ? ' <span class="tag" title="命中率闸 streak≥3">连≥3</span>'
          : '');
      const tradeable = !!row.tradeable;
      const tradeCell = tradeable
        ? '<span class="badge positive">可做</span>'
        : '<span class="badge negative">观察</span>';
      const themeDim = dims.theme != null ? Number(dims.theme).toFixed(0) : '—';
      const pbDim = dims.playbook != null ? Number(dims.playbook).toFixed(0) : '—';
      return '<tr data-symbol="' + esc(row.symbol) + '" title="' + esc(_dimTitle(dims)) + '">'
        + '<td class="mono">' + esc(row.symbol) + '</td>'
        + '<td>' + esc(name || '—') + focus + '</td>'
        + '<td>' + esc(row.theme_name || '—') + '</td>'
        + '<td>' + esc(row.role_zh || '—') + '</td>'
        + '<td><span class="tag">' + esc(SOURCE_ZH[row.source] || row.source || '—') + '</span></td>'
        + '<td class="mono">' + esc(String(streak)) + '</td>'
        + '<td>' + tradeCell + '</td>'
        + '<td class="dim-cell">' + esc(themeDim) + '</td>'
        + '<td class="dim-cell">' + esc(pbDim) + '</td>'
        + '<td class="composite-cell">' + esc(row.composite != null ? Number(row.composite).toFixed(1) : '—') + '</td>'
        + '<td>' + esc(action) + '</td>'
        + '<td class="hint" title="' + esc(dig.summary || '') + '">' + esc(deepCell) + '</td>'
        + '</tr>';
    }).join('') + '</tbody>';
    setHTML(tbl, head + body);
    tbl.querySelectorAll('tbody tr[data-symbol]').forEach((tr) => {
      tr.addEventListener('click', () => {
        tbl.querySelectorAll('tr.row-active').forEach((x) => x.classList.remove('row-active'));
        tr.classList.add('row-active');
        openDailyRow(tr.getAttribute('data-symbol'));
      });
    });
  }

  function renderDailyDeepReport(row) {
    const box = $('#research-daily-deep');
    if (!box) return;
    const rep = (row && (row.deep_report || row.deep_digest)) || null;
    if (!row || !rep) {
      box.style.display = 'none';
      setHTML(box, '');
      return;
    }
    const full = row.deep_report || {};
    const dig = row.deep_digest || {};
    const cap = full.capital_200d || {};
    const chip = full.chip_peaks || {};
    const res = full.theme_resonance || {};
    const title = (row.symbol || '') + ' ' + (row.name || '') + ' · 批研深报';
    let html = '<div class="trv3-card" style="padding:12px">';
    html += '<h4 style="margin:0 0 6px">' + esc(title) + '</h4>';
    html += '<p class="hint" style="margin:0 0 8px">'
      + esc(full.summary || dig.summary || '—')
      + '</p>';
    html += '<div class="research-ctx-tags" style="margin-bottom:8px">';
    html += '<span class="tag">200日资金 '
      + esc(cap.status || dig.capital_status || '—') + '</span> ';
    if (cap.main_net_sum_yi != null) {
      html += '<span class="tag">累计' + esc(cap.main_net_sum_yi) + '亿</span> ';
    }
    if (cap.recent20_net_yi != null) {
      html += '<span class="tag">近20日' + esc(cap.recent20_net_yi) + '亿</span> ';
    }
    if (cap.main_pos_streak != null) {
      html += '<span class="tag">连续+' + esc(cap.main_pos_streak) + '日</span> ';
    }
    html += '<span class="tag">筹码 '
      + esc(chip.phase || dig.chip_phase || chip.status || dig.chip_status || '—')
      + '</span> ';
    if (chip.slope_pct != null || dig.chip_slope_pct != null) {
      html += '<span class="tag">峰移'
        + esc(chip.slope_pct != null ? chip.slope_pct : dig.chip_slope_pct)
        + '</span> ';
    }
    html += '<span class="tag">'
      + esc(res.resonance_zh || dig.resonance_zh || '共振—')
      + '</span>';
    html += '</div>';
    html += '<p class="hint" style="margin:0">'
      + esc(full.disclaimer || '研究推断≠买卖建议；CYQ≠真实持仓')
      + ' · ' + esc(full.intent_flag || dig.intent_flag || 'NOT_REAL_INTENT')
      + '</p>';
    html += '</div>';
    box.style.display = 'block';
    setHTML(box, html);
  }

  function openDailyRow(symbol) {
    if (!symbol || !_lastDailyBoard) return;
    const row = ((_lastDailyBoard.items) || []).find((x) => x.symbol === symbol);
    if (!row) return;
    const ctx = Object.assign({}, row.theme_ctx || {}, {
      symbol: symbol,
      theme_name: row.theme_name || (row.theme_ctx && row.theme_ctx.theme_name) || '',
      role_zh: row.role_zh || '',
      structure_role: row.structure_role || '',
      source: row.source || 'dailyboard',
    });
    _lastCtx = ctx;
    writeCtx(ctx);
    const input = $('#research-symbol');
    if (input) input.value = symbol;
    const tagBox = $('#research-ctx-banner');
    if (tagBox) {
      const bits = [];
      if (ctx.theme_name) bits.push(ctx.theme_name);
      if (ctx.role_zh) bits.push(ctx.role_zh);
      bits.push('日更评分 ' + (row.composite != null ? Number(row.composite).toFixed(1) : ''));
      const dig = row.deep_digest || {};
      if (dig.chip_phase) bits.push('CYQ:' + dig.chip_phase);
      if (dig.resonance_zh) bits.push(dig.resonance_zh);
      setHTML(tagBox, bits.length
        ? '<span class="hint">来自评分板：</span> ' + bits.map((b) => '<span class="tag">' + esc(b) + '</span>').join(' ')
        : '');
    }
    renderDailyDeepReport(row);
    runResearch(symbol);
  }

  async function _postDailyBoardRun(body) {
    try {
      return await API.post('/api/research/dailyboard/run', body, { timeoutMs: 600000 });
    } catch (e) {
      // 服务重启后旧 CSRF cookie 失效：刷一次 health 种新 cookie 再试
      if (e && e.message === 'csrf_error') {
        try { await API.get('/api/health', { timeoutMs: 5000 }); } catch (_) { /* ignore */ }
        return API.post('/api/research/dailyboard/run', body, { timeoutMs: 600000 });
      }
      throw e;
    }
  }

  async function loadDailyBoard(opts) {
    let force = !!(opts && opts.force);
    const tbl = $('#research-daily-table');
    if (!tbl || _dailyLoading) return;
    _dailyLoading = true;
    const rerun = $('#research-daily-rerun');
    if (rerun) rerun.disabled = true;
    setDailyMsg(force ? '正在重跑今日批研（规则引擎，约数十秒）…' : '加载今日评分板…');
    let targetAsof = '';
    try {
      if (!force) {
        const cached = await API.get('/api/research/dailyboard', { timeoutMs: 15000 });
        if (cached && cached.ok && !cached.missing && (cached.items || []).length) {
          const asof = String(cached.asof || '').slice(0, 10);
          let ladderDate = String(cached.ladder_asof || cached.target_asof || '').slice(0, 10);
          const stale = !!cached.stale || (ladderDate && asof && asof < ladderDate);
          if (!ladderDate) {
            try {
              const lb = await API.get('/api/theme/lianban', { timeoutMs: 20000 });
              ladderDate = String((lb && lb.trade_date) || '').slice(0, 10);
            } catch (_) { /* ignore */ }
          }
          if (stale || (ladderDate && asof && asof < ladderDate)) {
            force = true;
            targetAsof = ladderDate || String(cached.target_asof || '').slice(0, 10);
            setDailyMsg(
              '评分板 asof ' + asof + ' 落后天梯 ' + (ladderDate || targetAsof || '—')
              + '，自动重跑…'
            );
            // 先展示旧板，避免长时间空白
            renderDailyBoard(cached);
          } else {
            renderDailyBoard(cached);
            setDailyMsg('');
            return;
          }
        }
      }
      if (!force) setDailyMsg('当日无缓存，正在自动批研…');
      if (!targetAsof) {
        try {
          const lb = await API.get('/api/theme/lianban', { timeoutMs: 20000 });
          targetAsof = String((lb && lb.trade_date) || '').slice(0, 10);
        } catch (_) { /* ignore */ }
      }
      const board = await _postDailyBoardRun({
        force: force ? 1 : 0,
        limit: 80,
        asof: targetAsof || undefined,
      });
      if (board && board.error) {
        setDailyMsg(String(board.error), true);
        return;
      }
      if (!board || !board.ok) {
        setDailyMsg((board && board.message) || '批研失败', true);
        return;
      }
      renderDailyBoard(board);
      const errN = (board.errors || []).length;
      setDailyMsg(
        (board.asof ? ('asof ' + board.asof + ' · ') : '')
        + (errN ? ('完成，' + errN + ' 只失败') : '已对齐天梯')
      );
    } catch (e) {
      setDailyMsg('评分板加载失败: ' + String((e && e.message) || e), true);
    } finally {
      _dailyLoading = false;
      if (rerun) rerun.disabled = false;
    }
  }

  const DOSSIER_DIM_ZH = {
    company: '公司基本面',
    industry_chain: '行业与产业链',
    theme_relation: '题材关联',
    financials: '财务质量',
    valuation: '估值水平',
    technical: '技术结构',
    capital: '资金行为',
    risk: '风险因素',
    events: '事件催化',
  };

  function renderDossier(data) {
    const body = $('#stock-dossier-body');
    const meta = $('#stock-dossier-meta');
    if (!body) return;
    if (!data || data.ok === false) {
      if (setHTML) setHTML(body, '<p class="hint">' + esc((data && data.error) || '加载失败') + '</p>');
      if (meta) meta.textContent = '加载失败';
      return;
    }
    const p = data.profile || {};
    const dims = data.dimensions || {};
    if (meta) {
      meta.textContent = (p.code || '') + ' ' + (p.name || '')
        + ' · ' + (p.research_status || '未分类')
        + ' · asof ' + (data.asof || '—');
    }
    let cards = '<div class="trv3-metrics" style="margin-bottom:12px">'
      + '<div class="trv3-metric static"><div class="trv3-metric-lab">代码/名称</div>'
      + '<div class="trv3-metric-val" style="font-size:18px">' + esc((p.code || '') + ' ' + (p.name || '')) + '</div></div>'
      + '<div class="trv3-metric static"><div class="trv3-metric-lab">最新价</div>'
      + '<div class="trv3-metric-val">' + esc(p.last_price != null ? p.last_price : '—') + '</div></div>'
      + '<div class="trv3-metric static"><div class="trv3-metric-lab">研究状态</div>'
      + '<div class="trv3-metric-val" style="font-size:18px">' + esc(p.research_status || '未分类') + '</div>'
      + '<div class="trv3-metric-sub">' + esc(p.research_status_reason || '') + '</div></div>'
      + '<div class="trv3-metric static"><div class="trv3-metric-lab">风险</div>'
      + '<div class="trv3-metric-val" style="font-size:18px">' + esc(p.risk_status || '—') + '</div></div>'
      + '</div>';
    cards += '<p class="hint">' + esc(data.disclaimer || '候选≠买入') + '</p>';
    cards += '<div class="trv3-split">';
    Object.keys(DOSSIER_DIM_ZH).forEach((k) => {
      const d = dims[k] || {};
      const st = d.status || '—';
      let detail = '';
      if (k === 'theme_relation') {
        const concepts = (d.concepts || []).slice(0, 8).map((c) => c.name || c).join('、');
        const cand = d.candidate || {};
        detail = (concepts || '无概念')
          + (cand.candidate_channel ? (' · 通道 ' + cand.candidate_channel) : '');
      } else if (k === 'industry_chain') {
        detail = (d.industries || []).slice(0, 6).map((c) => c.name || c).join('、') || '—';
      } else if (k === 'technical') {
        const f = d.factors || {};
        detail = '收盘 ' + (d.last_close != null ? d.last_close : '—')
          + ' · mom20 ' + (f.mom_20 != null ? f.mom_20 : '—')
          + ' · rsi14 ' + (f.rsi_14 != null ? f.rsi_14 : '—');
      } else if (k === 'valuation') {
        const lat = d.latest || {};
        detail = lat.run_id
          ? ('run ' + lat.run_id + ' · ' + (lat.status || ''))
          : (d.note || '暂无估值 run');
      } else if (k === 'events') {
        detail = '涨停史 ' + ((d.zt_history || []).length)
          + (d.on_ladder ? ' · 在天梯' : '');
      } else if (k === 'financials') {
        detail = d.error || (d.data ? '已取数' : (d.status || '—'));
      } else if (k === 'capital') {
        const mf = d.main_force_behavior || {};
        const fc = d.from_candidate || {};
        if (mf.primary_behavior) {
          const tfs = mf.timeframes || {};
          const parts = ['1d', '60m', '30m', '15m', '5m']
            .filter((tf) => tfs[tf] && tfs[tf].status === 'ok')
            .map((tf) => tf + ':' + (tfs[tf].behavior || '—'));
          const layers = mf.layers || {};
          const layerBits = [];
          if (layers.capital_flow && layers.capital_flow.status === 'ok') {
            const cf = layers.capital_flow;
            let fund = '资金连续+' + (cf.main_pos_streak || 0) + '日';
            if (cf.mrs_proxy != null) fund += ' MRS' + cf.mrs_proxy;
            if (cf.fund_accel != null) fund += ' 加速' + cf.fund_accel;
            if (cf.jumbo_share != null) fund += ' 超大' + cf.jumbo_share;
            if (cf.price_fund_div && cf.price_fund_div !== 'none') {
              fund += '/' + cf.price_fund_div;
            }
            if (cf.retail_driven) fund += '/小单驱动';
            layerBits.push(fund);
          }
          if (layers.turnover_chip && layers.turnover_chip.status === 'ok') {
            const tc = layers.turnover_chip;
            let turn = '换手' + (tc.turnover != null ? tc.turnover : '—');
            if (tc.float_mv_bucket) turn += '/' + tc.float_mv_bucket;
            if (tc.climax_turnover) turn += '/天量';
            if (tc.amt_price_div) turn += '/量价背离';
            if (tc.dry_up) turn += '/缩量';
            if (tc.amplitude_stress) turn += '/振幅压';
            layerBits.push(turn);
          }
          if (layers.context && layers.context.status && layers.context.status !== 'empty') {
            const cx = layers.context;
            const ctxBits = [];
            if (cx.near_limit) ctxBits.push('近涨停');
            if (cx.lb_stage && cx.lb_stage !== 'none') {
              ctxBits.push('连板' + cx.lb_stage + (cx.lbts != null ? '(' + cx.lbts + ')' : ''));
            } else if (cx.zt_recent) {
              ctxBits.push('涨停史' + cx.zt_recent);
            }
            if (cx.theme_heat != null) ctxBits.push('热度' + cx.theme_heat);
            if (cx.board_rank_pct != null) ctxBits.push('板块分位' + cx.board_rank_pct);
            if (cx.theme_fund_flow != null) {
              ctxBits.push('题材资' + (cx.theme_fund_flow > 0 ? '+' : '') + cx.theme_fund_flow);
            }
            if (cx.theme_summary) ctxBits.push(cx.theme_summary);
            if (cx.board_rank_pct == null && cx.gaps && cx.gaps.length) {
              ctxBits.push('缺口' + cx.gaps.slice(0, 2).join(','));
            }
            if (ctxBits.length) layerBits.push(ctxBits.join('/'));
          }
          const traj = mf.trajectory || (layers.trajectory) || {};
          const pathText = traj.path_text || ((traj.path || []).join('→'));
          const micro = layers.microstructure || {};
          if (micro.status === 'ok') {
            const mb = [];
            if (micro.sweep_buy) mb.push('扫买');
            if (micro.dump_sell) mb.push('砸盘');
            if (micro.auction_strong) mb.push('竞价强');
            if (micro.auction_weak) mb.push('竞价弱');
            if (micro.billboard_bias && micro.billboard_bias !== 'none') {
              mb.push('龙虎' + micro.billboard_bias);
            }
            if (micro.margin_crowded) mb.push('两融拥挤');
            if (mb.length) layerBits.push('微观' + mb.join('/'));
          } else if (micro.status === 'skipped') {
            layerBits.push('微观未加载');
          } else if (micro.status === 'empty') {
            const mnote = (micro.note || '微观暂缺').slice(0, 48);
            layerBits.push(mnote);
          }
          const cm = layers.chip_model || {};
          if (cm.status === 'ok') {
            let ct = 'CYQ:' + (cm.phase || '—');
            if (cm.slope_pct != null) ct += '/峰移' + cm.slope_pct;
            layerBits.push(ct);
          }
          const sf = layers.session_flow || {};
          if (sf.status === 'ok') {
            let st = '会话L1';
            if (sf.dominant_session) st += '/' + sf.dominant_session;
            if (sf.tail_thrust_proxy) st += '/尾盘上攻';
            layerBits.push(st);
          }
          const pf = mf.preflight || {};
          detail = '综合 ' + mf.primary_behavior
            + '（' + (mf.confidence || '—') + '）'
            + (mf.data_source ? (' · 源 ' + mf.data_source) : '')
            + (mf.rule_version ? (' · ' + mf.rule_version) : '')
            + (parts.length ? (' · ' + parts.join(' / ')) : '')
            + (layerBits.length ? (' · ' + layerBits.join(' · ')) : '')
            + (pathText ? (' · 轨迹 ' + pathText) : '')
            + (pf.ok === false && pf.hint ? (' · ' + pf.hint) : '')
            + (mf.error ? (' · ' + mf.error) : '')
            + (mf.summary ? (' · ' + mf.summary) : '');
        } else {
          detail = fc.net_inflow != null ? ('净流入 ' + fc.net_inflow) : (d.note || '—');
        }
      } else if (k === 'risk') {
        detail = 'level ' + (d.level || '—') + (d.hard_gate ? ' · 硬门禁' : '');
      } else {
        detail = (d.name || d.code || d.version || '—');
      }
      cards += '<section class="trv3-card"><h3>' + esc(DOSSIER_DIM_ZH[k])
        + ' <span class="trv3-pill">' + esc(st) + '</span></h3>'
        + '<p class="hint" style="margin:0">' + esc(detail) + '</p>'
        + '<p class="hint" style="margin:6px 0 0">版本 ' + esc(d.version || '—')
        + ' · ' + esc((d.analyzed_at || '').slice(0, 19)) + '</p></section>';
    });
    cards += '</div>';
    if (setHTML) setHTML(body, cards);
  }

  async function loadStockDossier() {
    const input = $('#stock-dossier-code');
    const meta = $('#stock-dossier-meta');
    const body = $('#stock-dossier-body');
    const btn = $('#stock-dossier-load');
    const code = ((input && input.value) || '').replace(/\D/g, '').slice(-6);
    if (!code || code.length !== 6) {
      if (meta) meta.textContent = '请输入 6 位代码';
      return;
    }
    if (input) input.value = code;
    if (btn) btn.disabled = true;
    if (meta) meta.textContent = '加载中…';
    if (body && setHTML) setHTML(body, '<p class="hint">正在聚合八维档案…</p>');
    try {
      const data = await API.get('/api/stocks/' + encodeURIComponent(code) + '/research', {
        timeoutMs: 90000,
      });
      renderDossier(data);
      const deepInput = $('#research-symbol');
      if (deepInput) deepInput.value = code;
    } catch (e) {
      if (meta) meta.textContent = '失败';
      if (body && setHTML) {
        setHTML(body, '<p class="hint">加载失败：' + esc((e && e.message) || e) + '</p>');
      }
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function bindStockDossier() {
    const loadBtn = $('#stock-dossier-load');
    const input = $('#stock-dossier-code');
    const toResearch = $('#stock-dossier-to-research');
    const toAnalysis = $('#stock-dossier-to-analysis');
    if (loadBtn && !loadBtn._dossierBound) {
      loadBtn._dossierBound = true;
      loadBtn.addEventListener('click', () => { loadStockDossier(); });
    }
    if (input && !input._dossierBound) {
      input._dossierBound = true;
      input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') loadStockDossier();
      });
    }
    if (toResearch && !toResearch._dossierBound) {
      toResearch._dossierBound = true;
      toResearch.addEventListener('click', () => {
        const code = ((input && input.value) || ($('#research-symbol') && $('#research-symbol').value) || '')
          .replace(/\D/g, '').slice(-6);
        if (code) {
          const ri = $('#research-symbol');
          if (ri) ri.value = code;
          runResearch(code);
        }
      });
    }
    if (toAnalysis && !toAnalysis._dossierBound) {
      toAnalysis._dossierBound = true;
      toAnalysis.addEventListener('click', () => {
        const code = ((input && input.value) || '')
          .replace(/\D/g, '').slice(-6);
        if (!code) return;
        if (window.VibeStockAnalysis && typeof window.VibeStockAnalysis.open === 'function') {
          window.VibeStockAnalysis.open(code);
          return;
        }
        try { sessionStorage.setItem('vibe_stock_analysis_code', code); } catch (e) { /* ignore */ }
        const sa = $('#stock-analysis-code');
        if (sa) sa.value = code;
        if (window.VibeNav && typeof window.VibeNav.show === 'function') {
          window.VibeNav.show('stock_analysis');
        } else {
          const nav = document.querySelector('[data-view="stock_analysis"]');
          if (nav) nav.click();
        }
      });
    }
  }

  function initResearch() {
    const btn = $('#research-run');
    const input = $('#research-symbol');
    const result = $('#research-result');
    if (!btn || !input || !result) return;
    ensureLLMToggle(btn);
    bindStockDossier();

    if (!_bound) {
      _bound = true;
      btn.addEventListener('click', () => { runResearch(); });
      input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') btn.click();
      });
      document.addEventListener('view:change', (ev) => {
        if (!ev.detail || ev.detail.view !== 'research') return;
        bindStockDossier();
        loadUiLabels().then(() => loadDailyBoard());
        if (consumeIncomingCtx()) {
          _autoRunPending = true;
          setTimeout(() => {
            if (_autoRunPending) {
              _autoRunPending = false;
              runResearch();
            }
          }, 60);
        }
      });
    }

    if (!_dailyBound) {
      _dailyBound = true;
      const rerun = $('#research-daily-rerun');
      if (rerun) {
        rerun.addEventListener('click', () => loadDailyBoard({ force: true }));
      }
    }

    loadUiLabels().then(() => loadDailyBoard());

    if (consumeIncomingCtx()) {
      _autoRunPending = true;
      setTimeout(() => {
        if (_autoRunPending) {
          _autoRunPending = false;
          runResearch();
        }
      }, 60);
    }
  }

  window.VibeResearch = {
    init: initResearch,
    run: runResearch,
    writeCtx: writeCtx,
    consumeCtx: consumeIncomingCtx,
    loadDailyBoard: loadDailyBoard,
    loadDossier: loadStockDossier,
  };

  document.addEventListener('DOMContentLoaded', () => {
    const navBtn = document.querySelector('[data-view="research"]');
    if (navBtn) {
      navBtn.addEventListener('click', () => setTimeout(initResearch, 50));
    }
    if (document.querySelector('#view-research.active')) {
      initResearch();
    }
  });
})();
