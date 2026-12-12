// ============================================================
// 个股分析（行为优先独立页）
// GET /api/stocks/{code}/analysis
// ============================================================

(function () {
  'use strict';

  const $ = (sel) => document.querySelector(sel);
  const esc = window.VibeUtils ? window.VibeUtils.esc : (s) => String(s == null ? '' : s);
  const setHTML = window.VibeUtils
    ? window.VibeUtils.setHTML
    : (el, html) => { if (el) el.innerHTML = html; };

  let _bound = false;
  let _lastCode = '';

  function num(v, d) {
    if (v == null || v === '' || Number.isNaN(Number(v))) return null;
    return Number(v).toFixed(d == null ? 2 : d);
  }

  function layerBlock(label, what, meaning, muted) {
    return '<div class="pool-evidence-item" style="margin:10px 0;padding-bottom:8px;border-bottom:1px solid var(--border,rgba(0,0,0,.06))'
      + (muted ? ';opacity:.72' : '') + '">'
      + '<div style="font-size:13px;font-weight:650;margin-bottom:2px">' + esc(label) + '</div>'
      + '<div style="font-size:13px;line-height:1.5">' + esc(what || '—') + '</div>'
      + (meaning
        ? ('<div class="hint" style="margin-top:4px;line-height:1.55">' + esc(meaning) + '</div>')
        : '')
      + '</div>';
  }

  function renderCapital(cf) {
    if (!cf || cf.status !== 'ok') {
      return layerBlock(
        '资金',
        '今日分单资金暂缺',
        '这一层看「大单/主力净流入是否支持价量」；缺数时只保留价量判断，不伪造资金结论。',
        true
      );
    }
    const streak = Number(cf.main_pos_streak || 0);
    const mrs = cf.mrs_proxy;
    const accel = cf.fund_accel;
    const jumbo = cf.jumbo_share;
    const div = cf.price_fund_div || 'none';
    const facts = [];
    facts.push(streak > 0
      ? ('主力净流入已连续 ' + streak + ' 日为正')
      : '今日起主力净流入未形成连续正流入');
    if (cf.main_net_yi != null) facts.push('当日主力净额约 ' + num(cf.main_net_yi, 2) + ' 亿');
    if (mrs != null) {
      facts.push('MRS 代理 ' + num(mrs, 2)
        + (mrs >= 3 ? '（主强于散，偏机构流入）'
          : (mrs <= -1 ? '（主弱于散/净流出偏空）' : '（主散力量接近）')));
    }
    if (accel != null) {
      facts.push('近3日资金加速度 ' + num(accel, 2)
        + (accel >= 0.5 ? '（流入在加速）' : (accel <= -0.5 ? '（流入在减速/转出）' : '（节奏平稳）')));
    }
    if (jumbo != null) {
      facts.push('超大单占比 ' + num(jumbo, 2)
        + (jumbo >= 0.65 ? '（超大单主导）' : '（并非超大单单边主导）'));
    }
    if (div === 'price_up_fund_out') facts.push('价涨但资金流出（价资背离）');
    if (div === 'price_down_fund_in') facts.push('价跌但资金流入（下跌吸筹嫌疑）');
    if (cf.retail_driven) facts.push('更像小单推动，主力并未主导');

    let meaning = '资金层回答：涨跌背后是不是大单在买。';
    if (mrs != null && mrs <= -1.5 && streak === 0) {
      meaning += '当前 MRS 偏空且无连续流入，价量若偏多也难确认「抢筹/拉升」，更易被读成兑现/出货嫌疑。';
    } else if (streak >= 3) {
      meaning += '连续正流入对「加仓」有确认作用。';
    } else if (div === 'price_up_fund_out') {
      meaning += '价格上涨缺少资金确认，研究上优先警惕对倒或派发。';
    } else {
      meaning += '数字是券商分单口径代理，≠真实主力账户。';
    }
    return layerBlock('资金', facts.join('；'), meaning);
  }

  function renderTurnover(tc) {
    if (!tc || tc.status !== 'ok') {
      return layerBlock('换手', '换手/成交额暂缺', '换手层用来识别「天量兑现」或「缩量蓄势」，缺数则跳过。', true);
    }
    const bucketMap = { small: '小市值', mid: '中市值', large: '大市值' };
    const facts = [];
    if (tc.turnover != null) facts.push('当日换手 ' + num(tc.turnover, 2) + '%');
    if (tc.float_mv_bucket) facts.push('流通盘档位：' + (bucketMap[tc.float_mv_bucket] || tc.float_mv_bucket));
    if (tc.turnover_z != null) facts.push('相对近窗均值约 ' + num(tc.turnover_z, 2) + ' 倍');
    if (tc.climax_turnover) facts.push('触及「天量」阈值（按市值分档）');
    if (tc.amt_price_div) facts.push('价近新高但成交额回落（量价背离）');
    if (tc.dry_up) facts.push('额量双低、波动收敛（缩量平台）');
    if (tc.amplitude_stress) facts.push('近端振幅显著抬升（震荡压力）');
    if (tc.close_loc != null) {
      facts.push('收盘在日内振幅位置 ' + num(tc.close_loc, 2)
        + (tc.close_loc <= 0.45 ? '（偏弱）' : (tc.close_loc >= 0.7 ? '（偏强）' : '（中性）')));
    }

    let meaning = '换手层回答：交易有多拥挤、是放量攻击还是缩量休整。';
    if (tc.climax_turnover) {
      meaning += '天量本身中性：收盘仍强且资金配合时可强化抢筹；收盘弱或资金背离时更像兑现。';
    } else if (tc.dry_up) {
      meaning += '缩量平台常见于吸筹/洗盘后半，不等于立刻上涨。';
    } else {
      meaning += '这是流通换手代理，不是真实筹码峰。';
    }
    return layerBlock('换手', facts.join('；'), meaning);
  }

  function renderContext(cx) {
    if (!cx || cx.status === 'empty') {
      return layerBlock('语境', '题材/天梯语境未注入', '语境只加权、不单独定性；缺省不影响价量主结论。', true);
    }
    const stageMap = { first: '首板/低位', mid: '中段连板', end: '高位末板', none: '无连板阶段' };
    const facts = [];
    if (cx.near_limit) facts.push('价格逼近涨停阈值');
    if (cx.lb_stage && cx.lb_stage !== 'none') {
      facts.push((stageMap[cx.lb_stage] || cx.lb_stage)
        + (cx.lbts != null ? ('（可见高度 ' + cx.lbts + ' 板）') : ''));
    } else if (cx.zt_recent) {
      facts.push('近端涨停史 ' + cx.zt_recent + ' 次');
    }
    if (cx.theme_heat != null) {
      facts.push('题材热度 ' + num(cx.theme_heat, 1)
        + (cx.theme_heat >= 60 ? '（偏热）' : (cx.theme_heat <= 20 ? '（偏冷）' : '（中性）')));
    }
    if (cx.board_rank_pct != null) {
      const pct = Math.round(Number(cx.board_rank_pct) * 100);
      facts.push('相对板块涨跌分位约 ' + pct + '%'
        + (cx.board_rank_pct < 0.3 ? '（弱于板块）' : (cx.board_rank_pct > 0.7 ? '（强于板块）' : '')));
    }
    if (cx.theme_fund_flow != null) {
      const tf = Number(cx.theme_fund_flow);
      const tfText = Math.abs(tf) >= 1e6 ? ((tf / 1e8).toFixed(2) + '亿') : String(tf);
      facts.push('题材资金 ' + (tf > 0 ? '+' : '') + tfText
        + (tf > 0 ? '（题材仍有流入）' : (tf < 0 ? '（题材在流出）' : '')));
    }
    if (cx.theme_summary) facts.push('相关题材：' + cx.theme_summary);

    let meaning = '语境层回答：这只票处在什么市场环境里（连板阶段、题材冷热、板块强弱）。';
    if (cx.lb_stage === 'end') {
      meaning += '高位末板会压制「抢筹/拉升」权重，量价转弱时更易改读兑现。';
    } else if (cx.theme_fund_flow != null && Number(cx.theme_fund_flow) > 0) {
      meaning += '个股若偏出货而题材仍流入，属于环境冲突，只做注记、不抹掉个股证据。';
    } else {
      meaning += '它只做加减权，不会单独把结论改成买卖建议。';
    }
    return layerBlock('语境', facts.length ? facts.join('；') : (cx.status || '—'), meaning);
  }

  function renderMicro(micro) {
    if (!micro || micro.status === 'skipped') {
      return layerBlock(
        '微观',
        '未开启微观层',
        '微观看分笔扫买/砸盘、竞价、龙虎与两融；默认关闭以控制耗时，需要时勾选后再加载。',
        true
      );
    }
    if (micro.status !== 'ok') {
      const gaps = (micro.gaps || []).slice(0, 3).join('；') || micro.note || micro.status || '字段暂缺';
      return layerBlock(
        '微观',
        '已尝试加载但关键字段不可用',
        '常见原因：本机 StockDB 暂无 ticks/竞价/分钟资金。耗时 '
          + (micro.elapsed_ms != null ? micro.elapsed_ms + 'ms' : '—')
          + '。缺口：' + gaps + '。缺微观时不影响日线主结论。',
        true
      );
    }
    const facts = [];
    if (micro.sweep_buy) facts.push('分笔偏扫买');
    if (micro.dump_sell) facts.push('分笔偏砸盘');
    if (micro.auction_strong) facts.push('竞价偏强');
    if (micro.auction_weak) facts.push('竞价偏弱');
    if (micro.billboard_bias && micro.billboard_bias !== 'none') {
      facts.push('龙虎榜偏向 ' + micro.billboard_bias);
    }
    if (micro.margin_crowded) facts.push('两融拥挤度偏高');
    return layerBlock(
      '微观',
      facts.length ? facts.join('；') : '微观字段已就绪，暂无极端盘口标记',
      '微观只确认日内抢筹/砸盘节奏，不能覆盖日线阶段判断。'
    );
  }

  function renderStructure(st) {
    if (!st || st.status === 'empty' || st.status === 'insufficient') {
      return layerBlock(
        '结构',
        '日线几何结构尚未成形',
        '结构层用缠论口径的笔/中枢描述「价格在震荡区上方、内部还是下方」；K 线太少时无法画笔。',
        true
      );
    }
    if (!st.ok && st.status !== 'ok' && st.status !== 'partial') {
      return layerBlock('结构', st.note || st.status || '—', '结构计算异常或数据不足。', true);
    }
    const posMap = { above: '中枢上方（上离开）', inside: '中枢内部震荡', below: '中枢下方（下离开）' };
    const facts = [];
    const bi = st.last_bi;
    if (bi) {
      facts.push('最近一笔向'
        + (bi.dir === 'up' ? '上' : '下')
        + '，幅度约 ' + (bi.pct != null ? bi.pct + '%' : '—')
        + '，跨越 ' + (bi.m_span != null ? bi.m_span : '—') + ' 根合并K');
    }
    const zs = st.active_zs;
    if (zs) {
      facts.push('活跃中枢区间 [' + zs.zd + ' , ' + zs.zg + ']，由 ' + zs.bi_n + ' 笔重叠构成');
      facts.push('现价相对位置：' + (posMap[st.pos] || st.pos || '未知'));
    }
    if (st.invalidation != null) {
      facts.push('结构失效参考价 ' + st.invalidation + '（跌破/突破后原离开段叙事减弱）');
    }
    const c = st.counts || {};
    if (c.bi != null || c.zs != null) {
      facts.push('统计：笔 ' + (c.bi || 0) + ' / 中枢 ' + (c.zs || 0));
    }

    let meaning = '结构层回答：几何上处在什么位置，而不是「该买还是该卖」。';
    if (st.pos === 'inside') {
      meaning += '中枢内更像震荡/洗盘环境，攻击性解读通常降权。';
    } else if (st.pos === 'above') {
      meaning += '中枢上离开对加仓/拉升有结构位支持，仍需资金与换手确认。';
    } else if (st.pos === 'below') {
      meaning += '中枢下离开偏弱结构，与出货同向时互相确认，与抢筹冲突时以降权为主。';
    } else {
      meaning += 'S0 只给笔与中枢，不含背驰与三类买卖点指令。';
    }
    return layerBlock('结构', facts.join('；') || (st.summary || '—'), meaning);
  }

  function renderChipModel(cm) {
    if (!cm || cm.status === 'empty') {
      return layerBlock('筹码模型', (cm && cm.note) || 'CYQ 暂缺', '用成本分布阶段辅助确认吸筹/派发，缺数则跳过。', true);
    }
    if (cm.status !== 'ok') return '';
    const phaseMap = {
      wash: '洗盘',
      accumulate: '吸筹',
      markup: '拉升',
      distribute: '派发',
      unknown: '未知',
    };
    const shapeMap = { single: '单峰', double: '双峰', multi: '多峰' };
    const facts = [];
    facts.push('阶段判断：' + (phaseMap[cm.phase] || cm.phase || '未知'));
    if (cm.slope_pct != null) {
      facts.push('主峰迁移 ' + num(cm.slope_pct, 4)
        + (cm.slope_pct >= 0.02 ? '（成本上移）' : (cm.slope_pct <= -0.02 ? '（成本下移）' : '（峰位变化不大）')));
    }
    if (cm.shape) facts.push('形态：' + (shapeMap[cm.shape] || cm.shape));
    return layerBlock(
      '筹码模型',
      facts.join('；'),
      'CYQ 阶段只做确认/降权：派发+天量才强化出货嫌疑；洗盘/吸筹则支持蓄势叙事。≠真实持仓名单。'
    );
  }

  function renderSession(sf) {
    if (!sf || sf.status === 'empty') {
      return layerBlock('会话资金', (sf && sf.note) || '分钟会话代理暂缺', '用分钟K近似开盘/午盘/尾盘强弱，不是真实分时净流入表。', true);
    }
    if (sf.status !== 'ok') return '';
    const segMap = { open: '开盘', mid: '午盘', close: '尾盘' };
    const facts = [];
    if (sf.dominant_session) {
      facts.push('主导时段偏 ' + (segMap[sf.dominant_session] || sf.dominant_session));
    }
    if (sf.tail_thrust_proxy) facts.push('尾盘出现放量上攻代理');
    if (sf.open_dump_proxy) facts.push('开盘出现砸盘代理');
    return layerBlock(
      '会话资金',
      facts.length ? facts.join('；') : '分钟会话节奏平稳',
      '这是 L1 价量代理：尾盘上攻可强化抢筹，开盘砸盘则降攻击性；不能当成真实分时资金。'
    );
  }

  function renderAdjustments(adj) {
    if (!adj || !adj.length) return '';
    const lines = adj.slice(0, 6).map((a, i) => {
      const delta = a.delta;
      const tone = delta > 0 ? '↑加权' : (delta < 0 ? '↓降权' : '·注记');
      return (i + 1) + '. [' + tone + '] ' + (a.note || a.rule || '');
    });
    return layerBlock(
      '修正合成',
      lines.join('；'),
      '把各层冲突显式写出来：谁确认了主结论、谁在反对、最终如何改读。不等于交易指令。'
    );
  }

  function renderAnalysis(data) {
    const body = $('#stock-analysis-body');
    const meta = $('#stock-analysis-meta');
    if (!data || data.ok === false && !data.main_force) {
      const hint = (data && (data.error || (data.preflight && data.preflight.hint))) || '无结果';
      if (meta) meta.textContent = '失败';
      setHTML(body, '<p class="hint">' + esc(hint) + '</p>');
      return;
    }
    const mf = data.main_force || data;
    const profile = data.profile || {};
    const layers = data.layers || mf.layers || {};
    const traj = data.trajectory || mf.trajectory || {};
    const pf = data.preflight || mf.preflight || {};
    const title = (profile.code || data.code || '')
      + (profile.name ? ' ' + profile.name : '');
    if (meta) {
      meta.textContent = title
        + (data.rule_version || mf.rule_version ? ' · ' + (data.rule_version || mf.rule_version) : '');
    }

    const tfs = mf.timeframes || {};
    const tfParts = ['1d', '60m', '30m', '15m', '5m']
      .filter((tf) => tfs[tf] && tfs[tf].status === 'ok')
      .map((tf) => tf + ':' + (tfs[tf].behavior || '—'));

    const points = (traj.points || []).slice(-8);
    const pointHtml = points.length
      ? ('<p class="hint" style="margin:6px 0 0">'
        + points.map((p) => esc((p.date || '').slice(0, 10)) + ':' + esc(p.behavior || '—')).join(' · ')
        + '</p>')
      : '';

    const adj = (data.adjustments || mf.adjustments || []).slice(0, 6);

    let html = '';
    html += '<div class="trv3-card" style="margin-top:12px">';
    html += '<h3 style="margin:0 0 6px">综合 '
      + esc(data.primary_behavior || mf.primary_behavior || '观望')
      + ' <span class="trv3-pill">' + esc(data.confidence || mf.confidence || '—') + '</span></h3>';
    html += '<p class="hint" style="margin:0">' + esc(data.summary || mf.summary || '') + '</p>';
    html += '<p class="hint" style="margin:6px 0 0">'
      + esc(data.intent_flag || mf.intent_flag || 'NOT_REAL_INTENT')
      + ' · ' + esc(data.disclaimer || '推断≠买卖建议')
      + '</p>';
    if (pf.ok === false && pf.hint) {
      html += '<p class="hint" style="margin:6px 0 0;color:var(--warn,#b45309)">'
        + esc(pf.hint) + '</p>';
    }
    html += '</div>';

    html += '<div class="trv3-card" style="margin-top:10px">';
    html += '<h3 style="margin:0 0 6px">多周期</h3>';
    html += '<p style="margin:0;font-size:13px;line-height:1.5">'
      + (tfParts.length
        ? esc(tfParts.join(' / '))
        : '暂无有效周期')
      + '</p>';
    html += '<p class="hint" style="margin:4px 0 0">分周期各自用价量特征投票；冲突会写进综合置信度与修正项。</p>';
    html += '</div>';

    html += '<div class="trv3-card" style="margin-top:10px">';
    html += '<h3 style="margin:0 0 4px">证据层</h3>';
    html += '<p class="hint" style="margin:0 0 8px">每一层先摆事实，再解释「它在回答什么问题」；全部为研究推断，≠买卖建议。</p>';
    html += renderStructure(layers.structure);
    html += renderCapital(layers.capital_flow);
    html += renderTurnover(layers.turnover_chip);
    html += renderContext(layers.context);
    html += renderMicro(layers.microstructure);
    html += renderChipModel(layers.chip_model);
    html += renderSession(layers.session_flow);
    if (layers.chip_dist && layers.chip_dist.status === 'ok') {
      const peaks = (layers.chip_dist.peaks || []).length;
      html += layerBlock(
        '筹码成本',
        '外部成本分布峰位 ' + peaks + ' 处（只读透传）',
        '这是外部供应商成本分布，仅供对照，不是本系统推算的持仓结构。'
      );
    }
    html += renderAdjustments(adj);
    html += '</div>';

    html += '<div class="trv3-card" style="margin-top:10px">';
    html += '<h3 style="margin:0 0 6px">轨迹</h3>';
    html += '<p style="margin:0;font-size:13px;line-height:1.5">'
      + esc(traj.path_text || ((traj.path || []).join('→')) || '—')
      + (traj.n != null ? (' · 近 ' + traj.n + ' 日') : '')
      + '</p>';
    html += '<p class="hint" style="margin:4px 0 0">行为标签随交易日滑动，用来看「加仓→拉升→兑现」是否切换，而不是单日拍板。</p>';
    html += pointHtml;
    html += '</div>';

    setHTML(body, html);
  }

  async function loadAnalysis(codeOpt) {
    const input = $('#stock-analysis-code');
    const meta = $('#stock-analysis-meta');
    const body = $('#stock-analysis-body');
    const btn = $('#stock-analysis-load');
    const micro = $('#stock-analysis-micro');
    let code = (codeOpt || (input && input.value) || '').replace(/\D/g, '').slice(-6);
    if (!code || code.length !== 6) {
      if (meta) meta.textContent = '请输入 6 位代码';
      return;
    }
    if (input) input.value = code;
    _lastCode = code;
    if (btn) btn.disabled = true;
    if (meta) meta.textContent = '分析中…';
    if (body) setHTML(body, '<p class="hint">加载中…</p>');
    try {
      const qs = (micro && micro.checked) ? '?include_micro=1' : '';
      const data = await API.get(
        '/api/stocks/' + encodeURIComponent(code) + '/analysis' + qs,
        { timeoutMs: 60000 },
      );
      renderAnalysis(data || {});
    } catch (e) {
      if (meta) meta.textContent = '失败';
      setHTML(body, '<p class="hint">分析失败：' + esc((e && e.message) || e) + '</p>');
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function openDossier() {
    const code = (_lastCode || (($('#stock-analysis-code') || {}).value || ''))
      .replace(/\D/g, '').slice(-6);
    if (!code) return;
    const di = $('#stock-dossier-code');
    if (di) di.value = code;
    if (window.VibeNav && typeof window.VibeNav.show === 'function') {
      window.VibeNav.show('research');
    } else {
      const nav = document.querySelector('[data-view="research"]');
      if (nav) nav.click();
    }
    setTimeout(() => {
      const di2 = $('#stock-dossier-code');
      if (di2) di2.value = code;
      if (window.VibeResearch && typeof window.VibeResearch.loadDossier === 'function') {
        window.VibeResearch.loadDossier();
      }
    }, 80);
  }

  function openAnalysis(code) {
    const c = String(code || '').replace(/\D/g, '').slice(-6);
    const input = $('#stock-analysis-code');
    if (c && input) input.value = c;
    if (window.VibeNav && typeof window.VibeNav.show === 'function') {
      window.VibeNav.show('stock_analysis');
    } else {
      const nav = document.querySelector('[data-view="stock_analysis"]');
      if (nav) nav.click();
    }
    if (c) setTimeout(() => loadAnalysis(c), 60);
  }

  function bind() {
    if (_bound) return;
    _bound = true;
    const loadBtn = $('#stock-analysis-load');
    const input = $('#stock-analysis-code');
    const toDossier = $('#stock-analysis-to-dossier');
    if (loadBtn) loadBtn.addEventListener('click', () => loadAnalysis());
    if (input) {
      input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') loadAnalysis();
      });
    }
    if (toDossier) toDossier.addEventListener('click', openDossier);
    document.addEventListener('view:change', (ev) => {
      if (!ev.detail || ev.detail.view !== 'stock_analysis') return;
      const pending = sessionStorage.getItem('vibe_stock_analysis_code');
      if (pending) {
        sessionStorage.removeItem('vibe_stock_analysis_code');
        loadAnalysis(pending);
      }
    });
  }

  function init() {
    if (!$('#view-stock_analysis')) return;
    bind();
  }

  window.VibeStockAnalysis = {
    init: init,
    load: loadAnalysis,
    open: openAnalysis,
  };

  document.addEventListener('DOMContentLoaded', () => {
    const navBtn = document.querySelector('[data-view="stock_analysis"]');
    if (navBtn) {
      navBtn.addEventListener('click', () => setTimeout(init, 50));
    }
    if (document.querySelector('#view-stock_analysis.active')) {
      init();
    }
  });
})();
