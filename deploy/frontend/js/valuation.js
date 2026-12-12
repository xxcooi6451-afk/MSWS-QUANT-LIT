// 企业量化估值研究工作台 V2.0 · 结论优先 / 分层依据 / 全程可追溯
(function () {
  const $ = (id) => document.getElementById(id);
  let _last = null;
  let _runs = [];
  let _compareCache = {};
  let _lastCompareMd = '';
  let _inited = false;
  let _pane = 'overview';
  let _rangeUnit = 'yi'; // yi = 亿元市值；ps = 每股元

  function el(tag, className, value) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (value !== undefined) node.textContent = String(value ?? '');
    return node;
  }

  function text(value) {
    return document.createTextNode(String(value ?? ''));
  }

  function appendCell(row, value, className) {
    row.appendChild(el('td', className, value));
  }

  function yi(v) {
    const n = Number(v);
    if (!Number.isFinite(n)) return '—';
    return (n / 1e8).toFixed(2) + ' 亿';
  }

  function pct(v) {
    const n = Number(v);
    if (!Number.isFinite(n)) return '—';
    return (n * 100).toFixed(1) + '%';
  }

  /** 界面展示用：状态/模型等英文码转中文，逻辑仍用原码。 */
  function zhStatus(code) {
    if (code == null || code === '') return '—';
    const raw = String(code);
    const s = raw.toUpperCase();
    const map = {
      PASS: '通过',
      SUCCESS: '成功',
      OK: '正常',
      FAIL: '失败',
      WARN: '警告',
      BLOCKED: '阻断',
      REVIEW: '待复核',
      REVIEW_REQUIRED: '需复核',
      DRAFT: '草稿',
      APPROVED: '已核准',
      REJECTED: '已驳回',
      REJECT: '拒绝',
      HOLD: '暂缓',
      DATA_HOLD: '数据暂缓',
      PROFIT_HOLD: '利润暂缓',
      'N/A': '不适用',
      NA: '不适用',
      PROXY: '代理参考',
      PIT_OK: '时点完整',
      PIT_INCOMPLETE: '时点不完整',
      VETO: '否决',
      ERROR: '错误',
      CONFIRMED: '已确认',
      PENDING: '待审批',
      PROMOTED: '已晋级',
      STRICT: '严格回测',
      LOOSE: '宽松回测',
      EXCLUDED_PIT_INCOMPLETE: '因时点不完整排除',
      UNCALIBRATED: '未校准',
      SKIP: '跳过',
      INFO: '提示',
      HIGH: '高',
      MEDIUM: '中',
      LOW: '低',
      HIGH_REVIEW: '高优先级复核',
    };
    if (map[s]) return map[s];
    if (map[raw]) return map[raw];
    // 复合码：DATA_HOLD,xxx → 分段翻译
    if (/[_|]/.test(raw) && /[A-Za-z]/.test(raw)) {
      return raw.split(/([_|,\s]+)/).map((p) => {
        const u = p.toUpperCase();
        return map[u] || p;
      }).join('');
    }
    return raw;
  }

  function zhModel(code) {
    if (code == null || code === '') return '—';
    const c = String(code).toUpperCase();
    const map = {
      PE: '市盈率',
      CYCLE_PE: '周期市盈率',
      PB: '市净率',
      DIVIDEND_A: '股息折现甲',
      DIVIDEND_B: '股息折现乙',
      DIVIDEND_YIELD: '股息率',
      DCF_FORMAL: '正式现金流折现',
      DCF: '利润资本化（参考）',
      PROFIT_CAP_PROXY: '利润资本化（参考）',
      EV_EBITDA: '企业价值倍数',
      SOTP: '分部加总',
      PRIMARY: '主模型',
    };
    return map[c] || String(code);
  }

  function zhAdmitLabel(code) {
    const s = String(code || '').toUpperCase();
    if (s === 'PASS') return '通过';
    if (s === 'REVIEW') return '待复核';
    if (s === 'BLOCKED') return '阻断';
    if (!code || code === '待校验') return '待校验';
    return zhStatus(code);
  }

  function zhChecklistStatus(st) {
    return zhStatus(st);
  }

  function zhSharesBasis(v) {
    const s = String(v || '').toLowerCase();
    if (s === 'total' || s === 'total_shares') return '总股本';
    if (s === 'float' || s === 'float_shares' || s === 'circulating') return '流通股本';
    if (!v) return '总股本';
    return String(v);
  }

  function zhCurrency(v) {
    const s = String(v || '').toUpperCase();
    if (s === 'CNY' || s === 'RMB') return '人民币';
    if (s === 'USD') return '美元';
    if (s === 'HKD') return '港币';
    if (!v) return '人民币';
    return String(v);
  }

  function zhConsolidation(v) {
    const s = String(v || '').toLowerCase();
    if (s === 'consolidated' || s === 'merge' || s === '合并') return '合并报表';
    if (s === 'parent' || s === '母公司') return '母公司口径';
    if (!v) return '合并报表';
    return String(v);
  }

  function zhSource(v) {
    const s = String(v || '').toLowerCase();
    const map = {
      rule: '规则初筛',
      rules: '规则初筛',
      manual: '人工覆盖',
      override: '人工覆盖',
      model: '模型推断',
      auto: '自动识别',
      schema: '指标字典',
      cache: '缓存快照',
    };
    if (map[s]) return map[s];
    return v ? String(v) : '—';
  }

  function zhProfitKey(key) {
    const map = { P1: '报告', P2: '扣非', P3: '调整', P4: '标准', P5: '中枢' };
    return map[String(key || '').toUpperCase()] || String(key || '—');
  }

  function zhPeriodType(v) {
    const s = String(v || '').toLowerCase();
    const map = {
      annual: '年报',
      yearly: '年报',
      year: '年报',
      quarterly: '季报',
      quarter: '季报',
      interim: '中报',
      semi: '中报',
      'semi-annual': '中报',
      ttm: '滚动十二个月',
    };
    if (map[s]) return map[s];
    return v ? String(v) : '—';
  }

  function zhHardStop(code) {
    return zhStatus(code);
  }

  function totalShares(data) {
    const inputs = (data && data.inputs) || {};
    const mkt = (data && data.market_state) || {};
    const n = Number(inputs.shares || inputs.total_shares || mkt.shares || mkt.total_shares);
    return Number.isFinite(n) && n > 0 ? n : NaN;
  }

  function closePrice(data) {
    const inputs = (data && data.inputs) || {};
    const mkt = (data && data.market_state) || {};
    const n = Number(inputs.close != null ? inputs.close : mkt.close);
    return Number.isFinite(n) ? n : NaN;
  }

  function perShare(equity, data) {
    const sh = totalShares(data);
    const n = Number(equity);
    if (!Number.isFinite(n) || !Number.isFinite(sh)) return NaN;
    return n / sh;
  }

  function fmtPs(v) {
    const n = Number(v);
    if (!Number.isFinite(n)) return '—';
    return n.toFixed(2) + ' 元';
  }

  function fmtRangeValue(equity, data, kind) {
    if (_rangeUnit === 'ps') {
      if (kind === 'mkt') {
        const px = closePrice(data);
        if (Number.isFinite(px)) return fmtPs(px);
        return fmtPs(perShare(equity, data));
      }
      return fmtPs(perShare(equity, data));
    }
    return yi(equity);
  }

  function rangeAxisValue(equity, data, kind) {
    if (_rangeUnit === 'ps') {
      if (kind === 'mkt') {
        const px = closePrice(data);
        if (Number.isFinite(px)) return px;
        return perShare(equity, data);
      }
      return perShare(equity, data);
    }
    return Number(equity);
  }

  function setStatus(msg, bad) {
    const node = $('val-status');
    if (!node) return;
    node.textContent = msg || '';
    node.classList.toggle('down', !!bad);
    const assist = $('val-assist-run');
    if (assist) {
      assist.textContent = msg || '等待开始分析';
      assist.classList.toggle('down', !!bad);
    }
  }

  function setText(id, value, className) {
    const node = $(id);
    if (!node) return;
    node.textContent = String(value ?? '—');
    if (className !== undefined) node.className = className;
  }

  function modelTier(status, modelCode, meta) {
    const code = String(modelCode || '');
    const st = String(status || '');
    const m = meta || {};
    if (st === 'PROXY' || code === 'PROFIT_CAP_PROXY') return '代理参考';
    if (
      m.review_required ||
      m.review_flag === 'REVIEW_REQUIRED' ||
      (code === 'PE' && (m.calibration_status || '') === 'uncalibrated')
    ) {
      return '待校准复核';
    }
    if (st === 'PASS') return '正式';
    if (st === 'N/A') return '不适用';
    return zhStatus(st) || '—';
  }

  function primaryEquity(data) {
    const cv = (data && data.cross_validation) || {};
    const primary = cv.primary || {};
    if (primary.equity_value != null) return Number(primary.equity_value);
    const pe = ((data && data.valuations) || {}).PE || {};
    const base = (pe.scenarios || {}).base || {};
    if (base.equity_value != null) return Number(base.equity_value);
    if (pe.equity_value != null) return Number(pe.equity_value);
    return NaN;
  }

  function modelEquity(model) {
    if (!model) return null;
    if (model.equity_value != null) return model.equity_value;
    const base = (model.scenarios || {}).base || {};
    return base.equity_value != null ? base.equity_value : null;
  }

  function peScenarioEquities(data) {
    const pe = ((data && data.valuations) || {}).PE || {};
    const sc = pe.scenarios || {};
    return {
      bear: sc.bear && sc.bear.equity_value,
      base: sc.base && sc.base.equity_value,
      bull: sc.bull && sc.bull.equity_value,
    };
  }

  function valuationScenarioEquities(data) {
    /** 区间图优先主模型；主模型无三情景时中枢用主估值，PE 情景仅作参考带。 */
    const cv = (data && data.cross_validation) || {};
    const primary = cv.primary || {};
    const key = primary.key || null;
    const vals = (data && data.valuations) || {};
    const primaryModel = (key && vals[key]) || {};
    const pe = peScenarioEquities(data);
    const primaryEq = primary.equity_value != null
      ? Number(primary.equity_value)
      : Number(modelEquity(primaryModel));

    if (primaryModel.scenarios && (primaryModel.scenarios.base || primaryModel.scenarios.bear)) {
      const sc = primaryModel.scenarios || {};
      return {
        bear: sc.bear && sc.bear.equity_value,
        base: sc.base && sc.base.equity_value,
        bull: sc.bull && sc.bull.equity_value,
        source: primary.model_code || key || 'primary',
        note: '主模型三情景',
      };
    }

    if (Number.isFinite(primaryEq)) {
      const hasPeBand = pe.bear != null || pe.bull != null || pe.base != null;
      return {
        bear: hasPeBand ? pe.bear : primaryEq,
        base: primaryEq,
        bull: hasPeBand ? pe.bull : primaryEq,
        source: primary.model_code || key || 'primary',
        note: hasPeBand
          ? '中枢=主模型；悲观/乐观取市盈率情景作参考带（非主结论平均）'
          : '主模型无三情景，仅显示中枢',
      };
    }

    return {
      bear: pe.bear,
      base: pe.base,
      bull: pe.bull,
      source: 'PE',
      note: '回退市盈率三情景',
    };
  }

  function modelRows(valuations) {
    const order = [
      'PE', 'CYCLE_PE', 'PB',
      'DIVIDEND_A', 'DIVIDEND_B', 'DIVIDEND_YIELD',
      'DCF_FORMAL', 'DCF', 'EV_EBITDA',
    ];
    const vals = valuations || {};
    return order.map((k) => {
      const m = vals[k] || {};
      const equity = modelEquity(m);
      const code = m.model_code || (k === 'DCF' ? 'PROFIT_CAP_PROXY' : k);
      const noteBits = [];
      if (m.reason) noteBits.push(m.reason);
      if (m.note) noteBits.push(m.note);
      if (m.calibration_status) noteBits.push('校准:' + zhStatus(m.calibration_status));
      if (m.review_flag) noteBits.push(zhStatus(m.review_flag));
      return {
        code,
        key: k,
        tier: modelTier(m.status, code, m),
        status: m.review_flag === 'REVIEW_REQUIRED'
          ? '需复核'
          : zhStatus(m.status || '—'),
        appl: modelApplicabilityLabel(m),
        equity,
        note: noteBits.join(' · '),
      };
    }).filter((r) => {
      // 无结果且无说明的占位行不刷屏；保留有状态/原因的 N/A
      const m = vals[r.key] || {};
      return m.status || m.reason || m.note || r.equity != null;
    });
  }

  function switchPane(pane) {
    _pane = pane || 'overview';
    document.querySelectorAll('#val-subnav .val-nav-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.valPane === _pane);
    });
    document.querySelectorAll('#val-flow .val-flow-step').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.valPane === _pane);
    });
    document.querySelectorAll('#view-valuation .val-pane').forEach((sec) => {
      sec.classList.toggle('active', sec.dataset.valPane === _pane);
    });
  }

  function toneForStatus(st) {
    const s = String(st || '').toUpperCase();
    if (s === 'PASS' || s === 'SUCCESS' || s === 'OK' || s === 'PIT_OK') return 'ok';
    if (s === 'WARN' || s === 'REVIEW_REQUIRED' || s === 'DRAFT' || s === 'PIT_INCOMPLETE') return 'warn';
    if (s === 'FAIL' || s === 'BLOCKED' || s === 'VETO' || s === 'ERROR') return 'bad';
    return '';
  }

  function renderAlertBanner(data) {
    const box = $('val-alert');
    if (!box) return;
    if (!data) {
      box.hidden = true;
      box.className = 'val-alert hidden';
      box.replaceChildren();
      return;
    }
    const admit = mapDataAdmission(data);
    const compute = data.compute_status || data.status || '—';
    const sc = valuationScenarioEquities(data);
    const stops = data.hard_stops || [];
    const bits = [];
    if (admit.code === 'BLOCKED' || /BLOCKED|HOLD|REJECT|FAIL/i.test(String(compute))) {
      bits.push('数据准入 ' + zhAdmitLabel(admit.code) + ' · 计算 ' + zhStatus(compute) + '：可作研究草稿，不得出正式结论');
      if (stops.length) bits.push('硬停 ' + stops.slice(0, 3).map(zhStatus).join('、'));
    } else if (admit.code === 'REVIEW') {
      bits.push('数据准入待复核：存在需人工确认项，计算成功≠数据可靠');
    }
    if (sc.source && sc.note && /参考带|回退 PE|回退/.test(sc.note)) {
      bits.push('主模型 ' + zhModel(sc.source) + ' · ' + sc.note);
    }
    if (!bits.length) {
      box.hidden = true;
      box.className = 'val-alert hidden';
      box.replaceChildren();
      return;
    }
    const tone = admit.code === 'BLOCKED' || /BLOCKED|HOLD|FAIL/i.test(String(compute)) ? 'bad' : 'warn';
    box.hidden = false;
    box.className = 'val-alert ' + tone;
    box.replaceChildren(
      el('strong', '', tone === 'bad' ? '结论受限' : '需复核'),
      text(' — ' + bits.join('；'))
    );
  }

  function renderOverviewKpis(data) {
    renderAlertBanner(data);
    if (!data) {
      setText('val-kpi-range', '待计算');
      setText('val-kpi-range-sub', '悲观 / 中性 / 乐观');
      setText('val-kpi-data', '待校验');
      setText('val-kpi-data-sub', '完整性 · 时点 · 口径');
      setText('val-kpi-p4', '待计算');
      setText('val-kpi-p4-sub', '真实盈利能力');
      setText('val-kpi-risk', '待检查');
      setText('val-kpi-risk-sub', '硬性否决 / 复核 / 提示');
      ['val-kpi-range', 'val-kpi-data', 'val-kpi-p4', 'val-kpi-risk'].forEach((id) => {
        const n = $(id);
        if (n) n.className = 'val-kpi-value';
      });
      return;
    }

    const sc = valuationScenarioEquities(data);
    const rangeText = [yi(sc.bear), yi(sc.base), yi(sc.bull)].join(' / ');
    setText('val-kpi-range', rangeText === '— / — / —' ? '暂无区间' : rangeText, 'val-kpi-value mono');
    const midPs = fmtPs(perShare(sc.base, data));
    setText(
      'val-kpi-range-sub',
      '主模型 ' + zhModel(sc.source || '—')
        + (midPs !== '—' ? ' · 中枢约 ' + midPs + '/股' : '')
        + ' · ' + (sc.note || '悲观/中性/乐观')
    );

    const admit = mapDataAdmission(data);
    const pit = (data.inputs || {}).pit_status || '—';
    const compute = data.compute_status || data.status || '—';
    setText('val-kpi-data', zhAdmitLabel(admit.code), 'val-kpi-value ' + admit.tone);
    setText(
      'val-kpi-data-sub',
      '准入 ' + zhAdmitLabel(admit.code) + ' · 计算 ' + zhStatus(compute) + ' · 时点 ' + zhStatus(pit)
    );

    const profit = data.profit || {};
    setText('val-kpi-p4', yi(profit.P4_normalized), 'val-kpi-value mono');
    setText('val-kpi-p4-sub', zhStatus(profit.status || '—') + (profit.note ? ' · 见利润页' : ''));

    const stops = data.hard_stops || [];
    const risks = data.risks || [];
    const veto = risks.filter((r) => r && (r.tier === 'VETO' || r.offsettable === false));
    let riskLabel = '通过';
    let riskTone = 'ok';
    if (stops.length || veto.length) {
      riskLabel = '硬性否决';
      riskTone = 'bad';
    } else if (risks.length || (data.review_checklist && !data.review_checklist.formal_conclusion_allowed)) {
      riskLabel = '需复核';
      riskTone = 'warn';
    }
    setText('val-kpi-risk', riskLabel, 'val-kpi-value ' + riskTone);
    setText(
      'val-kpi-risk-sub',
      '硬停 ' + stops.length + ' · 风险 ' + risks.length + ' · 否决 ' + veto.length
    );
  }

  function renderIdentity(data) {
    if (!data) {
      setText('val-id-code', '—');
      setText('val-id-name', '尚未选择公司');
      setText('val-id-type', '类型待定');
      setText('val-id-admit', '准入 —');
      setText('val-id-primary', '主模型 —');
      setText('val-id-compute', '未运行');
      setText('val-id-review', '审核 —');
      setText('val-id-meta', '运行编号 / 参数版本将在此显示');
      return;
    }
    const company = data.company || {};
    setText('val-id-code', (data.symbol || '') + (company.exchange ? ' · ' + company.exchange : ''));
    setText('val-id-name', company.name || '—');
    setText('val-id-type', (data.company_type || {}).primary || '类型待定');
    const admit = mapDataAdmission(data);
    const admitNode = $('val-id-admit');
    if (admitNode) {
      admitNode.textContent = '准入 ' + zhAdmitLabel(admit.code);
      admitNode.className = 'val-pill ' + (admit.tone || 'muted');
    }
    const sc = valuationScenarioEquities(data);
    const primaryNode = $('val-id-primary');
    if (primaryNode) {
      primaryNode.textContent = '主模型 ' + zhModel(sc.source || '—');
      primaryNode.className = 'val-pill';
    }
    const compute = data.compute_status || data.status || '—';
    const review = data.review_status || 'DRAFT';
    const cNode = $('val-id-compute');
    if (cNode) {
      cNode.textContent = '计算 ' + zhStatus(compute);
      cNode.className = 'val-pill ' + toneForStatus(compute);
    }
    const rNode = $('val-id-review');
    if (rNode) {
      rNode.textContent = '审核 ' + zhStatus(review);
      rNode.className = 'val-pill ' + toneForStatus(review);
    }
    const versions = data.versions || {};
    setText(
      'val-id-meta',
      '运行 ' + (data.run_id || '—')
        + ' · 估值日 ' + (data.valuation_date || '—')
        + ' · 截止 ' + (data.data_cutoff_date || '—')
        + ' · 模型 ' + (versions.model_version || '—')
        + ' · 参数 ' + (versions.parameter_version || '—')
        + '@' + String(versions.parameter_hash || '').slice(0, 8)
    );
  }

  function renderMeta(data) {
    const box = $('val-meta');
    if (!box) return;
    if (!data) {
      box.replaceChildren();
      return;
    }
    const inputs = data.inputs || {};
    const versions = data.versions || {};
    const mkt = data.market_state || {};
    const stops = data.hard_stops || [];
    const pit = inputs.pit_status || 'PIT_INCOMPLETE';
    const cl = data.review_checklist || {};
    const pc = data.process_checklist || {};
    const cv = data.cross_validation || {};
    const primary = (cv.primary || {}).model_code || '—';
    const formal = cl.formal_conclusion_allowed ? '是' : '否';
    const lines = el('div');
    lines.append(
      text('股本口径 '),
      el('code', '', zhSharesBasis(inputs.shares_basis || mkt.shares_basis || 'total')),
      text(' · 总/流通市值 '),
      text(yi(mkt.market_cap_total || mkt.market_cap) + ' / ' + yi(mkt.market_cap_float)),
      text(' · 流动性 '),
      el(
        'code',
        '',
        ((mkt.liquidity || {}).liquidity_band || '—')
          + (((mkt.liquidity || {}).affects_fundamental_value) ? '' : '（不改P4）')
      ),
      text(' · 时点 '),
      el('code', '', zhStatus(pit)),
      text(' · 参数 '),
      el('code', 'mono', (versions.parameter_version || '—') + '@' + String(versions.parameter_hash || '').slice(0, 8)),
      text(' · 主模型 '),
      el('code', '', zhModel(primary)),
      text(' · 正式结论 '),
      el('code', '', formal),
    );
    const nodes = [lines];
    if (pit !== 'PIT_OK') {
      const warn = el('p', 'hint');
      warn.style.margin = '6px 0 0';
      warn.append(
        el('strong', '', '操作规范：'),
        text('时点不完整不得出正式结论；代理参考模型仅作交叉对照。')
      );
      nodes.push(warn);
    }
    if (stops.length) {
      const stopLine = el('p', 'hint');
      stopLine.style.margin = '6px 0 0';
      stopLine.append(text('硬停止：' + stops.map(zhHardStop).join('、')));
      nodes.push(stopLine);
    }
    const risks = data.risks || [];
    const vetoRisks = risks.filter((r) => r && (r.tier === 'VETO' || r.offsettable === false));
    if (vetoRisks.length) {
      const riskLine = el('p', 'hint');
      riskLine.style.margin = '6px 0 0';
      const bits = vetoRisks.slice(0, 4).map((r) => {
        return zhStatus(r.tier || r.severity || 'VETO') + '：' + (r.risk_type || r.evidence || '');
      });
      riskLine.append(
        el('strong', '', '风险(不可抵消)：'),
        text(bits.join(' · '))
      );
      nodes.push(riskLine);
    }
    const psum = pc.summary || {};
    if (psum.total) {
      const procLine = el('p', 'hint');
      procLine.style.margin = '6px 0 0';
      procLine.append(
        text(
          '流程清单：通过=' + (psum.pass || 0)
          + ' 警告=' + (psum.warn || 0)
          + ' 跳过=' + (psum.skip || 0)
          + ' 失败=' + (psum.fail || 0)
          + (data.backtest_eligibility ? (' · 回测 ' + zhStatus(data.backtest_eligibility)) : '')
        )
      );
      nodes.push(procLine);
    }
    box.replaceChildren(...nodes);
  }

  function fillList(id, items, emptyText) {
    const ul = $(id);
    if (!ul) return;
    const rows = (items || []).filter(Boolean);
    if (!rows.length) {
      ul.replaceChildren(el('li', 'hint', emptyText || '无'));
      return;
    }
    ul.replaceChildren(...rows.map((t) => el('li', '', t)));
  }

  function posPct(value, min, max) {
    const n = Number(value);
    if (!Number.isFinite(n) || !(max > min)) return 50;
    return Math.max(0, Math.min(100, ((n - min) / (max - min)) * 100));
  }

  function marketCap(data) {
    const mkt = (data && data.market_state) || {};
    const inputs = (data && data.inputs) || {};
    const v = mkt.market_cap_total || mkt.market_cap || inputs.market_cap_total || inputs.market_cap;
    const n = Number(v);
    return Number.isFinite(n) ? n : NaN;
  }

  function renderCoreCompany(data) {
    const box = $('val-core-company');
    if (!box) return;
    if (!data) {
      box.className = 'hint';
      box.textContent = '运行后展示公司画像与市值口径。';
      return;
    }
    const company = data.company || {};
    const ctype = data.company_type || {};
    const dims = ctype.dimensions || {};
    const inputs = data.inputs || {};
    const mkt = data.market_state || {};
    const tags = ctype.tags || [];
    const conf = ctype.confidence;
    const confText = conf == null ? '—' : (Number(conf) <= 1 ? (Number(conf) * 100).toFixed(0) + '%' : String(conf));
    const confirm = ctype.review_status || data.review_status || 'DRAFT';
    const industry = company.industry || company.industry_l2 || company.industry_l1
      || dims.industry_attr || '—';

    const wrap = el('div', 'val-core-company');
    const title = el('div', 'val-company-title');
    title.append(
      el('span', 'val-identity-code', (data.symbol || '') + (company.exchange ? ' · ' + company.exchange : '')),
      el('span', 'val-identity-name', company.name || '—'),
      el('span', 'val-pill', industry)
    );
    wrap.appendChild(title);

    const pills = el('div', 'val-detail-row');
    pills.append(el('span', 'val-pill', '类型 ' + (ctype.primary || '待识别')));
    tags.forEach((t) => pills.appendChild(el('span', 'val-pill muted', t)));
    if (dims.operating_stage) pills.appendChild(el('span', 'val-pill muted', '阶段 ' + dims.operating_stage));
    if (dims.business_model) pills.appendChild(el('span', 'val-pill muted', '模式 ' + dims.business_model));
    pills.appendChild(el('span', 'val-pill ' + toneForStatus(confirm), '人工确认 ' + zhStatus(confirm)));
    pills.appendChild(el('span', 'val-pill muted', '置信度 ' + confText));
    pills.appendChild(el('span', 'val-pill muted', '来源 ' + zhSource(ctype.source)));
    wrap.appendChild(pills);

    const grid = el('div', 'val-kv-grid');
    [
      ['当前股价', inputs.close != null ? String(inputs.close) : (mkt.close != null ? String(mkt.close) : '—')],
      ['总市值', yi(mkt.market_cap_total || mkt.market_cap || inputs.market_cap_total)],
      ['流通市值', yi(mkt.market_cap_float || inputs.market_cap_float)],
      ['估值日期', data.valuation_date || '—'],
      ['数据截止日', data.data_cutoff_date || '—'],
      ['报告期', inputs.report_date || '—'],
      ['交易日', inputs.trade_date || '—'],
      ['股本口径', zhSharesBasis(inputs.shares_basis || mkt.shares_basis || 'total')],
    ].forEach(([k, v]) => {
      const item = el('div', 'val-kv');
      item.append(el('div', 'label', k), el('div', 'value mono', v));
      grid.appendChild(item);
    });
    wrap.appendChild(grid);
    box.className = '';
    box.replaceChildren(wrap);
  }

  function syncRangeUnitUi() {
    document.querySelectorAll('[data-range-unit]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.rangeUnit === _rangeUnit);
    });
    const mktLabel = $('val-m-mkt-label');
    if (mktLabel) mktLabel.textContent = _rangeUnit === 'ps' ? '当前股价' : '当前市值';
    const unitHint = $('val-range-unit-hint');
    if (unitHint) {
      unitHint.textContent = _rangeUnit === 'ps' ? '刻度：元/股（总股本口径）' : '刻度：亿元市值';
    }
  }

  function renderCoreRange(data) {
    const empty = $('val-range-empty');
    const plot = $('val-range-plot');
    syncRangeUnitUi();
    if (!data) {
      setText('val-m-bear', '—');
      setText('val-m-base', '—');
      setText('val-m-bull', '—');
      setText('val-m-mkt', '—');
      setText('val-m-dev', '—');
      if (empty) empty.classList.remove('hidden');
      if (plot) plot.classList.add('hidden');
      return;
    }
    const sc = valuationScenarioEquities(data);
    const mktEq = marketCap(data);
    const baseEq = Number(sc.base);
    const bearEq = Number(sc.bear);
    const bullEq = Number(sc.bull);
    const bear = rangeAxisValue(bearEq, data, 'bear');
    const base = rangeAxisValue(baseEq, data, 'base');
    const bull = rangeAxisValue(bullEq, data, 'bull');
    const mkt = rangeAxisValue(mktEq, data, 'mkt');

    setText('val-m-bear', fmtRangeValue(sc.bear, data, 'bear'), 'value mono');
    setText('val-m-base', fmtRangeValue(sc.base, data, 'base'), 'value mono');
    setText('val-m-bull', fmtRangeValue(sc.bull, data, 'bull'), 'value mono');
    setText('val-m-mkt', fmtRangeValue(mktEq, data, 'mkt'), 'value mono');

    let devText = '—';
    let devClass = 'value';
    if (Number.isFinite(baseEq) && baseEq !== 0 && Number.isFinite(mktEq)) {
      const dev = (mktEq - baseEq) / baseEq;
      devText = (dev >= 0 ? '+' : '') + (dev * 100).toFixed(1) + '%';
      if (Math.abs(dev) >= 0.2) devClass = 'value bad';
      else if (Math.abs(dev) >= 0.08) devClass = 'value warn';
      else devClass = 'value ok';
    }
    setText('val-m-dev', devText, devClass);

    const vals = [bear, base, bull, mkt].filter((n) => Number.isFinite(n));
    if (vals.length < 2 || !plot || !empty) {
      if (empty) empty.classList.remove('hidden');
      if (plot) plot.classList.add('hidden');
      return;
    }
    if (_rangeUnit === 'ps' && !Number.isFinite(totalShares(data))) {
      if (empty) {
        empty.classList.remove('hidden');
        empty.textContent = '缺少总股本，无法切换每股刻度；请先补齐股本口径。';
      }
      if (plot) plot.classList.add('hidden');
      return;
    }
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    const pad = (maxV - minV) * 0.08 || Math.abs(maxV) * 0.05 || 1;
    const lo = minV - pad;
    const hi = maxV + pad;
    const left = posPct(Math.min(bear, bull, base), lo, hi);
    const right = posPct(Math.max(bear, bull, base), lo, hi);
    const band = $('val-range-band');
    if (band) {
      band.style.left = left + '%';
      band.style.width = Math.max(2, right - left) + '%';
    }
    const place = (id, value, label, tip) => {
      const node = $(id);
      if (!node || !Number.isFinite(Number(value))) {
        if (node) node.style.display = 'none';
        return;
      }
      node.style.display = '';
      node.style.left = posPct(value, lo, hi) + '%';
      node.title = tip || '';
      const span = node.querySelector('span');
      if (span && tip) span.textContent = label;
    };
    const fmtAxis = (v) => (_rangeUnit === 'ps' ? fmtPs(v) : yi(v));
    place('val-tick-bear', bear, '悲观', '悲观 ' + fmtAxis(bear));
    place('val-tick-mid', base, '中枢', '中枢 ' + fmtAxis(base));
    place('val-tick-bull', bull, '乐观', '乐观 ' + fmtAxis(bull));
    place('val-tick-mkt', mkt, _rangeUnit === 'ps' ? '股价' : '市价', (_rangeUnit === 'ps' ? '股价 ' : '市价 ') + fmtAxis(mkt));
    const axis = $('val-range-axis');
    if (axis) {
      const sh = totalShares(data);
      axis.textContent = '主模型 ' + zhModel(sc.source || '—')
        + (sc.note ? (' · ' + sc.note) : '')
        + ' · 单位 ' + (_rangeUnit === 'ps' ? '元/股' : '亿元')
        + (_rangeUnit === 'ps' && Number.isFinite(sh) ? (' · 总股本 ' + (sh / 1e8).toFixed(2) + ' 亿股') : '')
        + ' · 轴域 ' + fmtAxis(lo) + ' — ' + fmtAxis(hi)
        + ' · 市价相对中枢 ' + devText
        + (((data.reverse || {}).expectation_gap) ? (' · ' + data.reverse.expectation_gap) : '');
    }
    empty.classList.add('hidden');
    empty.textContent = '运行后绘制悲观—中性—乐观区间与市场价格位置。';
    plot.classList.remove('hidden');
  }

  function profitDefs(data) {
    const p = (data && data.profit) || {};
    const ctype = (data && data.company_type) || {};
    const isCycle = (ctype.primary || '') === '强周期型'
      || ((ctype.dimensions || {}).industry_attr === '周期制造');
    return [
      {
        key: 'P1',
        title: '报告归母净利润',
        value: p.P1_reported,
        desc: '报表归母净利润',
        process: '直接取自财报归母净利润。',
        source: '报告期 ' + (((data && data.inputs) || {}).report_date || '—'),
      },
      {
        key: 'P2',
        title: '扣非归母净利润',
        value: p.P2_deducted,
        desc: '扣除非经常性损益后利润',
        process: p.p2_proxy != null
          ? '扣非缺失时存在代理值=' + yi(p.p2_proxy) + '（非扣非，不得冒充扣非）。'
          : '取自扣非归母净利润。',
        source: '扣非归母字段',
      },
      {
        key: 'P3',
        title: '证据审核调整后利润',
        value: p.P3_adjusted,
        desc: '仅已确认调整计入',
        process: '以扣非利润为起点，叠加调整台账中已确认且有证据的项目。',
        source: ((data && data.inputs) || {}).ledger_path || '调整台账',
        adjustments: p.adjustments_applied || [],
      },
      {
        key: 'P4',
        title: '标准化利润',
        value: p.P4_normalized,
        desc: '真实盈利能力主口径',
        process: p.note || '按企业类型规则将多期利润标准化（禁止单季度×4）。',
        source: '标准化利润 · 年报样本 '
          + String((((data && data.inputs) || {}).annual_history || []).length || 0) + ' 年',
      },
      {
        key: 'P5',
        title: '周期中枢利润',
        value: p.P5_cycle_mid,
        desc: isCycle ? '周期企业中枢' : '仅周期企业适用',
        process: isCycle
          ? '周期型企业取多期中枢利润。'
          : '当前企业非周期型，周期中枢不适用（显示为空属正常）。',
        source: '周期中枢利润',
        disabled: !isCycle && (p.P5_cycle_mid == null),
      },
    ];
  }

  function buildProfitDrillContent(item) {
    const wrap = el('div', 'val-detail');
    wrap.appendChild(el('p', '', item.desc));
    wrap.appendChild(el('h4', 'val-subhead', '计算过程'));
    wrap.appendChild(el('p', 'hint', item.process));
    wrap.appendChild(el('h4', 'val-subhead', '数据来源'));
    wrap.appendChild(el('p', 'hint mono', item.source));
    const adjs = item.adjustments || [];
    wrap.appendChild(el('h4', 'val-subhead', '调整项目'));
    if (!adjs.length) {
      wrap.appendChild(el('p', 'hint', '无已确认调整项入账。'));
    } else {
      const ul = el('ul', 'val-warn-list');
      adjs.forEach((a) => {
        const bit = typeof a === 'string'
          ? a
          : [a.item || a.name || a.type, a.amount != null ? yi(a.amount) : '', zhStatus(a.status || ''), a.evidence || '']
            .filter(Boolean).join(' · ');
        ul.appendChild(el('li', '', bit));
      });
      wrap.appendChild(ul);
    }
    if (_last && _last.profit && _last.profit.warnings && _last.profit.warnings.length) {
      wrap.appendChild(el('h4', 'val-subhead', '警告'));
      const ul = el('ul', 'val-warn-list');
      _last.profit.warnings.forEach((w) => ul.appendChild(el('li', '', w)));
      wrap.appendChild(ul);
    }
    return wrap;
  }

  function showDrillPanel(prefix, item) {
    const drill = $(prefix);
    const title = $(prefix + '-title');
    const body = $(prefix + '-body');
    if (!item || !drill || !body) return;
    if (title) title.textContent = item.title + ' · ' + yi(item.value);
    body.replaceChildren(buildProfitDrillContent(item));
    drill.hidden = false;
    drill.classList.remove('hidden');
  }

  function openProfitDrill(key) {
    const defs = profitDefs(_last);
    const item = defs.find((d) => d.key === key);
    if (!item) return;
    showDrillPanel('val-profit-drill', item);
    showDrillPanel('val-profit-center-drill', item);
    const onProfit = document.querySelector('#val-pane-profit.active');
    if (onProfit) {
      $('val-profit-center-drill')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }

  function closeProfitDrill() {
    ['val-profit-drill', 'val-profit-center-drill'].forEach((id) => {
      const drill = $(id);
      if (!drill) return;
      drill.hidden = true;
      drill.classList.add('hidden');
    });
  }

  function renderCoreProfit(data) {
    const box = $('val-profit-cards');
    if (!box) return;
    closeProfitDrill();
    if (!data) {
      box.replaceChildren(el('div', 'hint', '运行后展示利润口径链路；点击卡片查看计算过程。'));
      return;
    }
    const defs = profitDefs(data);
    box.replaceChildren(...defs.map((d) => {
      const card = el('button', 'val-profit-card' + (d.disabled ? ' disabled' : ''));
      card.type = 'button';
      card.dataset.profit = d.key;
      card.append(
        el('div', 'label', zhProfitKey(d.key)),
        el('div', 'title', d.title.replace(/^P\d\s*/, '')),
        el('div', 'value mono', yi(d.value)),
        el('div', 'sub hint', d.desc)
      );
      card.addEventListener('click', () => openProfitDrill(d.key));
      return card;
    }));
  }

  function modelApplicabilityLabel(m) {
    const appl = String((m && m.applicability) || '').toUpperCase();
    if (appl === 'A') return '适用';
    if (appl === 'B') return '交叉适用';
    if (appl === 'C') return '弱适用';
    if (appl === 'N/A' || (m && m.status) === 'N/A') return '不适用';
    return appl ? zhStatus(appl) : '—';
  }

  function modelComputeLabel(m) {
    const st = String((m && m.status) || '');
    if (st === 'PASS') return '成功';
    if (st === 'PROXY') return '代理参考';
    if (st === 'N/A') return '未计算';
    if (st === 'FAIL' || st === 'ERROR') return '失败';
    return st ? zhStatus(st) : '—';
  }

  function renderCoreModels(data) {
    const tb = document.querySelector('#val-overview-models tbody');
    if (!tb) return;
    if (!data) {
      tb.replaceChildren();
      const row = el('tr');
      const cell = el('td', 'hint', '运行后展示各模型适用性、结果与相对主估值差异');
      cell.colSpan = 6;
      row.appendChild(cell);
      tb.appendChild(row);
      return;
    }
    const primaryEq = primaryEquity(data);
    const primaryMeta = ((data.cross_validation || {}).primary) || {};
    const primaryKey = String(primaryMeta.key || primaryMeta.model_code || '').toUpperCase();
    const vals = data.valuations || {};
    const order = [
      ['PE', '市盈率'],
      ['CYCLE_PE', '周期市盈率'],
      ['PB', '市净率'],
      ['DIVIDEND_A', '股息折现甲'],
      ['DIVIDEND_B', '股息折现乙'],
      ['DIVIDEND_YIELD', '股息率'],
      ['DCF_FORMAL', '正式现金流折现'],
      ['DCF', '利润资本化（参考）'],
      ['EV_EBITDA', '企业价值倍数'],
    ];
    const nodes = order.map(([key, label]) => {
      const m = vals[key] || {};
      if (!m.status && !m.reason && !m.note && m.equity_value == null && !(m.scenarios || {}).base) {
        return null;
      }
      let equity = modelEquity(m);
      const code = m.model_code || (key === 'DCF' ? 'PROFIT_CAP_PROXY' : key);
      const isPrimary = !!primaryKey && (
        key.toUpperCase() === primaryKey ||
        String(code).toUpperCase() === primaryKey ||
        String(code).toUpperCase().includes(primaryKey)
      );
      const noteBits = [];
      if (isPrimary) noteBits.push('主模型');
      if (m.reason) noteBits.push(m.reason);
      if (m.note) noteBits.push(m.note);
      if (m.calibration_status) noteBits.push('校准:' + m.calibration_status);
      let delta = isPrimary ? '主估值' : '—';
      const eq = Number(equity);
      if (!isPrimary && Number.isFinite(eq) && Number.isFinite(primaryEq) && primaryEq !== 0) {
        const d = (eq - primaryEq) / primaryEq;
        delta = (d >= 0 ? '+' : '') + (d * 100).toFixed(1) + '%';
      }
      const tr = el('tr');
      tr.className = (isPrimary ? 'val-primary-row ' : '') + 'val-row-drill';
      tr.dataset.drillPane = 'models';
      tr.dataset.modelKey = key;
      tr.title = '打开估值模型中心查看细节';
      appendCell(tr, label + (isPrimary ? ' ★' : ''), 'mono');
      appendCell(tr, modelApplicabilityLabel(m));
      appendCell(tr, modelComputeLabel(m));
      appendCell(tr, yi(equity), 'mono');
      appendCell(tr, delta, 'mono');
      appendCell(tr, noteBits.join(' · ') || '—', 'hint');
      return tr;
    });

    const rev = data.reverse || {};
    if (rev && (rev.status || rev.implied_profit != null)) {
      const tr = el('tr');
      tr.className = 'val-row-drill';
      tr.dataset.drillPane = 'reverse';
      tr.title = '打开反向估值中心';
      appendCell(tr, '反向估值', 'mono');
      appendCell(tr, rev.status === 'N/A' ? '不适用' : '适用');
      appendCell(tr, modelComputeLabel(rev));
      appendCell(tr, '隐含利润 ' + yi(rev.implied_profit), 'mono');
      appendCell(tr, rev.expectation_gap || '—');
      appendCell(tr, '假设市盈率 ' + (rev.assumed_pe != null ? Number(rev.assumed_pe).toFixed(2) : '—')
        + ' · 隐含三年复合增速 ' + pct(rev.implied_cagr_3y), 'hint');
      nodes.push(tr);
    }
    tb.replaceChildren(...nodes.filter(Boolean));
  }

  function renderCoreRisks(data) {
    if (!data) {
      fillList('val-risk-hard', [], '—');
      fillList('val-risk-review', [], '—');
      fillList('val-risk-quality', [], '—');
      fillList('val-risk-ops', [], '—');
      fillList('val-risk-fail', [], '—');
      return;
    }
    const stops = data.hard_stops || [];
    fillList('val-risk-hard', stops.length ? stops.map(zhHardStop) : [], '无硬性阻断');

    const review = [];
    const cl = data.review_checklist || {};
    (cl.items || []).forEach((it) => {
      if (!it) return;
      const st = String(it.status || '').toUpperCase();
      if (st === 'FAIL' || st === 'WARN' || it.blocking) {
        review.push((it.title || it.id || '项') + '：' + (it.detail || zhStatus(st)));
      }
    });
    if (!cl.formal_conclusion_allowed) {
      review.push('正式结论不允许（审核清单未全部通过 / 自动运行恒为草稿）');
    }
    (data.valuations || {}).PE && String(data.valuations.PE.calibration_status || '') === 'uncalibrated'
      && review.push('市盈率参数未校准，需人工复核');
    const ctype = data.company_type || {};
    if ((ctype.review_status || 'DRAFT') !== 'CONFIRMED' && (ctype.review_status || 'DRAFT') !== 'APPROVED') {
      review.push('企业类型尚未人工确认（' + zhStatus(ctype.review_status || 'DRAFT') + '）');
    }
    fillList('val-risk-review', review, '暂无复核项');

    const quality = [];
    const fq = data.financial_quality || {};
    (fq.signals || []).forEach((s) => {
      quality.push(zhStatus(s.severity || 'INFO') + ' · ' + (s.title || s.signal_id || '')
        + (s.evidence ? '：' + s.evidence : ''));
    });
    (data.data_quality || {}).warnings && (data.data_quality.warnings || []).forEach((w) => {
      if (/财务|应收|存货|现金流|扣非|利润质量/.test(String(w))) quality.push(String(w));
    });
    fillList('val-risk-quality', quality, '暂无财务质量信号');

    const ops = [];
    (data.risks || []).forEach((r) => {
      if (!r) return;
      const tier = r.tier || r.severity || 'INFO';
      const bit = zhStatus(tier) + ' · ' + (r.risk_type || r.title || r.risk_id || '')
        + (r.evidence ? '：' + r.evidence : '');
      if (/经营|行业|竞争|产能|库存|需求|周期/.test(bit) || tier === 'HIGH_REVIEW' || tier === 'VETO') {
        ops.push(bit);
      } else if (!stops.includes(r.evidence)) {
        ops.push(bit);
      }
    });
    const dims = ctype.dimensions || {};
    if (dims.industry_attr) ops.push('行业属性：' + dims.industry_attr);
    if (dims.operating_stage) ops.push('经营阶段：' + dims.operating_stage);
    fillList('val-risk-ops', ops, '暂无经营/行业风险条目');

    const fail = [
      '利润调整无证据或不为已确认状态',
      '关键数据缺失或数据/利润暂缓',
      '参数未校准仍给出正式结论',
      '披露日后数据被前视使用（时点不完整）',
      '过期缓存或股本/市值口径无法核对',
    ];
    if (((data.inputs || {}).pit_status || '') !== 'PIT_OK') {
      fail.unshift('当前时点=' + zhStatus((data.inputs || {}).pit_status || 'PIT_INCOMPLETE') + '，正式结论失效');
    }
    fillList('val-risk-fail', fail, '—');
  }

  function renderSummary(data) {
    const box = $('val-summary');
    if (!box) return;
    if (!data) {
      box.textContent = '尚未运行';
      renderMeta(null);
      setText('val-quick-primary', '—');
      setText('val-quick-mkt', '—');
      setText('val-quick-gap', '—');
      setText('val-quick-formal', '—');
      return;
    }
    const ct = (data.company_type || {}).primary || '—';
    const profit = data.profit || {};
    const rev = data.reverse || {};
    const name = (data.company || {}).name || '';
    const p4 = Number(profit.P4_normalized);
    const summary = el('div');
    summary.append(
      el('b', '', data.symbol || ''),
      text(' ' + name + ' · 计算 '),
      el('code', '', zhStatus(data.compute_status || data.status || '')),
      text(' · 审核 '),
      el('code', '', zhStatus(data.review_status || 'DRAFT')),
      text(' · 类型 ' + ct + ' · 标准化利润 ' + yi(profit.P4_normalized)),
      text(' · 预期差 ' + (rev.expectation_gap || '—'))
    );
    const nodes = [summary];
    if (Number.isFinite(p4) && p4 <= 0) {
      const lossHint = el('p', 'hint');
      lossHint.style.margin = '8px 0 0';
      lossHint.append(
        text('当前标准化利润≤0（亏损/微利），市盈率与利润资本化参考模型标记为'),
        el('strong', '', '模型不适用'),
        text('，不是缺数；请看市净率与反向估值。')
      );
      nodes.push(lossHint);
    }
    const disclaimer = el('p', 'hint', data.disclaimer || '研究输出，非买卖建议');
    disclaimer.style.margin = '8px 0 0';
    nodes.push(disclaimer);
    box.replaceChildren(...nodes);
    renderMeta(data);

    const mkt = data.market_state || {};
    const cl = data.review_checklist || {};
    setText('val-quick-primary', yi(primaryEquity(data)));
    setText('val-quick-mkt', yi(mkt.market_cap_total || mkt.market_cap));
    setText('val-quick-gap', rev.expectation_gap || '—');
    setText('val-quick-formal', cl.formal_conclusion_allowed ? '是' : '否');
  }

  function fieldPresent(inputs, keys) {
    return keys.some((k) => {
      const v = inputs[k];
      return v !== undefined && v !== null && v !== '';
    });
  }

  function computeCompleteness(data) {
    const inputs = (data && data.inputs) || {};
    const schema = ((data && data.data_quality) || {}).schema || {};
    if (schema.present_fields && (schema.missing_r0 || schema.missing_r1)) {
      const present = (schema.present_fields || []).length;
      const miss = (schema.missing_r0 || []).length + (schema.missing_r1 || []).length;
      const total = present + miss;
      if (total > 0) {
        return {
          rate: present / total,
          present,
          total,
          missing: [...(schema.missing_r0 || []), ...(schema.missing_r1 || [])],
          source: 'schema',
        };
      }
    }
    const checklist = [
      ['报告期', ['report_date']],
      ['归母净利润', ['np_parent']],
      ['扣非净利润', ['np_adj']],
      ['收盘价', ['close']],
      ['总股本', ['shares', 'total_shares']],
      ['流通股本', ['float_shares']],
      ['BPS', ['bps']],
      ['EPS', ['eps']],
      ['ROE', ['roe']],
      ['披露日', ['publish_date']],
      ['总市值', ['market_cap_total', 'market_cap']],
    ];
    const missing = [];
    let present = 0;
    checklist.forEach(([label, keys]) => {
      if (fieldPresent(inputs, keys)) present += 1;
      else missing.push(label);
    });
    return {
      rate: checklist.length ? present / checklist.length : 0,
      present,
      total: checklist.length,
      missing,
      source: 'key_fields',
    };
  }

  function mapDataAdmission(data) {
    if (!data) {
      return { code: '待校验', tone: '', reason: '尚未运行数据校验' };
    }
    const dq = data.data_quality || {};
    const raw = String(dq.status || '').toUpperCase();
    const stops = data.hard_stops || [];
    const dataStops = stops.filter((s) => /DATA_|CACHE_|NO_FUND|KEY_FIELDS|SHARES_MCAP|SCHEMA/.test(String(s)));
    const schema = dq.schema || {};
    const pit = String((data.inputs || {}).pit_status || '');

    if (raw === 'REJECT' || raw === 'HOLD' || raw === 'FAIL' || schema.status === 'FAIL' || dataStops.length) {
      const topWarn = (dq.warnings || []).slice(0, 2).join('；');
      return {
        code: 'BLOCKED',
        tone: 'bad',
        reason: '关键数据不满足计算/正式结论要求'
          + (dataStops.length ? ' · ' + dataStops.join(', ') : '')
          + (schema.missing_r0 && schema.missing_r0.length ? ' · 缺R0:' + schema.missing_r0.join(',') : '')
          + (topWarn ? ' · ' + topWarn : ''),
      };
    }
    if (
      raw === 'WARN'
      || pit === 'PIT_INCOMPLETE'
      || schema.status === 'WARN'
      || (dq.warnings || []).length
    ) {
      return {
        code: 'REVIEW',
        tone: 'warn',
        reason: '存在需人工确认的问题（时点完整性/缺字段/警告），不可因计算成功视为数据可靠',
      };
    }
    if (raw === 'PASS' || raw === 'OK') {
      return { code: 'PASS', tone: 'ok', reason: '数据满足对应模型的准入要求' };
    }
    return { code: raw || 'REVIEW', tone: 'warn', reason: '数据状态待人工确认' };
  }

  function renderAdmissionSplit(data) {
    const admit = mapDataAdmission(data);
    setText('val-admit-data-status', zhAdmitLabel(admit.code), 'value ' + admit.tone);
    setText('val-admit-data-sub', admit.reason.replace(/PIT/g, '时点完整性'), 'sub hint');
    const computeRaw = data ? (data.compute_status || data.status || '—') : '未运行';
    const reviewRaw = data ? (data.review_status || 'DRAFT') : '—';
    setText('val-admit-compute-status', data ? zhStatus(computeRaw) : '未运行', 'value ' + toneForStatus(computeRaw));
    setText(
      'val-admit-compute-sub',
      data
        ? ('审核 ' + zhStatus(reviewRaw) + ' · 计算成功≠数据可靠')
        : '计算成功 ≠ 数据可靠',
      'sub hint'
    );
    const note = $('val-admit-note');
    if (note && data) {
      const computeOk = /SUCCESS|PASS|OK/i.test(String(computeRaw));
      const computeBlocked = /BLOCKED|FAIL|HOLD|REJECT/i.test(String(computeRaw));
      if (admit.code !== 'PASS' && computeOk) {
        note.textContent = '注意：本次估值计算为 ' + zhStatus(computeRaw) + '，但数据准入为 ' + zhAdmitLabel(admit.code)
          + '。请勿将“模型跑通”误读为“数据完全可信”。';
      } else if (admit.code === 'BLOCKED' || computeBlocked) {
        note.textContent = '数据准入 ' + zhAdmitLabel(admit.code) + ' · 计算 ' + zhStatus(computeRaw)
          + '。可继续研究草稿，但不得据此给出正式结论；请先处理硬停/勾稽/时点完整性问题。';
      } else {
        note.textContent = '数据完整性与估值计算状态必须分开解读：模型跑通不代表数据完全可信，也不能据此给出正式结论。';
      }
    }
  }

  function renderData(data) {
    const box = $('val-data-body');
    if (!box) return;
    renderAdmissionSplit(data);
    if (!data) {
      box.textContent = '运行后展示完整率、时点匹配、三大报表勾稽、股本市值口径、单位币种、数据源与异常冲突。';
      box.className = 'hint';
      return;
    }

    const dq = data.data_quality || {};
    const inputs = data.inputs || {};
    const mkt = data.market_state || {};
    const schema = dq.schema || {};
    const checks = data.consistency_checks || dq.consistency_checks || {};
    const findings = checks.findings || checks.items || [];
    const comp = computeCompleteness(data);
    const wrap = el('div', 'val-detail val-data-center');

    // 完整率
    const rateCard = el('div', 'val-data-rate');
    const pctVal = (comp.rate * 100).toFixed(0) + '%';
    rateCard.append(
      el('div', 'label', '财务数据完整率'),
      el('div', 'value mono ' + (comp.rate >= 0.9 ? 'ok' : comp.rate >= 0.7 ? 'warn' : 'bad'), pctVal),
      el('div', 'sub hint', comp.present + ' / ' + comp.total + ' · 依据 ' + (comp.source === 'schema' ? '指标字典' : '关键字段清单'))
    );
    const bar = el('div', 'bar-wrap');
    const fill = el('div', 'bar');
    fill.style.width = Math.max(0, Math.min(100, comp.rate * 100)) + '%';
    bar.appendChild(fill);
    rateCard.appendChild(bar);
    wrap.appendChild(rateCard);

    // PIT / 披露匹配
    const pit = inputs.pit_status || '—';
    const publish = inputs.publish_date || schema.publish_date || '—';
    const report = inputs.report_date || '—';
    const cutoff = data.data_cutoff_date || '—';
    const pitBlock = el('div', 'val-data-block');
    pitBlock.appendChild(el('h4', 'val-subhead', '财报披露日与估值截止日匹配'));
    const pitGrid = el('div', 'val-kv-grid');
    [
      ['时点状态', zhStatus(pit)],
      ['时点代理说明', inputs.pit_proxy || '—'],
      ['报告期', report],
      ['披露日', publish || '缺失'],
      ['数据截止日', cutoff],
      ['估值日期', data.valuation_date || '—'],
    ].forEach(([k, v]) => {
      const item = el('div', 'val-kv');
      item.append(el('div', 'label', k), el('div', 'value mono', v));
      pitGrid.appendChild(item);
    });
    pitBlock.appendChild(pitGrid);
    if (pit !== 'PIT_OK') {
      pitBlock.appendChild(el(
        'p',
        'hint',
        '披露日不可用或与截止日不匹配时标记为「时点不完整」：可出研究稿，但不得作为正式结论依据。'
      ));
    }
    wrap.appendChild(pitBlock);

    // 三大报表勾稽
    const consBlock = el('div', 'val-data-block');
    consBlock.appendChild(el('h4', 'val-subhead', '三大报表勾稽情况'));
    if (findings.length) {
      const table = el('table');
      const thead = el('thead');
      const hr = el('tr');
      ['检查项', '级别', '证据'].forEach((h) => hr.appendChild(el('th', '', h)));
      thead.appendChild(hr);
      table.appendChild(thead);
      const tbody = el('tbody');
      findings.forEach((f) => {
        const tr = el('tr');
        appendCell(tr, f.title || f.check_id || '—');
        appendCell(tr, zhStatus(f.severity || checks.status || '—'));
        appendCell(tr, f.evidence || '—', 'hint');
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      const tw = el('div', 'table-wrap');
      tw.appendChild(table);
      consBlock.appendChild(tw);
      consBlock.appendChild(el('p', 'hint', '勾稽总状态：' + zhStatus(checks.status || '—')));
    } else {
      consBlock.appendChild(el(
        'p',
        'hint',
        '本次运行未返回详细勾稽 findings。后端最小集覆盖资产负债结构、经营现金流与利润背离、市值/资产粗检；请结合警告与财务质量信号复核。'
      ));
    }
    wrap.appendChild(consBlock);

    // 股本市值 / 单位币种 / 数据源
    const metaBlock = el('div', 'val-data-block');
    metaBlock.appendChild(el('h4', 'val-subhead', '口径 · 单位 · 数据源'));
    const metaGrid = el('div', 'val-kv-grid');
    [
      ['股本口径', zhSharesBasis(inputs.shares_basis || mkt.shares_basis || 'total')],
      ['总股本', inputs.shares != null ? String(inputs.shares) : (inputs.total_shares != null ? String(inputs.total_shares) : '—')],
      ['流通股本', inputs.float_shares != null ? String(inputs.float_shares) : '—'],
      ['总市值', yi(mkt.market_cap_total || mkt.market_cap || inputs.market_cap_total)],
      ['流通市值', yi(mkt.market_cap_float || inputs.market_cap_float)],
      ['币种', zhCurrency(inputs.currency || schema.currency || (data.profit || {}).unit || 'CNY')],
      ['合并口径', zhConsolidation(inputs.consolidation || schema.consolidation || 'consolidated')],
      ['期间类型', zhPeriodType(inputs.period_type || schema.period_type || '—')],
      ['单位体系', zhCurrency(schema.unit_system || 'CNY')],
      ['数据源', inputs.fund_source || '—'],
      ['缓存/快照', inputs.cache_path ? String(inputs.cache_path).split(/[/\\]/).slice(-2).join('/') : '—'],
      ['更新/交易日', inputs.trade_date || data.created_at || '—'],
      ['字典版本', inputs.dictionary_version || schema.dictionary_version || '—'],
      ['多期条数', String(inputs.history_n || 0) + ' / ' + String(inputs.history_total_n || 0)],
    ].forEach(([k, v]) => {
      const item = el('div', 'val-kv');
      item.append(el('div', 'label', k), el('div', 'value mono', v));
      metaGrid.appendChild(item);
    });
    metaBlock.appendChild(metaGrid);
    wrap.appendChild(metaBlock);

    // 缺失 / 异常 / 冲突
    const issueBlock = el('div', 'val-data-block');
    issueBlock.appendChild(el('h4', 'val-subhead', '缺失 · 异常 · 冲突数据'));
    const issues = el('div', 'val-issue-grid');

    const missCol = el('div', 'val-issue-col');
    missCol.appendChild(el('div', 'val-risk-col-title', '缺失数据'));
    const missList = el('ul', 'val-risk-list');
    if (comp.missing.length) comp.missing.forEach((m) => missList.appendChild(el('li', '', m)));
    else missList.appendChild(el('li', 'hint', '关键字段未见缺失'));
    missCol.appendChild(missList);
    issues.appendChild(missCol);

    const warnCol = el('div', 'val-issue-col');
    warnCol.appendChild(el('div', 'val-risk-col-title', '异常 / 警告'));
    const warnList = el('ul', 'val-risk-list');
    const warns = dq.warnings || [];
    if (warns.length) warns.forEach((w) => warnList.appendChild(el('li', '', w)));
    else warnList.appendChild(el('li', 'hint', '无警告'));
    warnCol.appendChild(warnList);
    issues.appendChild(warnCol);

    const conflictCol = el('div', 'val-issue-col');
    conflictCol.appendChild(el('div', 'val-risk-col-title', '冲突数据'));
    const conflictList = el('ul', 'val-risk-list');
    const conflicts = [];
    const totalSh = Number(inputs.shares || inputs.total_shares);
    const floatSh = Number(inputs.float_shares);
    if (Number.isFinite(totalSh) && Number.isFinite(floatSh) && floatSh > totalSh) {
      conflicts.push('流通股本大于总股本');
    }
    findings.forEach((f) => {
      if (String(f.severity || '').toUpperCase() === 'HOLD' || String(f.severity || '').toUpperCase() === 'WARN') {
        conflicts.push((f.title || f.check_id) + '：' + (f.evidence || ''));
      }
    });
    if (inputs.np_parent != null && inputs.np_adj != null
      && Number(inputs.np_adj) > Number(inputs.np_parent) * 1.05) {
      conflicts.push('扣非净利润显著高于归母净利润，请核对口径');
    }
    if (conflicts.length) conflicts.forEach((c) => conflictList.appendChild(el('li', '', c)));
    else conflictList.appendChild(el('li', 'hint', '未检出明显冲突'));
    conflictCol.appendChild(conflictList);
    issues.appendChild(conflictCol);

    issueBlock.appendChild(issues);
    wrap.appendChild(issueBlock);

    box.className = '';
    box.replaceChildren(wrap);
  }

  function deltaText(cur, prev) {
    const a = Number(cur);
    const b = Number(prev);
    if (!Number.isFinite(a) || !Number.isFinite(b)) return '—';
    if (b === 0) return a === 0 ? '0' : '—';
    const d = (a - b) / Math.abs(b);
    return (d >= 0 ? '+' : '') + (d * 100).toFixed(1) + '%';
  }

  function renderProfit(data) {
    const tb = document.querySelector('#val-profit-table tbody');
    const note = $('val-profit-note');
    const chain = $('val-profit-chain');
    const adjBox = $('val-profit-adjustments');
    const histBox = $('val-profit-history');

    if (!data || !data.profit) {
      if (tb) tb.replaceChildren();
      if (note) note.textContent = '';
      setText('val-profit-hero-p4', '待计算', 'value mono');
      setText('val-profit-hero-sub', '真实可持续盈利能力，禁止单季度×4', 'sub hint');
      setText('val-profit-hero-side', '报告利润/扣非/调整后利润口径全程保留，互不覆盖。', 'val-profit-hero-side hint');
      if (chain) chain.replaceChildren(el('div', 'hint', '运行后展示利润标准化链路。'));
      if (adjBox) { adjBox.className = 'hint'; adjBox.textContent = '运行后展示。'; }
      if (histBox) { histBox.className = 'hint'; histBox.textContent = '运行后展示。'; }
      return;
    }

    const p = data.profit;
    const ctype = data.company_type || {};
    const isCycle = (ctype.primary || '') === '强周期型'
      || ((ctype.dimensions || {}).industry_attr === '周期制造');

    setText('val-profit-hero-p4', yi(p.P4_normalized), 'value mono');
    setText(
      'val-profit-hero-sub',
      zhStatus(p.status || '—') + ' · 企业类型 ' + (ctype.primary || '—') + ' · 主估值利润基础',
      'sub hint'
    );
    const side = $('val-profit-hero-side');
    if (side) {
      side.textContent = '相对报告利润 '
        + deltaText(p.P4_normalized, p.P1_reported)
        + ' · 相对扣非 '
        + deltaText(p.P4_normalized, p.P2_deducted)
        + ' · 口径并列保留，不以报表利润直接估值';
    }

    const levels = [
      { key: 'P1', title: '报告归母', value: p.P1_reported, role: '披露原值' },
      { key: 'P2', title: '扣非归母', value: p.P2_deducted, role: '剔除非经常性' },
      { key: 'P3', title: '调整后', value: p.P3_adjusted, role: '证据审核' },
      { key: 'P4', title: '标准化', value: p.P4_normalized, role: '核心竞争力', hero: true },
      { key: 'P5', title: '周期中枢', value: p.P5_cycle_mid, role: isCycle ? '周期适用' : '非周期不适用' },
    ];

    if (chain) {
      const nodes = [];
      levels.forEach((lv, idx) => {
        const card = el('button', 'val-chain-node' + (lv.hero ? ' hero' : '') + (lv.value == null && lv.key === 'P5' ? ' disabled' : ''));
        card.type = 'button';
        card.append(
          el('div', 'key', zhProfitKey(lv.key)),
          el('div', 'title', lv.title),
          el('div', 'value mono', yi(lv.value)),
          el('div', 'role hint', lv.role)
        );
        card.addEventListener('click', () => openProfitDrill(lv.key));
        nodes.push(card);
        if (idx < levels.length - 1) nodes.push(el('div', 'val-chain-arrow', '→'));
      });
      chain.replaceChildren(...nodes);
    }

    const rowDefs = [
      ['报告归母利润', p.P1_reported, null, '报表利润，只读保留'],
      ['扣非归母利润', p.P2_deducted, p.P1_reported, p.p2_proxy != null ? '存在扣非代理值，不得冒充扣非' : '扣非归母'],
      ['调整后利润', p.P3_adjusted, p.P2_deducted, '仅已确认且有证据的调整计入'],
      ['标准化利润', p.P4_normalized, p.P3_adjusted, '类型规则标准化；禁止单季度×4'],
      ['周期中枢利润', p.P5_cycle_mid, p.P4_normalized, isCycle ? '周期中枢利润' : '仅周期企业适用'],
    ];
    const keyMap = {
      '报告归母利润': 'P1',
      '扣非归母利润': 'P2',
      '调整后利润': 'P3',
      '标准化利润': 'P4',
      '周期中枢利润': 'P5',
    };
    if (tb) {
      tb.replaceChildren(...rowDefs.map(([name, val, prev, desc]) => {
        const tr = el('tr');
        tr.style.cursor = 'pointer';
        tr.title = '查看计算过程';
        tr.addEventListener('click', () => openProfitDrill(keyMap[name] || 'P4'));
        appendCell(tr, name);
        appendCell(tr, yi(val), 'mono');
        appendCell(tr, deltaText(val, prev), 'mono');
        appendCell(tr, desc, 'hint');
        return tr;
      }));
    }

    if (adjBox) {
      const adjs = p.adjustments_applied || [];
      if (!adjs.length) {
        adjBox.className = 'hint';
        adjBox.textContent = '无已确认调整项入账；草稿台账不计入调整后利润。调整后=' + yi(p.P3_adjusted) + '（通常等于扣非利润）。';
      } else {
        const table = el('table');
        const thead = el('thead');
        const hr = el('tr');
        ['项目', '金额', '状态', '证据'].forEach((h) => hr.appendChild(el('th', '', h)));
        thead.appendChild(hr);
        table.appendChild(thead);
        const tbody = el('tbody');
        adjs.forEach((a) => {
          const tr = el('tr');
          if (typeof a === 'string') {
            appendCell(tr, a);
            appendCell(tr, '—');
            appendCell(tr, '—');
            appendCell(tr, '—', 'hint');
          } else {
            appendCell(tr, a.item || a.name || a.type || '—');
            appendCell(tr, a.amount != null ? yi(a.amount) : '—', 'mono');
            appendCell(tr, zhStatus(a.status || a.review_status || '—'));
            appendCell(tr, a.evidence || a.source || '—', 'hint');
          }
          tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        const tw = el('div', 'table-wrap');
        tw.appendChild(table);
        adjBox.className = '';
        adjBox.replaceChildren(tw);
      }
    }

    if (histBox) {
      const hist = (data.inputs || {}).annual_history || [];
      if (!hist.length) {
        histBox.className = 'hint';
        histBox.textContent = '无年报样本；标准化利润规则说明：' + (p.note || '—');
      } else {
        const table = el('table');
        const thead = el('thead');
        const hr = el('tr');
        ['报告期', '扣非净利润', 'EPS', 'ROE'].forEach((h) => hr.appendChild(el('th', '', h)));
        thead.appendChild(hr);
        table.appendChild(thead);
        const tbody = el('tbody');
        hist.forEach((h) => {
          const tr = el('tr');
          appendCell(tr, h.report_date || '—', 'mono');
          appendCell(tr, yi(h.np_adj), 'mono');
          appendCell(tr, h.eps != null ? String(h.eps) : '—', 'mono');
          appendCell(tr, h.roe != null ? String(h.roe) + '%' : '—', 'mono');
          tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        const tw = el('div', 'table-wrap');
        tw.appendChild(table);
        const tip = el('p', 'hint', p.note || '标准化利润由类型规则与年报样本形成，不覆盖报告/扣非/调整后利润口径。');
        histBox.className = '';
        histBox.replaceChildren(tw, tip);
      }
    }

    if (note) {
      const warns = p.warnings || [];
      note.textContent = (p.note || '')
        + (warns.length ? (' · 警告：' + warns.join('；')) : '')
        + ' · 原则：各口径并列、证据审核、禁止单季度×4。';
    }
  }

  function renderForecast(data) {
    const tb = document.querySelector('#val-forecast-table tbody');
    const note = $('val-forecast-note');
    const cards = $('val-fc-cards');
    if (!data || !data.forecast) {
      if (tb) tb.replaceChildren();
      if (note) note.textContent = '';
      if (cards) cards.replaceChildren(el('div', 'hint', '运行后展示悲观 / 中性 / 乐观情景卡片。'));
      setText('val-fc-horizon', '—');
      setText('val-fc-anchor', '—');
      setText('val-fc-status', '—');
      setText('val-fc-span', '—');
      return;
    }
    const fc = data.forecast;
    const p4 = (data.profit || {}).P4_normalized;
    const sc = fc.scenarios || {};
    const labels = {
      bear: { name: '悲观', tone: 'warn' },
      base: { name: '中性', tone: '' },
      bull: { name: '乐观', tone: 'ok' },
    };
    const order = ['bear', 'base', 'bull'];
    const nps = order.map((k) => Number((sc[k] || {}).np)).filter((n) => Number.isFinite(n));
    const span = nps.length >= 2
      ? yi(Math.min(...nps)) + ' — ' + yi(Math.max(...nps))
      : '—';

    setText('val-fc-horizon', (fc.horizon_years != null ? fc.horizon_years + ' 年' : '—'));
    setText('val-fc-anchor', yi(p4), 'value mono');
    setText('val-fc-status', zhStatus(fc.status || '—'), 'value ' + toneForStatus(fc.status));
    setText('val-fc-span', span, 'value mono');

    if (cards) {
      cards.replaceChildren(...order.map((k) => {
        const row = sc[k] || {};
        const meta = labels[k];
        const card = el('div', 'val-fc-card ' + meta.tone);
        card.append(
          el('div', 'label', meta.name),
          el('div', 'value mono', yi(row.np)),
          el('div', 'sub hint', '相对标准化利润 ' + deltaText(row.np, p4)),
          el('ul', 'val-fc-assumptions')
        );
        const ul = card.querySelector('ul');
        const assumptions = row.assumptions || [];
        if (!assumptions.length) ul.appendChild(el('li', 'hint', '无显式假设'));
        else assumptions.forEach((a) => ul.appendChild(el('li', '', a)));
        return card;
      }));
    }

    if (tb) {
      tb.replaceChildren(...order.map((k) => {
        const row = sc[k] || {};
        const tr = el('tr');
        appendCell(tr, labels[k].name);
        appendCell(tr, yi(row.np), 'mono');
        appendCell(tr, deltaText(row.np, p4), 'mono');
        appendCell(tr, (row.assumptions || []).join('；') || '—', 'hint');
        return tr;
      }));
    }
    if (note) {
      note.textContent = (fc.note || '情景由规则缩放生成，行业驱动变量在模板补齐后将替换为经营变量传导。')
        + ' · 锚点利润使用标准化利润，而非单季年化。';
    }
  }

  function renderModels(data) {
    const tb = document.querySelector('#val-models-table tbody');
    const notes = $('val-model-notes');
    if (!tb) return;

    if (!data) {
      tb.replaceChildren();
      setText('val-model-primary', '—');
      setText('val-model-primary-eq', '—');
      setText('val-model-formal', '—');
      setText('val-model-cross-n', '—');
      const box = $('val-pe-scenarios');
      if (box) box.replaceChildren();
      if (notes) notes.textContent = '';
      return;
    }

    const cv = data.cross_validation || {};
    const primary = cv.primary || {};
    const primaryEq = primaryEquity(data);
    const formal = (data.review_checklist || {}).formal_conclusion_allowed;
    const cross = cv.cross || cv.cross_models || [];
    const crossN = Array.isArray(cross)
      ? cross.length
      : modelRows(data.valuations).filter((r) => r.status === '通过' || r.tier === '正式').length;

    setText('val-model-primary', zhModel(primary.model_code || primary.key || 'PE'));
    setText('val-model-primary-eq', yi(primaryEq), 'value mono');
    setText('val-model-formal', formal ? '是' : '否', 'value ' + (formal ? 'ok' : 'warn'));
    setText('val-model-cross-n', String(crossN));

    const primaryCode = String(primary.model_code || primary.key || '').toUpperCase();
    const rows = modelRows(data.valuations);
    tb.replaceChildren(...rows.map((r) => {
      const row = el('tr');
      const isPrimary = primaryCode && (
        String(r.code || '').toUpperCase() === primaryCode ||
        String(r.key || '').toUpperCase() === primaryCode ||
        String(r.code || '').toUpperCase().includes(primaryCode)
      );
      if (isPrimary) row.className = 'val-primary-row';
      let delta = isPrimary ? '主估值' : '—';
      const eq = Number(r.equity);
      if (!isPrimary && Number.isFinite(eq) && Number.isFinite(primaryEq) && primaryEq !== 0) {
        const d = (eq - primaryEq) / primaryEq;
        delta = (d >= 0 ? '+' : '') + (d * 100).toFixed(1) + '%';
      }
      appendCell(row, zhModel(r.code || r.key || '—') + (isPrimary ? ' ★' : ''), 'mono');
      appendCell(row, r.tier);
      appendCell(row, r.status);
      appendCell(row, r.appl);
      appendCell(row, yi(r.equity), 'mono');
      appendCell(row, delta, 'mono');
      appendCell(row, (isPrimary ? '主模型 · ' : '') + (r.note || '—'), 'hint');
      return row;
    }));

    const box = $('val-pe-scenarios');
    if (box) {
      const pe = (data.valuations || {}).PE || {};
      const sc = pe.scenarios || {};
      if (!sc.base) {
        box.replaceChildren();
      } else {
        const wrap = el('div');
        wrap.appendChild(el('h4', 'val-subhead', '主估值市盈率三情景明细'));
        const table = el('table');
        table.setAttribute('aria-label', 'PE三情景');
        const thead = el('thead');
        const hr = el('tr');
        ['情景', 'PE', '利润基础', '股权价值'].forEach((h) => hr.appendChild(el('th', '', h)));
        thead.appendChild(hr);
        table.appendChild(thead);
        const tbody = el('tbody');
        ['bear', 'base', 'bull'].forEach((k) => {
          const s = sc[k] || {};
          const tr = el('tr');
          appendCell(tr, k);
          appendCell(tr, s.pe != null ? Number(s.pe).toFixed(2) : '—', 'mono');
          appendCell(tr, yi(s.profit), 'mono');
          appendCell(tr, yi(s.equity_value), 'mono');
          tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        const tw = el('div', 'table-wrap');
        tw.appendChild(table);
        wrap.appendChild(tw);
        const meta = el('p', 'hint');
        meta.textContent = [
          pe.profit_basis ? ('利润基础 ' + pe.profit_basis) : '',
          pe.parameter_source ? ('参数 ' + pe.parameter_source) : '',
          pe.calibration_status ? ('校准 ' + pe.calibration_status) : '',
          pe.applicability ? ('适用性 ' + pe.applicability) : '',
        ].filter(Boolean).join(' · ');
        wrap.appendChild(meta);
        box.replaceChildren(wrap);
      }
    }

    if (notes) {
      const bits = [
        '禁止将市盈率/市净率/股息/代理参考结果简单平均作为正式结论。',
        primary.reason ? ('主模型选择：' + primary.reason) : '',
        primary.selection_rule ? ('规则 ' + primary.selection_rule) : '',
      ].filter(Boolean);
      notes.textContent = bits.join(' ');
    }
  }

  function renderReverse(data) {
    const box = $('val-reverse-body');
    if (!box) return;
    if (!data || !data.reverse) {
      box.textContent = '运行后展示隐含利润、复合增速、相对标准化利润与中枢估值的偏离。';
      box.className = 'hint';
      setText('val-rev-gap', '—');
      setText('val-rev-implied', '—');
      setText('val-rev-cagr', '—');
      setText('val-rev-vs-p4', '—');
      return;
    }
    const r = data.reverse;
    const p4 = (data.profit || {}).P4_normalized;
    const primaryEq = primaryEquity(data);
    const mkt = Number(r.market_cap);
    setText('val-rev-gap', r.expectation_gap || '—');
    setText('val-rev-implied', yi(r.implied_profit), 'value mono');
    setText('val-rev-cagr', pct(r.implied_cagr_3y), 'value mono');
    setText('val-rev-vs-p4', deltaText(r.implied_profit, p4), 'value mono');

    const wrap = el('div', 'val-detail');
    const grid = el('div', 'val-kv-grid');
    [
      ['状态', zhStatus(r.status || '—')],
      ['当前市值', yi(r.market_cap)],
      ['假设市盈率', r.assumed_pe != null ? Number(r.assumed_pe).toFixed(2) : '—'],
      ['隐含利润', yi(r.implied_profit)],
      ['隐含三年复合增速', pct(r.implied_cagr_3y)],
      ['预期差', r.expectation_gap || '—'],
      ['相对标准化利润', deltaText(r.implied_profit, p4)],
      ['市值相对主估值中枢', (Number.isFinite(mkt) && Number.isFinite(primaryEq) && primaryEq)
        ? (((mkt - primaryEq) / primaryEq >= 0 ? '+' : '')
          + (((mkt - primaryEq) / primaryEq) * 100).toFixed(1) + '%')
        : '—'],
    ].forEach(([k, v]) => {
      const item = el('div', 'val-kv');
      item.append(el('div', 'label', k), el('div', 'value mono', v));
      grid.appendChild(item);
    });
    wrap.appendChild(grid);
    wrap.appendChild(el(
      'p',
      'hint',
      '反向估值解释“市价已经定价了怎样的利润与增长”，用于对照正向估值区间，而不是给出买卖建议。'
    ));
    box.className = '';
    box.replaceChildren(wrap);
  }

  function renderRisk(data) {
    const box = $('val-risk-body');
    if (!box) return;
    if (!data) {
      box.textContent = '硬性否决、复核项、财务质量与失效条件将在此分类列出。';
      box.className = 'hint';
      setText('val-risk-h-hard', '—');
      setText('val-risk-h-review', '—');
      setText('val-risk-h-formal', '—');
      setText('val-risk-h-count', '—');
      return;
    }
    const wrap = el('div', 'val-detail');
    const stops = data.hard_stops || [];
    const risks = data.risks || [];
    const cl = data.review_checklist || {};
    const dq = data.data_quality || {};
    const reviewItems = (cl.items || []).filter((it) => {
      const st = String((it && it.status) || '').toUpperCase();
      return st === 'FAIL' || st === 'WARN' || (it && it.blocking);
    });

    setText('val-risk-h-hard', String(stops.length), 'value ' + (stops.length ? 'bad' : 'ok'));
    setText('val-risk-h-review', String(reviewItems.length), 'value ' + (reviewItems.length ? 'warn' : 'ok'));
    setText(
      'val-risk-h-formal',
      cl.formal_conclusion_allowed ? '允许' : '不允许',
      'value ' + (cl.formal_conclusion_allowed ? 'ok' : 'warn')
    );
    setText('val-risk-h-count', String(risks.length));

    const head = el('div', 'val-detail-row');
    head.append(
      el('span', 'val-pill ' + (stops.length ? 'bad' : 'ok'), '硬停 ' + stops.length),
      el('span', 'val-pill ' + (risks.length ? 'warn' : 'ok'), '风险 ' + risks.length),
      el(
        'span',
        'val-pill ' + (cl.formal_conclusion_allowed ? 'ok' : 'warn'),
        '正式结论 ' + (cl.formal_conclusion_allowed ? '允许' : '不允许')
      ),
      el('span', 'val-pill muted', '数据准入 ' + mapDataAdmission(data).code)
    );
    wrap.appendChild(head);

    const grid = el('div', 'val-risk-grid');
    const mkCol = (title, items, emptyText) => {
      const col = el('div', 'val-risk-col');
      col.appendChild(el('div', 'val-risk-col-title', title));
      const ul = el('ul', 'val-risk-list');
      if (!items.length) ul.appendChild(el('li', 'hint', emptyText));
      else items.forEach((t) => ul.appendChild(el('li', '', t)));
      col.appendChild(ul);
      return col;
    };

    grid.appendChild(mkCol('数据硬性阻断', stops, '无硬性阻断'));
    grid.appendChild(mkCol(
      '需人工复核',
      reviewItems.map((it) => (it.title || it.id || '项') + '：' + (it.detail || it.status || '')),
      '暂无复核项'
    ));

    const quality = [];
    ((data.financial_quality || {}).signals || []).forEach((s) => {
      quality.push((s.severity || 'INFO') + ' · ' + (s.title || s.signal_id || '')
        + (s.evidence ? '：' + s.evidence : ''));
    });
    (dq.warnings || []).forEach((w) => {
      if (/财务|应收|存货|现金流|扣非|利润质量|PIT|校准/.test(String(w))) quality.push(String(w));
    });
    grid.appendChild(mkCol('财务 / 数据质量', quality, '暂无财务质量信号'));

    const ops = risks.map((r) => zhStatus(r.tier || r.severity || 'INFO') + ' · '
      + (r.risk_type || r.title || r.risk_id || '')
      + (r.evidence ? '：' + r.evidence : ''));
    grid.appendChild(mkCol('经营 / 模型风险', ops, '暂无经营/模型风险条目'));

    const fail = [
      '利润调整无证据或不为已确认状态',
      '关键数据缺失或数据/利润暂缓',
      '参数未校准仍给出正式结论',
      '披露日后数据被前视使用（时点不完整）',
      '过期缓存或股本/市值口径无法核对',
    ];
    if (((data.inputs || {}).pit_status || '') !== 'PIT_OK') {
      fail.unshift('当前时点=' + zhStatus((data.inputs || {}).pit_status || 'PIT_INCOMPLETE') + '，正式结论失效');
    }
    const failCol = mkCol('估值假设失效条件', fail, '—');
    failCol.classList.add('val-risk-col-wide');
    grid.appendChild(failCol);
    wrap.appendChild(grid);

    wrap.appendChild(buildInvalidationPanel(data.invalidation_monitor || null));

    if (cl.note) wrap.appendChild(el('p', 'hint', cl.note));
    wrap.appendChild(el('p', 'hint', '硬停止与高优先级风险不可被“优点评分”抵消；自动运行审核态恒为草稿。'));
    box.className = '';
    box.replaceChildren(wrap);
  }

  function renderAssist(data) {
    const conclusion = $('val-assist-conclusion');
    const risksBox = $('val-assist-risks');
    const versions = $('val-assist-versions');
    if (!data) {
      if (conclusion) conclusion.textContent = '运行后显示区间、主模型与预期差。';
      if (risksBox) risksBox.textContent = '暂无';
      if (versions) versions.textContent = '模型 / 参数指纹';
      return;
    }
    const sc = valuationScenarioEquities(data);
    const rev = data.reverse || {};
    const admit = mapDataAdmission(data);
    const cl = data.review_checklist || {};
    const answers = data.executive_answers || [];
    const pickQa = (prefix) => {
      const hit = answers.find((a) => String(a.q || '').startsWith(prefix));
      return hit ? String(hit.a || '') : '';
    };
    if (conclusion) {
      conclusion.replaceChildren();
      const lines = el('div');
      lines.append(
        el('div', '', '区间 ' + [yi(sc.bear), yi(sc.base), yi(sc.bull)].join(' / ')),
        el('div', 'hint', '主模型 ' + zhModel(sc.source || '—') + ' · 中性 ' + yi(primaryEquity(data))),
        el('div', 'hint', '数据准入 ' + zhAdmitLabel(admit.code)
          + ' · 计算 ' + zhStatus(data.compute_status || data.status || '—')
          + ' · 审核 ' + zhStatus(data.review_status || 'DRAFT')),
        el('div', 'hint', '正式结论 ' + (cl.formal_conclusion_allowed ? '允许' : '不允许')
          + ' · 预期差 ' + (rev.expectation_gap || '—')),
        el('div', 'hint', '市值 ' + yi((data.market_state || {}).market_cap_total || (data.market_state || {}).market_cap))
      );
      const p4a = pickQa('标准化利润');
      const riskA = pickQa('最大风险');
      const killA = pickQa('哪些假设失效');
      if (p4a) lines.appendChild(el('div', 'hint', '标准化利润 ' + p4a));
      if (riskA && riskA !== '—') lines.appendChild(el('div', 'hint', '风险 ' + riskA));
      if (killA) lines.appendChild(el('div', 'hint', '失效 ' + killA.slice(0, 72) + (killA.length > 72 ? '…' : '')));
      conclusion.appendChild(lines);
    }
    if (risksBox) {
      const stops = data.hard_stops || [];
      const risks = data.risks || [];
      if (!stops.length && !risks.length) {
        risksBox.textContent = '暂无硬性风险';
      } else {
        const bits = [];
        stops.slice(0, 3).forEach((s) => bits.push('硬停：' + zhHardStop(s)));
        risks.slice(0, 3).forEach((r) => bits.push(zhStatus(r.tier || 'VETO') + '：' + (r.risk_type || r.evidence || '')));
        risksBox.textContent = bits.join(' · ') || '暂无';
      }
    }
    if (versions) {
      const v = data.versions || {};
      versions.textContent = '模型 ' + (v.model_version || '—')
        + ' · 参数 ' + (v.parameter_version || '—')
        + '@' + String(v.parameter_hash || '').slice(0, 12)
        + ' · 输入 ' + (String(v.input_hash || '').slice(0, 8) || '—')
        + ' · 代码 ' + (String(v.git_commit || '').slice(0, 8) || '—')
        + (data.run_id ? (' · 运行 ' + data.run_id) : '');
    }
  }

  function renderExecutiveQa(data) {
    const box = $('val-exec-qa-list');
    if (!box) return;
    if (!data) {
      box.replaceChildren(el('li', 'hint', '运行后显示执行摘要问答（可占位，不可省略）。'));
      return;
    }
    const answers = data.executive_answers || [];
    if (!answers.length) {
      box.replaceChildren(el('li', 'hint', '本次运行未返回 executive_answers；见报告正文 1.1 节。'));
      return;
    }
    box.replaceChildren(...answers.map((item) => {
      const li = el('li', 'val-exec-qa-item');
      li.append(
        el('strong', '', item.q || '问'),
        text(' '),
        el('span', '', item.a || '（待补充）')
      );
      return li;
    }));
  }

  function syncApproveUi(data) {
    const btn = $('val-approve-btn');
    const hint = $('val-approve-hint');
    const banner = $('val-sop-banner');
    const sop = (data && data.sop) || {};
    const rules = sop.rules || [
      '时点不完整不得出正式结论',
      '代理模型仅交叉参考',
      '自动运行恒为草稿；已核准仅人工且清单全部通过',
    ];
    if (banner) {
      const ruleText = Array.isArray(rules)
        ? rules.map((r) => String(r)
          .replace(/PIT/g, '时点')
          .replace(/PROXY/g, '代理模型')
          .replace(/DRAFT/g, '草稿')
          .replace(/APPROVED/g, '已核准')
          .replace(/PASS/g, '通过')).join('；')
        : String(rules);
      banner.textContent = '操作规范：' + ruleText;
    }
    if (!btn || !hint) return;
    if (!data || !data.run_id) {
      btn.disabled = true;
      hint.textContent = '先运行或打开历史记录';
      return;
    }
    const review = String(data.review_status || 'DRAFT').toUpperCase();
    const cl = data.review_checklist || {};
    const formal = !!cl.formal_conclusion_allowed;
    if (review === 'APPROVED') {
      btn.disabled = true;
      hint.textContent = '已核准'
        + (data.approved_by ? (' · ' + data.approved_by) : '')
        + (data.approved_at ? (' @ ' + data.approved_at) : '');
      return;
    }
    btn.disabled = false;
    hint.textContent = formal
      ? '清单允许正式结论；选择审核员/管理员后提交'
      : ('正式结论不允许：' + ((cl.blocking_failures || []).slice(0, 3).map(zhStatus).join('、') || cl.note || '见审核清单'));
  }

  function renderReport(data) {
    const pre = $('val-report');
    const meta = $('val-report-meta');
    const check = $('val-report-check');
    if (!pre) return;

    if (!data) {
      pre.textContent = '—';
      setText('val-rpt-run', '—', 'value mono');
      setText('val-rpt-status', '—');
      setText('val-rpt-formal', '—');
      setText('val-rpt-admit', '—');
      if (meta) meta.replaceChildren();
      if (check) check.replaceChildren();
      renderExecutiveQa(null);
      syncApproveUi(null);
      return;
    }

    renderExecutiveQa(data);
    const admit = mapDataAdmission(data);
    const cl = data.review_checklist || {};
    const pc = data.process_checklist || {};
    const versions = data.versions || {};
    const compute = data.compute_status || data.status || '—';
    const review = data.review_status || 'DRAFT';

    setText('val-rpt-run', data.run_id || '—', 'value mono');
    setText(
      'val-rpt-status',
      zhStatus(compute) + ' / ' + zhStatus(review),
      'value ' + toneForStatus(review === 'APPROVED' ? 'PASS' : compute)
    );
    setText(
      'val-rpt-formal',
      cl.formal_conclusion_allowed ? '允许' : '不允许',
      'value ' + (cl.formal_conclusion_allowed ? 'ok' : 'warn')
    );
    setText('val-rpt-admit', zhAdmitLabel(admit.code), 'value ' + admit.tone);
    syncApproveUi(data);

    if (meta) {
      const grid = el('div', 'val-kv-grid');
      [
        ['证券', (data.symbol || '') + ' ' + ((data.company || {}).name || '')],
        ['估值日', data.valuation_date || '—'],
        ['数据截止', data.data_cutoff_date || '—'],
        ['企业类型', ((data.company_type || {}).primary) || '—'],
        ['标准化利润', yi((data.profit || {}).P4_normalized)],
        ['主估值中性', yi(primaryEquity(data))],
        ['预期差', ((data.reverse || {}).expectation_gap) || '—'],
        ['模型版本', versions.model_version || '—'],
        ['参数版本', versions.parameter_version || '—'],
        ['参数指纹', String(versions.parameter_hash || '').slice(0, 16) || '—'],
        ['输入指纹', String(versions.input_hash || '').slice(0, 16) || '—'],
        ['代码版本', String(versions.git_commit || '').slice(0, 10) || '—'],
        ['快照', '只读计算快照；审核态可人工回写'],
        ['创建时间', data.created_at || '—'],
        ['创建者', data.created_by || '—'],
        ['审核人', data.approved_by || '—'],
      ].forEach(([k, v]) => {
        const item = el('div', 'val-kv');
        item.append(el('div', 'label', k), el('div', 'value mono', v));
        grid.appendChild(item);
      });
      meta.replaceChildren(el('h4', 'val-subhead', '报告指纹 / 版本信息'), grid);
    }

    if (check) {
      const wrap = el('div');
      wrap.appendChild(el('h4', 'val-subhead', '审核清单与流程清单'));
      const items = cl.items || [];
      if (items.length) {
        const table = el('table');
        const thead = el('thead');
        const hr = el('tr');
        ['项', '状态', '阻断', '说明'].forEach((h) => hr.appendChild(el('th', '', h)));
        thead.appendChild(hr);
        table.appendChild(thead);
        const tbody = el('tbody');
        items.forEach((it) => {
          const tr = el('tr');
          appendCell(tr, it.title || it.id || '—');
          appendCell(tr, zhChecklistStatus(it.status || '—'));
          appendCell(tr, it.blocking ? '是' : '否');
          appendCell(tr, it.detail || '—', 'hint');
          tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        const tw = el('div', 'table-wrap');
        tw.appendChild(table);
        wrap.appendChild(tw);
      } else {
        wrap.appendChild(el('p', 'hint', '本次运行未返回审核清单明细；正式结论='
          + (cl.formal_conclusion_allowed ? '允许' : '不允许')
          + (cl.note ? (' · ' + cl.note) : '')));
      }
      const psum = pc.summary || {};
      if (psum.total) {
        wrap.appendChild(el(
          'p',
          'hint',
          '流程清单：通过=' + (psum.pass || 0)
            + ' 警告=' + (psum.warn || 0)
            + ' 跳过=' + (psum.skip || 0)
            + ' 失败=' + (psum.fail || 0)
            + (data.backtest_eligibility ? (' · 回测资格 ' + zhStatus(data.backtest_eligibility)) : '')
        ));
      }
      wrap.appendChild(el(
        'p',
        'hint',
        data.disclaimer || '研究工作流输出；不构成买卖建议。自动运行审核态恒为草稿。'
      ));
      check.replaceChildren(wrap);
    }

    pre.textContent = data.report_markdown || '—';
  }

  function renderReplayFingerprint(data) {
    const box = $('val-hist-replay');
    if (!box) return;
    if (!data) {
      box.className = 'val-hist-replay hint';
      box.textContent = '选择“打开”后，此处显示该次运行的复现指纹。';
      return;
    }
    const v = data.versions || {};
    const wrap = el('div', 'val-detail');
    wrap.appendChild(el('h4', 'val-subhead', '当前回放指纹'));
    const grid = el('div', 'val-kv-grid');
    [
      ['运行编号', data.run_id || '—'],
      ['证券', data.symbol || '—'],
      ['估值日', data.valuation_date || '—'],
      ['数据截止', data.data_cutoff_date || '—'],
      ['模型版本', v.model_version || '—'],
      ['参数版本', v.parameter_version || '—'],
      ['参数指纹', String(v.parameter_hash || '').slice(0, 20) || '—'],
      ['输入指纹', String(v.input_hash || '').slice(0, 20) || '—'],
      ['代码版本', String(v.git_commit || '').slice(0, 10) || '—'],
      ['计算', zhStatus(data.compute_status || data.status || '—')],
      ['审核', zhStatus(data.review_status || 'DRAFT')],
      ['数据准入', zhAdmitLabel(mapDataAdmission(data).code)],
      ['标准化利润', yi((data.profit || {}).P4_normalized)],
      ['主估值中性', yi(primaryEquity(data))],
    ].forEach(([k, val]) => {
      const item = el('div', 'val-kv');
      item.append(el('div', 'label', k), el('div', 'value mono', val));
      grid.appendChild(item);
    });
    wrap.appendChild(grid);
    wrap.appendChild(el(
      'p',
      'hint',
      '复现判定：同一证券、数据截止日、模型版本、参数指纹与输入指纹下，结果应一致。计算快照只读；审核已核准仅回写审查字段。'
    ));
    box.className = 'val-hist-replay';
    box.replaceChildren(wrap);
  }

  function renderHistoryHero(data) {
    setText('val-hist-n', String((_runs || []).length));
    setText('val-hist-current', (data && data.run_id) || '—', 'value mono');
    const v = (data && data.versions) || {};
    const ph = String(v.parameter_hash || '');
    const ih = String(v.input_hash || '');
    setText(
      'val-hist-hash',
      (ph ? ph.slice(0, 8) : '—') + ' / ' + (ih ? ih.slice(0, 8) : '—'),
      'value mono'
    );
    setText('val-hist-tip', data ? '可回放 · 快照只读' : '只读回放');
  }

  function fillCompareSelects() {
    const a = $('val-compare-a');
    const b = $('val-compare-b');
    const prev = $('val-compare-prev');
    const curA = a ? a.value : '';
    const curB = b ? b.value : '';
    const curPrev = prev ? prev.value : '';
    const opts = (_runs || []).map((r) => {
      const id = String(r.run_id || '');
      const label = String(r.created_at || '').slice(0, 19)
        + ' · ' + (r.symbol || '')
        + ' · 截止 ' + (r.data_cutoff_date || r.valuation_date || '—')
        + ' · ' + (r.compute_status || r.status || '')
        + ' · ' + id.slice(-8);
      return { id, label };
    });
    const build = (sel, prefer, emptyLabel) => {
      if (!sel) return;
      sel.replaceChildren(el('option', '', emptyLabel || '选择运行…'));
      sel.options[0].value = '';
      opts.forEach((o) => {
        const op = el('option', '', o.label);
        op.value = o.id;
        sel.appendChild(op);
      });
      if (prefer && opts.some((o) => o.id === prefer)) sel.value = prefer;
    };
    build(a, curA || (_last && _last.run_id) || (opts[0] && opts[0].id) || '');
    build(b, curB || (opts[1] && opts[1].id) || (opts[0] && opts[0].id) || '');
    build(prev, curPrev, '不对照');
  }

  function buildInvalidationPanel(mon) {
    const panel = el('div', 'val-invalidation-panel');
    const head = el('div', 'val-panel-head');
    if (!mon) {
      head.appendChild(el('h4', 'val-subhead', 'C12-3 重跑失效监控'));
      panel.appendChild(head);
      panel.appendChild(el('p', 'hint', '未挂载失效监控。运行时可在「对照历史」选择上次 run，或在历史中心对比两次运行。'));
      return panel;
    }
    const st = String(mon.status || 'N/A');
    const stClass = st === 'WARN' ? 'warn' : (st === 'OK' ? 'ok' : 'muted');
    head.appendChild(el('h4', 'val-subhead', 'C12-3 重跑失效监控 · ' + st));
    panel.appendChild(head);

    const meta = el('div', 'val-detail-row');
    meta.append(
      el('span', 'val-pill ' + stClass, '状态 ' + st),
      el('span', 'val-pill muted mono', '前 ' + String(mon.before_run_id || '—').slice(-10)),
      el('span', 'val-pill muted mono', '后 ' + String(mon.after_run_id || '—').slice(-10))
    );
    panel.appendChild(meta);

    const triggers = mon.invalidation_triggers || [];
    const flags = mon.flags || [];
    if (triggers.length) {
      const ul = el('ul', 'val-risk-list');
      triggers.forEach((t) => ul.appendChild(el('li', 'bad', String(t))));
      const col = el('div', '');
      col.appendChild(el('div', 'val-risk-col-title', '失效触发'));
      col.appendChild(ul);
      panel.appendChild(col);
    }
    if (flags.length) {
      panel.appendChild(el(
        'p',
        'hint',
        '全部标志：' + flags.map((f) => String(f)).join(' · ')
      ));
    } else if (st === 'OK' || st === 'N/A') {
      panel.appendChild(el('p', 'hint', st === 'N/A' ? '无对照 run，监控为 N/A。' : '未发现失效触发标志。'));
    }

    const blocks = [
      ['权益漂移', mon.run_drift],
      ['预测修订', mon.forecast_revision],
      ['质量偏移', mon.quality_shift],
    ];
    const bits = blocks.map(([label, block]) => {
      if (!block) return null;
      return label + '=' + String(block.status || '—')
        + ((block.flags && block.flags.length) ? ('(' + block.flags.join(',') + ')') : '');
    }).filter(Boolean);
    if (bits.length) panel.appendChild(el('p', 'hint mono', bits.join(' · ')));
    if (mon.note) panel.appendChild(el('p', 'hint', mon.note));
    return panel;
  }

  function fingerprintOf(data) {
    const v = (data && data.versions) || {};
    const sc = valuationScenarioEquities(data);
    return {
      run_id: data.run_id || '—',
      symbol: data.symbol || '—',
      valuation_date: data.valuation_date || '—',
      data_cutoff_date: data.data_cutoff_date || '—',
      compute: zhStatus(data.compute_status || data.status || '—'),
      review: zhStatus(data.review_status || 'DRAFT'),
      admit: zhAdmitLabel(mapDataAdmission(data).code),
      company_type: ((data.company_type || {}).primary) || '—',
      primary_model: zhModel(sc.source || '—'),
      P4: yi((data.profit || {}).P4_normalized),
      P4_raw: (data.profit || {}).P4_normalized,
      primary_eq: yi(primaryEquity(data)),
      primary_raw: primaryEquity(data),
      bear: yi(sc.bear),
      base: yi(sc.base),
      bull: yi(sc.bull),
      gap: ((data.reverse || {}).expectation_gap) || '—',
      model_version: v.model_version || '—',
      parameter_version: v.parameter_version || '—',
      parameter_hash: String(v.parameter_hash || '').slice(0, 16) || '—',
      input_hash: String(v.input_hash || '').slice(0, 16) || '—',
      git_commit: String(v.git_commit || '').slice(0, 10) || '—',
    };
  }

  async function fetchRunCached(runId) {
    if (!runId) return null;
    if (_last && _last.run_id === runId) return _last;
    if (_compareCache[runId]) return _compareCache[runId];
    const data = await API.get(
      '/api/valuation/run?run_id=' + encodeURIComponent(runId),
      { timeoutMs: 20000 }
    );
    if (data && !data.error) _compareCache[runId] = data;
    return data;
  }

  function buildCompareRows(fa, fb) {
    const keys = [
      ['证券', 'symbol'],
      ['估值日', 'valuation_date'],
      ['数据截止', 'data_cutoff_date'],
      ['计算状态', 'compute'],
      ['审核状态', 'review'],
      ['数据准入', 'admit'],
      ['企业类型', 'company_type'],
      ['主模型', 'primary_model'],
      ['标准化利润', 'P4'],
      ['主估值中性', 'primary_eq'],
      ['悲观', 'bear'],
      ['中性', 'base'],
      ['乐观', 'bull'],
      ['预期差', 'gap'],
      ['模型版本', 'model_version'],
      ['参数版本', 'parameter_version'],
      ['参数指纹', 'parameter_hash'],
      ['输入指纹', 'input_hash'],
      ['代码版本', 'git_commit'],
    ];
    return keys.map(([label, key]) => {
      const va = fa[key];
      const vb = fb[key];
      return { label, va, vb, same: String(va) === String(vb) };
    });
  }

  function buildCompareMarkdown(fa, fb, rows, summary) {
    const lines = [
      '# 估值运行对比',
      '',
      '- 甲：`' + fa.run_id + '`',
      '- 乙：`' + fb.run_id + '`',
      '- ' + summary,
      '',
      '| 字段 | 甲 | 乙 | 是否一致 |',
      '|---|---|---|---|',
    ];
    rows.forEach((r) => {
      lines.push('| ' + r.label + ' | ' + r.va + ' | ' + r.vb + ' | ' + (r.same ? '一致' : '差异') + ' |');
    });
    lines.push('');
    return lines.join('\n');
  }

  async function copyCompareMd() {
    if (!_lastCompareMd) {
      setStatus('暂无对比结果可复制', true);
      return;
    }
    try {
      await navigator.clipboard.writeText(_lastCompareMd);
      setStatus('已复制对比文稿');
    } catch (e) {
      setStatus('复制失败：' + (e.message || e), true);
    }
  }

  function renderCompareResult(aData, bData, invalidationMonitor) {
    const box = $('val-hist-compare');
    if (!box) return;
    if (!aData || !bData || aData.error || bData.error) {
      _lastCompareMd = '';
      box.className = 'val-hist-compare hint';
      box.textContent = '对比失败：无法加载所选运行。';
      return;
    }
    const fa = fingerprintOf(aData);
    const fb = fingerprintOf(bData);
    const sameSymbol = fa.symbol === fb.symbol;
    const rows = buildCompareRows(fa, fb);
    const diffCount = rows.filter((r) => !r.same).length;
    const reproducible = sameSymbol
      && fa.data_cutoff_date === fb.data_cutoff_date
      && fa.parameter_hash === fb.parameter_hash
      && fa.model_version === fb.model_version;
    const resultSame = diffCount === 0;
    const summary = (reproducible
      ? '复现条件匹配（同股+截止日+模型版本+参数哈希）。'
      : '复现条件未完全匹配，差异可能来自输入/参数/截止日变化。')
      + (resultSame ? ' 关键字段全部一致。' : (' 发现 ' + diffCount + ' 项差异。'));
    _lastCompareMd = buildCompareMarkdown(fa, fb, rows, summary);

    const wrap = el('div', 'val-detail');
    const head = el('div', 'val-panel-head');
    head.appendChild(el(
      'h4',
      'val-subhead',
      '差异对比 · 甲 ' + fa.run_id + '  /  乙 ' + fb.run_id
        + (sameSymbol ? '' : '（警告：非同一股票）')
    ));
    const copyBtn = el('button', 'btn', '复制对比文稿');
    copyBtn.type = 'button';
    copyBtn.addEventListener('click', copyCompareMd);
    head.appendChild(copyBtn);
    wrap.appendChild(head);
    if (!sameSymbol) {
      wrap.appendChild(el('p', 'hint', '建议只对比同一证券代码的两次运行。'));
    }
    const table = el('table');
    const thead = el('thead');
    const hr = el('tr');
    ['字段', '甲', '乙', '是否一致'].forEach((h) => hr.appendChild(el('th', '', h)));
    thead.appendChild(hr);
    table.appendChild(thead);
    const tbody = el('tbody');
    rows.forEach((r) => {
      const tr = el('tr');
      if (!r.same) tr.className = 'val-diff-row';
      appendCell(tr, r.label);
      appendCell(tr, r.va, 'mono');
      appendCell(tr, r.vb, 'mono');
      appendCell(tr, r.same ? '一致' : '差异', r.same ? 'ok' : 'bad');
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    const tw = el('div', 'table-wrap');
    tw.appendChild(table);
    wrap.appendChild(tw);
    wrap.appendChild(el('p', 'hint', summary));
    wrap.appendChild(buildInvalidationPanel(invalidationMonitor || null));
    box.className = 'val-hist-compare';
    box.replaceChildren(wrap);
  }

  function fingerprintKeyFromListItem(r) {
    return [
      r.symbol || '',
      r.data_cutoff_date || r.valuation_date || '',
      r.model_version || '',
      String(r.parameter_hash || '').slice(0, 12),
      String(r.input_hash || '').slice(0, 12),
    ].join('|');
  }

  function listItemQuickSignature(r) {
    return [
      r.compute_status || r.status || '',
      r.P4_normalized != null ? String(r.P4_normalized) : '',
      r.primary_equity != null ? String(r.primary_equity) : '',
      r.expectation_gap || '',
      r.data_quality_status || '',
    ].join('|');
  }

  function groupRunsByFingerprint(items) {
    const groups = {};
    (items || []).forEach((r) => {
      if (!r || !r.symbol || !r.run_id) return;
      const key = fingerprintKeyFromListItem(r);
      if (!groups[key]) groups[key] = [];
      groups[key].push(r);
    });
    return Object.keys(groups)
      .map((key) => ({ key, runs: groups[key] }))
      .filter((g) => g.runs.length >= 2);
  }

  function resultSignature(data) {
    const f = fingerprintOf(data);
    return [f.compute, f.P4, f.primary_eq, f.bear, f.base, f.bull, f.gap].join('|');
  }

  async function scanFingerprintDiffs() {
    const box = $('val-hist-scan');
    const btn = $('val-scan-fingerprint');
    const groups = groupRunsByFingerprint(_runs).map((g) => {
      const sigs = g.runs.map(listItemQuickSignature);
      const suspicious = new Set(sigs).size > 1;
      return Object.assign({}, g, { suspicious: suspicious });
    }).sort((a, b) => Number(b.suspicious) - Number(a.suspicious));
    if (!groups.length) {
      if (box) {
        box.className = 'val-hist-scan hint';
        box.textContent = '历史中暂无“同股+数据截止日+模型版本+参数哈希+输入哈希”可成组的运行对。';
      }
      setStatus('无可扫描的同指纹组');
      return;
    }
    if (btn) {
      btn.disabled = true;
      btn.textContent = '扫描中…';
    }
    setStatus('正在扫描同指纹差异（优先可疑组，最多 ' + Math.min(groups.length, 8) + ' 组）…');
    const findings = [];
    try {
      const limited = groups.slice(0, 8);
      for (let i = 0; i < limited.length; i += 1) {
        const g = limited[i];
        const a = g.runs[0];
        const b = g.runs[1];
        const listDiff = listItemQuickSignature(a) !== listItemQuickSignature(b);
        const pair = await Promise.all([
          fetchRunCached(a.run_id),
          fetchRunCached(b.run_id),
        ]);
        const aData = pair[0];
        const bData = pair[1];
        if (!aData || !bData || aData.error || bData.error) {
          findings.push({
            ok: false,
            symbol: a.symbol,
            cutoff: a.data_cutoff_date || a.valuation_date || '—',
            a: a.run_id,
            b: b.run_id,
            hash: a.parameter_hash,
            note: listDiff ? '列表摘要已不一致，详情加载失败' : '加载失败',
          });
          continue;
        }
        const fa = fingerprintOf(aData);
        const fb = fingerprintOf(bData);
        const rows = buildCompareRows(fa, fb);
        const diffs = rows.filter((r) => !r.same).map((r) => r.label);
        const sameResult = resultSignature(aData) === resultSignature(bData);
        findings.push({
          ok: sameResult && diffs.length === 0,
          symbol: a.symbol,
          cutoff: a.data_cutoff_date || fa.data_cutoff_date || a.valuation_date || '—',
          a: a.run_id,
          b: b.run_id,
          hash: a.parameter_hash || fa.parameter_hash,
          diffs: diffs,
          note: sameResult && !diffs.length
            ? '结果一致'
            : ('差异：' + (diffs.slice(0, 6).join('、') || '关键结果字段')),
        });
      }
      renderScanFindings(findings, groups.length);
      const bad = findings.filter((f) => !f.ok).length;
      setStatus(bad ? ('扫描完成：发现 ' + bad + ' 组异常') : '扫描完成：抽查组结果一致');
    } catch (e) {
      setStatus('扫描失败：' + (e.message || e), true);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = '扫描同指纹差异';
      }
    }
  }

  function renderScanFindings(findings, totalGroups) {
    const box = $('val-hist-scan');
    if (!box) return;
    const wrap = el('div', 'val-detail');
    wrap.appendChild(el(
      'h4',
      'val-subhead',
      '同指纹扫描 · 成组 ' + totalGroups + ' · 本次抽查 ' + findings.length
    ));
    if (!findings.length) {
      wrap.appendChild(el('p', 'hint', '无结果'));
      box.className = 'val-hist-scan';
      box.replaceChildren(wrap);
      return;
    }
    const table = el('table');
    const thead = el('thead');
    const hr = el('tr');
    ['证券', '截止日', 'A', 'B', '参数哈希', '结论', ''].forEach((h) => hr.appendChild(el('th', '', h)));
    thead.appendChild(hr);
    table.appendChild(thead);
    const tbody = el('tbody');
    findings.forEach((f) => {
      const tr = el('tr');
      if (!f.ok) tr.className = 'val-diff-row';
      appendCell(tr, f.symbol || '—', 'mono');
      appendCell(tr, f.cutoff || '—', 'mono');
      appendCell(tr, String(f.a || '').slice(-10), 'mono hint');
      appendCell(tr, String(f.b || '').slice(-10), 'mono hint');
      appendCell(tr, f.hash || '—', 'mono');
      appendCell(tr, f.note || '—', f.ok ? 'ok' : 'bad');
      const action = el('td');
      const btn = el('button', 'btn', '载入对比');
      btn.type = 'button';
      btn.addEventListener('click', () => {
        const a = $('val-compare-a');
        const b = $('val-compare-b');
        if (a) a.value = f.a;
        if (b) b.value = f.b;
        compareRuns();
      });
      action.appendChild(btn);
      tr.appendChild(action);
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    const tw = el('div', 'table-wrap');
    tw.appendChild(table);
    wrap.appendChild(tw);
    wrap.appendChild(el(
      'p',
      'hint',
      '同指纹定义：同一证券 + 数据截止日 + 模型版本 + 参数哈希前缀。列表摘要（标准化利润/主估值/计算态）不一致的组会优先抽查。'
    ));
    box.className = 'val-hist-scan';
    box.replaceChildren(wrap);
  }

  async function compareRuns() {
    const idA = (($('val-compare-a') && $('val-compare-a').value) || '').trim();
    const idB = (($('val-compare-b') && $('val-compare-b').value) || '').trim();
    if (!idA || !idB) {
      setStatus('请选择两次运行再对比', true);
      return;
    }
    if (idA === idB) {
      setStatus('请选择两个不同的运行编号', true);
      return;
    }
    const btn = $('val-compare-run');
    if (btn) {
      btn.disabled = true;
      btn.textContent = '对比中…';
    }
    setStatus('加载对比运行与失效监控…');
    try {
      const [aData, bData, cmp] = await Promise.all([
        fetchRunCached(idA),
        fetchRunCached(idB),
        API.get(
          '/api/valuation/compare?before=' + encodeURIComponent(idA)
            + '&after=' + encodeURIComponent(idB),
          { timeoutMs: 20000 }
        ).catch(() => null),
      ]);
      const mon = (cmp && !cmp.error) ? (cmp.invalidation_monitor || null) : null;
      renderCompareResult(aData, bData, mon);
      const monSt = mon ? String(mon.status || '') : '';
      setStatus(
        '对比完成：甲 ' + idA.slice(-8) + ' / 乙 ' + idB.slice(-8)
          + (monSt ? (' · 失效监控 ' + monSt) : (cmp && cmp.error ? ' · 失效监控加载失败' : ''))
      );
    } catch (e) {
      setStatus('对比失败：' + (e.message || e), true);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = '对比差异';
      }
    }
  }

  function renderRuns(items) {
    const tb = document.querySelector('#val-runs-table tbody');
    if (!tb) return;
    _runs = items || [];
    renderHistoryHero(_last);
    fillCompareSelects();
    const rows = _runs;
    if (!rows.length) {
      const row = el('tr');
      const cell = el('td', 'hint', '暂无历史');
      cell.colSpan = 12;
      row.appendChild(cell);
      tb.replaceChildren(row);
      return;
    }
    const currentId = _last && _last.run_id;
    tb.replaceChildren(...rows.map((r) => {
      const row = el('tr');
      const runId = String(r.run_id || '');
      if (currentId && runId === currentId) row.classList.add('val-run-active');
      appendCell(row, String(r.created_at || '').slice(0, 19), 'mono');
      appendCell(row, r.symbol || '', 'mono');
      appendCell(row, r.data_cutoff_date || '—', 'mono');
      appendCell(row, r.valuation_date || '—', 'mono');
      appendCell(row, yi(r.P4_normalized), 'mono');
      appendCell(row, zhStatus(r.compute_status || r.status || ''));
      appendCell(row, zhStatus(r.review_status || 'DRAFT'));
      appendCell(row, r.parameter_hash || '—', 'mono hint');
      appendCell(row, r.input_hash || '—', 'mono hint');
      appendCell(row, r.git_commit || '—', 'mono hint');
      appendCell(row, runId, 'mono hint');
      const action = el('td');
      const openBtn = el('button', 'btn val-open-run', currentId === runId ? '当前' : '打开');
      openBtn.type = 'button';
      openBtn.dataset.run = runId;
      if (currentId === runId) openBtn.disabled = true;
      openBtn.addEventListener('click', () => {
        openRun(openBtn.dataset.run);
        switchPane('history');
      });
      const setA = el('button', 'btn', 'A');
      setA.type = 'button';
      setA.title = '设为对比 A';
      setA.addEventListener('click', () => {
        const sel = $('val-compare-a');
        if (sel) sel.value = runId;
      });
      const setB = el('button', 'btn', 'B');
      setB.type = 'button';
      setB.title = '设为对比 B';
      setB.addEventListener('click', () => {
        const sel = $('val-compare-b');
        if (sel) sel.value = runId;
      });
      action.append(openBtn, setA, setB);
      row.appendChild(action);
      return row;
    }));
  }

  function renderAll(data) {
    renderOverviewKpis(data);
    renderIdentity(data);
    renderCoreCompany(data);
    renderCoreRange(data);
    renderCoreProfit(data);
    renderCoreModels(data);
    renderCoreRisks(data);
    renderSummary(data);
    renderData(data);
    renderProfit(data);
    renderForecast(data);
    renderModels(data);
    renderReverse(data);
    renderRisk(data);
    renderAssist(data);
    renderReport(data);
    renderHistoryHero(data);
    renderReplayFingerprint(data);
    if (_runs && _runs.length) renderRuns(_runs);
  }

  async function loadRuns() {
    try {
      const r = await API.get('/api/valuation/runs?limit=40', { timeoutMs: 15000 });
      renderRuns((r && r.items) || []);
    } catch (e) {
      setStatus('加载历史失败：' + (e.message || e), true);
    }
  }

  async function openRun(runId) {
    if (!runId) return;
    setStatus('加载 ' + runId + ' …');
    try {
      const data = await API.get(
        '/api/valuation/run?run_id=' + encodeURIComponent(runId),
        { timeoutMs: 20000 }
      );
      if (!data || data.error) {
        setStatus((data && data.error) || '未找到运行', true);
        return;
      }
      _last = data;
      if (data.run_id) _compareCache[data.run_id] = data;
      if (data.symbol && $('val-symbol')) $('val-symbol').value = data.symbol;
      if (data.valuation_date && $('val-date')) $('val-date').value = data.valuation_date;
      if (data.data_cutoff_date && $('val-cutoff')) $('val-cutoff').value = data.data_cutoff_date;
      renderAll(data);
      setStatus('已打开 ' + runId + '（只读回放）');
    } catch (e) {
      setStatus('打开失败：' + (e.message || e), true);
    }
  }

  async function runValuation() {
    const symbol = (($('val-symbol') && $('val-symbol').value) || '').trim();
    if (!symbol) {
      setStatus('请输入六位证券代码', true);
      return;
    }
    const valuation_date = (($('val-date') && $('val-date').value) || '').trim() || undefined;
    const data_cutoff_date = (($('val-cutoff') && $('val-cutoff').value) || '').trim() || valuation_date || undefined;
    const company_type = (($('val-company-type') && $('val-company-type').value) || '').trim() || undefined;
    const btn = $('val-run');
    if (btn) {
      btn.disabled = true;
      btn.textContent = '分析中…';
    }
    setStatus('正在运行估值流水线…');
    try {
      const compare_run_id = (($('val-compare-prev') && $('val-compare-prev').value) || '').trim() || undefined;
      const data = await API.post('/api/valuation/run', {
        symbol,
        valuation_date,
        data_cutoff_date,
        company_type,
        compare_run_id,
      }, { timeoutMs: 90000 });
      if (!data || data.error) {
        setStatus((data && (data.message || data.error)) || '估值失败', true);
        return;
      }
      _last = data;
      if (data.run_id) _compareCache[data.run_id] = data;
      renderAll(data);
      switchPane('overview');
      const mon = data.invalidation_monitor;
      setStatus(
        (data.ok ? '完成' : '已阻断/需复核')
        + ' · 计算 ' + zhStatus(data.compute_status || data.status || '')
        + ' · 审核 ' + zhStatus(data.review_status || 'DRAFT')
        + (data.run_id ? (' · 运行 ' + data.run_id) : '')
        + (mon && mon.status ? (' · 失效监控 ' + mon.status) : '')
      );
      await loadRuns();
    } catch (e) {
      setStatus('估值异常：' + (e.message || e), true);
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = '开始分析';
      }
    }
  }

  async function approveValuation() {
    if (!_last || !_last.run_id) {
      setStatus('请先运行或打开历史记录', true);
      return;
    }
    const role = (($('val-approve-role') && $('val-approve-role').value) || 'researcher').trim();
    const actor = (($('val-approve-actor') && $('val-approve-actor').value) || '').trim() || 'reviewer';
    const btn = $('val-approve-btn');
    if (btn) btn.disabled = true;
    setStatus('提交审核（已核准）…');
    try {
      const data = await API.post('/api/valuation/approve', {
        run_id: _last.run_id,
        actor,
        actor_role: role,
      }, { timeoutMs: 30000 });
      if (!data || data.error) {
        setStatus((data && (data.message || data.error)) || '审核失败', true);
        syncApproveUi(_last);
        return;
      }
      _last = data;
      if (data.run_id) _compareCache[data.run_id] = data;
      renderAll(data);
      switchPane('report');
      setStatus('已核准 · ' + (data.run_id || '') + (data.approved_by ? (' · ' + data.approved_by) : ''));
      await loadRuns();
    } catch (e) {
      setStatus('审核异常：' + (e.message || e), true);
      syncApproveUi(_last);
    } finally {
      if (_last) syncApproveUi(_last);
    }
  }

  function renderParamChanges(items) {
    const tb = document.querySelector('#val-param-changes-table tbody');
    if (!tb) return;
    const rows = Array.isArray(items) ? items : [];
    tb.replaceChildren(...rows.map((it) => {
      const row = document.createElement('tr');
      const cid = it.change_id || '—';
      appendCell(row, cid, 'mono');
      appendCell(row, it.parameter_version || '—', 'mono');
      appendCell(row, zhStatus(it.status || '—'));
      appendCell(row, it.author || '—');
      appendCell(row, it.approver || '—');
      appendCell(row, it.effective_date || '—');
      appendCell(row, String(it.diff_n != null ? it.diff_n : '—'));
      const action = document.createElement('td');
      const st = String(it.status || '').toUpperCase();
      if (st === 'PENDING') {
        const ap = el('button', 'btn', '批');
        ap.type = 'button';
        ap.title = '审批通过';
        ap.addEventListener('click', () => approveParamChange(cid));
        const rj = el('button', 'btn', '驳');
        rj.type = 'button';
        rj.title = '驳回';
        rj.addEventListener('click', () => rejectParamChange(cid));
        action.append(ap, rj);
      } else if (st === 'APPROVED') {
        const pv = el('button', 'btn', '预');
        pv.type = 'button';
        pv.title = '预览拟写入参数文件（不落盘）';
        pv.addEventListener('click', () => previewApplyParamChange(cid));
        const ap = el('button', 'btn primary', '盘');
        ap.type = 'button';
        ap.title = '确认写入生产参数文件（须二次确认）';
        ap.addEventListener('click', () => applyParamChangeYaml(cid));
        const pm = el('button', 'btn', '升');
        pm.type = 'button';
        pm.title = '仅标记已晋级（不写参数文件）';
        pm.addEventListener('click', () => promoteParamChange(cid));
        action.append(pv, ap, pm);
      } else {
        action.textContent = '—';
      }
      row.appendChild(action);
      return row;
    }));
  }

  async function loadParamChanges() {
    try {
      const r = await API.get('/api/valuation/param-changes?limit=40', { timeoutMs: 15000 });
      renderParamChanges((r && r.items) || []);
    } catch (e) {
      setStatus('加载参数变更失败：' + (e.message || e), true);
    }
  }

  async function approveParamChange(changeId) {
    if (!changeId) return;
    const role = (($('val-approve-role') && $('val-approve-role').value) || 'reviewer').trim();
    const actor = (($('val-approve-actor') && $('val-approve-actor').value) || '').trim() || 'reviewer';
    setStatus('审批参数变更 ' + changeId + ' …');
    try {
      const out = await API.post('/api/valuation/param-change/approve', {
        change_id: changeId,
        approver: actor,
        role,
      }, { timeoutMs: 20000 });
      if (!out || out.error) {
        setStatus((out && (out.message || out.error)) || '参数审批失败', true);
        return;
      }
      setStatus('参数变更已核准 · ' + changeId);
      await loadParamChanges();
    } catch (e) {
      setStatus('参数审批异常：' + (e.message || e), true);
    }
  }

  async function rejectParamChange(changeId) {
    if (!changeId) return;
    const role = (($('val-approve-role') && $('val-approve-role').value) || 'reviewer').trim();
    const actor = (($('val-approve-actor') && $('val-approve-actor').value) || '').trim() || 'reviewer';
    setStatus('驳回参数变更 ' + changeId + ' …');
    try {
      const out = await API.post('/api/valuation/param-change/reject', {
        change_id: changeId,
        approver: actor,
        role,
        reason: 'ui_reject',
      }, { timeoutMs: 20000 });
      if (!out || out.error) {
        setStatus((out && (out.message || out.error)) || '参数驳回失败', true);
        return;
      }
      setStatus('参数变更已驳回 · ' + changeId);
      await loadParamChanges();
    } catch (e) {
      setStatus('参数驳回异常：' + (e.message || e), true);
    }
  }

  async function promoteParamChange(changeId) {
    if (!changeId) return;
    setStatus('标记已晋级 ' + changeId + ' …');
    try {
      const out = await API.post('/api/valuation/param-change/promote', {
        change_id: changeId,
      }, { timeoutMs: 20000 });
      if (!out || out.error) {
        setStatus((out && (out.message || out.error)) || '晋级标记失败', true);
        return;
      }
      setStatus((out.note || '已晋级') + ' · ' + changeId);
      await loadParamChanges();
    } catch (e) {
      setStatus('晋级标记异常：' + (e.message || e), true);
    }
  }

  async function previewApplyParamChange(changeId) {
    if (!changeId) return;
    setStatus('预览落盘 ' + changeId + ' …');
    try {
      const out = await API.post('/api/valuation/param-change/preview-apply', {
        change_id: changeId,
      }, { timeoutMs: 20000 });
      if (!out || out.error) {
        setStatus((out && (out.message || out.error)) || '预览失败', true);
        return;
      }
      setStatus(
        (out.can_apply ? '可落盘' : ('不可落盘：' + (out.block_reason || '')))
        + ' · diff ' + (out.diff_n || 0)
        + ' · hash ' + String(out.content_hash_after || '').slice(0, 12)
        + ' · token ' + (out.confirm_token || '')
      );
    } catch (e) {
      setStatus('预览异常：' + (e.message || e), true);
    }
  }

  async function applyParamChangeYaml(changeId) {
    if (!changeId) return;
    const role = (($('val-approve-role') && $('val-approve-role').value) || 'admin').trim();
    const actor = (($('val-approve-actor') && $('val-approve-actor').value) || '').trim() || 'admin';
    const token = 'APPLY:' + changeId;
    if (!window.confirm('确认将变更单 ' + changeId + ' 对照差异写入生产参数文件？\n需确认口令＝' + token)) {
      setStatus('已取消落盘');
      return;
    }
    setStatus('写入生产参数文件 ' + changeId + ' …');
    try {
      const out = await API.post('/api/valuation/param-change/apply-yaml', {
        change_id: changeId,
        confirm_token: token,
        actor,
        role,
        mark_promoted: true,
      }, { timeoutMs: 30000 });
      if (!out || out.error) {
        setStatus((out && (out.message || out.error)) || '落盘失败', true);
        return;
      }
      setStatus(
        (out.note || '已落盘')
        + (out.backup_path ? (' · 备份 ' + out.backup_path) : '')
      );
      await loadParamChanges();
    } catch (e) {
      setStatus('落盘异常：' + (e.message || e), true);
    }
  }

  async function copyMd() {
    const md = (_last && _last.report_markdown) || (($('val-report') && $('val-report').textContent) || '');
    try {
      await navigator.clipboard.writeText(md);
      setStatus('已复制报告文稿');
    } catch (e) {
      setStatus('复制失败：' + (e.message || e), true);
    }
  }

  function downloadMd() {
    const md = (_last && _last.report_markdown) || (($('val-report') && $('val-report').textContent) || '');
    if (!md || md === '—') {
      setStatus('暂无报告可导出', true);
      return;
    }
    const symbol = (_last && _last.symbol) || 'report';
    const runId = (_last && _last.run_id) || 'draft';
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'valuation_' + symbol + '_' + runId + '.md';
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    setStatus('已导出 ' + a.download);
  }

  function bindNav() {
    document.querySelectorAll('#val-subnav .val-nav-btn, #val-flow .val-flow-step').forEach((btn) => {
      btn.addEventListener('click', () => switchPane(btn.dataset.valPane));
    });
    document.querySelectorAll('#val-overview .val-kpi').forEach((card) => {
      card.addEventListener('click', () => {
        const map = { range: 'overview', data: 'data', p4: 'profit', risk: 'risk' };
        switchPane(map[card.dataset.kpi] || 'overview');
        if (card.dataset.kpi === 'range') {
          $('val-core-stack')?.querySelector('[data-core="B"]')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      });
    });
    document.querySelectorAll('[data-range-unit]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const next = btn.dataset.rangeUnit === 'ps' ? 'ps' : 'yi';
        if (next === _rangeUnit) return;
        _rangeUnit = next;
        renderCoreRange(_last);
      });
    });
    document.querySelector('#val-overview-models')?.addEventListener('click', (ev) => {
      const tr = ev.target && ev.target.closest ? ev.target.closest('tr.val-row-drill') : null;
      if (!tr) return;
      const pane = tr.dataset.drillPane || 'models';
      switchPane(pane);
      const target = pane === 'reverse'
        ? $('val-pane-reverse')
        : $('val-models-table');
      target?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      if (pane === 'models' && tr.dataset.modelKey) {
        const key = String(tr.dataset.modelKey).toUpperCase();
        document.querySelectorAll('#val-models-table tbody tr').forEach((row) => {
          const code = (row.cells && row.cells[0] ? row.cells[0].textContent : '') || '';
          const hit = code.toUpperCase().includes(key) || code.toUpperCase().includes(key.replace('_', ''));
          row.classList.toggle('val-row-flash', hit);
        });
        window.setTimeout(() => {
          document.querySelectorAll('#val-models-table tr.val-row-flash').forEach((r) => {
            r.classList.remove('val-row-flash');
          });
        }, 1600);
      }
    });
    $('val-assist-toggle')?.addEventListener('click', () => {
      $('val-workbench')?.classList.toggle('assist-collapsed');
    });
    $('val-profit-drill-close')?.addEventListener('click', closeProfitDrill);
    $('val-profit-center-drill-close')?.addEventListener('click', closeProfitDrill);
  }

  function init() {
    if (_inited) return;
    _inited = true;
    bindNav();
    $('val-run')?.addEventListener('click', runValuation);
    $('val-refresh-runs')?.addEventListener('click', loadRuns);
    $('val-refresh-changes')?.addEventListener('click', loadParamChanges);
    $('val-approve-btn')?.addEventListener('click', approveValuation);
    $('val-copy-md')?.addEventListener('click', copyMd);
    $('val-download-md')?.addEventListener('click', downloadMd);
    $('val-compare-run')?.addEventListener('click', compareRuns);
    $('val-scan-fingerprint')?.addEventListener('click', scanFingerprintDiffs);
    $('val-symbol')?.addEventListener('keydown', (ev) => {
      if (ev.key === 'Enter') runValuation();
    });
    const today = new Date().toISOString().slice(0, 10);
    const d = $('val-date');
    if (d && !d.value) d.value = today;
    const c = $('val-cutoff');
    if (c && !c.value) c.value = today;
    renderAll(null);
    switchPane('overview');
    loadRuns();
    loadParamChanges();
  }

  window.VibeValuation = {
    init,
    openRun,
    runValuation,
    approveValuation,
    loadParamChanges,
    switchPane,
    compareRuns,
    scanFingerprintDiffs,
    copyCompareMd,
  };
})();
