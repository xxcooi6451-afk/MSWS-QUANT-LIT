// 🔥 热点板块视图控制器
(function() {
  const $ = (id) => document.getElementById(id);
  const U = window.VibeUtils;
  const esc = U.esc;
  const fmt = U.fmtAmount;
  const inflowCls = U.inflowCls;
  const fmtForwardPct = (value, digits = 2) => (
    typeof value === 'number' && Number.isFinite(value)
      ? `${value.toFixed(digits)}%`
      : '—'
  );

  let currentData = null;

  async function loadSummary() {
    const dateEl = $('hotspot-date');
    if (dateEl) dateEl.textContent = '加载中…';
    try {
      // 鉴权修复：改走 API.get（自动携带 Bearer + 15s 超时 + 401 触发重认证）
      const data = await API.get('/api/hotspot/summary?top_n=10');
      currentData = data;
      if (dateEl) dateEl.textContent = '分析日期: ' + (data.analysis_date || '-');
      renderSummaryCards(data);
      renderRareTable(data.rare_leaders || []);
      renderHotspotsTable(data.hotspots || []);
      renderConceptTable(data.concept_leaders || []);
    } catch (e) {
      if (dateEl) dateEl.textContent = '加载失败：' + e.message;
      console.error('hotspot load error:', e);
    }
  }

  function renderSummaryCards(data) {
    const cards = $('hotspot-summary-cards');
    if (!cards) return;
    const hotspots = data.hotspots || [];
    const concepts = data.concept_leaders || [];
    const rare = data.rare_leaders || [];
    window.VibeUtils.setHTML(cards, `
      <div class="card">
        <div class="label">热点行业数</div>
        <div class="value">${hotspots.length}</div>
        <div class="sub">突破次数 ≥ 1</div>
      </div>
      <div class="card">
        <div class="label">概念领头羊</div>
        <div class="value">${concepts.length}</div>
        <div class="sub">按资金净流入排序</div>
      </div>
      <div class="card">
        <div class="label">稀缺领头羊</div>
        <div class="value">${rare.length}</div>
        <div class="sub">突破 + 独特性</div>
      </div>
    `);
  }

  function renderRareTable(rare) {
    const tbl = $('hotspot-rare-table');
    if (!tbl) return;
    if (!rare.length) {
      window.VibeUtils.setHTML(tbl, '<tr><td colspan="8" style="padding:20px;color:var(--muted)">暂无数据</td></tr>');
      return;
    }
    let html = `<thead><tr>
      <th>#</th><th>板块</th><th>所属概念</th><th>突破得分</th>
      <th>净流入</th><th>资金占比</th><th>领头股</th><th>独特性</th>
    </tr></thead><tbody>`;
    rare.forEach((r, i) => {
      const rankCls = i < 3 ? `rank-${i+1}` : '';
      const safeName = esc(r.name || '');
      const safeConcept = esc(r.concept || '');
      const safeLead = esc(r.lead_stock || '');
      const uniqScore = typeof r.uniqueness_score === 'number' ? r.uniqueness_score : 0;
      html += `<tr>
        <td class="${esc(rankCls)}">${i+1}</td>
        <td><strong>${safeName}</strong></td>
        <td><span class="tag">${safeConcept}</span></td>
        <td><strong>${typeof r.breakout_score === 'number' ? r.breakout_score.toFixed(1) : '-'}</strong></td>
        <td class="${inflowCls(r.net_inflow)}">${fmt(r.net_inflow)}</td>
        <td>${typeof r.inflow_ratio === 'number' ? r.inflow_ratio.toFixed(2) : '0.00'}%</td>
        <td>${safeLead} <span style="color:var(--muted);font-size:11px">${typeof r.lead_pct === 'number' ? r.lead_pct.toFixed(2) : '0.00'}%</span></td>
        <td>
          <div class="bar-wrap"><div class="bar" style="width:${Math.min(100, Math.round((uniqScore)*100))}%"></div></div>
          <span style="font-size:11px;color:var(--muted)">${uniqScore.toFixed(2)}</span>
        </td>
      </tr>`;
    });
    html += '</tbody>';
    window.VibeUtils.setHTML(tbl, html);
  }

  function renderHotspotsTable(hotspots) {
    const tbl = $('hotspot-hot-table');
    if (!tbl) return;
    if (!hotspots.length) {
      window.VibeUtils.setHTML(tbl, '<tr><td colspan="9" style="padding:20px;color:var(--muted)">暂无数据</td></tr>');
      return;
    }
    let html = `<thead><tr>
      <th>排名</th><th>板块</th><th>突破次数</th><th>突破幅度</th>
      <th>3日收益</th><th>胜率</th><th>净流入</th><th>资金占比</th><th>领头股</th>
    </tr></thead><tbody>`;
    hotspots.forEach((h, i) => {
      const rankCls = i < 3 ? `rank-${i+1}` : '';
      const safeName = esc(h.name || '');
      const safeBkCode = esc(h.bk_code || '');
      const safeLead = esc(h.lead_stock || '');
      html += `<tr>
        <td class="${esc(rankCls)}">${i+1}</td>
        <td><strong>${safeName}</strong> <span style="color:var(--muted);font-size:11px">${safeBkCode}</span></td>
        <td><span class="badge">${Number(h.breakout_count) || 0}</span></td>
        <td>${typeof h.avg_breakout_pct === 'number' ? h.avg_breakout_pct.toFixed(2) : '0.00'}%</td>
        <td>${fmtForwardPct(h.avg_forward_3d)}</td>
        <td>${fmtForwardPct(typeof h.hit_rate === 'number' ? h.hit_rate * 100 : null, 0)}</td>
        <td class="${inflowCls(h.net_inflow)}">${fmt(h.net_inflow)}</td>
        <td>${typeof h.inflow_ratio === 'number' ? h.inflow_ratio.toFixed(2) : '0.00'}%</td>
        <td>${safeLead}</td>
      </tr>`;
    });
    html += '</tbody>';
    window.VibeUtils.setHTML(tbl, html);
  }

  function renderConceptTable(concepts) {
    const tbl = $('hotspot-concept-table');
    if (!tbl) return;
    if (!concepts.length) {
      window.VibeUtils.setHTML(tbl, '<tr><td colspan="7" style="padding:20px;color:var(--muted)">暂无数据</td></tr>');
      return;
    }
    let html = `<thead><tr>
      <th>排名</th><th>概念</th><th>净流入</th><th>流入占比</th>
      <th>Top1 个股</th><th>Top2 个股</th><th>Top3 个股</th>
    </tr></thead><tbody>`;
    concepts.forEach((c, i) => {
      const rankCls = i < 3 ? `rank-${i+1}` : '';
      const stocks = c.top_stocks || [];
      const renderStock = (s) => s ? `${esc(s.name||'')} <span class="${inflowCls(s.net_inflow||0)}" style="font-size:11px">${fmt(s.net_inflow||0)}</span>` : '-';
      html += `<tr>
        <td class="${rankCls}">${i+1}</td>
        <td><strong>${esc(c.concept_name||'')}</strong></td>
        <td class="${inflowCls(c.net_inflow)}">${fmt(c.net_inflow)}</td>
        <td>${typeof c.inflow_ratio === 'number' ? c.inflow_ratio.toFixed(2) : '0.00'}%</td>
        <td>${renderStock(stocks[0])}</td>
        <td>${renderStock(stocks[1])}</td>
        <td>${renderStock(stocks[2])}</td>
      </tr>`;
    });
    html += '</tbody>';
    window.VibeUtils.setHTML(tbl, html);
  }

  // Tab 切换
  document.querySelectorAll('[data-hotspot-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      const tab = btn.dataset.hotspotTab;
      document.querySelectorAll('[data-hotspot-tab]').forEach(b => b.classList.toggle('active', b === btn));
      document.querySelectorAll('.hotspot-tab').forEach(t => {
        if (t) t.classList.add('hidden');
      });
      const targetTab = $('hotspot-tab-' + tab);
      if (targetTab) targetTab.classList.remove('hidden');
    });
  });

  // View 切换时按需加载（兼容 core.js 的 view:change 事件）
  document.addEventListener('view:change', (e) => {
    if (e.detail && e.detail.view === 'hotspot' && !currentData) {
      loadSummary();
    }
  });

  // （原 DOMContentLoaded + setTimeout(50ms) 的 nav-btn 兜底加载已移除：
  //   core.js 导航切换现在会派发 view:change 事件，按需加载时机精确且无竞态）

  // 手动刷新按钮
  const refreshBtn = $('hotspot-refresh');
  if (refreshBtn) {
    refreshBtn.addEventListener('click', () => {
      currentData = null;
      loadSummary();
    });
  }

  // 打开完整报告
  const reportBtn = $('hotspot-open-report');
  if (reportBtn) {
    reportBtn.addEventListener('click', () => {
      window.open('/api/hotspot/report', '_blank');
    });
  }
})();
