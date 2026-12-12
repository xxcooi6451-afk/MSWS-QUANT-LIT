(function() {
  'use strict';

  // API is a global const from core.js; do not redeclare it.
  var $ = function(sel) { return document.querySelector(sel); };
  var esc = window.VibeUtils ? window.VibeUtils.esc : String;

  function initPaper() {
    var btn = $('#paper-refresh');
    if (btn) {
      btn.addEventListener('click', loadPortfolio);
      loadPortfolio();
    }
  }

  function loadPortfolio() {
    API.get('/api/portfolio').then(function(data) {
      renderPaperStats(data);
      renderPositions(data);
      renderHistory(data);
    }).catch(function(e) {
      console.warn('[paper] failed:', e.message || e);
    });
  }

  function renderPaperStats(data) {
    var el = $('#paper-stats');
    if (!el) return;
    var summary = (data && data.summary) || {};
    var totalValue = Number(summary.total) || 0;
    var totalReturn = Number(summary.pnl_pct) || 0;
    var positions = (data && data.holdings) || [];
    var history = (data && data.history) || [];

    var html = '<div class="card"><div class="card-label">总资产</div>' +
      '<div class="card-value">¥' + esc(Number(totalValue).toLocaleString()) + '</div></div>';
    html += '<div class="card"><div class="card-label">浮动盈亏</div>' +
      '<div class="card-value" style="color:' + (totalReturn >= 0 ? 'var(--green)' : 'var(--red)') + '">' +
      (totalReturn >= 0 ? '+' : '') + esc((Number(totalReturn) * 100).toFixed(2)) + '%</div></div>';
    html += '<div class="card"><div class="card-label">持仓数</div>' +
      '<div class="card-value">' + Number(positions.length) + '</div></div>';
    html += '<div class="card"><div class="card-label">历史记录</div>' +
      '<div class="card-value">' + Number(history.length) + '</div></div>';
    window.VibeUtils.setHTML(el, html);
  }

  function renderPositions(data) {
    var table = $('#paper-positions');
    if (!table) return;
    var positions = (data && data.holdings) || [];
    if (!positions.length) {
      window.VibeUtils.setHTML(table,
        '<tr><td colspan="6" class="hint">暂无持仓</td></tr>');
      return;
    }
    var html = '<thead><tr><th>代码</th><th>名称</th><th>数量</th>' +
      '<th>成本价</th><th>现价</th><th>盈亏</th></tr></thead><tbody>';
    positions.forEach(function(p) {
      var pnl = Number(p.pnl) || 0;
      var pnlPct = Number(p.pnl_pct) || 0;
      html += '<tr><td>' + esc(p.code || '—') + '</td>' +
        '<td>' + esc(p.name || '—') + '</td>' +
        '<td>' + Number(p.shares) + '</td>' +
        '<td>' + esc(Number(p.cost || 0).toFixed(2)) + '</td>' +
        '<td>' + esc(Number(p.price || 0).toFixed(2)) + '</td>' +
        '<td style="color:' + (pnl >= 0 ? 'var(--green)' : 'var(--red)') + '">' +
        (pnl >= 0 ? '+' : '') + esc(pnl.toFixed(2)) + ' (' + esc(pnlPct.toFixed(1)) + '%)</td></tr>';
    });
    html += '</tbody>';
    window.VibeUtils.setHTML(table, html);
  }

  function renderHistory(data) {
    var table = $('#paper-history');
    if (!table) return;
    var history = (data && data.history) || [];
    if (!history.length) {
      window.VibeUtils.setHTML(table,
        '<tr><td colspan="2" class="hint">暂无历史记录</td></tr>');
      return;
    }
    var html = '<thead><tr><th>日期</th><th>总资产</th></tr></thead><tbody>';
    history.slice(-30).reverse().forEach(function(item) {
      html += '<tr><td>' + esc(item.date || '—') + '</td>' +
        '<td>' + esc(Number(item.total || 0).toLocaleString()) + '</td></tr>';
    });
    html += '</tbody>';
    window.VibeUtils.setHTML(table, html);
  }

  function initAttribution() {
    var btn = $('#att-run');
    if (!btn) return;
    btn.addEventListener('click', function() {
      var runId = $('#att-run-id') ? $('#att-run-id').value.trim() : '';
      if (!runId) {
        $('#att-status').textContent = '请输入 Run ID';
        return;
      }
      btn.disabled = true;
      btn.textContent = '计算中…';
      $('#att-status').textContent = '';
      API.get('/api/backtest/attribution?id=' + encodeURIComponent(runId)).then(function(result) {
        if (result.error) {
          $('#att-status').textContent = '错误: ' + result.error;
          return;
        }
        renderAttribution(result);
      }).catch(function(e) {
        $('#att-status').textContent = '请求失败: ' + (e.message || e);
      }).finally(function() {
        btn.disabled = false;
        btn.textContent = '▶ 运行归因分析';
      });
    });
  }

  function renderAttribution(data) {
    var resultEl = $('#att-result');
    var cardsEl = $('#att-factor-cards');
    var tableEl = $('#att-factor-table');
    if (!resultEl || !cardsEl || !tableEl) return;
    resultEl.classList.remove('hidden');

    var attribution = data && data.attribution;
    var cumulative = attribution && attribution.cumulative;
    var sectorSummary = attribution && attribution.sector_summary;
    var totalReturn = cumulative ? cumulative.active : 0;

    var cardsHtml = '<div class="card"><div class="card-label">总超额</div>' +
      '<div class="card-value">' + esc((totalReturn * 100).toFixed(2)) + '%</div></div>';
    cardsHtml += '<div class="card"><div class="card-label">行业因子数</div>' +
      '<div class="card-value">' + Number(Object.keys(sectorSummary || {}).length) + '</div></div>';
    window.VibeUtils.setHTML(cardsEl, cardsHtml);

    if (!attributions.length) {
      window.VibeUtils.setHTML(tableEl,
        '<tr><td colspan="6" class="hint">暂无归因数据</td></tr>');
      return;
    }
    var html = '<thead><tr><th>行业</th><th>配置</th><th>选择</th>' +
      '<th>交叉</th><th>合计</th><th>平均权重</th></tr></thead><tbody>';
    Object.keys(sectorSummary).forEach(function(sector) {
      var item = sectorSummary[sector] || {};
      html += '<tr><td>' + esc(sector) + '</td>' +
        '<td>' + esc((Number(item.allocation || 0) * 100).toFixed(2)) + '%</td>' +
        '<td>' + esc((Number(item.selection || 0) * 100).toFixed(2)) + '%</td>' +
        '<td>' + esc((Number(item.interaction || 0) * 100).toFixed(2)) + '%</td>' +
        '<td style="color:' + (Number(item.total || 0) >= 0 ? 'var(--green)' : 'var(--red)') + '">' +
        esc((Number(item.total || 0) * 100).toFixed(2)) + '%</td>' +
        '<td>' + esc((Number(item.avg_weight || 0) * 100).toFixed(1)) + '%</td></tr>';
    });
    html += '</tbody>';
    window.VibeUtils.setHTML(tableEl, html);
  }

  document.addEventListener('DOMContentLoaded', function() {
    var paperNav = document.querySelector('[data-view="paper"]');
    if (paperNav) {
      paperNav.addEventListener('click', function() {
        setTimeout(initPaper, 50);
      });
    }
    if (document.querySelector('#view-paper.active')) initPaper();

    var attNav = document.querySelector('[data-view="attribution"]');
    if (attNav) {
      attNav.addEventListener('click', function() {
        setTimeout(initAttribution, 50);
      });
    }
    if (document.querySelector('#view-attribution.active')) initAttribution();
  });
})();
