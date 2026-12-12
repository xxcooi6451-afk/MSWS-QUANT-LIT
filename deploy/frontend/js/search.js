(function() {
  'use strict';

  var $ = function(sel) { return document.querySelector(sel); };
  var esc = window.VibeUtils ? window.VibeUtils.esc : String;
  var overlay = null;
  var input = null;
  var resultsEl = null;
  var activeIndex = -1;

  var PAGES = [
    { label: '聊天 · 阿祖', view: 'chat', icon: '💬' },
    { label: '回测分析', view: 'backtest', icon: '📊' },
    { label: '个股分析', view: 'stock_analysis', icon: '股' },
    { label: '多角色研究', view: 'research', icon: '🔬' },
    { label: '策略管理', view: 'strategy', icon: '📈' },
    { label: '资金雷达', view: 'radar', icon: '📡' },
    { label: '投资组合', view: 'portfolio', icon: '💼' },
    { label: '股票池', view: 'pool', icon: '🗂' },
    { label: '因子库', view: 'factors', icon: '📊' },
    { label: '归因分析', view: 'attribution', icon: '📈' },
    { label: '模拟盘', view: 'paper', icon: '💰' },
    { label: '系统监控', view: 'monitor', icon: '🖥' },
    { label: '热点板块', view: 'hotspot', icon: '🔥' },
    { label: '审计日志', view: 'audit', icon: '🛡' },
    { label: '设置', view: 'settings', icon: '⚙️' },
  ];

  function ensureOverlay() {
    if (overlay) return;
    overlay = document.createElement('div');
    overlay.id = 'global-search-overlay';
    overlay.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.5);' +
      'z-index:9998;display:flex;justify-content:center;padding-top:15vh;';

    var box = document.createElement('div');
    box.style.cssText = 'width:min(480px,90vw);background:var(--bg);' +
      'border:1px solid var(--border);border-radius:12px;overflow:hidden;';

    input = document.createElement('input');
    input.id = 'global-search-input';
    input.placeholder = '搜索因子、策略、页面、股票代码…';
    input.style.cssText = 'width:100%;padding:14px 18px;border:none;outline:none;' +
      'font-size:15px;background:transparent;color:var(--text);border-bottom:1px solid var(--border);';

    resultsEl = document.createElement('div');
    resultsEl.id = 'global-search-results';
    resultsEl.style.cssText = 'max-height:50vh;overflow-y:auto;';
    resultsEl.addEventListener('click', function(e) {
      var row = e.target.closest('.search-result');
      if (!row) return;
      var idx = parseInt(row.getAttribute('data-index'), 10);
      if (!isNaN(idx)) window._searchSelect(idx);
    });

    box.appendChild(input);
    box.appendChild(resultsEl);
    overlay.appendChild(box);
    document.body.appendChild(overlay);

    overlay.addEventListener('click', function(e) {
      if (e.target === overlay) closeSearch();
    });

    input.addEventListener('input', doSearch);
    input.addEventListener('keydown', handleKeys);
  }

  function openSearch() {
    ensureOverlay();
    overlay.style.display = 'flex';
    input.value = '';
    input.focus();
    doSearch();
  }

  function closeSearch() {
    if (overlay) overlay.style.display = 'none';
  }

  function doSearch() {
    if (!resultsEl) return;
    var query = (input ? input.value : '').toLowerCase().trim();
    var results = [];

    PAGES.forEach(function(page) {
      if (query === '' || page.label.toLowerCase().includes(query) ||
          page.view.includes(query)) {
        results.push({
          type: 'page', icon: page.icon,
          label: page.label, view: page.view,
        });
      }
    });

    if (query.length >= 1 && /^\d{6}$/.test(query)) {
      results.push({
        type: 'stock', icon: '📈',
        label: '个股分析: ' + query,
        action: 'stock_analysis:' + query,
      });
      results.push({
        type: 'stock', icon: '🔬',
        label: '研究档案: ' + query,
        action: 'research:' + query,
      });
    }

    renderResults(results);
  }

  function renderResults(items) {
    activeIndex = -1;
    if (!items.length) {
      window.VibeUtils.setHTML(resultsEl,
        '<div style="padding:16px;color:var(--muted);' +
        'text-align:center;font-size:13px">无结果</div>');
      return;
    }

    var html = '';
    items.forEach(function(item, i) {
      html += '<div class="search-result" data-index="' + i + '" ' +
        'style="padding:10px 18px;display:flex;align-items:center;gap:10px;' +
        'cursor:pointer;border-bottom:1px solid var(--border);">' +
        '<span>' + item.icon + '</span>' +
        '<span>' + esc(item.label) + '</span>' +
        '<span style="margin-left:auto;color:var(--muted);font-size:11px">' +
        esc(item.type) + '</span></div>';
    });
    window.VibeUtils.setHTML(resultsEl, html);

    window._searchItems = items;
  }

  window._searchSelect = function(index) {
    var items = window._searchItems || [];
    var item = items[index];
    if (!item) return;

    closeSearch();

    if (item.type === 'page') {
      var btn = document.querySelector('[data-view="' + item.view + '"]');
      if (btn) btn.click();
    } else if (item.type === 'stock') {
      var parts = String(item.action || '').split(':');
      var dest = parts[0] || 'research';
      var code = parts[1] || '';
      if (dest === 'stock_analysis') {
        if (window.VibeStockAnalysis && typeof window.VibeStockAnalysis.open === 'function') {
          window.VibeStockAnalysis.open(code);
          return;
        }
        try { sessionStorage.setItem('vibe_stock_analysis_code', code); } catch (e) {}
        var saBtn = document.querySelector('[data-view="stock_analysis"]');
        if (saBtn) saBtn.click();
        return;
      }
      var researchBtn = document.querySelector('[data-view="research"]');
      if (researchBtn) {
        researchBtn.click();
        setTimeout(function() {
          var dossier = document.getElementById('stock-dossier-code');
          if (dossier) dossier.value = code;
          var symInput = document.getElementById('research-symbol');
          if (symInput) symInput.value = code;
          if (window.VibeResearch && typeof window.VibeResearch.loadDossier === 'function') {
            window.VibeResearch.loadDossier();
          }
        }, 100);
      }
    }
  };

  function handleKeys(e) {
    var items = window._searchItems || [];
    var resultDivs = resultsEl.querySelectorAll('.search-result');

    if (e.key === 'Escape') {
      closeSearch();
    } else if (e.key === 'ArrowDown') {
      e.preventDefault();
      activeIndex = Math.min(activeIndex + 1, items.length - 1);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      activeIndex = Math.max(activeIndex - 1, 0);
    } else if (e.key === 'Enter' && activeIndex >= 0) {
      e.preventDefault();
      window._searchSelect(activeIndex);
    }

    resultDivs.forEach(function(div, i) {
      div.style.background = i === activeIndex ? 'var(--bg2)' : '';
    });
  }

  document.addEventListener('keydown', function(e) {
    if (e.ctrlKey && e.key === 'k') {
      e.preventDefault();
      if (overlay && overlay.style.display === 'flex') {
        closeSearch();
      } else {
        openSearch();
      }
    }
  });
})();
