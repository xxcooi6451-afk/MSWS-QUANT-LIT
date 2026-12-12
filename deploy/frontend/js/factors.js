(function() {
  'use strict';

  var $ = function(sel) { return document.querySelector(sel); };
  var esc = window.VibeUtils ? window.VibeUtils.esc : String;
  var setHTML = window.VibeUtils ? window.VibeUtils.setHTML : null;

  function initFactors() {
    var selector = $('#factor-category');
    if (!selector) return;
    if (window._factorsUiReady) {
      loadFactors();
      return;
    }
    window._factorsUiReady = true;
    selector.addEventListener('change', loadFactors);
    var sortSelector = $('#factor-lb-sort');
    if (sortSelector) sortSelector.addEventListener('change', loadFactorLeaderboard);
    bindDetailModal();
    loadFactors();
    loadFactorLeaderboard();
    loadFactorCorrelation();
  }

  function loadFactors() {
    var selector = $('#factor-category');
    var category = selector ? selector.value : 'all';
    API.get('/api/factors?category=' + encodeURIComponent(category)).then(function(data) {
      renderFactorStats(data);
      renderFactorTable(data);
    }).catch(function(error) {
      console.warn('[factors] failed:', error.message || error);
    });
  }

  function renderFactorStats(data) {
    var element = $('#factor-stats');
    if (!element) return;

    var factors = (data && data.factors) || [];
    var categories = {};
    factors.forEach(function(factor) {
      categories[factor.category] = (categories[factor.category] || 0) + 1;
    });

    var html = '<div class="card"><div class="card-label">总因子数</div>' +
      '<div class="card-value">' + Number(data && data.count || 0) + '</div></div>';
    Object.keys(categories).forEach(function(category) {
      html += '<div class="card"><div class="card-label">' + esc(category) +
        '</div><div class="card-value">' + Number(categories[category]) + '</div></div>';
    });
    setHTML(element, html);
  }

  function loadFactorLeaderboard() {
    var sortBy = currentLbSort();
    API.get('/api/factors/leaderboard?limit=' + 10 +
            '&sort_by=' + encodeURIComponent(sortBy)).then(function(data) {
      renderFactorLeaderboard(data, sortBy);
    }).catch(function(error) {
      console.warn('[factor-leaderboard] failed:', error.message || error);
    });
  }

  // 后端 list_factor_leaderboard 支持的排序字段（VALID_SORT_FIELDS 的子集，
  // 且每一个都在下表里有对应列，避免「排序键看不见」）
  var LB_SORT_LABELS = {
    composite_score: '综合分',
    icir: '验证 ICIR',
    turnover: '换手率',
    stability_score: '稳定性',
    crowding_score: '拥挤度'
  };

  function currentLbSort() {
    var selector = $('#factor-lb-sort');
    return (selector && selector.value) || 'composite_score';
  }

  function lbSortHeader(key, sortBy) {
    return LB_SORT_LABELS[key] + (key === sortBy ? ' ▾' : '');
  }

  function renderFactorLeaderboard(data, sortBy) {
    var table = $('#factor-leaderboard-table');
    if (!table) return;

    sortBy = sortBy || (data && data.sort_by) || 'composite_score';
    var offset = Number((data && data.offset) || 0) || 0;
    var factors = (data && data.factors) || [];
    if (!factors.length) {
      setHTML(table, '<tr><td colspan="9" class="hint">暂无排行数据</td></tr>');
      return;
    }

    var html = '<thead><tr><th>排名</th><th>因子</th>' +
      '<th>' + esc(lbSortHeader('composite_score', sortBy)) + '</th>' +
      '<th>' + esc(lbSortHeader('icir', sortBy)) + '</th>' +
      '<th>' + esc(lbSortHeader('turnover', sortBy)) + '</th>' +
      '<th>' + esc(lbSortHeader('stability_score', sortBy)) + '</th>' +
      '<th>' + esc(lbSortHeader('crowding_score', sortBy)) + '</th>' +
      '<th>有效性</th><th>操作</th></tr></thead><tbody>';
    factors.forEach(function(factor, index) {
      var metrics = factor.metrics || {};
      html += '<tr><td>' + Number(offset + index + 1) + '</td>' +
        '<td><code>' + esc(factor.name) + '</code></td>' +
        '<td>' + esc(formatMetric(factor.score)) + '</td>' +
        '<td>' + esc(formatMetric(metrics.icir)) + '</td>' +
        '<td>' + esc(formatMetric(metrics.turnover)) + '</td>' +
        '<td>' + esc(formatMetric(metrics.stability_score)) + '</td>' +
        '<td>' + esc(formatMetric(metrics.crowding_score)) + '</td>' +
        '<td>' + esc(effectivenessLabel(factor.effectiveness)) + '</td>' +
        '<td><button class="btn" data-factor-id="' + esc(factor.id) + '">详情</button></td></tr>';
    });
    html += '</tbody>';
    setHTML(table, html);
  }

  function loadFactorCorrelation() {
    API.get('/api/factors/correlation?limit=' + 10).then(function(data) {
      renderFactorCorrelation(data);
    }).catch(function(error) {
      console.warn('[factor-correlation] failed:', error.message || error);
    });
  }

  function renderFactorCorrelation(data) {
    var table = $('#factor-correlation-table');
    if (!table) return;

    var pairs = (data && data.high_correlation_pairs) || [];
    var crowding = (data && data.crowding) || {};
    var summary = '';
    if (crowding.level) {
      var worst = (crowding.factors || [])[0] || {};
      summary = '拥挤度：' + crowdingLevelLabel(crowding.level) +
        '（最高 |相关| ' + formatMetric(crowding.max_abs_correlation) +
        '，高重叠 ' + Number(crowding.high_overlap_pairs || 0) + ' 对' +
        (worst.factor ? '，最冗余：' + worst.factor : '') + '）';
    }
    if (!pairs.length) {
      setHTML(table, '<thead><tr><th colspan="4">' + esc(summary || '暂无高相关因子') +
        '</th></tr></thead>');
      return;
    }

    var html = '<thead><tr><th colspan="4">' + esc(summary) + '</th></tr>' +
      '<tr><th>因子 A</th><th>因子 B</th><th>相关性</th><th>结论</th></tr></thead><tbody>';
    pairs.forEach(function(pair) {
      html += '<tr><td><code>' + esc(pair.factor_1) + '</code></td>' +
        '<td><code>' + esc(pair.factor_2) + '</code></td>' +
        '<td>' + esc(Number(pair.correlation).toFixed(4)) + '</td>' +
        '<td>冗余</td></tr>';
    });
    html += '</tbody>';
    setHTML(table, html);
  }

  function renderFactorTable(data) {
    var table = $('#factor-table');
    if (!table) return;

    var factors = (data && data.factors) || [];
    if (!factors.length) {
      setHTML(table, '<tr><td colspan="7" class="hint">暂无因子</td></tr>');
      return;
    }

    var html = '<thead><tr><th>因子</th><th>分类</th><th>有效性</th>' +
      '<th>综合分</th><th>ICIR</th><th>评级</th><th>操作</th></tr></thead><tbody>';
    factors.forEach(function(factor) {
      var metrics = factor.metrics || {};
      html += '<tr><td><code>' + esc(factor.name) + '</code></td>' +
        '<td>' + esc(factor.family || factor.category) + '</td>' +
        '<td><span class="factor-status ' + esc(factor.effectiveness) + '">' +
        esc(effectivenessLabel(factor.effectiveness)) + '</span></td>' +
        '<td>' + esc(formatMetric(factor.score)) + '</td>' +
        '<td>' + esc(formatMetric(metrics.icir)) + '</td>' +
        '<td>' + esc(metrics.summary || '未评估') + '</td>' +
        '<td><button class="btn" data-factor-id="' + esc(factor.id) + '">详情</button></td></tr>';
    });
    html += '</tbody>';
    setHTML(table, html);
    bindDetailButtons();
  }

  function effectivenessLabel(effectiveness) {
    if (effectiveness === 'strong') return '强相关';
    if (effectiveness === 'watch') return '可观测';
    if (effectiveness === 'invalid') return '失效';
    return '未评估';
  }

  // 拥挤度档位（后端 summarize_crowding：low/medium/high/extreme）
  var CROWDING_LABELS = { low: '低', medium: '中', high: '高', extreme: '极高' };

  function crowdingLevelLabel(level) {
    return CROWDING_LABELS[level] || level || '-';
  }

  function formatMetric(value) {
    if (value === undefined || value === null || value === '') return '-';
    return Number(value).toFixed(4);
  }

  function bindDetailButtons() {
    var table = $('#factor-table');
    if (!table) return;
    table.addEventListener('click', function(event) {
      var button = event.target.closest('[data-factor-id]');
      if (button) loadFactorDetail(button.getAttribute('data-factor-id'));
    });
  }

  function bindDetailModal() {
    var modal = $('#factor-detail-modal');
    var closeButton = $('#factor-detail-close');
    if (!modal || !closeButton) return;

    closeButton.addEventListener('click', closeFactorDetail);
    modal.addEventListener('click', function(event) {
      if (event.target === modal) closeFactorDetail();
    });
    document.addEventListener('keydown', function(event) {
      if (event.key === 'Escape' && !modal.classList.contains('hidden')) {
        closeFactorDetail();
      }
    });
  }

  function loadFactorDetail(factorId) {
    API.get('/api/factors/detail?id=' + encodeURIComponent(factorId)).then(function(data) {
      renderFactorDetail(data.factor);
    }).catch(function(error) {
      console.warn('[factor-detail] failed:', error.message || error);
    });
  }

  function renderFactorDetail(factor) {
    var modal = $('#factor-detail-modal');
    if (!modal || !factor) return;

    $('#factor-detail-title').textContent = factor.name || factor.id;
    $('#factor-detail-category').textContent = factor.family || factor.category || '-';
    $('#factor-detail-formula').textContent = factor.formula || '-';
    $('#factor-detail-score').textContent = formatMetric(factor.score);
    $('#factor-detail-icir').textContent = formatMetric(factor.metrics && factor.metrics.icir);
    $('#factor-detail-rating').textContent = (factor.metrics && factor.metrics.summary) || '未评估';
    $('#factor-detail-effectiveness').textContent = effectivenessLabel(factor.effectiveness);
    $('#factor-detail-code').textContent = factor.code || '';
    modal.classList.remove('hidden');
    $('#factor-detail-close').focus();
  }

  function closeFactorDetail() {
    var modal = $('#factor-detail-modal');
    if (modal) modal.classList.add('hidden');
  }

  window.loadFactors = loadFactors;
  window.loadFactorLeaderboard = loadFactorLeaderboard;
  window.loadFactorCorrelation = loadFactorCorrelation;

  document.addEventListener('DOMContentLoaded', function() {
    var navigationButton = document.querySelector('[data-view="factors"]');
    if (navigationButton) {
      navigationButton.addEventListener('click', function() {
        setTimeout(initFactors, 50);
      });
    }
    if (document.querySelector('#view-factors.active')) initFactors();
  });
})();

// ===== Tear Sheet =====
function initTearSheet() {
    var selector = document.getElementById('ts-factor-select');
    if (!selector) return;
    if (window._tearSheetReady) {
        loadTearSheetFactors();
        return;
    }
    window._tearSheetReady = true;
    selector.addEventListener('change', function() {
        var name = selector.value;
        if (name) loadTearSheet(name);
    });
    document.getElementById('ts-refresh').addEventListener('click', function() {
        var name = selector.value;
        if (name) loadTearSheet(name);
    });
    loadTearSheetFactors();
}

function loadTearSheetFactors() {
    API.get('/api/factors?category=all').then(function(data) {
        var selector = document.getElementById('ts-factor-select');
        if (!selector) return;
        var factors = (data && data.factors) || [];
        var html = '<option value="">选择因子…</option>';
        factors.forEach(function(factor) {
            html += '<option value="' + factor.name + '">' + factor.name + ' (' + factor.category + ')</option>';
        });
        setHTML(selector, html);
    }).catch(function(error) {
        console.warn('[tear-sheet] load factors failed:', error);
    });
}

function loadTearSheet(name) {
    var loading = document.getElementById('ts-loading');
    var content = document.getElementById('ts-content');
    if (loading) loading.style.display = 'block';
    if (content) content.classList.add('hidden');

    API.get('/api/factors/tear_sheet?name=' + encodeURIComponent(name))
        .then(function(data) {
            if (loading) loading.style.display = 'none';
            if (content) content.classList.remove('hidden');
            if (window.TearSheet) {
                window.TearSheet.renderAll(data.tear_sheet);
            }
        })
        .catch(function(error) {
            if (loading) loading.style.display = 'none';
            if (window.VibeUtils && window.VibeUtils.toast) {
                window.VibeUtils.toast('加载 Tear Sheet 失败: ' + (error.message || error), 'error');
            }
        });
}

// Expose for view switching
window.initTearSheet = initTearSheet;
window.loadTearSheet = loadTearSheet;
