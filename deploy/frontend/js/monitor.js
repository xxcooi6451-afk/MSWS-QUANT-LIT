(function() {
  'use strict';

  var $ = function(sel) { return document.querySelector(sel); };
  var esc = window.VibeUtils ? window.VibeUtils.esc : String;

  function envData(res) {
    if (!res || res.ok === false) return null;
    return res.data != null ? res.data : res;
  }

  function initMonitor() {
    var btn = $('#monitor-refresh');
    if (btn) btn.addEventListener('click', loadMonitorData);
    var dry = $('#monitor-theme-alert-dry');
    if (dry && !dry.dataset.bound) {
      dry.dataset.bound = '1';
      dry.addEventListener('click', previewThemeAlert);
    }
    loadMonitorData();
  }

  function loadMonitorData() {
    Promise.all([
      API.get('/api/health'),
      API.get('/api/metrics'),
      API.get('/api/snapshot/health'),
      API.get('/api/theme/v2/monitor?limit=20').catch(function() { return null; }),
      API.get('/api/theme/v2/monitor/alerts?limit=12').catch(function() { return null; }),
      API.get('/api/theme/v2/monitor/alert/config').catch(function() { return null; }),
    ]).then(function(results) {
      renderHealth(results[0]);
      renderMetrics(results[1]);
      renderSnapshot(results[2]);
      renderThemeMonitor(envData(results[3]), envData(results[4]), envData(results[5]));
    }).catch(function(e) {
      console.warn('[monitor] failed:', e.message || e);
    });
  }

  function renderHealth(data) {
    var cardsEl = $('#monitor-health-cards');
    var providersEl = $('#monitor-providers');
    if (!cardsEl || !providersEl) return;

    var html = '';
    html += '<div class="card"><div class="card-label">状态</div>' +
      '<div class="card-value" style="color:var(--green)">' +
      (data.ok ? '正常运行' : '异常') + '</div></div>';
    html += '<div class="card"><div class="card-label">版本</div>' +
      '<div class="card-value">' + esc(data.version || '—') + '</div></div>';
    html += '<div class="card"><div class="card-label">磁盘使用</div>' +
      '<div class="card-value"' + (data.disk_used_pct > 80 ? ' style="color:var(--red)"' : '') + '>' +
      Number(data.disk_used_pct || 0).toFixed(1) + '%</div></div>';
    window.VibeUtils.setHTML(cardsEl, html);

    var providers = data.providers || {};
    var keys = Object.keys(providers);
    if (!keys.length) {
      window.VibeUtils.setHTML(providersEl,
        '<tr><td colspan="4" class="hint">暂无数据源</td></tr>');
      return;
    }

    var pHtml = '<thead><tr><th>数据源</th><th>断路器</th><th>状态</th><th>启用</th></tr></thead><tbody>';
    keys.forEach(function(name) {
      var p = providers[name];
      var stateColor = p.state === 'CLOSED' ? 'var(--green)' :
        (p.state === 'OPEN' ? 'var(--red)' : 'var(--yellow,#e5a04b)');
      pHtml += '<tr><td>' + esc(name) + '</td>' +
        '<td style="color:' + stateColor + ';font-weight:600">' + esc(p.state) + '</td>' +
        '<td>' + (p.state === 'CLOSED' ? '正常' : '异常') + '</td>' +
        '<td>' + (p.enabled ? '是' : '否') + '</td></tr>';
    });
    pHtml += '</tbody>';
    window.VibeUtils.setHTML(providersEl, pHtml);
  }

  function renderMetrics(data) {
    var el = $('#monitor-metrics');
    if (!el) return;

    var html = '';
    var keys = Object.keys(data || {});
    keys.forEach(function(key) {
      var value = data[key];
      if (typeof value === 'object') return;
      html += '<div class="card"><div class="card-label">' + esc(key) +
        '</div><div class="card-value">' + esc(String(value)) + '</div></div>';
    });

    if (!html) {
      html = '<div class="card"><div class="card-label">暂无指标</div></div>';
    }
    window.VibeUtils.setHTML(el, html);
  }

  function renderSnapshot(data) {
    var el = $('#monitor-snapshot');
    if (!el) return;

    var items = (data && data.items) || [];
    if (!items.length && !data) {
      window.VibeUtils.setHTML(el,
        '<tr><td colspan="4" class="hint">暂无快照数据</td></tr>');
      return;
    }

    if (!Array.isArray(items)) items = [data];

    var html = '<thead><tr><th>名称</th><th>状态</th><th>日期</th><th>校验</th></tr></thead><tbody>';
    items.forEach(function(s) {
      html += '<tr><td>' + esc(s.name || s.id || '—') + '</td>' +
        '<td style="color:' + (s.ok ? 'var(--green)' : 'var(--red)') + '">' +
        (s.ok ? '完整' : '异常') + '</td>' +
        '<td>' + esc(s.date || s.created_at || '—') + '</td>' +
        '<td>' + (s.checksum_ok ? '通过' : '失败') + '</td></tr>';
    });
    html += '</tbody>';
    window.VibeUtils.setHTML(el, html);
  }

  function healthColor(health) {
    var h = String(health || '').toUpperCase();
    if (h === 'OK') return 'var(--green)';
    if (h === 'WARN') return 'var(--yellow,#e5a04b)';
    if (h === 'DEGRADED') return 'var(--red)';
    return 'inherit';
  }

  function renderThemeMonitor(monitor, alertsPayload, alertConfig) {
    var cardsEl = $('#monitor-theme-cards');
    var tableEl = $('#monitor-theme-alerts');
    if (!cardsEl || !tableEl) return;

    if (!monitor) {
      window.VibeUtils.setHTML(cardsEl,
        '<div class="card"><div class="card-label">题材 V2</div>' +
        '<div class="card-value">暂无监控数据</div></div>');
    } else {
      var health = monitor.health || '—';
      var html = '';
      html += '<div class="card"><div class="card-label">健康</div>' +
        '<div class="card-value" style="color:' + healthColor(health) + '">' +
        esc(health) + '</div></div>';
      html += '<div class="card"><div class="card-label">近期 runs</div>' +
        '<div class="card-value">' + esc(String(monitor.n_runs != null ? monitor.n_runs : '—')) +
        '</div></div>';
      html += '<div class="card"><div class="card-label">失败 run</div>' +
        '<div class="card-value"' +
        (monitor.fail_n ? ' style="color:var(--red)"' : '') + '>' +
        esc(String(monitor.fail_n != null ? monitor.fail_n : '—')) + '</div></div>';
      html += '<div class="card"><div class="card-label">质量 WARN</div>' +
        '<div class="card-value">' +
        esc(String(monitor.quality_warn_n != null ? monitor.quality_warn_n : '—')) +
        '</div></div>';
      if (alertConfig) {
        var ready = alertConfig.readiness || '—';
        var readyColor = ready === 'ready' ? 'var(--green)' :
          (ready === 'console_only' ? 'var(--yellow,#e5a04b)' : 'var(--red)');
        html += '<div class="card"><div class="card-label">告警校准</div>' +
          '<div class="card-value" style="color:' + readyColor + '">' +
          esc(ready) + ' · ' + esc(alertConfig.channel || '—') + '</div></div>';
      }
      window.VibeUtils.setHTML(cardsEl, html);
    }

    var alerts = (alertsPayload && alertsPayload.alerts) || [];
    if (!alerts.length) {
      window.VibeUtils.setHTML(tableEl,
        '<tr><td colspan="4" class="hint">暂无题材告警历史（健康 OK 时不推送）</td></tr>');
      return;
    }
    var aHtml = '<thead><tr><th>时间</th><th>健康</th><th>消息数</th><th>备注</th></tr></thead><tbody>';
    alerts.forEach(function(a) {
      aHtml += '<tr><td class="mono">' + esc(a.at || a.ts || '—') + '</td>' +
        '<td style="color:' + healthColor(a.health) + '">' + esc(a.health || '—') + '</td>' +
        '<td>' + esc(String(a.n_messages != null ? a.n_messages : (a.n != null ? a.n : '—'))) + '</td>' +
        '<td class="hint">' + esc(a.reason || a.channel || (a.skipped ? 'skipped' : '—')) + '</td></tr>';
    });
    aHtml += '</tbody>';
    window.VibeUtils.setHTML(tableEl, aHtml);
  }

  function previewThemeAlert() {
    var btn = $('#monitor-theme-alert-dry');
    if (btn) {
      btn.disabled = true;
      btn.textContent = '预览中…';
    }
    API.post('/api/theme/v2/monitor/alert', { dry_run: true, force: true })
      .then(function(res) {
        var data = envData(res) || res || {};
        var n = data.n != null ? data.n : ((data.messages || []).length);
        var health = data.health || '—';
        var cardsEl = $('#monitor-theme-cards');
        if (cardsEl) {
          var note = document.createElement('div');
          note.className = 'card';
          note.innerHTML = '<div class="card-label">告警预览</div>' +
            '<div class="card-value">' + esc(String(n)) + ' 条 · health=' + esc(health) + '</div>';
          cardsEl.appendChild(note);
        }
      })
      .catch(function(e) {
        console.warn('[monitor] theme alert dry_run failed:', e.message || e);
      })
      .finally(function() {
        if (btn) {
          btn.disabled = false;
          btn.textContent = '预览告警';
        }
      });
  }

  document.addEventListener('DOMContentLoaded', function() {
    var navBtn = document.querySelector('[data-view="monitor"]');
    if (navBtn) {
      navBtn.addEventListener('click', function() {
        setTimeout(initMonitor, 50);
      });
    }
    if (document.querySelector('#view-monitor.active')) initMonitor();
  });
})();
