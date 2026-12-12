// ============================================================
// 审计日志面板 — Audit Log Panel
// GET /api/audit/summary → 统计卡片
// GET /api/audit/events → 事件时间线
// GET /api/audit/failures → 失败事件
// ============================================================

(function() {
  'use strict';

  // API is a global const from core.js; do not redeclare it.
  const $ = (sel) => document.querySelector(sel);
  const esc = window.VibeUtils ? window.VibeUtils.esc : String;
  const setHTML = window.VibeUtils ? window.VibeUtils.setHTML : null;

  function initAudit() {
    const refreshBtn = $('#audit-refresh');
    if (!refreshBtn) return;

    refreshBtn.addEventListener('click', loadAuditData);
    loadAuditData();
  }

  async function loadAuditData() {
    try {
      const [summary, events, failures] = await Promise.all([
        API.get('/api/audit/summary'),
        API.get('/api/audit/events'),
        API.get('/api/audit/failures'),
      ]);
      renderSummary(summary);
      renderEvents(events);
      renderFailures(failures);
    } catch (e) {
      console.warn('[audit] failed to load:', e.message || e);
    }
  }

  function renderSummary(data) {
    const el = $('#audit-stats');
    if (!el) return;

    const items = data && typeof data === 'object' ? Object.entries(data) : [];
    if (!items.length) {
      setHTML(el, '<p class="hint">暂无审计数据</p>');
      return;
    }

    setHTML(el, items.map(([key, count]) => `
      <div class="card">
        <div class="card-label">${esc(key)}</div>
        <div class="card-value">${Number(count) || 0}</div>
      </div>
    `).join(''));
  }

  function renderEvents(data) {
    const table = $('#audit-events-table');
    if (!table) return;

    const events = Array.isArray(data) ? data : (data && data.items) || [];
    if (!events.length) {
      setHTML(table, '<tr><td colspan="5" class="hint">暂无事件</td></tr>');
      return;
    }

    setHTML(table, `
      <thead>
        <tr>
          <th>时间</th>
          <th>事件</th>
          <th>方法</th>
          <th>路径</th>
          <th>状态</th>
        </tr>
      </thead>
      <tbody>
        ${events.slice(0, 50).map(e => `
          <tr>
            <td>${esc(e.ts ? new Date(e.ts * 1000).toLocaleString() : '—')}</td>
            <td>${esc(e.event || '—')}</td>
            <td>${esc(e.method || '—')}</td>
            <td>${esc(e.path || '—')}</td>
            <td>${e.status >= 400 ? '<span class="risk">!' + esc(e.status) + '</span>' : esc(e.status)}</td>
          </tr>
        `).join('')}
      </tbody>
    `);
  }

  function renderFailures(data) {
    const table = $('#audit-failures-table');
    if (!table) return;

    const failures = Array.isArray(data) ? data : (data && data.items) || [];
    if (!failures.length) {
      setHTML(table, '<tr><td colspan="4" class="hint">无失败事件</td></tr>');
      return;
    }

    setHTML(table, `
      <thead>
        <tr>
          <th>时间</th>
          <th>事件</th>
          <th>错误</th>
          <th>IP</th>
        </tr>
      </thead>
      <tbody>
        ${failures.slice(0, 50).map(f => `
          <tr>
            <td>${esc(f.ts ? new Date(f.ts * 1000).toLocaleString() : '—')}</td>
            <td>${esc(f.event || '—')}</td>
            <td>${esc(f.error || '—')}</td>
            <td>${esc(f.ip || '—')}</td>
          </tr>
        `).join('')}
      </tbody>
    `);
  }

  document.addEventListener('DOMContentLoaded', () => {
    const navBtn = document.querySelector('[data-view="audit"]');
    if (navBtn) {
      navBtn.addEventListener('click', () => setTimeout(initAudit, 50));
    }
    if (document.querySelector('#view-audit.active')) {
      initAudit();
    }
  });
})();
