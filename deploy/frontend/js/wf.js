// ============================================================
// Walk-Forward 分析 + 版本管理
// POST /api/backtest (type=walk_forward) → WF 结果
// GET /api/backtest/versions → 版本列表
// ============================================================

(function() {
  'use strict';

  // API is a global const from core.js; do not redeclare it.
  const $ = (sel) => document.querySelector(sel);
  const esc = window.VibeUtils ? window.VibeUtils.esc : String;
  const setHTML = window.VibeUtils ? window.VibeUtils.setHTML : null;

  function initWalkForward() {
    const btn = $('#wf-run');
    if (!btn) return;

    btn.addEventListener('click', async () => {
      const code = $('#bt-code') ? $('#bt-code').value.trim() : '600519';
      const strategy = $('#bt-strategy') ? $('#bt-strategy').value : 'dual_ma';
      const train = $('#wf-train') ? parseInt($('#wf-train').value) || 24 : 24;
      const test = $('#wf-test') ? parseInt($('#wf-test').value) || 6 : 6;
      const step = $('#wf-step') ? parseInt($('#wf-step').value) || 3 : 3;

      if (!code) {
        $('#wf-status').textContent = '请输入股票代码';
        return;
      }

      btn.disabled = true;
      btn.textContent = '运行中…';
      $('#wf-status').textContent = '';

      try {
        const result = await API.post('/api/backtest', {
          type: 'walk_forward',
          code: code,
          strategy: strategy,
          train_months: train,
          test_months: test,
          step_months: step,
          start: '2020-01-01',
          end: '2024-12-31',
          cash: 100000,
        });

        if (result.error) {
          $('#wf-status').textContent = '错误: ' + result.error;
          return;
        }

        renderWFResult(result);
      } catch (e) {
        $('#wf-status').textContent = '请求失败: ' + (e.message || e);
      } finally {
        btn.disabled = false;
        btn.textContent = '▶ 运行 Walk-Forward';
      }
    });
  }

  function renderWFResult(data) {
    const resultEl = $('#wf-result');
    const metricsEl = $('#wf-metrics');
    const foldsEl = $('#wf-folds');
    if (!resultEl || !metricsEl || !foldsEl) return;

    resultEl.classList.remove('hidden');

    // Metrics cards
    const dsr = data.deflated_sharpe || 0;
    const nWindows = data.n_windows || 0;
    const degradation = data.degradation_mean || 0;

    setHTML(metricsEl, `
      <div class="card">
        <div class="card-label">窗口数</div>
        <div class="card-value">${esc(Number(nWindows) || 0)}</div>
      </div>
      <div class="card">
        <div class="card-label">Deflated Sharpe</div>
        <div class="card-value">${Number(dsr).toFixed(4)}</div>
      </div>
      <div class="card">
        <div class="card-label">退化均值</div>
        <div class="card-value">${(Number(degradation) * 100).toFixed(1)}%</div>
      </div>
    `);

    // Folds table
    const folds = data.folds || [];
    if (folds.length === 0) {
      setHTML(foldsEl, '<tr><td colspan="6" class="hint">无折叠结果</td></tr>');
      return;
    }

    setHTML(foldsEl, `
      <thead>
        <tr>
          <th>折叠</th>
          <th>训练期</th>
          <th>测试期</th>
          <th>IS Sharpe</th>
          <th>OOS Sharpe</th>
          <th>退化</th>
        </tr>
      </thead>
      <tbody>
        ${folds.map(f => {
          const isSharpe = f.is_metrics ? f.is_metrics.sharpe || 0 : 0;
          const oosSharpe = f.oos_metrics ? f.oos_metrics.sharpe || 0 : 0;
          const deg = isSharpe !== 0 ? (1 - oosSharpe / isSharpe) : 0;
          return `
            <tr>
              <td>${esc(Number(f.index) + 1)}</td>
              <td>${esc(f.train_start)} ~ ${esc(f.train_end)}</td>
              <td>${esc(f.test_start)} ~ ${esc(f.test_end)}</td>
              <td>${Number(isSharpe).toFixed(2)}</td>
              <td>${Number(oosSharpe).toFixed(2)}</td>
              <td style="color:${deg > 0.3 ? 'var(--red)' : 'var(--green)'}">
                ${(deg * 100).toFixed(1)}%
              </td>
            </tr>
          `;
        }).join('')}
      </tbody>
    `);
  }

  function initVersions() {
    const btn = $('#version-load');
    if (!btn) return;

    btn.addEventListener('click', async () => {
      btn.disabled = true;
      btn.textContent = '加载中…';

      try {
        const versions = await API.get('/api/backtest/versions');
        renderVersions(versions);
      } catch (e) {
        console.warn('[version] failed to load:', e.message || e);
      } finally {
        btn.disabled = false;
        btn.textContent = '🔄 加载版本列表';
      }
    });
  }

  function renderVersions(data) {
    const table = $('#version-table');
    if (!table) return;

    const versions = Array.isArray(data) ? data : (data && data.items) || [];
    if (!versions.length) {
      setHTML(table, '<tr><td colspan="4" class="hint">暂无版本记录</td></tr>');
      return;
    }

    setHTML(table, `
      <thead>
        <tr>
          <th>策略</th>
          <th>版本</th>
          <th>参数</th>
          <th>创建时间</th>
        </tr>
      </thead>
      <tbody>
        ${versions.slice(0, 20).map(v => `
          <tr>
            <td>${esc(v.strategy_id || '—')}</td>
            <td>${esc(v.version || '—')}</td>
            <td><code>${esc(JSON.stringify(v.params || {}))}</code></td>
            <td>${esc(v.created_at || '—')}</td>
          </tr>
        `).join('')}
      </tbody>
    `);
  }

  document.addEventListener('DOMContentLoaded', () => {
    // Init when backtest view is shown
    const navBtn = document.querySelector('[data-view="backtest"]');
    if (navBtn) {
      navBtn.addEventListener('click', () => {
        setTimeout(() => { initWalkForward(); initVersions(); }, 50);
      });
    }
    // Also init if already visible
    if (document.querySelector('#view-backtest.active')) {
      initWalkForward();
      initVersions();
    }
  });
})();
