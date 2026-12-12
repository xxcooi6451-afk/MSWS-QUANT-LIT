// @ts-check
// 🔧 Vibe-Trading 前端公共工具（XSS 防护 + DOM 辅助）
// 暴露到全局 window.VibeUtils（IIFE 风格，避免模块加载器依赖）。
(function () {
  'use strict';

  /**
   * HTML 转义（XSS 防护）。
   * 用法：esc(userInput) → 安全字符串
   * 任何来自网络/外部数据源的字符串插入 innerHTML 前必须先 esc。
   * @param {unknown} s 任意输入
   * @returns {string}
   */
  function esc(s) {
    if (s === null || s === undefined) return '';
    const div = document.createElement('div');
    div.textContent = String(s);
    return div.innerHTML
      .replace(/"/g, '&#34;')
      .replace(/'/g, '&#39;');
  }

  /**
   * 限流：fn 在 ms 毫秒内最多触发一次。
   * @template {(...args: any[]) => any} F
   * @param {F} fn
   * @param {number} ms
   * @returns {F}
   */
  function throttle(fn, ms) {
    let last = 0;
    let timer = null;
    return function (...args) {
      const now = Date.now();
      const remaining = ms - (now - last);
      if (remaining <= 0) {
        last = now;
        fn.apply(this, args);
      } else {
        clearTimeout(timer);
        timer = setTimeout(() => {
          last = Date.now();
          fn.apply(this, args);
        }, remaining);
      }
    };
  }

  /**
   * 流量格式化（人民币 / 金额）：>= 1e8 → 亿，>= 1e4 → 万
   * @param {number | string} v
   * @returns {string}
   */
  function fmtAmount(v) {
    if (typeof v !== 'number') v = Number(v) || 0;
    if (Math.abs(v) >= 1e8) return (v / 1e8).toFixed(2) + '亿';
    if (Math.abs(v) >= 1e4) return (v / 1e4).toFixed(0) + '万';
    return v.toFixed(0);
  }

  /**
   * 资金流入 CSS 类名：正/负/零
   * @param {number} v
   * @returns {'up' | 'down' | ''}
   */
  function inflowCls(v) {
    return v > 0 ? 'up' : (v < 0 ? 'down' : '');
  }

  function setHTML(el, html) {
    if (el) el.innerHTML = html == null ? '' : String(html);
  }

  // 全局暴露
  window.VibeUtils = { esc, throttle, fmtAmount, inflowCls, setHTML };
})();
