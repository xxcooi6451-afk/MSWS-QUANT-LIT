// SSE 流读取看门狗：reader.read() 空闲超时保护，防止服务端停顿导致 UI 无限等待
// 暴露到全局 window.VibeSSE（IIFE 风格，对齐 VibeUtils 约定）；Node 下走 module.exports。
(function (global) {
  'use strict';

  function readWithWatchdog(reader, idleMs) {
    let timer = null;
    function next() {
      clearTimeout(timer);
      return new Promise((resolve, reject) => {
        const to = setTimeout(() => {
          const err = new Error('SSE idle timeout: ' + idleMs + 'ms 内无数据');
          err.name = 'IdleTimeoutError';
          reader.cancel(err).catch(() => {});
          reject(err);
        }, idleMs);
        reader.read().then(
          result => { clearTimeout(to); resolve(result); },
          e => { clearTimeout(to); reject(e); }
        );
      });
    }
    return {
      next: next,
      cancel: () => { clearTimeout(timer); return reader.cancel(); },
    };
  }

  const VibeSSE = { readWithWatchdog: readWithWatchdog };
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = VibeSSE;
  } else {
    global.VibeSSE = VibeSSE;
  }
})(typeof window !== 'undefined' ? window : globalThis);
