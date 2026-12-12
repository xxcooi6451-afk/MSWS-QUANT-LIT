// 首屏前应用主题，避免 FOUC（须在 common.css 之后尽早加载；禁止依赖内联脚本）
(function () {
  var KEY = 'vibe-theme';
  var theme = 'dark';
  try {
    theme = localStorage.getItem(KEY) === 'light' ? 'light' : 'dark';
  } catch (e) { /* ignore */ }
  var root = document.documentElement;
  if (theme === 'dark') root.classList.add('dark');
  else root.classList.remove('dark');
  root.dataset.theme = theme;
})();
