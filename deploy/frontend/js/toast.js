(function() {
  'use strict';

  var container = null;

  function ensureContainer() {
    if (container) return container;
    container = document.createElement('div');
    container.id = 'toast-container';
    container.style.cssText = 'position:fixed;top:16px;right:16px;z-index:9999;' +
      'display:flex;flex-direction:column;gap:8px;pointer-events:none;';
    document.body.appendChild(container);
    return container;
  }

  function showToast(message, type, duration) {
    var el = ensureContainer();
    var toast = document.createElement('div');
    toast.className = 'toast toast-' + (type || 'info');
    toast.textContent = message;
    toast.style.pointerEvents = 'auto';
    el.appendChild(toast);

    requestAnimationFrame(function() {
      toast.classList.add('toast-visible');
    });

    var autoRemove = duration !== 0;
    var timeout = duration || (type === 'error' ? 0 : 3000);

    if (autoRemove && timeout > 0) {
      setTimeout(function() { removeToast(toast); }, timeout);
    }

    toast.addEventListener('click', function() {
      removeToast(toast);
    });

    return toast;
  }

  function removeToast(toast) {
    if (!toast || !toast.parentNode) return;
    toast.classList.remove('toast-visible');
    toast.classList.add('toast-leaving');
    setTimeout(function() {
      if (toast.parentNode) toast.parentNode.removeChild(toast);
    }, 300);
  }

  window.VibeToast = {
    success: function(msg, dur) { showToast(msg, 'success', dur); },
    error: function(msg) { showToast(msg, 'error', 0); },
    info: function(msg, dur) { showToast(msg, 'info', dur); },
    warning: function(msg, dur) { showToast(msg, 'warning', dur); },
    loading: function(msg) {
      var t = showToast(msg, 'loading', 0);
      return { remove: function() { removeToast(t); } };
    },
  };
})();
