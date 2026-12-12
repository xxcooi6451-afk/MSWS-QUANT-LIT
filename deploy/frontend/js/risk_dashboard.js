// @ts-check
// Risk Dashboard: VaR, CVaR, Monte Carlo, Stress Testing visualization
// Pure Canvas 2D rendering, zero external dependencies

(function() {
  'use strict';

  var $ = function(sel) { return document.querySelector(sel); };
  var $$ = function(sel) { return document.querySelectorAll(sel); };
  var esc = window.VibeUtils ? window.VibeUtils.esc : String;
  var setHTML = window.VibeUtils ? window.VibeUtils.setHTML : function(el, html) { el.textContent = html == null ? '' : String(html); };

  var ChartCanvas = function(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.width = canvas.width;
    this.height = canvas.height;
  };

  ChartCanvas.prototype.clear = function() {
    this.ctx.clearRect(0, 0, this.width, this.height);
  };

  ChartCanvas.prototype.drawAxes = function(xMin, xMax, yMin, yMax, padding) {
    padding = padding || 40;
    var ctx = this.ctx;
    var w = this.width - 2 * padding;
    var h = this.height - 2 * padding;

    ctx.strokeStyle = '#e0e0e0';
    ctx.lineWidth = 1;

    ctx.beginPath();
    ctx.moveTo(padding, padding);
    ctx.lineTo(this.width - padding, padding);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(padding, padding);
    ctx.lineTo(padding, this.height - padding);
    ctx.stroke();

    for (var i = 1; i <= 5; i++) {
      var y = padding + (i / 5) * h;
      ctx.beginPath();
      ctx.moveTo(padding, y);
      ctx.lineTo(this.width - padding, y);
      ctx.stroke();

      var x = padding + (i / 5) * w;
      ctx.beginPath();
      ctx.moveTo(x, padding);
      ctx.lineTo(x, this.height - padding);
      ctx.stroke();
    }
  };

  ChartCanvas.prototype._mapX = function(v) {
    var w = this.width - 80;
    return 40 + ((v - this.xMin) / (this.xMax - this.xMin)) * w;
  };

  ChartCanvas.prototype._mapY = function(v) {
    var h = this.height - 80;
    return 40 + h - ((v - this.yMin) / (this.yMax - this.yMin)) * h;
  };

  ChartCanvas.prototype.setDataRange = function(xVals, yVals) {
    this.xMin = Math.min.apply(null, xVals);
    this.xMax = Math.max.apply(null, xVals);
    this.yMin = Math.min.apply(null, yVals);
    this.yMax = Math.max.apply(null, yVals);
  };

  ChartCanvas.prototype.drawLine = function(xVals, yVals, color, lineWidth) {
    if (xVals.length !== yVals.length || xVals.length < 2) return;
    var ctx = this.ctx;
    ctx.strokeStyle = color || '#4f7cff';
    ctx.lineWidth = lineWidth || 2;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (var i = 0; i < xVals.length; i++) {
      var px = this._mapX(xVals[i]);
      var py = this._mapY(yVals[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
  };

  ChartCanvas.prototype.drawBars = function(xVals, yVals, color) {
    if (xVals.length !== yVals.length || xVals.length === 0) return;
    var ctx = this.ctx;
    ctx.fillStyle = color || '#4f7cff';
    var xMin = this.xMin;
    var xMax = this.xMax;
    var barWidth = (xMax - xMin) / xVals.length * 0.6;
    for (var i = 0; i < xVals.length; i++) {
      var x = this._mapX(xVals[i]) - barWidth / 2;
      var y = this._mapY(Math.max(0, yVals[i]));
      var h = this._mapY(0) - y;
      if (yVals[i] < 0) {
        y = this._mapY(0);
        h = this._mapY(yVals[i]) - this._mapY(0);
      }
      ctx.fillRect(x, y, barWidth, h);
    }
  };

  ChartCanvas.prototype.drawText = function(x, y, text, font, color, align) {
    this.ctx.font = font || '12px sans-serif';
    this.ctx.fillStyle = color || '#333';
    this.ctx.textAlign = align || 'left';
    this.ctx.fillText(text, x, y);
  };

  ChartCanvas.prototype.drawZeroLine = function() {
    var ctx = this.ctx;
    ctx.strokeStyle = '#999';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(this._mapX(this.xMin), this._mapY(0));
    ctx.lineTo(this._mapX(this.xMax), this._mapY(0));
    ctx.stroke();
  };

  ChartCanvas.prototype.drawArea = function(xVals, yVals, color) {
    var ctx = this.ctx;
    ctx.fillStyle = color || 'rgba(79, 124, 255, 0.2)';
    ctx.beginPath();
    ctx.moveTo(this._mapX(xVals[0]), this._mapY(0));
    for (var i = 0; i < xVals.length; i++) {
      ctx.lineTo(this._mapX(xVals[i]), this._mapY(yVals[i]));
    }
    ctx.lineTo(this._mapX(xVals[xVals.length-1]), this._mapY(0));
    ctx.closePath();
    ctx.fill();
  };

  ChartCanvas.prototype.drawHistogram = function(bins, counts, color) {
    var ctx = this.ctx;
    ctx.fillStyle = color || '#4f7cff';
    var binWidth = (bins[1] - bins[0]) * (this.width - 80) / (this.xMax - this.xMin) * 0.9;
    for (var i = 0; i < counts.length; i++) {
      if (counts[i] > 0) {
        var center = (bins[i] + bins[i+1]) / 2;
        var x = this._mapX(center) - binWidth / 2;
        var y = this._mapY(counts[i]);
        var h = this.height - 40 - this._mapY(counts[i]);
        ctx.fillRect(x, y, binWidth, h);
      }
    }
  };

  function renderVaRHistory(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.dates || !data.var_values || !data.dates.length) return;
    var xVals = data.dates.map(function(_, i) { return i; });
    var varVals = data.var_values;
    var cvarVals = data.cvar_values || [];
    chart.setDataRange(xVals, varVals.concat(cvarVals));
    chart.drawAxes(chart.xMin, chart.xMax, chart.yMin, chart.yMax);
    chart.drawArea(xVals, varVals, 'rgba(79, 124, 255, 0.2)');
    chart.drawLine(xVals, varVals, '#4f7cff', 2);
    if (cvarVals.length) {
      chart.drawLine(xVals, cvarVals, '#ff6b6b', 2);
    }
    chart.drawZeroLine();
    chart.drawText(chart.width / 2, 25, 'Historical VaR / CVaR (95%)', 'bold 14px sans-serif', '#333', 'center');
    chart.drawText(50, chart.height - 20, 'VaR', '11px sans-serif', '#4f7cff');
    if (cvarVals.length) chart.drawText(120, chart.height - 20, 'CVaR', '11px sans-serif', '#ff6b6b');
  }

  function renderMCDistribution(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.returns || !data.returns.length) return;
    var returns = data.returns;
    var bins = 30;
    var min = Math.min.apply(null, returns);
    var max = Math.max.apply(null, returns);
    var binWidth = (max - min) / bins;
    var hist = new Array(bins).fill(0);
    returns.forEach(function(v) {
      var idx = Math.min(Math.floor((v - min) / binWidth), bins - 1);
      hist[idx]++;
    });
    var maxCount = Math.max.apply(null, hist);
    chart.setDataRange([min, max], [0, maxCount * 1.2]);
    chart.drawAxes(min, max, 0, maxCount * 1.2);
    chart.drawHistogram(
      Array.from({length: bins+1}, function(_, i) { return min + i * binWidth; }),
      hist,
      '#4f7cff'
    );
    if (data.var_95) {
      chart.ctx.strokeStyle = '#ff6b6b';
      chart.ctx.lineWidth = 2;
      chart.ctx.setLineDash([5, 5]);
      chart.ctx.beginPath();
      chart.ctx.moveTo(chart._mapX(data.var_95), 40);
      chart.ctx.lineTo(chart._mapX(data.var_95), chart.height - 40);
      chart.ctx.stroke();
      chart.ctx.setLineDash([]);
      chart.drawText(chart._mapX(data.var_95) + 5, 60, 'VaR 95%', '11px sans-serif', '#ff6b6b');
    }
    if (data.cvar_95) {
      chart.ctx.strokeStyle = '#ff6b6b';
      chart.ctx.lineWidth = 2;
      chart.ctx.beginPath();
      chart.ctx.moveTo(chart._mapX(data.cvar_95), 40);
      chart.ctx.lineTo(chart._mapX(data.cvar_95), chart.height - 40);
      chart.ctx.stroke();
      chart.drawText(chart._mapX(data.cvar_95) + 5, 80, 'CVaR 95%', '11px sans-serif', '#ff6b6b');
    }
    chart.drawZeroLine();
    chart.drawText(chart.width / 2, 25, 'Monte Carlo Return Distribution', 'bold 14px sans-serif', '#333', 'center');
  }

  function renderStressTest(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.scenarios || !data.scenarios.length) return;
    var scenarios = data.scenarios;
    var names = scenarios.map(function(s) { return s.name; });
    var shocks = scenarios.map(function(s) { return s.portfolio_shock * 100; });
    var varBreach = scenarios.map(function(s) { return s.var_breach; });
    var xVals = names.map(function(_, i) { return i; });
    chart.setDataRange(xVals, shocks);
    chart.drawAxes(chart.xMin, chart.xMax, chart.yMin, chart.yMax);
    var barWidth = 0.6;
    for (var i = 0; i < scenarios.length; i++) {
      var x = chart._mapX(i);
      var y = chart._mapY(shocks[i]);
      var h = chart._mapY(0) - y;
      if (shocks[i] < 0) {
        y = chart._mapY(shocks[i]);
        h = chart._mapY(0) - y;
      }
      var bx = x - barWidth * (chart.width - 80) / (chart.xMax - chart.xMin) / 2;
      chart.ctx.fillStyle = varBreach[i] ? '#ff6b6b' : (shocks[i] >= 0 ? '#4ecdc4' : '#4f7cff');
      chart.ctx.fillRect(bx, Math.min(y, chart._mapY(0)), barWidth * (chart.width - 80) / (chart.xMax - chart.xMin), Math.abs(h));
      chart.drawText(x, chart.height - 20, names[i], '11px sans-serif', '#333', 'center');
    }
    chart.drawZeroLine();
    chart.drawText(50, chart.height - 20, 'Breach', '11px sans-serif', '#ff6b6b');
    chart.drawText(120, chart.height - 20, 'No Breach', '11px sans-serif', '#4ecdc4');
    chart.drawText(chart.width / 2, 25, 'Stress Test Portfolio Shocks', 'bold 14px sans-serif', '#333', 'center');
  }

  function renderDrawdown(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.drawdowns || !data.drawdowns.length) return;
    var xVals = data.drawdowns.map(function(_, i) { return i; });
    var yVals = data.drawdowns.map(function(d) { return d * 100; });
    chart.setDataRange(xVals, yVals);
    chart.drawAxes(chart.xMin, chart.xMax, chart.yMin, chart.yMax);
    chart.drawArea(xVals, yVals, 'rgba(255, 107, 107, 0.2)');
    chart.drawLine(xVals, yVals, '#ff6b6b', 2);
    chart.drawZeroLine();
    chart.drawText(chart.width / 2, 25, 'Drawdown Curve (%)', 'bold 14px sans-serif', '#333', 'center');
  }

  window.RiskDashboard = {
    charts: {},
    currentPortfolio: null,

    init: function() {
      this.charts = {
        'var_history': renderVaRHistory,
        'mc_dist': renderMCDistribution,
        'stress': renderStressTest,
        'drawdown': renderDrawdown,
      };
    },

    loadPortfolio: function(portfolioName) {
      this.currentPortfolio = portfolioName;
      API.get('/api/risk/dashboard?portfolio=' + encodeURIComponent(portfolioName))
        .then(function(data) {
          this.updateRiskCards(data);
          this.renderAll(data);
        }.bind(this))
        .catch(function(error) {
          console.error('[risk-dashboard] failed:', error);
          if (window.VibeUtils && window.VibeUtils.toast) {
            window.VibeUtils.toast('加载风险仪表盘失败: ' + (error.message || error), 'error');
          }
        });
      // Bind stream buttons
      var startBtn = document.getElementById('rd-stream-start');
      var stopBtn = document.getElementById('rd-stream-stop');
      var statusEl = document.getElementById('rd-stream-status');
      if (startBtn) {
        startBtn.onclick = function() {
          this.startStream(portfolioName);
          startBtn.style.display = 'none';
          stopBtn.style.display = 'inline-block';
          if (statusEl) statusEl.textContent = '🟢 实时流运行中';
        }.bind(this);
        stopBtn.onclick = function() {
          this.stopStream();
          startBtn.style.display = 'inline-block';
          stopBtn.style.display = 'none';
          if (statusEl) statusEl.textContent = '🔴 实时流已停止';
        }.bind(this);
      }
    },

    updateRiskCards: function(data) {
      var setValue = function(id, value, isPct) {
        var el = document.getElementById(id);
        if (el) {
          el.textContent = (value !== null && value !== undefined)
            ? (isPct ? (value * 100).toFixed(2) + '%' : value.toFixed(4))
            : '-';
          if (isPct) {
            el.classList.remove('negative', 'positive');
            if (value < 0) el.classList.add('negative');
            else if (value > 0) el.classList.add('positive');
          }
        }
      };
      setValue('rd-var95', data.var_95, true);
      setValue('rd-cvar95', data.cvar_95, true);
      setValue('rd-maxdd', data.max_drawdown, true);
      setValue('rd-vol', data.volatility, false);
      var loading = document.getElementById('rd-loading');
      var content = document.getElementById('rd-content');
      if (loading) loading.style.display = 'none';
      if (content) content.classList.remove('hidden');
    },

    renderAll: function(data) {
      var self = this;
      Object.keys(this.charts).forEach(function(key) {
        var canvas = document.getElementById('chart-' + key);
        if (canvas && data.charts && data.charts[key]) {
          try {
            self.charts[key](canvas, data.charts[key]);
          } catch (e) {
            console.error('[risk-dashboard] chart ' + key + ' failed:', e);
          }
        }
      });
    },

    resizeAll: function() {
      if (this.currentPortfolio) this.loadPortfolio(this.currentPortfolio);
    },
    // --- Circuit Breaker Status ---
    _circuitBreakerPollTimer: null,

    startCircuitBreakerPoll: function() {
      var self = this;
      this._circuitBreakerPollTimer = setInterval(function() {
        self.fetchCircuitBreakerStatus();
      }, 5000);
      this.fetchCircuitBreakerStatus();
    },

    stopCircuitBreakerPoll: function() {
      if (this._circuitBreakerPollTimer) {
        clearInterval(this._circuitBreakerPollTimer);
        this._circuitBreakerPollTimer = null;
      }
    },

    fetchCircuitBreakerStatus: function() {
      var self = this;
      API.get('/api/risk/circuit-breakers')
        .then(function(data) {
          self.updateCircuitBreakerUI(data);
        })
        .catch(function(err) {
          console.warn('[risk-dashboard] circuit breaker fetch failed:', err);
        });
    },

    updateCircuitBreakerUI: function(data) {
      var esc = function(v) {
        return String(v === null || v === undefined ? '' : v).replace(/[&<>"']/g, function(c) {
          return {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c];
        });
      };
      var container = document.getElementById('circuit-breaker-status');
      if (!container) return;
      if (!data || !data.breakers) {
        setHTML(container, '<div class="cb-empty">暂无熔断器数据</div>');
        return;
      }

      var html = '<div class="cb-grid">';
      data.breakers.forEach(function(b) {
        var stateClass = b.state === 0 ? 'cb-closed' : (b.state === 1 ? 'cb-half-open' : 'cb-open');
        var stateText = b.state === 0 ? '关闭' : (b.state === 1 ? '半开' : '开启');
        var failureRate = ((b.failure_rate || 0) * 100).toFixed(1);

        html += '<div class="cb-card ' + stateClass + '">';
        html += '  <div class="cb-name">' + esc(b.name) + '</div>';
        html += '  <div class="cb-state ' + stateClass + '">' + stateText + '</div>';
        html += '  <div class="cb-metrics">';
        html += '    <span>调用: ' + esc(b.total_calls) + '</span>';
        html += '    <span>成功: ' + esc(b.successful_calls) + '</span>';
        html += '    <span>失败: ' + esc(b.failed_calls) + '</span>';
        html += '    <span>拒绝: ' + esc(b.rejected_calls) + '</span>';
        html += '    <span class="cb-failure-rate">失败率: ' + failureRate + '%</span>';
        html += '  </div>';
        html += '</div>';
      });
      html += '</div>';
      setHTML(container, html);
    },

    startStream: function(portfolioName) {
      this.startCircuitBreakerPoll();
    },

    stopStream: function() {
      this.stopCircuitBreakerPoll();
    }
  };

  document.addEventListener('DOMContentLoaded', function() {
    window.RiskDashboard.init();
    var resizeTimer;
    window.addEventListener('resize', function() {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function() {
        if (window.RiskDashboard.currentPortfolio) {
          window.RiskDashboard.loadPortfolio(window.RiskDashboard.currentPortfolio);
        }
      }, 200);
    });
  });
})();
