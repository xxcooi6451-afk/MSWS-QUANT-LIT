(function() {
  'use strict';

  var $ = function(sel) { return document.querySelector(sel); };
  var esc = window.VibeUtils ? window.VibeUtils.esc : String;
  var setHTML = window.VibeUtils ? window.VibeUtils.setHTML : function(el, html) { el.textContent = html == null ? '' : String(html); };

  // Chart Canvas class for pure Canvas 2D rendering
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

    // X axis
    ctx.beginPath();
    ctx.moveTo(padding, padding);
    ctx.lineTo(this.width - padding, padding);
    ctx.stroke();

    // Y axis
    ctx.beginPath();
    ctx.moveTo(padding, padding);
    ctx.lineTo(padding, this.height - padding);
    ctx.stroke();

    // Grid lines (5 on each axis)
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

  ChartCanvas.prototype.drawBars = function(xVals, yVals, color, barWidthRatio) {
    if (xVals.length !== yVals.length || xVals.length === 0) return;
    var ctx = this.ctx;
    ctx.fillStyle = color || '#4f7cff';
    var xMin = this.xMin;
    var xMax = this.xMax;
    var barWidth = (xMax - xMin) / xVals.length * (barWidthRatio || 0.6);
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

  ChartCanvas.prototype.drawErrorBars = function(xVals, upper, lower, color) {
    var ctx = this.ctx;
    ctx.strokeStyle = color || '#666';
    ctx.lineWidth = 1;
    for (var i = 0; i < xVals.length; i++) {
      var x = this._mapX(xVals[i]);
      var yUpper = this._mapY(upper[i]);
      var yLower = this._mapY(lower[i]);
      ctx.beginPath();
      ctx.moveTo(x, yUpper);
      ctx.lineTo(x, yLower);
      ctx.stroke();
      // Caps
      var capW = 5;
      ctx.moveTo(x - capW, yUpper);
      ctx.lineTo(x + capW, yUpper);
      ctx.moveTo(x - capW, yLower);
      ctx.lineTo(x + capW, yLower);
      ctx.stroke();
    }
  };

  // ===== Tear Sheet Chart Functions =====

  function renderICTimesSeries(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.ic_values || !data.ic_values.length) return;
    var xVals = data.ic_values.map(function(_, i) { return i; });
    var yVals = data.ic_values;
    chart.setDataRange(xVals, yVals);
    chart.drawAxes(chart.xMin, chart.xMax, chart.yMin, chart.yMax);
    chart.drawLine(xVals, yVals, '#4f7cff', 1.5);
    if (data.rolling_ic && data.rolling_ic.length) {
      var rolling = data.rolling_ic.map(function(v, i) { return v === null ? null : v; });
      var valid = [];
      for (var i = 0; i < rolling.length; i++) {
        if (rolling[i] !== null) valid.push([i, rolling[i]]);
      }
      if (valid.length) {
        var rx = valid.map(function(v) { return v[0]; });
        var ry = valid.map(function(v) { return v[1]; });
        chart.setDataRange(xVals.concat(rx), yVals.concat(ry));
        chart.drawAxes(chart.xMin, chart.xMax, chart.yMin, chart.yMax);
        chart.drawLine(xVals, yVals, '#4f7cff', 1.5);
        chart.ctx.setLineDash([5, 5]);
        chart.drawLine(rx, ry, '#ff6b6b', 2);
        chart.ctx.setLineDash([]);
      }
    }
    chart.drawZeroLine();
    chart.drawText(chart.width / 2, 25, 'IC Time Series', 'bold 14px sans-serif', '#333', 'center');
    chart.drawText(50, chart.height - 20, 'IC', '11px sans-serif', '#4f7cff');
    if (data.rolling_ic) chart.drawText(120, chart.height - 20, 'Rolling IC (252d)', '11px sans-serif', '#ff6b6b');
  }

  function renderICDistribution(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.ic_values || !data.ic_values.length) return;
    var vals = data.ic_values;
    var bins = 20;
    var min = Math.min.apply(null, vals);
    var max = Math.max.apply(null, vals);
    var binWidth = (max - min) / bins;
    var hist = new Array(bins).fill(0);
    vals.forEach(function(v) {
      var idx = Math.min(Math.floor((v - min) / binWidth), bins - 1);
      hist[idx]++;
    });
    var maxCount = Math.max.apply(null, hist);
    chart.setDataRange([min, max], [0, maxCount * 1.2]);
    chart.drawAxes(min, max, 0, maxCount * 1.2);
    var barW = binWidth * (chart.width - 80) / (max - min) * 0.9;
    for (var i = 0; i < bins; i++) {
      if (hist[i] > 0) {
        var center = min + (i + 0.5) * binWidth;
        var x = chart._mapX(center) - barW / 2;
        var y = chart._mapY(hist[i]);
        var h = chart.height - 40 - chart._mapY(hist[i]);
        chart.ctx.fillStyle = center >= 0 ? '#4f7cff' : '#ff6b6b';
        chart.ctx.fillRect(x, y, barW, h);
      }
    }
    chart.ctx.strokeStyle = '#999';
    ctx.lineWidth = 1;
    chart.ctx.beginPath();
    chart.ctx.moveTo(chart._mapX(0), 40);
    chart.ctx.lineTo(chart._mapX(0), chart.height - 40);
    chart.ctx.stroke();
    chart.drawText(chart.width / 2, 25, 'IC Distribution', 'bold 14px sans-serif', '#333', 'center');
  }

  function renderICvsPeriod(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.periods || !data.periods.length) return;
    var xVals = data.periods;
    var yVals = data.ic_means;
    var err = data.ic_stds || new Array(xVals.length).fill(0);
    chart.setDataRange(xVals, yVals.map(function(m, i) { return m + err[i]; }));
    chart.drawAxes(chart.xMin, chart.xMax, chart.yMin, chart.yMax);
    // Error band
    chart.ctx.fillStyle = 'rgba(79, 124, 255, 0.2)';
    chart.ctx.beginPath();
    for (var i = 0; i < xVals.length; i++) {
      var px = chart._mapX(xVals[i]);
      var py = chart._mapY(yVals[i] + err[i]);
      if (i === 0) chart.ctx.moveTo(px, py);
      else chart.ctx.lineTo(px, py);
    }
    for (var i = xVals.length - 1; i >= 0; i--) {
      var px = chart._mapX(xVals[i]);
      var py = chart._mapY(yVals[i] - err[i]);
      chart.ctx.lineTo(px, py);
    }
    chart.ctx.closePath();
    chart.ctx.fill();
    // Mean line
    chart.drawLine(xVals, yVals, '#4f7cff', 2);
    // Half-life marker
    if (data.half_life) {
      var idx = xVals.indexOf(data.half_life);
      if (idx >= 0) {
        chart.ctx.strokeStyle = '#ff6b6b';
        chart.ctx.lineWidth = 2;
        chart.ctx.setLineDash([5, 5]);
        chart.ctx.beginPath();
        chart.ctx.moveTo(chart._mapX(data.half_life), 40);
        chart.ctx.lineTo(chart._mapX(data.half_life), chart.height - 40);
        chart.ctx.stroke();
        chart.ctx.setLineDash([]);
        chart.drawText(chart._mapX(data.half_life) + 5, 60, 'Half-life: ' + data.half_life + 'd', '11px sans-serif', '#ff6b6b');
      }
    }
    chart.drawText(chart.width / 2, 25, 'IC vs Holding Period', 'bold 14px sans-serif', '#333', 'center');
  }

  function renderQuantileReturns(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    var quantiles = data.quantiles || [];
    if (!quantiles.length) return;
    var means = quantiles.map(function(q) { return q.mean_return || 0; });
    var stds = quantiles.map(function(q) { return q.std_return || 0; });
    var xMin = -0.5, xMax = quantiles.length - 0.5;
    var yMin = Math.min.apply(null, means.map(function(m, i) { return m - stds[i]; }));
    var yMax = Math.max.apply(null, means.map(function(m, i) { return m + stds[i]; }));
    chart.setDataRange([xMin, xMax], [yMin, yMax]);
    chart.drawAxes(xMin, xMax, yMin, yMax);
    var barWidth = 0.6;
    for (var i = 0; i < quantiles.length; i++) {
      var x = chart._mapX(i);
      var y = chart._mapY(means[i]);
      var h = chart._mapY(0) - y;
      if (means[i] < 0) {
        y = chart._mapY(means[i]);
        h = chart._mapY(0) - y;
      }
      var bx = x - barWidth * (chart.width - 80) / (xMax - xMin) / 2;
      chart.ctx.fillStyle = means[i] >= 0 ? '#4f7cff' : '#ff6b6b';
      chart.ctx.fillRect(bx, y, barWidth * (chart.width - 80) / (xMax - xMin), Math.abs(h));
      if (stds[i] > 0) {
        var upper = chart._mapY(means[i] + stds[i]);
        var lower = chart._mapY(means[i] - stds[i]);
        chart.drawErrorBars([i], [means[i] + stds[i]], [means[i] - stds[i]], '#666');
      }
      chart.drawText(x, chart.height - 20, 'Q' + (i + 1), '11px sans-serif', '#333', 'center');
    }
    chart.drawZeroLine();
    chart.drawText(chart.width / 2, 25, 'Quantile Returns', 'bold 14px sans-serif', '#333', 'center');
  }

  function renderQuantileCumulative(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.cumulative || !data.dates) return;
    var dates = data.dates;
    var xVals = dates.map(function(_, i) { return i; });
    var colors = ['#4f7cff', '#ff6b6b', '#4ecdc4', '#ffe66d', '#95e1d3', '#f38181', '#aa96da', '#fcbad3'];
    var allVals = [];
    for (var q = 0; q < 8; q++) {
      if (data.cumulative['Q' + (q + 1)]) {
        allVals = allVals.concat(data.cumulative['Q' + (q + 1)]);
      }
    }
    if (!allVals.length) return;
    chart.setDataRange(xVals, allVals);
    chart.drawAxes(chart.xMin, chart.xMax, chart.yMin, chart.yMax);
    for (var q = 0; q < 8; q++) {
      var key = 'Q' + (q + 1);
      var vals = data.cumulative[key];
      if (!vals || vals.length !== xVals.length) continue;
      chart.drawLine(xVals, vals, colors[q], 2);
    }
    chart.drawZeroLine();
    for (var q = 0; q < 8; q++) {
      chart.drawText(50 + q * 100, chart.height - 20, 'Q' + (q + 1), '11px sans-serif', colors[q]);
    }
    chart.drawText(chart.width / 2, 25, 'Cumulative Returns by Quantile', 'bold 14px sans-serif', '#333', 'center');
  }

  function renderQuantileTurnover(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.turnover || !data.turnover.quantile_turnover) return;
    var qTurnover = data.turnover.quantile_turnover;
    var quantiles = Object.keys(qTurnover).sort(function(a, b) { return a - b; });
    var values = quantiles.map(function(q) { return qTurnover[q]; });
    var xMin = -0.5, xMax = quantiles.length - 0.5;
    var yMin = 0, yMax = Math.max.apply(null, values) * 1.2;
    chart.setDataRange([xMin, xMax], [yMin, yMax]);
    chart.drawAxes(xMin, xMax, yMin, yMax);
    var barWidth = 0.6;
    for (var i = 0; i < quantiles.length; i++) {
      var x = chart._mapX(i);
      var y = chart._mapY(values[i]);
      var h = chart._mapY(0) - y;
      var bx = x - barWidth * (chart.width - 80) / (xMax - xMin) / 2;
      chart.ctx.fillStyle = '#4ecdc4';
      chart.ctx.fillRect(bx, y, barWidth * (chart.width - 80) / (xMax - xMin), h);
      chart.drawText(x, chart.height - 20, 'Q' + (Number(quantiles[i]) + 1), '11px sans-serif', '#333', 'center');
    }
    var meanT = data.turnover.mean_turnover || 0;
    chart.ctx.strokeStyle = '#ff6b6b';
    chart.ctx.lineWidth = 2;
    chart.ctx.setLineDash([5, 5]);
    chart.ctx.beginPath();
    chart.ctx.moveTo(chart._mapX(xMin), chart._mapY(meanT));
    chart.ctx.lineTo(chart._mapX(xMax), chart._mapY(meanT));
    chart.ctx.stroke();
    chart.ctx.setLineDash([]);
    chart.drawText(chart.width - 50, chart._mapY(meanT) - 10, 'Mean: ' + (meanT * 100).toFixed(1) + '%', '10px sans-serif', '#ff6b6b', 'right');
    chart.drawText(chart.width / 2, 25, 'Quantile Turnover', 'bold 14px sans-serif', '#333', 'center');
  }

  function renderTopBottomSpread(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.spread_returns || !data.spread_returns.length) return;
    var xVals = data.spread_returns.map(function(_, i) { return i; });
    var yVals = data.spread_returns;
    var cumSpread = [];
    var sum = 0;
    for (var i = 0; i < yVals.length; i++) {
      sum += yVals[i];
      cumSpread.push(sum);
    }
    chart.setDataRange(xVals, cumSpread);
    chart.drawAxes(chart.xMin, chart.xMax, chart.yMin, chart.yMax);
    chart.drawLine(xVals, cumSpread, '#4f7cff', 2);
    chart.drawZeroLine();
    chart.drawText(chart.width / 2, 25, 'Top-Bottom Spread', 'bold 14px sans-serif', '#333', 'center');
  }

  function renderAutocorrelation(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.lags || !data.lags.length) return;
    var lags = data.lags;
    var acorr = data.autocorrelations;
    var rankAcorr = data.rank_autocorrelations || [];
    var xMin = Math.min.apply(null, lags) - 0.5;
    var xMax = Math.max.apply(null, lags) + 0.5;
    var allVals = acorr.concat(rankAcorr);
    var yMin = Math.min.apply(null, allVals) - 0.1;
    var yMax = Math.max.apply(null, allVals) + 0.1;
    chart.setDataRange([xMin, xMax], [yMin, yMax]);
    chart.drawAxes(xMin, xMax, yMin, yMax);
    // Pearson bars
    var barWidth = 0.35;
    for (var i = 0; i < lags.length; i++) {
      var x = chart._mapX(lags[i]);
      var y = chart._mapY(acorr[i]);
      var h = acorr[i] >= 0 ? chart._mapY(0) - y : chart._mapY(acorr[i]) - chart._mapY(0);
      var bx = x - barWidth * (chart.width - 80) / (xMax - xMin) / 2;
      chart.ctx.fillStyle = acorr[i] >= 0 ? '#4f7cff' : '#ff6b6b';
      chart.ctx.fillRect(bx, Math.min(y, chart._mapY(0)), barWidth * (chart.width - 80) / (xMax - xMin), Math.abs(h));
    }
    // Rank ACF line
    if (rankAcorr.length) {
      chart.drawLine(lags, rankAcorr, '#4ecdc4', 2);
    }
    chart.drawZeroLine();
    if (data.half_life) {
      chart.ctx.strokeStyle = '#ff6b6b';
      chart.ctx.lineWidth = 2;
      chart.ctx.setLineDash([5, 5]);
      chart.ctx.beginPath();
      chart.ctx.moveTo(chart._mapX(data.half_life), 40);
      chart.ctx.lineTo(chart._mapX(data.half_life), chart.height - 40);
      chart.ctx.stroke();
      chart.ctx.setLineDash([]);
      chart.drawText(chart._mapX(data.half_life) + 5, 60, 'Half-life: ' + data.half_life, '11px sans-serif', '#ff6b6b');
    }
    chart.drawText(50, chart.height - 20, 'Pearson ACF', '11px sans-serif', '#4f7cff');
    if (rankAcorr.length) chart.drawText(180, chart.height - 20, 'Rank ACF', '11px sans-serif', '#4ecdc4');
    chart.drawText(chart.width / 2, 25, 'Factor Autocorrelation', 'bold 14px sans-serif', '#333', 'center');
  }

  function renderRollingIC(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.rolling_ic) return;
    var valid = data.rolling_ic.map(function(v, i) { return v === null ? null : [i, v]; }).filter(function(v) { return v !== null; });
    if (!valid.length) return;
    var xVals = valid.map(function(v) { return v[0]; });
    var yVals = valid.map(function(v) { return v[1]; });
    chart.setDataRange(xVals, yVals);
    chart.drawAxes(chart.xMin, chart.xMax, chart.yMin, chart.yMax);
    chart.drawLine(xVals, yVals, '#4f7cff', 1.5);
    chart.drawZeroLine();
    chart.drawText(chart.width / 2, 25, 'Rolling IC (252-day)', 'bold 14px sans-serif', '#333', 'center');
  }

  function renderSharpeByQuantile(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.quantiles) return;
    var quantiles = Object.keys(data.quantiles).sort(function(a, b) { return a - b; });
    var sharpes = quantiles.map(function(q) { return data.quantiles[q].sharpe || 0; });
    var xMin = -0.5, xMax = quantiles.length - 0.5;
    var yMin = Math.min.apply(null, sharpes) * 1.2;
    var yMax = Math.max.apply(null, sharpes) * 1.2;
    chart.setDataRange([xMin, xMax], [yMin, yMax]);
    chart.drawAxes(xMin, xMax, yMin, yMax);
    var barWidth = 0.6;
    for (var i = 0; i < quantiles.length; i++) {
      var x = chart._mapX(i);
      var y = chart._mapY(sharpes[i]);
      var h = sharpes[i] >= 0 ? chart._mapY(0) - y : chart._mapY(sharpes[i]) - chart._mapY(0);
      var bx = x - barWidth * (chart.width - 80) / (xMax - xMin) / 2;
      chart.ctx.fillStyle = sharpes[i] >= 0 ? '#4f7cff' : '#ff6b6b';
      chart.ctx.fillRect(bx, Math.min(y, chart._mapY(0)), barWidth * (chart.width - 80) / (xMax - xMin), Math.abs(h));
      chart.drawText(x, chart.height - 20, 'Q' + (i + 1), '11px sans-serif', '#333', 'center');
    }
    chart.drawZeroLine();
    chart.drawText(chart.width / 2, 25, 'Sharpe Ratio by Quantile', 'bold 14px sans-serif', '#333', 'center');
  }

  function renderCostAdjusted(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.quantiles) return;
    var quantiles = Object.keys(data.quantiles).sort(function(a, b) { return a - b; });
    var gross = quantiles.map(function(q) { return data.quantiles[q].mean_return || 0; });
    var net = quantiles.map(function(q) { return data.quantiles[q].net_return || data.quantiles[q].mean_return || 0; });
    var xMin = -0.5, xMax = quantiles.length - 0.5;
    var allVals = gross.concat(net);
    var yMin = Math.min.apply(null, allVals) * 1.2;
    var yMax = Math.max.apply(null, allVals) * 1.2;
    chart.setDataRange([xMin, xMax], [yMin, yMax]);
    chart.drawAxes(xMin, xMax, yMin, yMax);
    var barWidth = 0.3;
    for (var i = 0; i < quantiles.length; i++) {
      var x = chart._mapX(i);
      var gy = chart._mapY(gross[i]);
      var gh = gross[i] >= 0 ? chart._mapY(0) - gy : chart._mapY(gross[i]) - chart._mapY(0);
      var bx = x - 0.35 * (chart.width - 80) / (xMax - xMin);
      chart.ctx.fillStyle = '#4f7cff';
      chart.ctx.fillRect(bx, Math.min(gy, chart._mapY(0)), barWidth * (chart.width - 80) / (xMax - xMin), Math.abs(gh));
      var ny = chart._mapY(net[i]);
      var nh = net[i] >= 0 ? chart._mapY(0) - ny : chart._mapY(net[i]) - chart._mapY(0);
      var bx2 = x + 0.05 * (chart.width - 80) / (xMax - xMin);
      chart.ctx.fillStyle = '#4ecdc4';
      chart.ctx.fillRect(bx2, Math.min(ny, chart._mapY(0)), barWidth * (chart.width - 80) / (xMax - xMin), Math.abs(nh));
      chart.drawText(x, chart.height - 20, 'Q' + (i + 1), '11px sans-serif', '#333', 'center');
    }
    chart.drawZeroLine();
    chart.drawText(50, chart.height - 20, 'Gross', '11px sans-serif', '#4f7cff');
    chart.drawText(120, chart.height - 20, 'Net', '11px sans-serif', '#4ecdc4');
    chart.drawText(chart.width / 2, 25, 'Cost-Adjusted Returns', 'bold 14px sans-serif', '#333', 'center');
  }

  function renderCorrelationHeatmap(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    if (!data.matrix || !data.matrix.length) return;
    var n = data.matrix.length;
    var names = data.names || [];
    var cellSize = Math.min((chart.width - 100) / n, (chart.height - 100) / n);
    for (var i = 0; i < n; i++) {
      for (var j = 0; j < n; j++) {
        var val = data.matrix[i][j];
        var intensity = Math.abs(val);
        var r, g, b;
        if (val >= 0) {
          r = 255 - Math.floor(155 * intensity);
          g = 255 - Math.floor(155 * intensity);
          b = 255;
        } else {
          r = 255;
          g = 255 - Math.floor(155 * intensity);
          b = 255 - Math.floor(155 * intensity);
        }
        var color = 'rgb(' + r + ',' + g + ',' + b + ')';
        var x = 50 + j * cellSize;
        var y = 50 + i * cellSize;
        chart.ctx.fillStyle = color;
        chart.ctx.fillRect(x, y, cellSize, cellSize);
        chart.drawText(x + cellSize / 2, y + cellSize / 2 + 4, val.toFixed(2), '10px sans-serif', '#333', 'center');
      }
    }
    for (var i = 0; i < names.length; i++) {
      chart.drawText(45, 50 + i * cellSize + cellSize / 2 + 4, names[i], '10px sans-serif', '#333', 'right');
      chart.drawText(50 + i * cellSize + cellSize / 2, 45, names[i], '10px sans-serif', '#333', 'center');
    }
    chart.drawText(chart.width / 2, 25, 'Factor Correlation Heatmap', 'bold 14px sans-serif', '#333', 'center');
  }

  function renderSummaryTable(canvas, data) {
    var chart = new ChartCanvas(canvas);
    chart.clear();
    var summary = data.summary || {};
    var rows = [
      ['Factor Name', summary.factor_name || ''],
      ['Best Holding Period', (summary.best_holding_period || 1) + ' days'],
      ['Best ICIR', (summary.best_icir || 0).toFixed(4)],
      ['Best Annualized IR', (summary.best_annualized_ir || 0).toFixed(4)],
      ['Half-Life', (summary.half_life_days || 'N/A') + ' days'],
      ['Any Significant', summary.any_significant ? 'Yes' : 'No'],
      ['Periods Analyzed', summary.periods_analyzed || 0],
      ['Total Observations', summary.total_observations || 0],
    ];
    var startX = 50, startY = 50;
    var colWidth = 250, rowHeight = 30;
    chart.ctx.font = '12px sans-serif';
    for (var i = 0; i < rows.length; i++) {
      var y = startY + i * rowHeight;
      chart.ctx.fillStyle = i % 2 === 0 ? '#f5f5f5' : '#fff';
      chart.ctx.fillRect(startX, y - 20, colWidth * 2, rowHeight);
      chart.ctx.fillStyle = '#333';
      chart.ctx.textAlign = 'left';
      chart.ctx.fillText(rows[i][0], startX + 10, y);
      chart.ctx.fillText(rows[i][1], startX + colWidth + 10, y);
    }
    chart.drawText(chart.width / 2, 25, 'Summary Statistics', 'bold 14px sans-serif', '#333', 'center');
  }

  // ===== Tear Sheet Manager =====
  window.TearSheet = {
    charts: {},
    currentFactor: null,

    init: function() {
      // Register chart renderers
      this.charts = {
        'ic_time_series': renderICTimesSeries,
        'ic_distribution': renderICDistribution,
        'ic_vs_period': renderICvsPeriod,
        'quantile_returns': renderQuantileReturns,
        'quantile_cumulative': renderQuantileCumulative,
        'quantile_turnover': renderQuantileTurnover,
        'top_bottom_spread': renderTopBottomSpread,
        'autocorrelation': renderAutocorrelation,
        'rolling_ic': renderRollingIC,
        'sharpe_by_quantile': renderSharpeByQuantile,
        'cost_adjusted': renderCostAdjusted,
        'correlation_heatmap': renderCorrelationHeatmap,
        'summary_table': renderSummaryTable,
      };
    },

    loadFactor: function(factorName) {
      this.currentFactor = factorName;
      API.get('/api/factors/tear_sheet?name=' + encodeURIComponent(factorName))
        .then(function(data) {
          this.renderAll(data);
        }.bind(this))
        .catch(function(error) {
          console.error('[tear-sheet] failed:', error);
          if (window.VibeUtils && window.VibeUtils.toast) {
            window.VibeUtils.toast('加载 Tear Sheet 失败: ' + (error.message || error), 'error');
          }
        });
    },

    renderAll: function(data) {
      var self = this;
      Object.keys(this.charts).forEach(function(key) {
        var canvas = document.getElementById('chart-' + key);
        if (canvas && data.charts && data.charts[key]) {
          try {
            self.charts[key](canvas, data.charts[key]);
          } catch (e) {
            console.error('[tear-sheet] chart ' + key + ' failed:', e);
          }
        }
      });
    },

    resizeAll: function() {
      // Re-render on resize
      if (this.currentFactor) this.loadFactor(this.currentFactor);
    }
  };

  document.addEventListener('DOMContentLoaded', function() {
    window.TearSheet.init();
    // Auto-resize on window resize
    var resizeTimer;
    window.addEventListener('resize', function() {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function() {
        if (window.TearSheet.currentFactor) {
          window.TearSheet.loadFactor(window.TearSheet.currentFactor);
        }
      }, 200);
    });
  });
})();
