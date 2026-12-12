(function() {
  'use strict';

  function ChartEnhance(canvas, data) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.data = data || [];
    this.view = { xMin: 0, xMax: this.data.length, yMin: null, yMax: null };
    this.isPanning = false;
    this.panStart = { x: 0, xMin: 0, xMax: 0 };
    this.mousePos = { x: 0, y: 0, inside: false };

    this._computeBounds();
    this._bind();
  }

  ChartEnhance.prototype._computeBounds = function() {
    if (!this.data.length) return;
    var values = this.data.map(function(d) { return d.value; });
    this._yMin = Math.min.apply(null, values);
    this._yMax = Math.max.apply(null, values);
    if (this.view.yMin === null) this.view.yMin = this._yMin;
    if (this.view.yMax === null) this.view.yMax = this._yMax;
  };

  ChartEnhance.prototype._bind = function() {
    var self = this;

    this.canvas.addEventListener('wheel', function(e) {
      e.preventDefault();
      var delta = e.deltaY > 0 ? 1.1 : 0.9;
      var range = self.view.yMax - self.view.yMin;
      var center = (self.view.yMax + self.view.yMin) / 2;
      var newRange = range * delta;
      self.view.yMin = center - newRange / 2;
      self.view.yMax = center + newRange / 2;
      self._ensureBounds();
      if (self.onRedraw) self.onRedraw(self.view);
    });

    this.canvas.addEventListener('mousedown', function(e) {
      self.isPanning = true;
      self.panStart = { x: e.offsetX, xMin: self.view.xMin, xMax: self.view.xMax };
      self.canvas.style.cursor = 'grabbing';
    });

    window.addEventListener('mouseup', function() {
      if (self.isPanning) {
        self.isPanning = false;
        self.canvas.style.cursor = 'crosshair';
      }
    });

    this.canvas.addEventListener('mousemove', function(e) {
      self.mousePos = { x: e.offsetX, y: e.offsetY, inside: true };

      if (self.isPanning) {
        var dx = e.offsetX - self.panStart.x;
        var scale = (self.panStart.xMax - self.panStart.xMin) / self.canvas.width;
        var dataDx = -dx * scale;
        self.view.xMin = self.panStart.xMin + dataDx;
        self.view.xMax = self.panStart.xMax + dataDx;
        self._clampX();
        if (self.onRedraw) self.onRedraw(self.view);
      } else if (self.onCrosshair) {
        self.onCrosshair(self.mousePos);
      }
    });

    this.canvas.addEventListener('mouseleave', function() {
      self.mousePos.inside = false;
      if (self.onCrosshair) self.onCrosshair(self.mousePos);
    });

    this.canvas.addEventListener('dblclick', function() {
      self.reset();
    });

    this.canvas.style.cursor = 'crosshair';
  };

  ChartEnhance.prototype._ensureBounds = function() {
    if (this.view.yMin < this._yMin * 0.5) this.view.yMin = this._yMin * 0.5;
    if (this.view.yMax > this._yMax * 1.5) this.view.yMax = this._yMax * 1.5;
    if (this.view.yMin >= this.view.yMax) {
      var mid = (this.view.yMin + this.view.yMax) / 2;
      this.view.yMin = mid - 1;
      this.view.yMax = mid + 1;
    }
  };

  ChartEnhance.prototype._clampX = function() {
    var max = this.data.length;
    if (this.view.xMin < 0) {
      this.view.xMax -= this.view.xMin;
      this.view.xMin = 0;
    }
    if (this.view.xMax > max) {
      this.view.xMin -= (this.view.xMax - max);
      this.view.xMax = max;
    }
  };

  ChartEnhance.prototype.reset = function() {
    this.view = { xMin: 0, xMax: this.data.length, yMin: this._yMin, yMax: this._yMax };
    if (this.onRedraw) this.onRedraw(this.view);
  };

  ChartEnhance.prototype.drawCrosshair = function(ctx) {
    if (!this.mousePos.inside) return;

    var x = this.mousePos.x;
    var y = this.mousePos.y;
    var w = this.canvas.width;
    var h = this.canvas.height;

    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,0.3)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);

    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
    ctx.restore();

    var idx = Math.floor((x / w) * (this.view.xMax - this.view.xMin)) +
      this.view.xMin;
    idx = Math.max(0, Math.min(idx, this.data.length - 1));
    var point = this.data[idx];
    if (!point) return;

    var label = (point.label || '') + ': ' + Number(point.value).toFixed(2);
    ctx.save();
    ctx.font = '12px sans-serif';
    var textW = ctx.measureText(label).width + 12;
    var bx = x + 10;
    if (bx + textW > w) bx = x - textW - 10;
    var by = y - 30;
    if (by < 0) by = y + 10;

    ctx.fillStyle = 'rgba(0,0,0,0.8)';
    ctx.fillRect(bx, by, textW, 22);
    ctx.fillStyle = '#fff';
    ctx.fillText(label, bx + 6, by + 15);
    ctx.restore();
  };

  window.ChartEnhance = ChartEnhance;
})();
