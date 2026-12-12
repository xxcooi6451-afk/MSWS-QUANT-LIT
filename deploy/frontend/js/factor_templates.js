(function() {
  "use strict";

  var $ = function(sel) { return document.querySelector(sel); };
  var esc = window.VibeUtils ? window.VibeUtils.esc : String;
  var setHTML = window.VibeUtils ? window.VibeUtils.setHTML : null;
  var toast = window.VibeUtils ? window.VibeUtils.toast : function(msg) { console.log(msg); };

  // 预定义因子模板
  var FACTOR_TEMPLATES = {
    "momentum": {
      name: "动量因子",
      category: "动量",
      description: "价格动量：当前价格相对 N 期前价格的变化",
      formula: "close / close[N] - 1",
      params: [
        { key: "window", label: "回看窗口", type: "number", default: 20, min: 5, max: 252 }
      ],
      code: "function compute(panel) {\n  return panel.close / panel.close.shift(window) - 1;\n}"
    },
    "mean_reversion": {
      name: "均值回归",
      category: "均值回归",
      description: "价格偏离移动平均线的标准化程度",
      formula: "(close - MA(close, N)) / STD(close, N)",
      params: [
        { key: "window", label: "窗口", type: "number", default: 20, min: 5, max: 100 }
      ],
      code: "function compute(panel) {\n  var ma = panel.close.rolling(window).mean();\n  var std = panel.close.rolling(window).std();\n  return (panel.close - ma) / std;\n}"
    },
    "volatility": {
      name: "波动率",
      category: "波动率",
      description: "收益率的滚动标准差",
      formula: "STD(returns, N)",
      params: [
        { key: "window", label: "窗口", type: "number", default: 20, min: 5, max: 100 }
      ],
      code: "function compute(panel) {\n  var ret = panel.close.pct_change();\n  return ret.rolling(window).std();\n}"
    },
    "vp_corr": {
      name: "量价相关性",
      category: "量价",
      description: "价格与成交量的滚动相关性",
      formula: "CORR(close, volume, N)",
      params: [
        { key: "window", label: "窗口", type: "number", default: 20, min: 5, max: 100 }
      ],
      code: "function compute(panel) {\n  return panel.close.rolling(window).corr(panel.volume);\n}"
    },
    "ts_score": {
      name: "趋势得分",
      category: "趋势",
      description: "价格在过去 N 期中的相对位置",
      formula: "(close - MIN(close, N)) / (MAX(close, N) - MIN(close, N))",
      params: [
        { key: "window", label: "窗口", type: "number", default: 20, min: 5, max: 100 }
      ],
      code: "function compute(panel) {\n  var min = panel.close.rolling(window).min();\n  var max = panel.close.rolling(window).max();\n  return (panel.close - min) / (max - min);\n}"
    },
    "reversal": {
      name: "反转因子",
      category: "反转",
      description: "短期收益率的负值（反转策略）",
      formula: "-returns[N]",
      params: [
        { key: "window", label: "窗口", type: "number", default: 5, min: 1, max: 20 }
      ],
      code: "function compute(panel) {\n  return -panel.close.pct_change(window);\n}"
    },
    "rsi": {
      name: "RSI 指标",
      category: "技术指标",
      description: "相对强弱指标",
      formula: "100 - 100 / (1 + RS)，RS = 平均上涨幅度 / 平均下跌幅度",
      params: [
        { key: "window", label: "周期", type: "number", default: 14, min: 5, max: 50 }
      ],
      code: "function compute(panel) {\n  var delta = panel.close.diff();\n  var gain = delta.where(delta > 0, 0);\n  var loss = -delta.where(delta < 0, 0);\n  var avg_gain = gain.rolling(window).mean();\n  var avg_loss = loss.rolling(window).mean();\n  var rs = avg_gain / avg_loss;\n  return 100 - 100 / (1 + rs);\n}"
    },
    "macd": {
      name: "MACD",
      category: "技术指标",
      description: "指数平滑异同移动平均线",
      formula: "EMA(close, fast) - EMA(close, slow)，信号线 = EMA(MACD, signal)",
      params: [
        { key: "fast", label: "快线", type: "number", default: 12, min: 5, max: 30 },
        { key: "slow", label: "慢线", type: "number", default: 26, min: 10, max: 60 },
        { key: "signal", label: "信号线", type: "number", default: 9, min: 3, max: 20 }
      ],
      code: "function compute(panel) {\n  var ema_fast = panel.close.ewm(span=fast).mean();\n  var ema_slow = panel.close.ewm(span=slow).mean();\n  var macd = ema_fast - ema_slow;\n  var signal = macd.ewm(span=signal).mean();\n  return macd - signal;\n}"
    },
    "bollinger": {
      name: "布林带位置",
      category: "技术指标",
      description: "价格在布林带中的相对位置",
      formula: "(close - MA(close, N)) / (2 * STD(close, N))",
      params: [
        { key: "window", label: "周期", type: "number", default: 20, min: 10, max: 50 },
        { key: "num_std", label: "标准差倍数", type: "number", default: 2, min: 1, max: 3, step: 0.5 }
      ],
      code: "function compute(panel) {\n  var ma = panel.close.rolling(window).mean();\n  var std = panel.close.rolling(window).std();\n  var upper = ma + num_std * std;\n  var lower = ma - num_std * std;\n  return (panel.close - ma) / (upper - lower);\n}"
    }
  };

  function initFactorTemplates() {
    var container = $("#factor-template-editor");
    if (!container) return;
    if (window._factorTemplatesReady) return;
    window._factorTemplatesReady = true;

    renderTemplateList();
    bindEvents();
  }

  function renderTemplateList() {
    var container = $("#factor-template-list");
    if (!container) return;

    var html = "<h4>预定义因子模板</h4><div class=\"template-grid\">";
    Object.keys(FACTOR_TEMPLATES).forEach(function(key) {
      var t = FACTOR_TEMPLATES[key];
      html += "<div class=\"template-card\" data-template=\"" + key + "\">";
      html += "  <div class=\"template-header\">";
      html += "    <span class=\"template-name\">" + esc(t.name) + "</span>";
      html += "    <span class=\"template-category\">" + esc(t.category) + "</span>";
      html += "  </div>";
      html += "  <div class=\"template-desc\">" + esc(t.description) + "</div>";
      html += "  <div class=\"template-formula\"><code>" + esc(t.formula) + "</code></div>";
      html += "  <button class=\"btn template-use\" data-template=\"" + key + "\">使用此模板</button>";
      html += "</div>";
    });
    html += "</div>";
    setHTML(container, html);
  }

  function bindEvents() {
    var list = $("#factor-template-list");
    if (!list) return;

    list.addEventListener("click", function(e) {
      var btn = e.target.closest(".template-use");
      if (btn) {
        var key = btn.getAttribute("data-template");
        loadTemplate(key);
      }
    });

    var buildBtn = $("#factor-template-build");
    if (buildBtn) {
      buildBtn.addEventListener("click", buildCustomFactor);
    }

    var testBtn = $("#factor-template-test");
    if (testBtn) {
      testBtn.addEventListener("click", testFactorFormula);
    }
  }

  function loadTemplate(key) {
    var t = FACTOR_TEMPLATES[key];
    if (!t) return;

    $("#factor-template-name").value = t.name;
    $("#factor-template-category").value = t.category;
    $("#factor-template-desc").value = t.description;
    $("#factor-template-formula").value = t.formula;
    $("#factor-template-code").value = t.code;

    // 渲染参数输入框
    var paramsContainer = $("#factor-template-params");
    if (paramsContainer) {
      var html = "";
      t.params.forEach(function(p) {
        html += "<label>" + esc(p.label) + " <input type=\"" + p.type + "\" name=\"param_" + p.key + "\" value=\"" + p.default + "\"";
        if (p.min) html += " min=\"" + p.min + "\"";
        if (p.max) html += " max=\"" + p.max + "\"";
        if (p.step) html += " step=\"" + p.step + "\"";
        html += "></label>";
      });
      setHTML(paramsContainer, html);
    }

    // 切换到编辑器标签
    var editorTab = document.querySelector("[data-tab=\"factor-template-editor\"]");
    if (editorTab) editorTab.click();
  }

  function buildCustomFactor() {
    var name = $("#factor-template-name").value || "custom_factor";
    var category = $("#factor-template-category").value || "custom";
    var formula = $("#factor-template-formula").value;
    var code = $("#factor-template-code").value;

    // 收集参数
    var params = {};
    var paramsContainer = $("#factor-template-params");
    if (paramsContainer) {
      var inputs = paramsContainer.querySelectorAll("input[name^=param_]");
      inputs.forEach(function(input) {
        var key = input.name.replace("param_", "");
        params[key] = input.value;
      });
    }

    // 这里可以发送到后端保存或生成因子
    var payload = {
      name: name,
      category: category,
      formula: formula,
      code: code,
      params: params
    };

    console.log("Build factor:", payload);
    toast("因子配置已生成，可发送到后端保存: " + JSON.stringify(payload), "info");

    // 如果需要直接保存到后端，可以在这里调用 API
    // API.post("/api/factors/template/save", payload).then(...)
  }

  function testFactorFormula() {
    var formula = $("#factor-template-formula").value;
    var code = $("#factor-template-code").value;
    
    if (!formula && !code) {
      toast("请先输入公式或代码", "warning");
      return;
    }

    toast("公式语法检查通过（模拟）", "info");
    console.log("Formula:", formula);
    console.log("Code:", code);
  }

  window.initFactorTemplates = initFactorTemplates;

  document.addEventListener("DOMContentLoaded", function() {
    var navBtn = document.querySelector("[data-view=\"factor_templates\"]");
    if (navBtn) {
      navBtn.addEventListener("click", function() {
        setTimeout(initFactorTemplates, 50);
      });
    }
    if (document.querySelector("#view-factor_templates.active")) {
      initFactorTemplates();
    }
  });
})();
