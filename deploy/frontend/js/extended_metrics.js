(function() {
  "use strict";

  var $ = function(sel) { return document.querySelector(sel); };
  var esc = window.VibeUtils ? window.VibeUtils.esc : String;
  var setHTML = window.VibeUtils ? window.VibeUtils.setHTML : null;
  var toast = window.VibeUtils ? window.VibeUtils.toast : function(msg) { console.log(msg); };

  var currentFactor = null;
  var currentMetricsType = "all";

  function initExtendedMetrics() {
    var selector = $("#em-factor-select");
    if (!selector) return;
    if (window._extendedMetricsReady) {
      loadFactors();
      return;
    }
    window._extendedMetricsReady = true;

    selector.addEventListener("change", function() {
      currentFactor = selector.value;
      syncOrthogonalizeButton();
      if (currentFactor) loadMetrics();
    });

    var typeSelector = $("#em-metrics-type");
    if (typeSelector) {
      typeSelector.addEventListener("change", function() {
        currentMetricsType = typeSelector.value;
        if (currentFactor) loadMetrics();
      });
    }

    var orthoBtn = $("#em-orthogonalize-btn");
    if (orthoBtn) {
      orthoBtn.addEventListener("click", function() {
        runOrthogonalizePreview(currentFactor);
      });
    }

    syncOrthogonalizeButton();
    loadFactors();
  }

  function syncOrthogonalizeButton() {
    var button = $("#em-orthogonalize-btn");
    if (button) button.style.display = currentFactor ? "" : "none";
    if (!currentFactor) {
      var preview = $("#em-orthogonalize-preview");
      if (preview) setHTML(preview, "");
    }
  }

  function loadFactors() {
    API.get("/api/factors?category=all").then(function(data) {
      var selector = $("#em-factor-select");
      if (!selector) return;
      var factors = (data && data.factors) || [];
      var html = "<option value=\"\">选择因子...</option>";
      factors.forEach(function(factor) {
        html += "<option value=\"" + esc(factor.name) + "\">" + esc(factor.name) + " (" + esc(factor.category) + ")</option>";
      });
      setHTML(selector, html);
    }).catch(function(error) {
      console.warn("[extended-metrics] load factors failed:", error.message || error);
    });
  }

  function loadMetrics() {
    if (!currentFactor) return;

    var loading = $("#em-loading");
    var content = $("#em-content");
    if (loading) loading.style.display = "block";
    if (content) content.classList.add("hidden");

    var url = "/api/factors/extended_metrics?name=" + encodeURIComponent(currentFactor) + "&type=" + encodeURIComponent(currentMetricsType);
    API.get(url).then(function(data) {
      if (loading) loading.style.display = "none";
      if (content) content.classList.remove("hidden");
      renderMetrics(data);
    }).catch(function(error) {
      if (loading) loading.style.display = "none";
      toast("加载扩展指标失败: " + (error.message || error), "error");
    });
  }


  // 正交化预览：获取同类因子并调用 API
  function runOrthogonalizePreview(factorName) {
    var orthoBtn = document.querySelector("#em-orthogonalize-btn");
    var previewEl = document.querySelector("#em-orthogonalize-preview");
    if (!factorName) return;

    function finish() {
      if (orthoBtn) {
        orthoBtn.disabled = false;
        orthoBtn.textContent = "正交化预览";
      }
    }

    if (orthoBtn) {
      orthoBtn.disabled = true;
      orthoBtn.textContent = "计算中...";
    }
    if (previewEl) setHTML(previewEl, "<div class=\"hint\">正在计算正交化预览...</div>");

    API.get("/api/factors?category=all").then(function(data) {
      var factors = (data && data.factors) || [];
      var selected = factors.find(function(factor) { return factor.name === factorName; });
      var peerNames = factors
        .filter(function(factor) {
          return factor.name !== factorName &&
            (!selected || factor.category === selected.category);
        })
        .slice(0, 5)
        .map(function(factor) { return factor.name; });

      if (peerNames.length < 1) {
        if (previewEl) setHTML(previewEl, "<div class=\"hint\">无同类因子可进行正交化</div>");
        return null;
      }

      var names = [factorName].concat(peerNames);
      return window.requestOrthogonalization(names, {method: "ic_pca", persist: false});
    }).then(function(result) {
      if (window.renderOrthogonalizePreview && previewEl) {
        if (result) window.renderOrthogonalizePreview(result);
      }
      finish();
    }).catch(function(error) {
      if (previewEl) {
        setHTML(previewEl, "<div class=\"hint\">请求失败: " + esc(error.message || error) + "</div>");
      }
      finish();
    });
  }


  function renderMetrics(data) {
    if (!data || !data.ok) return;
    var metrics = data.metrics || {};

    if (metrics.quantile) renderQuantileMetrics(metrics.quantile);
    if (metrics.turnover) renderTurnoverMetrics(metrics.turnover);
    if (metrics.crowding) renderCrowdingMetrics(metrics.crowding);
    if (metrics.stability) renderStabilityMetrics(metrics.stability);
    if (metrics.scorecard) renderScorecard(metrics.scorecard);
    if (data.orthogonalize_preview) renderOrthogonalizePreview(data.orthogonalize_preview);
  }

  function renderQuantileMetrics(q) {
    var el = $("#em-quantile");
    if (!el) return;
    var qr = q.quantile_returns || {};
    var qi = q.quantile_ic || {};

    var html = "<h4>分位收益分析 (十分位)</h4>";
    html += "<div class=\"cards\">";
    html += "<div class=\"card\"><div class=\"card-label\">多空收益</div><div class=\"card-value\">" + formatPct(q.long_short_return) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">多空 t-stat</div><div class=\"card-value\">" + Number(q.long_short_tstat).toFixed(2) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">单调性评分</div><div class=\"card-value\">" + Number(q.monotonicity_score).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">分位差</div><div class=\"card-value\">" + formatPct(q.quantile_spread) + "</div></div>";
    html += "</div>";

    html += "<h4 style=\"margin-top:16px\">各分位详情</h4>";
    html += "<div class=\"table-wrap\"><table><thead><tr><th>分位</th><th>平均收益</th><th>IC</th><th>换手率</th></tr></thead><tbody>";
    for (var i = 0; i < 10; i++) {
      var qKey = "Q" + (i + 1);
      var ret = qr[i] !== undefined ? qr[i] : 0;
      var ic = qi[i] !== undefined ? qi[i] : 0;
      var turnover = (q.turnover_by_quantile && q.turnover_by_quantile[i]) ? q.turnover_by_quantile[i] : 0;
      html += "<tr><td>" + esc(qKey) + "</td><td>" + formatPct(ret) + "</td><td>" + Number(ic).toFixed(4) + "</td><td>" + Number(turnover).toFixed(2) + "</td></tr>";
    }
    html += "</tbody></table></div>";

    setHTML(el, html);
  }

  function renderTurnoverMetrics(t) {
    var el = $("#em-turnover");
    if (!el) return;
    if (t.error) {
      setHTML(el, "<div class=\"hint down\">" + esc(t.error) + "</div>");
      return;
    }

    var html = "<h4>换手率与容量分析</h4>";
    html += "<div class=\"cards\">";
    html += "<div class=\"card\"><div class=\"card-label\">平均换手率</div><div class=\"card-value\">" + Number(t.avg_turnover).toFixed(2) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">换手率波动率</div><div class=\"card-value\">" + Number(t.turnover_vol).toFixed(2) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">最大换手率</div><div class=\"card-value\">" + Number(t.max_turnover).toFixed(2) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">容量估算</div><div class=\"card-value\">" + formatNumber(t.capacity_estimate) + " 元</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">流动性评分</div><div class=\"card-value\">" + Number(t.liquidity_score).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">交易成本</div><div class=\"card-value\">" + Number(t.transaction_cost_bps).toFixed(1) + " bps</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">扣成本后收益</div><div class=\"card-value\">" + formatPct(t.net_return_after_cost) + "</div></div>";
    html += "</div>";

    setHTML(el, html);
  }

  function renderCrowdingMetrics(c) {
    var el = $("#em-crowding");
    if (!el) return;
    if (c.error) {
      setHTML(el, "<div class=\"hint down\">" + esc(c.error) + "</div>");
      return;
    }

    var html = "<h4>拥挤度与重叠度检测</h4>";
    html += "<div class=\"cards\">";
    html += "<div class=\"card\"><div class=\"card-label\">拥挤度评分</div><div class=\"card-value " + (c.crowding_score > 0.7 ? "down" : "") + "\">" + Number(c.crowding_score).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">最大相似度</div><div class=\"card-value " + (c.max_similarity > 0.7 ? "down" : "") + "\">" + Number(c.max_similarity).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">重叠度</div><div class=\"card-value\">" + Number(c.overlap_ratio).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">拥挤预警</div><div class=\"card-value " + (c.crowded_warning ? "down" : "up") + "\">" + (c.crowded_warning ? "⚠️ 是" : "✅ 否") + "</div></div>";
    html += "</div>";

    if (c.similarity_to_peers && Object.keys(c.similarity_to_peers).length > 0) {
      html += "<h4 style=\"margin-top:16px\">与同类因子相似度</h4>";
      html += "<div class=\"table-wrap\"><table><thead><tr><th>同类因子</th><th>相似度</th></tr></thead><tbody>";
      Object.keys(c.similarity_to_peers).forEach(function(key) {
        var sim = c.similarity_to_peers[key];
        html += "<tr><td><code>" + esc(key) + "</code></td><td>" + Number(sim).toFixed(4) + (sim > 0.7 ? " ⚠️" : "") + "</td></tr>";
      });
      html += "</tbody></table></div>";
    }

    setHTML(el, html);
  }

  function renderStabilityMetrics(s) {
    var el = $("#em-stability");
    if (!el) return;

    var html = "<h4>稳定性与鲁棒性评分</h4>";
    html += "<div class=\"cards\">";
    html += "<div class=\"card\"><div class=\"card-label\">IC 稳定性</div><div class=\"card-value\">" + Number(s.ic_stability).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">参数敏感性</div><div class=\"card-value " + (s.param_sensitivity > 0.5 ? "down" : "") + "\">" + Number(s.param_sensitivity).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">样本外 IC</div><div class=\"card-value\">" + Number(s.out_of_sample_ic).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">子周期一致性</div><div class=\"card-value\">" + Number(s.subperiod_consistency).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">鲁棒性综合评分</div><div class=\"card-value\">" + Number(s.robustness_score).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">半衰期稳定性</div><div class=\"card-value\">" + Number(s.half_life_stability).toFixed(4) + "</div></div>";
    html += "</div>";

    if (s.regime_stability && Object.keys(s.regime_stability).length > 0) {
      html += "<h4 style=\"margin-top:16px\">不同市场环境下的稳定性</h4>";
      html += "<div class=\"table-wrap\"><table><thead><tr><th>市场环境</th><th>稳定性</th></tr></thead><tbody>";
      Object.keys(s.regime_stability).forEach(function(key) {
        var val = s.regime_stability[key];
        html += "<tr><td>" + esc(key) + "</td><td>" + Number(val).toFixed(4) + "</td></tr>";
      });
      html += "</tbody></table></div>";
    }

    setHTML(el, html);
  }

  function renderScorecard(sc) {
    var el = $("#em-scorecard");
    if (!el) return;

    var qualityClass = sc.quality === "excellent" ? "up" : 
                       sc.quality === "good" ? "" : 
                       sc.quality === "average" ? "hint" : "down";

    var html = "<h4>因子综合评分卡</h4>";
    html += "<div class=\"cards\">";
    html += "<div class=\"card\"><div class=\"card-label\">综合总分</div><div class=\"card-value\">" + Number(sc.total_score).toFixed(1) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">质量等级</div><div class=\"card-value " + qualityClass + "\">" + esc(qualityLabel(sc.quality)) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">IC 评分 (30%)</div><div class=\"card-value\">" + Number(sc.ic_score).toFixed(1) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">分位收益 (20%)</div><div class=\"card-value\">" + Number(sc.quantile_score).toFixed(1) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">换手率 (15%)</div><div class=\"card-value\">" + Number(sc.turnover_score).toFixed(1) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">拥挤度 (15%)</div><div class=\"card-value\">" + Number(sc.crowding_score).toFixed(1) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">稳定性 (20%)</div><div class=\"card-value\">" + Number(sc.stability_score).toFixed(1) + "</div></div>";
    html += "</div>";
    
    html += "<h4 style=\"margin-top:16px\">权重配置</h4>";
    html += "<div class=\"table-wrap\"><table><thead><tr><th>维度</th><th>权重</th><th>得分</th><th>加权贡献</th></tr></thead><tbody>";
    var weights = sc.weights || { ic: 0.30, quantile: 0.20, turnover: 0.15, crowding: 0.15, stability: 0.20 };
    html += "<tr><td>IC</td><td>" + (weights.ic * 100).toFixed(0) + "%</td><td>" + Number(sc.ic_score).toFixed(1) + "</td><td>" + (sc.ic_score * weights.ic).toFixed(1) + "</td></tr>";
    html += "<tr><td>分位收益</td><td>" + (weights.quantile * 100).toFixed(0) + "%</td><td>" + Number(sc.quantile_score).toFixed(1) + "</td><td>" + (sc.quantile_score * weights.quantile).toFixed(1) + "</td></tr>";
    html += "<tr><td>换手率</td><td>" + (weights.turnover * 100).toFixed(0) + "%</td><td>" + Number(sc.turnover_score).toFixed(1) + "</td><td>" + (sc.turnover_score * weights.turnover).toFixed(1) + "</td></tr>";
    html += "<tr><td>拥挤度</td><td>" + (weights.crowding * 100).toFixed(0) + "%</td><td>" + Number(sc.crowding_score).toFixed(1) + "</td><td>" + (sc.crowding_score * weights.crowding).toFixed(1) + "</td></tr>";
    html += "<tr><td>稳定性</td><td>" + (weights.stability * 100).toFixed(0) + "%</td><td>" + Number(sc.stability_score).toFixed(1) + "</td><td>" + (sc.stability_score * weights.stability).toFixed(1) + "</td></tr>";
    html += "</tbody></table></div>";

    setHTML(el, html);
  }

  function qualityLabel(quality) {
    var labels = {
      "excellent": "优秀",
      "good": "良好",
      "average": "一般",
      "poor": "较差",
      "reject": "拒绝"
    };
    return labels[quality] || quality;
  }

  function formatPct(value) {
    if (value === undefined || value === null) return "-";
    return (Number(value) * 100).toFixed(2) + "%";
  }

  function formatNumber(value) {
    if (value === undefined || value === null) return "-";
    var num = Number(value);
    if (num >= 1e8) return (num / 1e8).toFixed(2) + " 亿";
    if (num >= 1e4) return (num / 1e4).toFixed(2) + " 万";
    return num.toFixed(0);
  }

  function initBatchEvaluate() {
    var button = $("#em-batch-run");
    if (!button) return;
    if (window._batchEvaluateReady) return;
    window._batchEvaluateReady = true;

    button.addEventListener("click", function() {
      runBatchEvaluate();
    });
  }

  function runBatchEvaluate() {
    var button = $("#em-batch-run");
    var category = $("#em-batch-category") ? $("#em-batch-category").value : "generated";
    var limit = parseInt(($("#em-batch-limit") || {}).value || "20");
    var status = $("#em-batch-status");
    var table = $("#em-batch-table");

    if (!button) return;
    button.disabled = true;
    if (status) status.textContent = "评估中...";

    API.get("/api/factors/batch_evaluate?category=" + encodeURIComponent(category) + "&limit=" + limit)
      .then(function(data) {
        if (button) button.disabled = false;
        if (status) status.textContent = "完成，共 " + (data.count || 0) + " 个因子";
        renderBatchResults(data.results || []);
      })
      .catch(function(error) {
        if (button) button.disabled = false;
        if (status) status.textContent = "失败: " + (error.message || error);
      });
  }

  function renderBatchResults(results) {
    var table = $("#em-batch-table");
    if (!table) return;

    if (!results.length) {
      setHTML(table, "<tr><td colspan=\"8\" class=\"hint\">暂无数据</td></tr>");
      return;
    }

    var html = "<thead><tr><th>因子</th><th>总分</th><th>质量</th><th>IC</th><th>分位</th><th>换手</th><th>拥挤</th><th>稳定</th></tr></thead><tbody>";
    results.forEach(function(r) {
      var qualityClass = r.quality === "excellent" ? "up" : 
                         r.quality === "good" ? "" : 
                         r.quality === "average" ? "hint" : "down";
      html += "<tr>" +
        "<td><code>" + esc(r.factor) + "</code></td>" +
        "<td>" + Number(r.score).toFixed(1) + "</td>" +
        "<td><span class=\"" + qualityClass + "\">" + esc(qualityLabel(r.quality)) + "</span></td>" +
        "<td>" + Number(r.ic_score).toFixed(1) + "</td>" +
        "<td>" + Number(r.quantile_score).toFixed(1) + "</td>" +
        "<td>" + Number(r.turnover_score).toFixed(1) + "</td>" +
        "<td>" + Number(r.crowding_score).toFixed(1) + "</td>" +
        "<td>" + Number(r.stability_score).toFixed(1) + "</td>" +
        "</tr>";
    });
    html += "</tbody>";
    setHTML(table, html);
  }

  function initTaskHistory() {
    var button = $("#em-history-refresh");
    var table = $("#em-history-table");
    if (!button) return;
    if (window._taskHistoryReady) {
      loadTaskHistory();
      return;
    }
    window._taskHistoryReady = true;

    button.addEventListener("click", loadTaskHistory);
    if (table) table.addEventListener("click", handleTaskHistoryAction);
    loadTaskHistory();
  }

  function loadTaskHistory() {
    var button = $("#em-history-refresh");
    var status = $("#em-history-status");
    var table = $("#em-history-table");

    if (button) button.disabled = true;
    if (status) status.textContent = "加载中...";

    return API.get("/api/factors/task_history")
      .then(function(data) {
        if (button) button.disabled = false;
        if (status) status.textContent = "共 " + (data.count || 0) + " 个任务";
        renderTaskHistory(data.tasks || []);
      })
      .catch(function(error) {
        if (button) button.disabled = false;
        if (status) status.textContent = "失败: " + (error.message || error);
      });
  }

  function handleTaskHistoryAction(event) {
    var button = event.target.closest("button[data-task-action]");
    if (!button) return;
    var taskId = button.getAttribute("data-task-id");
    var action = button.getAttribute("data-task-action");
    if (!taskId || ["cancel", "retry"].indexOf(action) < 0) return;
    var status = $("#em-history-status");
    button.disabled = true;
    if (status) status.textContent = action === "cancel" ? "正在请求取消..." : "正在重试...";
    API.post("/api/factors/task/" + action, {task_id: taskId})
      .then(function(data) {
        return loadTaskHistory().then(function() {
          if (status) {
            status.textContent = action === "cancel"
              ? "已请求取消"
              : "已创建第 " + Number(data.attempt || 2) + " 次尝试";
          }
        });
      })
      .catch(function(error) {
        button.disabled = false;
        if (status) status.textContent = "操作失败: " + (error.message || error);
      });
  }

  function taskStatusLabel(status) {
    return {
      pending: "等待", running: "运行中", cancelling: "取消中",
      cancelled: "已取消", failed: "失败", completed: "完成",
      interrupted: "已中断",
    }[status] || status || "未知";
  }

  function renderTaskHistory(tasks) {
    var table = $("#em-history-table");
    if (!table) return;

    if (!tasks.length) {
      setHTML(table, "<tr><td colspan=\"10\" class=\"hint\">暂无任务历史</td></tr>");
      return;
    }

    var html = "<thead><tr><th>任务 ID</th><th>类型</th><th>状态</th><th>阶段</th><th>进度</th><th>尝试</th><th>更新时间</th><th>结果</th><th>错误</th><th>操作</th></tr></thead><tbody>";
    tasks.forEach(function(task) {
      var statusClass = task.status === "completed" ? "up" : 
                        (task.status === "failed" || task.status === "interrupted") ? "down" :
                        (task.status === "running" || task.status === "cancelling") ? "" : "hint";
      var result = task.result_summary || {};
      var engine = task.kind === "nightly_research" ? "ResearchRunner" : (task.engine || "legacy");
      var candidates = Number(result.candidate_count || result.candidates_evaluated || 0);
      var saved = Number(result.saved_count || 0);
      var resultText = task.result_summary
        ? "候选 " + candidates + " / 保存 " + saved : "-";
      var errorText = task.status === "interrupted"
        ? "进程重启，任务中断" : (task.error || "-");
      var actions = "";
      if (task.can_cancel && (task.status === "pending" || task.status === "running")) {
        actions += "<button class=\"btn\" data-task-action=\"cancel\" data-task-id=\"" + esc(task.task_id) + "\" aria-label=\"取消任务 " + esc(task.task_id) + "\">取消</button>";
      }
      if (task.can_retry) {
        actions += "<button class=\"btn\" data-task-action=\"retry\" data-task-id=\"" + esc(task.task_id) + "\" aria-label=\"重试任务 " + esc(task.task_id) + "\">重试</button>";
      }
      if (!actions) actions = "-";
      html += "<tr>" +
        "<td><code title=\"" + esc(task.task_id) + "\">" + esc(task.task_id.slice(0, 8)) + "...</code></td>" +
        "<td>" + esc(engine) + "</td>" +
        "<td><span class=\"" + statusClass + "\">" + esc(taskStatusLabel(task.status)) + "</span></td>" +
        "<td>" + esc(task.stage || "-") + "</td>" +
        "<td>" + Math.round((task.progress || 0) * 100) + "%</td>" +
        "<td>" + Number(task.attempt || 1) + "</td>" +
        "<td>" + esc(task.updated_at) + "</td>" +
        "<td>" + esc(resultText) + "</td>" +
        "<td>" + esc(errorText) + "</td>" +
        "<td>" + actions + "</td>" +
        "</tr>";
    });
    html += "</tbody>";
    setHTML(table, html);
  }

  function initFactorDiagnostics() {
    var selector = $("#diag-factor-select");
    if (!selector) return;
    if (window._factorDiagnosticsReady) {
      loadFactorsForDiag();
      return;
    }
    window._factorDiagnosticsReady = true;

    selector.addEventListener("change", function() {
      var name = selector.value;
      if (name) loadDiagnostics(name);
    });

    loadFactorsForDiag();
  }

  function loadFactorsForDiag() {
    API.get("/api/factors?category=all").then(function(data) {
      var selector = $("#diag-factor-select");
      if (!selector) return;
      var factors = (data && data.factors) || [];
      var html = "<option value=\"\">选择因子...</option>";
      factors.forEach(function(factor) {
        html += "<option value=\"" + esc(factor.name) + "\">" + esc(factor.name) + " (" + esc(factor.category) + ")</option>";
      });
      setHTML(selector, html);
    }).catch(function(error) {
      console.warn("[diagnostics] load factors failed:", error.message || error);
    });
  }

  function loadDiagnostics(factorName) {
    var loading = $("#diag-loading");
    var content = $("#diag-content");
    if (loading) loading.style.display = "block";
    if (content) content.classList.add("hidden");

    API.get("/api/factors/diagnostics?name=" + encodeURIComponent(factorName))
      .then(function(data) {
        if (loading) loading.style.display = "none";
        if (content) content.classList.remove("hidden");
        renderDiagnostics(data);
      })
      .catch(function(error) {
        if (loading) loading.style.display = "none";
        toast("加载诊断失败: " + (error.message || error), "error");
      });
  }

  function renderDiagnostics(data) {
    if (!data || !data.ok) return;
    var ic = data.ic_report || {};
    var batch = data.batch_summary || {};

    var html = "<h4>IC 诊断报告</h4>";
    html += "<div class=\"cards\">";
    html += "<div class=\"card\"><div class=\"card-label\">IC 均值</div><div class=\"card-value\">" + Number(ic.ic_mean).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">IC 标准差</div><div class=\"card-value\">" + Number(ic.ic_std).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">ICIR</div><div class=\"card-value\">" + Number(ic.icir).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">t-stat</div><div class=\"card-value\">" + Number(ic.t_stat).toFixed(2) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">p-value</div><div class=\"card-value\">" + Number(ic.p_value).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">评级</div><div class=\"card-value\">" + esc(ic.rating) + "</div></div>";
    html += "</div>";

    html += "<h4 style=\"margin-top:16px\">批量评估摘要</h4>";
    html += "<div class=\"cards\">";
    html += "<div class=\"card\"><div class=\"card-label\">因子数量</div><div class=\"card-value\">" + Number(batch.n_factors || 0) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">平均 ICIR</div><div class=\"card-value\">" + Number(batch.avg_icir || 0).toFixed(4) + "</div></div>";
    html += "<div class=\"card\"><div class=\"card-label\">平均 IC 均值</div><div class=\"card-value\">" + Number(batch.avg_ic_mean || 0).toFixed(4) + "</div></div>";
    html += "</div>";

    var el = $("#diag-result");
    if (el) setHTML(el, html);
  }

  

// ===== 图表渲染功能 =====

// 渲染分位收益柱状图
function renderQuantileChart(q, canvasId) {
    var canvas = document.getElementById(canvasId);
    if (!canvas) return;
    var qr = q.quantile_returns || {};
    var data = [];
    for (var i = 0; i < 10; i++) {
        var val = qr[i] !== undefined ? qr[i] * 100 : 0;
        data.push({ label: 'Q' + (i + 1), value: val });
    }
    // Add long-short as last bar
    data.push({ label: 'LS', value: (q.long_short_return || 0) * 100 });
    
    if (window.ChartEnhance) {
        if (canvas._chart) canvas._chart.data = data;
        else canvas._chart = new ChartEnhance(canvas, data);
        canvas._chart.onRedraw = function(view) { canvas._chart.draw(canvas._chart.ctx, view); };
        canvas._chart.draw(canvas._chart.ctx, canvas._chart.view);
    }
}

// 渲染IC衰减图
function renderIcDecayChart(q, canvasId) {
    var canvas = document.getElementById(canvasId);
    if (!canvas) return;
    var qi = q.quantile_ic || {};
    var data = [];
    for (var i = 0; i < 10; i++) {
        var val = qi[i] !== undefined ? qi[i] : 0;
        data.push({ label: 'Q' + (i + 1), value: val });
    }
    
    if (window.ChartEnhance) {
        if (canvas._chart) canvas._chart.data = data;
        else canvas._chart = new ChartEnhance(canvas, data);
        canvas._chart.onRedraw = function(view) { canvas._chart.draw(canvas._chart.ctx, view); };
        canvas._chart.draw(canvas._chart.ctx, canvas._chart.view);
    }
}

// 渲染换手率分布图
function renderTurnoverChart(t, canvasId) {
    var canvas = document.getElementById(canvasId);
    if (!canvas || t.error) return;
    var data = [
        { label: '平均', value: (t.avg_turnover || 0) * 100 },
        { label: '波动率', value: (t.turnover_vol || 0) * 100 },
        { label: '最大', value: (t.max_turnover || 0) * 100 },
    ];
    
    if (window.ChartEnhance) {
        if (canvas._chart) canvas._chart.data = data;
        else canvas._chart = new ChartEnhance(canvas, data);
        canvas._chart.onRedraw = function(view) { canvas._chart.draw(canvas._chart.ctx, view); };
        canvas._chart.draw(canvas._chart.ctx, canvas._chart.view);
    }
}

// 渲染拥挤度雷达图
function renderCrowdingChart(c, canvasId) {
    var canvas = document.getElementById(canvasId);
    if (!canvas || c.error) return;
    var data = [
        { label: '拥挤度', value: (c.crowding_score || 0) * 100 },
        { label: '最大相似度', value: (c.max_similarity || 0) * 100 },
        { label: '重叠度', value: (c.overlap_ratio || 0) * 100 },
    ];
    
    if (window.ChartEnhance) {
        if (canvas._chart) canvas._chart.data = data;
        else canvas._chart = new ChartEnhance(canvas, data);
        canvas._chart.onRedraw = function(view) { canvas._chart.draw(canvas._chart.ctx, view); };
        canvas._chart.draw(canvas._chart.ctx, canvas._chart.view);
    }
}

// 渲染稳定性雷达图
function renderStabilityChart(s, canvasId) {
    var canvas = document.getElementById(canvasId);
    if (!canvas) return;
    var data = [
        { label: 'IC稳定性', value: (s.ic_stability || 0) * 100 },
        { label: '参数敏感性', value: (1 - (s.param_sensitivity || 0)) * 100 },
        { label: '样本外IC', value: (s.out_of_sample_ic || 0) * 100 },
        { label: '子周期一致性', value: (s.subperiod_consistency || 0) * 100 },
        { label: '鲁棒性', value: (s.robustness_score || 0) * 100 },
        { label: '半衰期', value: (s.half_life_stability || 0) * 100 },
    ];
    
    if (window.ChartEnhance) {
        if (canvas._chart) canvas._chart.data = data;
        else canvas._chart = new ChartEnhance(canvas, data);
        canvas._chart.onRedraw = function(view) { canvas._chart.draw(canvas._chart.ctx, view); };
        canvas._chart.draw(canvas._chart.ctx, canvas._chart.view);
    }
}

// 渲染评分卡雷达图
function renderScorecardRadar(sc, canvasId) {
    var canvas = document.getElementById(canvasId);
    if (!canvas) return;
    var data = [
        { label: 'IC评分', value: sc.ic_score || 0 },
        { label: '分位收益', value: sc.quantile_score || 0 },
        { label: '换手率', value: sc.turnover_score || 0 },
        { label: '拥挤度', value: sc.crowding_score || 0 },
        { label: '稳定性', value: sc.stability_score || 0 },
    ];
    
    if (window.ChartEnhance) {
        if (canvas._chart) canvas._chart.data = data;
        else canvas._chart = new ChartEnhance(canvas, data);
        canvas._chart.onRedraw = function(view) { canvas._chart.draw(canvas._chart.ctx, view); };
        canvas._chart.draw(canvas._chart.ctx, canvas._chart.view);
    }
}

// 在渲染指标后自动渲染图表
function autoRenderCharts(metrics) {
    setTimeout(function() {
        if (metrics.quantile) {
            renderQuantileChart(metrics.quantile, 'em-chart-quantile');
            renderIcDecayChart(metrics.quantile, 'em-chart-ic-decay');
        }
        if (metrics.turnover) {
            renderTurnoverChart(metrics.turnover, 'em-chart-turnover');
        }
        if (metrics.crowding) {
            renderCrowdingChart(metrics.crowding, 'em-chart-crowding');
        }
        if (metrics.stability) {
            renderStabilityChart(metrics.stability, 'em-chart-stability');
        }
        if (metrics.scorecard) {
            renderScorecardRadar(metrics.scorecard, 'em-chart-scorecard');
        }
    }, 100);
}

// 扩展原有的 renderMetrics 函数
var originalRenderMetrics = renderMetrics;
renderMetrics = function(data) {
    originalRenderMetrics(data);
    if (data && data.metrics) {
        autoRenderCharts(data.metrics);
    }
};

window.initExtendedMetrics = initExtendedMetrics;
  window.initBatchEvaluate = initBatchEvaluate;
  window.initTaskHistory = initTaskHistory;
  window.initFactorDiagnostics = initFactorDiagnostics;

  function bootExtendedMetricsPage() {
    initExtendedMetrics();
    initBatchEvaluate();
    initTaskHistory();
    initFactorDiagnostics();
  }

  document.addEventListener("view:change", function(e) {
    if (e.detail && e.detail.view === "extended_metrics") {
      bootExtendedMetricsPage();
    }
  });

  document.addEventListener("DOMContentLoaded", function() {
    if (document.querySelector("#view-extended_metrics.active")) {
      bootExtendedMetricsPage();
    }
  });
})();
