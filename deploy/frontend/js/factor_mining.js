(function() {
  var $ = function(sel) { return document.querySelector(sel); };
  var activeTaskId = null;
  var activeStream = null;
  var pendingSubmission = null;
  var selectedResearchCandidate = null;
  var stageLabels = {
    queued: "排队", validation: "数据校验", data_fetch: "获取数据",
    search: "搜索", candidate_persist: "候选入库", persist: "持久化",
    completed: "完成", failed: "失败", running: "运行",
    cancelling: "取消中", cancelled: "已取消", interrupted: "已中断",
  };
  function initFactorMining() {
    var button = document.querySelector("#factor-mine-run");
    if (!button) return;
    if (window._factorMiningReady) return;
    window._factorMiningReady = true;
    button.addEventListener("click", runFactorMining);
    var engine = document.querySelector("#factor-mine-engine");
    var nightly = document.querySelector("#factor-mine-nightly");
    var loadResearch = document.querySelector("#factor-research-load");
    var promoteResearch = document.querySelector("#factor-research-promote");
    if (engine) engine.addEventListener("change", syncMiningControls);
    if (nightly) nightly.addEventListener("change", syncMiningControls);
    if (loadResearch) loadResearch.addEventListener("click", loadResearchRun);
    if (promoteResearch) promoteResearch.addEventListener("click", promoteResearchCandidate);
    syncMiningControls();
  }
  function requestPayload() {
    var symbols = (document.querySelector("#factor-mine-symbols") || {}).value || "";
    var engineInput = document.querySelector("#factor-mine-engine");
    var engine = engineInput ? String(engineInput.value) : "legacy";
    if (["legacy", "gp_v2", "research"].indexOf(engine) < 0) engine = "legacy";
    var dataSource = readText("factor-mine-data-source") || "tdx";
    if (["tdx", "tencent"].indexOf(dataSource) < 0) dataSource = "tdx";
    var payload = {
      engine: engine,
      data_source: dataSource,
      symbols: symbols.split(/[\s,，]+/).filter(Boolean),
      days: readNumber("factor-mine-days", 365),
      forward_days: readNumber("factor-mine-forward", 5),
      max_factors: readNumber("factor-mine-max", 10),
      min_icir: readNumber("factor-mine-icir", 0.15),
      max_pair_corr: readNumber("factor-mine-corr", 0.7),
      window_step: readNumber("factor-mine-step", 10),
      include_templates: readFlag("factor-mine-templates", false),
      template_limit: readNumber("factor-mine-template-limit", 3),
      dsl_expressions: readDslExpressions(),
      async: true,
      nightly: engine === "research" || (
        engine === "gp_v2" && readFlag("factor-mine-nightly", false)
      ),
    };
    if (engine === "gp_v2" || engine === "research") {
      payload.population_size = readNumber("factor-mine-population", 100);
      payload.max_generations = readNumber("factor-mine-generations", 30);
      payload.max_depth = readNumber("factor-mine-depth", 5);
      payload.n_jobs = readNumber("factor-mine-jobs", 2);
    }
    if (engine === "research") {
      payload.snapshot_id = readText("factor-mine-snapshot");
      payload.as_of = readText("factor-mine-as-of");
      payload.universe_id = readText("factor-mine-universe");
      payload.holdout_fraction = readNumber("factor-mine-holdout", 0.2);
      payload.methods = readMethods();
    }
    return payload;
  }
  function readText(id) {
    var input = document.querySelector("#" + id);
    return input ? String(input.value || "").trim() : "";
  }
  function readMethods() {
    var input = document.querySelector("#factor-mine-methods");
    if (!input) return ["gp"];
    var selected = Array.prototype.slice.call(input.selectedOptions || [])
      .map(function(option) { return option.value; });
    return selected.length ? selected : ["gp"];
  }
  function syncMiningControls() {
    var engine = readText("factor-mine-engine") || "legacy";
    var research = engine === "research";
    var nightly = research || (
      engine === "gp_v2" && readFlag("factor-mine-nightly", false)
    );
    var fields = document.querySelector("#factor-mine-research-fields");
    var nightlyRow = document.querySelector("#factor-mine-nightly-row");
    var nightlyInput = document.querySelector("#factor-mine-nightly");
    var button = document.querySelector("#factor-mine-run");
    if (fields) fields.classList.toggle("hidden", !research);
    if (nightlyRow) nightlyRow.classList.toggle("hidden", engine === "legacy");
    if (nightlyInput) {
      nightlyInput.disabled = research;
      if (research) nightlyInput.checked = true;
    }
    if (button) button.textContent = research ? "提交夜间研究" : "自动挖掘";
    setNightlyBound("factor-mine-population", nightly, 100, 500);
    setNightlyBound("factor-mine-generations", nightly, 30, 200);
    setNightlyBound("factor-mine-jobs", nightly, 4, 16);
  }
  function setNightlyBound(id, nightly, nightlyMax, standardMax) {
    var input = document.querySelector("#" + id);
    if (!input) return;
    var maximum = nightly ? nightlyMax : standardMax;
    input.max = String(maximum);
    if (Number(input.value) > maximum) input.value = String(maximum);
  }
  function validatePayload(payload) {
    if (payload.engine !== "research") return "";
    if (!payload.snapshot_id || !payload.as_of || !payload.universe_id) {
      return "请填写快照 ID、截止日期和股票池版本";
    }
    if (payload.symbols.length < 10 || payload.symbols.length > 100) {
      return "自主研究需要 10 到 100 个快照标的";
    }
    return "";
  }
  function readNumber(id, fallback) {
    var input = document.querySelector("#" + id);
    var value = input ? Number(input.value) : fallback;
    return Number.isFinite(value) ? value : fallback;
  }
  function readFlag(id, fallback) {
    var input = document.querySelector("#" + id);
    return input ? !!input.checked : fallback;
  }
  function readDslExpressions() {
    var input = document.querySelector("#factor-mine-dsl");
    if (!input) return [];
    return String(input.value || "")
      .split(/[\r\n;]+/)
      .map(function(line) { return line.trim(); })
      .filter(Boolean)
      .slice(0, 20);
  }
  function runFactorMining() {
    var button = document.querySelector("#factor-mine-run");
    var status = document.querySelector("#factor-mine-status");
    var progressBar = document.querySelector("#factor-mine-progress");
    if (!button || !status) return;
    var payload = requestPayload();
    var serializedPayload = JSON.stringify(payload);
    if (pendingSubmission && pendingSubmission.payload === serializedPayload) {
      payload.idempotency_key = pendingSubmission.key;
    } else {
      payload.idempotency_key = createSubmissionKey();
    }
    pendingSubmission = {payload: serializedPayload, key: payload.idempotency_key};
    var validationError = validatePayload(payload);
    if (validationError) {
      status.textContent = validationError;
      return;
    }
    button.disabled = true;
    status.textContent = "提交任务...";
    setTaskMetadata({});
    if (progressBar) progressBar.style.display = "block";
    setProgress(0);
    API.post('/api/factors/mine', payload)
      .then(function(result) {
        pendingSubmission = null;
        if (result.task_id) { beginTaskTracking(result.task_id); }
        else { status.textContent = "已保存 " + Number(result.saved_count || 0) + " 个因子"; refreshFactorLists(); button.disabled = false; var pb = document.querySelector("#factor-mine-progress"); if (pb) pb.style.display = "none"; }
      }).catch(function(error) { status.textContent = "提交失败: " + (error.message || error); button.disabled = false; var pb = document.querySelector("#factor-mine-progress"); if (pb) pb.style.display = "none"; });
  }
  function createSubmissionKey() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    return "web-" + Date.now() + "-" + Math.random().toString(16).slice(2);
  }
  function beginTaskTracking(taskId) {
    if (activeStream) activeStream.close();
    activeTaskId = taskId;
    streamTaskStatus(taskId);
  }
  function streamTaskStatus(taskId) {
    if (typeof EventSource !== "function") {
      pollTaskStatus(taskId);
      return;
    }
    var source;
    try {
      source = new EventSource(
        "/api/factors/task_stream?id=" + encodeURIComponent(taskId)
      );
    } catch (_error) {
      pollTaskStatus(taskId);
      return;
    }
    activeStream = source;
    var fallbackStarted = false;
    function fallback() {
      if (fallbackStarted || activeTaskId !== taskId) return;
      fallbackStarted = true;
      source.close();
      if (activeStream === source) activeStream = null;
      pollTaskStatus(taskId);
    }
    function receive(event) {
      if (activeTaskId !== taskId) {
        source.close();
        return;
      }
      try {
        renderTaskStatus(JSON.parse(event.data));
      } catch (_error) {
        fallback();
      }
    }
    source.addEventListener("connected", receive);
    source.addEventListener("progress", receive);
    source.addEventListener("done", receive);
    source.onerror = fallback;
  }
  function pollTaskStatus(taskId) {
    if (activeTaskId !== taskId) return;
    API.get('/api/factors/mine/status?id=' + encodeURIComponent(taskId))
      .then(function(task) {
        if (!task || activeTaskId !== taskId) return;
        renderTaskStatus(task);
        if (activeTaskId === taskId) {
          setTimeout(function() { pollTaskStatus(taskId); }, 1000);
        }
      }).catch(function(error) {
        var status = document.querySelector("#factor-mine-status");
        if (status) status.textContent = "轮询失败: " + (error.message || error);
        finishMining(0);
      });
  }
  function renderTaskStatus(task) {
    var status = document.querySelector("#factor-mine-status");
    var progress = Math.round((task.progress || 0) * 100);
    setTaskMetadata(task);
    if (task.status === "pending" || task.status === "running" || task.status === "cancelling") {
      setProgress(progress);
      if (status) {
        status.textContent = task.status === "cancelling"
          ? "正在取消任务... " + progress + "%"
          : "任务进行中... " + progress + "%";
      }
      return;
    }
    if (task.status === "completed") {
      setProgress(100);
      var result = task.result || {};
      var candidateCount = Number(result.candidate_count || 0);
      var saved = result.saved_count != null
        ? Number(result.saved_count) : (result.saved || []).length;
      if (status) {
        status.textContent = result.candidate_count != null
          ? "已完成，生成 " + candidateCount + " 个研究候选"
          : "已完成，保存了 " + saved + " 个因子";
      }
      refreshFactorLists();
      if (result.run_id && result.candidate_count != null) {
        renderResearchCandidates(result);
      }
      finishMining(2000);
      return;
    }
    if (task.status === "failed") {
      if (status) status.textContent = "任务失败: " + (task.error || "未知错误");
      finishMining(0);
      return;
    }
    if (task.status === "cancelled") {
      if (status) status.textContent = "任务已取消";
      finishMining(0);
      return;
    }
    if (task.status === "interrupted") {
      if (status) status.textContent = "服务重启，任务已中断，请重新提交";
      finishMining(0);
    }
  }
  function setTaskMetadata(task) {
    var stage = document.querySelector("#factor-mine-stage");
    var budget = document.querySelector("#factor-mine-budget");
    var history = Array.isArray(task.stage_history) ? task.stage_history : [];
    var labels = history.map(function(event) {
      return stageLabels[event.stage] || event.stage;
    }).filter(Boolean);
    if (stage) {
      var current = stageLabels[task.stage] || task.stage || "等待提交";
      stage.textContent = "阶段: " + current + (
        labels.length ? " · " + labels.join(" → ") : ""
      );
    }
    if (budget) {
      var names = {
        population_size: "种群", max_generations: "代数",
        n_jobs: "worker", max_factors: "候选",
      };
      var values = [];
      Object.keys(names).forEach(function(key) {
        if (task.budget && task.budget[key] != null) {
          values.push(names[key] + " " + task.budget[key]);
        }
      });
      budget.textContent = values.length ? "夜间预算: " + values.join(" · ") : "";
    }
  }
  function setProgress(percent) {
    var fill = document.querySelector("#factor-mine-progress-fill");
    var text = document.querySelector("#factor-mine-progress-text");
    var bar = document.querySelector('[role="progressbar"][aria-label="挖掘任务进度"]');
    if (fill) fill.style.width = percent + "%";
    if (text) text.textContent = percent + "%";
    if (bar) bar.setAttribute("aria-valuenow", String(percent));
  }
  function finishMining(hideDelay) {
    activeTaskId = null;
    if (activeStream) {
      activeStream.close();
      activeStream = null;
    }
    var button = document.querySelector("#factor-mine-run");
    if (button) button.disabled = false;
    var hide = function() {
      var bar = document.querySelector("#factor-mine-progress");
      if (bar) bar.style.display = "none";
    };
    if (hideDelay > 0) setTimeout(hide, hideDelay); else hide();
  }
  function loadResearchRun() {
    var runId = readText("factor-research-run-id");
    var status = document.querySelector("#factor-research-status");
    if (!runId) {
      if (status) status.textContent = "Run ID 必填";
      return;
    }
    if (status) status.textContent = "查询中...";
    API.get("/api/factors/research/run?run_id=" + encodeURIComponent(runId))
      .then(function(record) {
        renderResearchCandidates(record);
        if (status) {
          status.textContent = "已加载 " + (record.candidates || []).length + " 个候选";
        }
      }).catch(function(error) {
        if (status) status.textContent = "查询失败: " + (error.message || error);
      });
  }
  function renderResearchCandidates(record) {
    var table = document.querySelector("#factor-research-candidates");
    var input = document.querySelector("#factor-research-run-id");
    if (!table) return;
    selectedResearchCandidate = null;
    var detail = document.querySelector("#factor-research-detail");
    if (detail) detail.classList.add("hidden");
    if (input) input.value = record.run_id || "";
    table.replaceChildren();
    var head = document.createElement("thead");
    var header = document.createElement("tr");
    ["表达式", "方法", "OOS ICIR", "综合分", "晋级状态", "操作"].forEach(function(text) {
      var cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = text;
      header.appendChild(cell);
    });
    head.appendChild(header);
    table.appendChild(head);
    var body = document.createElement("tbody");
    var candidates = Array.isArray(record.candidates) ? record.candidates : [];
    if (!candidates.length) {
      var empty = document.createElement("tr");
      var cell = document.createElement("td");
      cell.colSpan = 6;
      cell.className = "hint";
      cell.textContent = "暂无研究候选";
      empty.appendChild(cell);
      body.appendChild(empty);
    }
    candidates.forEach(function(candidate) {
      var row = document.createElement("tr");
      var oos = (candidate.validation || {}).oos || {};
      [
        candidate.expression || candidate.candidate_id || "",
        candidate.method || "",
        formatMetric(oos.icir),
        formatMetric(oos.composite_score),
        candidate.promotion_status || "research_only",
      ].forEach(function(value) {
        var cell = document.createElement("td");
        cell.textContent = String(value);
        row.appendChild(cell);
      });
      var action = document.createElement("td");
      var inspect = document.createElement("button");
      inspect.type = "button";
      inspect.className = "btn";
      inspect.textContent = "查看";
      inspect.addEventListener("click", function() {
        selectResearchCandidate(record.run_id, candidate.candidate_id);
      });
      action.appendChild(inspect);
      row.appendChild(action);
      body.appendChild(row);
    });
    table.appendChild(body);
  }
  function formatMetric(value) {
    if (value == null || value === "") return "-";
    var number = Number(value);
    return Number.isFinite(number) ? number.toFixed(4) : "-";
  }
  function selectResearchCandidate(runId, candidateId) {
    var status = document.querySelector("#factor-research-status");
    if (status) status.textContent = "加载候选证据...";
    API.get(
      "/api/factors/research/candidate?run_id=" + encodeURIComponent(runId) +
      "&candidate_id=" + encodeURIComponent(candidateId)
    ).then(function(detail) {
      renderResearchCandidate(detail);
      if (status) status.textContent = "候选证据已加载";
    }).catch(function(error) {
      if (status) status.textContent = "候选查询失败: " + (error.message || error);
    });
  }
  function setEvidence(id, pairs) {
    var element = document.querySelector("#" + id);
    if (!element) return;
    element.textContent = pairs.map(function(pair) {
      return pair[0] + ": " + (pair[1] == null || pair[1] === "" ? "-" : pair[1]);
    }).join("\n");
  }
  function renderResearchCandidate(detail) {
    var container = document.querySelector("#factor-research-detail");
    var candidate = detail.candidate || {};
    var lineage = detail.lineage || {};
    var snapshot = detail.data_snapshot || {};
    var family = detail.trial_family || {};
    var trial = family.trial || {};
    var oos = detail.oos || {};
    var lifecycle = detail.lifecycle || {};
    selectedResearchCandidate = {
      run_id: detail.run_id,
      candidate_id: candidate.candidate_id,
      expected_version: lifecycle.lifecycle_version,
    };
    if (container) container.classList.remove("hidden");
    setEvidence("factor-research-expression", [
      ["ID", candidate.candidate_id], ["表达式", candidate.expression],
    ]);
    setEvidence("factor-research-lineage", [
      ["父因子", (lineage.parent_ids || []).join(", ")],
      ["AST", lineage.ast_hash], ["假设", lineage.hypothesis],
    ]);
    setEvidence("factor-research-snapshot", [
      ["快照", snapshot.snapshot_id], ["截止", snapshot.as_of],
      ["股票池", snapshot.universe_id], ["数据指纹", snapshot.data_fingerprint],
    ]);
    setEvidence("factor-research-trials", [
      ["试验族", family.trial_family], ["试验数", family.n_trials],
      ["总求值", family.n_evaluations], ["覆盖", family.coverage_status],
      ["绑定试验", trial.trial_id || candidate.trial_id],
    ]);
    setEvidence("factor-research-oos", [
      ["IC", formatMetric(oos.ic_mean)], ["ICIR", formatMetric(oos.icir)],
      ["p 值", formatMetric(oos.p_value)],
      ["稳定性", formatMetric(oos.stability)],
      ["综合分", formatMetric(oos.composite_score)],
      ["样本", oos.n_samples != null ? oos.n_samples : oos.n_periods],
    ]);
    setEvidence("factor-research-cost", [
      ["实际求值", (detail.cost || {}).evaluations],
      ["口径", (detail.cost || {}).metric],
    ]);
    setEvidence("factor-research-relations", [[
      "记录", (detail.relations || []).length
        ? JSON.stringify(detail.relations) : "暂无关系记录",
    ]]);
    setEvidence("factor-research-lifecycle", [
      ["状态", lifecycle.lifecycle_state], ["版本", lifecycle.lifecycle_version],
      ["晋级", candidate.promotion_status],
      ["阻断", (candidate.promotion_blocks || []).join(", ")],
    ]);
    var button = document.querySelector("#factor-research-promote");
    var eligible = candidate.promotion_status === "simulation_eligible" &&
      lifecycle.lifecycle_state === "research";
    if (button) {
      button.classList.toggle("hidden", !eligible);
      button.disabled = false;
    }
    var promotionStatus = document.querySelector("#factor-research-promote-status");
    if (promotionStatus) {
      promotionStatus.textContent = eligible ? "" : "当前候选不可晋级模拟";
    }
  }
  function promoteResearchCandidate() {
    if (!selectedResearchCandidate) return;
    var button = document.querySelector("#factor-research-promote");
    var status = document.querySelector("#factor-research-promote-status");
    if (button) button.disabled = true;
    if (status) status.textContent = "晋级中...";
    API.post("/api/factors/research/promote", {
      run_id: selectedResearchCandidate.run_id,
      candidate_id: selectedResearchCandidate.candidate_id,
      target: "simulation",
      expected_version: selectedResearchCandidate.expected_version,
    }).then(function(detail) {
      renderResearchCandidate(detail);
      if (status) status.textContent = "已晋级模拟";
    }).catch(function(error) {
      if (button) button.disabled = false;
      if (status) status.textContent = "晋级失败: " + (error.message || error);
    });
  }
  function refreshFactorLists() {
    if (window.loadFactors) window.loadFactors();
    if (window.loadFactorLeaderboard) window.loadFactorLeaderboard();
    if (window.loadFactorCorrelation) window.loadFactorCorrelation();
  }
  document.addEventListener("DOMContentLoaded", function() {
    var navigationButton = document.querySelector('[data-view="factors"]');
    if (navigationButton) { navigationButton.addEventListener("click", function() { setTimeout(initFactorMining, 50); }); }
    if (document.querySelector("#view-factors.active")) initFactorMining();
  });
})();
