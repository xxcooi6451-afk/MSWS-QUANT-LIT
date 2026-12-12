/* Factor orthogonalization preview and rendering helpers. */
(function () {
  "use strict";

  var esc = window.VibeUtils ? window.VibeUtils.esc : String;
  function setHTML(el, html) {
    if (!window.VibeUtils || typeof window.VibeUtils.setHTML !== "function") {
      throw new Error("VibeUtils.setHTML is required for safe HTML rendering");
    }
    window.VibeUtils.setHTML(el, html);
  }

  function apiPost(url, body) {
    if (window.API && typeof window.API.post === "function") {
      return window.API.post(url, body);
    }
    return fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    }).then(function (response) {
      return response.json().then(function (data) {
        if (!response.ok) {
          throw new Error(data.error || ("HTTP " + response.status));
        }
        return data;
      });
    });
  }

  function previewOrthogonalize(factorNames, options) {
    options = options || {};
    var payload = {
      names: factorNames,
      method: options.method || "ic_pca",
      persist: options.persist === true,
      standardize: options.standardize !== false
    };
    if (options.nComponents !== undefined && options.nComponents !== null) {
      payload.n_components = options.nComponents;
    }
    if (options.icirThreshold !== undefined) {
      payload.icir_threshold = options.icirThreshold;
    }
    return apiPost("/api/factors/orthogonalize", payload).then(function (data) {
      if (!data || !data.ok) {
        throw new Error((data && data.error) || "正交化预览失败");
      }
      return data;
    });
  }

  function renderOrthogonalizePreview(data) {
    var el = document.querySelector("#em-orthogonalize-preview");
    if (!el) return;
    if (!data || !data.components || !data.components.length) {
      setHTML(el, '<div class="hint">暂无正交化预览数据</div>');
      return;
    }

    var methodLabel = data.method === "ic_pca"
      ? "IC-PCA（按 |ICIR| 加权）"
      : "PCA（标准主成分）";
    var html = "<h4>正交化预览（" + esc(methodLabel) + "）</h4>";
    html += '<div class="cards">';
    html += '<div class="card"><div class="card-label">方法</div><div class="card-value">' +
      esc(methodLabel) + "</div></div>";
    html += '<div class="card"><div class="card-label">源因子数</div><div class="card-value">' +
      (data.source_factors ? data.source_factors.length : 0) + "</div></div>";
    html += '<div class="card"><div class="card-label">主成分数</div><div class="card-value">' +
      data.components.length + "</div></div></div>";

    html += '<h4 class="ortho-section-title">主成分解释方差</h4>';
    html += '<div class="table-wrap"><table><thead><tr><th>主成分</th>' +
      "<th>解释方差比</th><th>累计解释方差</th></tr></thead><tbody>";
    var cumulative = 0;
    data.components.forEach(function (component) {
      cumulative += Number(component.explained_variance_ratio || 0);
      html += "<tr><td><code>" + esc(component.name) + "</code></td><td>" +
        Number(component.explained_variance_ratio || 0).toFixed(4) + "</td><td>" +
        cumulative.toFixed(4) + "</td></tr>";
    });
    html += "</tbody></table></div>";

    html += '<h4 class="ortho-section-title">载荷矩阵（因子 × 主成分）</h4>';
    html += '<div class="table-wrap"><table><thead><tr><th>因子名</th>';
    data.components.forEach(function (component) {
      html += "<th>" + esc(component.name.split("@")[0]) + "</th>";
    });
    html += "</tr></thead><tbody>";
    var allFactors = new Set();
    data.components.forEach(function (component) {
      Object.keys(component.loadings || {}).forEach(function (name) {
        allFactors.add(name);
      });
    });
    Array.from(allFactors).sort().forEach(function (factorName) {
      html += "<tr><td><code>" + esc(factorName) + "</code></td>";
      data.components.forEach(function (component) {
        var value = Number((component.loadings || {})[factorName] || 0);
        var className = value > 0.5 ? "up" : (value < -0.5 ? "down" : "");
        html += '<td class="' + className + '">' + value.toFixed(4) + "</td>";
      });
      html += "</tr>";
    });
    html += "</tbody></table></div>";

    if (data.recipe) {
      html += '<details class="ortho-recipe"><summary>查看可复现配方</summary><pre>' +
        esc(JSON.stringify(data.recipe, null, 2)) + "</pre></details>";
    }
    if (data.persisted && data.persisted.length) {
      html += '<h4 class="ortho-section-title">已落库因子</h4><ul>';
      data.persisted.forEach(function (item) {
        html += "<li><code>" + esc(item.name) + "</code></li>";
      });
      html += "</ul>";
    }
    setHTML(el, html);
  }

  window.previewOrthogonalize = previewOrthogonalize;
  window.renderOrthogonalizePreview = renderOrthogonalizePreview;
})();
