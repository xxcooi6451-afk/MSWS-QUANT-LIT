"""ML selection controls must drive the production portfolio request contract."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "deploy" / "frontend" / "js" / "backtest.js"
VIEW = ROOT / "deploy" / "frontend" / "views" / "app.html"


def _run_js(scenario: str) -> dict[str, object]:
    script = r"""
const fs = require('fs');
const vm = require('vm');

class ClassList {
  constructor(hidden = false) { this.values = new Set(hidden ? ['hidden'] : []); }
  toggle(name, force) {
    if (force) this.values.add(name); else this.values.delete(name);
  }
  add(name) { this.values.add(name); }
  remove(name) { this.values.delete(name); }
  contains(name) { return this.values.has(name); }
}
class Element {
  constructor(value = '') {
    this.value = value;
    this.disabled = false;
    this.textContent = '';
    this.classList = new ClassList();
  }
  addEventListener() {}
}

const elements = new Map();
function element(id) {
  if (!elements.has(id)) elements.set(id, new Element());
  return elements.get(id);
}
const values = {
  'bt-engine': 'portfolio',
  'bt-portfolio-mode': 'ml_selection',
  'bt-code': '',
  'bt-codes': 'AAA,BBB',
  'bt-start': '2024-01-01',
  'bt-end': '2025-12-31',
  'bt-cash': '1000000',
  'bt-fee': '0.03',
  'bt-slip': '0.1',
  'bt-ml-factor-ids': 'mom_20, vol_20，rsi_14',
  'bt-ml-model': 'ridge',
  'bt-ml-horizon': '5',
  'bt-ml-train-window': '120',
  'bt-ml-purge': '5',
  'bt-ml-min-samples': '60',
  'bt-ml-rebalance': 'W',
  'bt-ml-topn': '3',
  'bt-ml-max-weight': '0.2',
  'bt-ml-weighting': 'risk_parity',
};
for (const [id, value] of Object.entries(values)) element(id).value = value;

const posted = [];
const toasts = [];
const context = {
  console,
  document: {addEventListener() {}, querySelector() { return {click() {}}; }},
  window: {VibeUtils: {setHTML(el, html) { el.html = html; }}},
  $: selector => element(selector.slice(1)),
  API: {
    get: async () => ({}),
    post: async (path, body) => {
      posted.push({path, body});
      throw new Error('stop after capturing request');
    },
  },
  toast: message => toasts.push(message),
  esc: String,
  fmt: String,
  pctCls: () => '',
  drawLine() {},
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);

(async () => {
  const scenario = process.argv[2];
  if (scenario === 'visibility') {
    context.syncBtEngine();
    const visibleForMl = !element('bt-ml-extra').classList.contains('hidden');
    element('bt-portfolio-mode').value = 'equal_weight';
    context.syncBtEngine();
    const hiddenForEqualWeight = element('bt-ml-extra').classList.contains('hidden');
    process.stdout.write(JSON.stringify({visibleForMl, hiddenForEqualWeight}));
    return;
  }
  if (scenario === 'diagnostics') {
    context.renderMlDiagnostics({
      model: 'ridge',
      factor_ids: ['mom_20', 'vol_20'],
      horizon: 5,
      train_window_bars: 120,
      min_train_samples: 60,
      rebalances: [{
        date: '2025-01-06', n_train: 120, n_pred: 2,
        selected: ['AAA', 'BBB'], scores: {AAA: 0.2, BBB: 0.1},
      }],
      run_manifest: {fingerprint: 'manifest-fingerprint'},
    });
    const visible = !element('bt-ml-panel').classList.contains('hidden');
    const summary = element('bt-ml-summary').textContent;
    const table = element('bt-ml-diagnostics').html;
    context.renderMlDiagnostics(null);
    const hiddenWithoutDiagnostics =
      element('bt-ml-panel').classList.contains('hidden');
    process.stdout.write(JSON.stringify({
      visible, summary, table, hiddenWithoutDiagnostics,
    }));
    return;
  }
  if (scenario === 'missing_factors') element('bt-ml-factor-ids').value = ' , ';
  if (scenario === 'assembled_conflict') element('bt-assembled').value = 'demo';
  await context.runBacktest();
  process.stdout.write(JSON.stringify({posted, toasts}));
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
"""
    result = subprocess.run(
        ["node", "-e", script, str(FRONTEND), scenario],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
    )
    return json.loads(result.stdout)


def test_ml_selection_controls_exist_in_backtest_view() -> None:
    view = VIEW.read_text(encoding="utf-8")
    frontend = FRONTEND.read_text(encoding="utf-8")

    assert '<option value="ml_selection">' in view
    for control in (
        "bt-ml-extra",
        "bt-ml-factor-ids",
        "bt-ml-model",
        "bt-ml-horizon",
        "bt-ml-train-window",
        "bt-ml-purge",
        "bt-ml-min-samples",
        "bt-ml-rebalance",
        "bt-ml-topn",
        "bt-ml-max-weight",
        "bt-ml-weighting",
    ):
        assert f'id="{control}"' in view
    for control in ("bt-ml-panel", "bt-ml-summary", "bt-ml-diagnostics"):
        assert f'id="{control}"' in view
    assert "renderMlDiagnostics(r.ml_diagnostics)" in frontend


def test_ml_controls_follow_portfolio_mode() -> None:
    assert _run_js("visibility") == {
        "visibleForMl": True,
        "hiddenForEqualWeight": True,
    }


def test_ml_diagnostics_render_training_rebalances_and_manifest() -> None:
    result = _run_js("diagnostics")

    assert result["visible"] is True
    assert result["hiddenWithoutDiagnostics"] is True
    assert "ridge" in result["summary"]
    assert "mom_20" in result["summary"]
    assert "manifest-fingerprint" in result["summary"]
    assert "2025-01-06" in result["table"]
    assert "120" in result["table"]
    assert "AAA, BBB" in result["table"]


def test_ml_selection_builds_complete_production_portfolio_payload() -> None:
    result = _run_js("valid")

    assert len(result["posted"]) == 1
    request = result["posted"][0]
    assert request["path"] == "/api/backtest"
    body = request["body"]
    assert body["engine_version"] == "portfolio"
    assert body["portfolio"]["codes"] == ["AAA", "BBB"]
    assert body["portfolio"]["mode"] == "ml_selection"
    assert body["portfolio"]["ml"] == {
        "factor_ids": ["mom_20", "vol_20", "rsi_14"],
        "model_name": "ridge",
        "horizon": 5,
        "train_window_bars": 120,
        "purge_bars": 5,
        "min_train_samples": 60,
        "rebalance_freq": "W",
        "top_n": 3,
        "max_weight": 0.2,
        "weighting": "risk_parity",
    }


def test_ml_selection_rejects_empty_factor_ids_before_posting() -> None:
    result = _run_js("missing_factors")

    assert result["posted"] == []
    assert any("因子" in message for message in result["toasts"])


def test_ml_selection_rejects_conflicting_assembled_strategy() -> None:
    result = _run_js("assembled_conflict")

    assert result["posted"] == []
    assert any("装配策略" in message for message in result["toasts"])


def test_mobile_layout_does_not_leave_backtest_form_beside_fixed_sidebar() -> None:
    css = (ROOT / "deploy" / "frontend" / "common.css").read_text(
        encoding="utf-8"
    )

    assert "@media (max-width: 800px)" in css
    assert "#app-main { flex-direction: column; }" in css
    assert "#main {" in css
    assert "max-width: 100%;" in css
    assert ".form-grid { grid-template-columns: minmax(0, 1fr); }" in css
