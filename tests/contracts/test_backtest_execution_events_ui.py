"""Rejected and cancelled portfolio orders must be visible in backtest results."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "deploy" / "frontend" / "js" / "backtest.js"
VIEW = ROOT / "deploy" / "frontend" / "views" / "app.html"


def _render_execution_events() -> dict[str, object]:
    script = r"""
const fs = require('fs');
const vm = require('vm');

class ClassList {
  constructor() { this.values = new Set(); }
  add(name) { this.values.add(name); }
  remove(name) { this.values.delete(name); }
  contains(name) { return this.values.has(name); }
  toggle(name, force) {
    if (force) this.values.add(name); else this.values.delete(name);
  }
}
class Element {
  constructor() {
    this.value = '';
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
const context = {
  console,
  document: {addEventListener() {}, querySelector() { return {click() {}}; }},
  window: {VibeUtils: {setHTML(el, html) { el.html = html; }}},
  $: selector => element(selector.slice(1)),
  API: {get: async () => ({}), post: async () => ({})},
  toast() {},
  esc: value => String(value)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;'),
  fmt: String,
  pctCls: () => '',
  drawLine() {},
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);
context.renderExecutionEvents({
  rejected: [{
    date: '2025-01-06', security_id: 'AAA', plugin: 'position_cap',
    reason: '<b>position_cap</b>',
  }],
  cancelled: [{
    cancelled_at: '2025-01-07T09:30:00', security_id: 'BBB', direction: 1,
    reason: 'insufficient_cash',
  }],
});
const visible = !element('bt-execution-events-panel').classList.contains('hidden');
const summary = element('bt-execution-events-summary').textContent;
const table = element('bt-execution-events').html;
context.renderExecutionEvents({rejected: [], cancelled: []});
const hiddenWhenEmpty =
  element('bt-execution-events-panel').classList.contains('hidden');
process.stdout.write(JSON.stringify({visible, summary, table, hiddenWhenEmpty}));
"""
    result = subprocess.run(
        ["node", "-e", script, str(FRONTEND)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
    )
    return json.loads(result.stdout)


def test_execution_event_controls_are_wired_into_backtest_results() -> None:
    view = VIEW.read_text(encoding="utf-8")
    frontend = FRONTEND.read_text(encoding="utf-8")

    for control in (
        "bt-execution-events-panel",
        "bt-execution-events-summary",
        "bt-execution-events",
    ):
        assert f'id="{control}"' in view
    assert "renderExecutionEvents(r)" in frontend


def test_execution_events_render_rejections_cancellations_and_escape_html() -> None:
    result = _render_execution_events()

    assert result["visible"] is True
    assert result["hiddenWhenEmpty"] is True
    assert result["summary"] == "风控拒单 1 笔｜执行撤单 1 笔"
    for expected in (
        "2025-01-06",
        "AAA",
        "position_cap",
        "2025-01-07T09:30:00",
        "BBB",
        "买入",
        "insufficient_cash",
    ):
        assert expected in result["table"]
    assert "<b>position_cap</b>" not in result["table"]
    assert "&lt;b&gt;position_cap&lt;/b&gt;" in result["table"]
