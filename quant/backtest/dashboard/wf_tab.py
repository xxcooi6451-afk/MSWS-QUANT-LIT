"""Walk-Forward tab rendering."""
from __future__ import annotations

from typing import Any

from .svg import _render_equity_svg
from .theme import _esc, _fmt_pct, _fmt_val


def _wf_metrics(wf_result: object | None) -> dict[str, Any]:
    if wf_result is None:
        return {}
    try:
        return {
            "total_return": getattr(wf_result, "total_return", 0.0),
            "annualized_return": getattr(wf_result, "annualized_return", 0.0),
            "max_drawdown": getattr(wf_result, "max_drawdown", 0.0),
            "sharpe_ratio": getattr(wf_result, "sharpe_ratio", 0.0),
            "dsr": getattr(wf_result, "dsr", 0.0),
            "psr": getattr(wf_result, "psr", 0.0),
            "num_folds": getattr(wf_result, "num_folds", 0),
        }
    except Exception:
        return {}


def _wf_summary_cards(metrics: dict[str, Any]) -> str:
    if not metrics:
        return '<div class="placeholder">No Walk-Forward data</div>'
    tr = metrics.get("total_return", 0.0)
    tr_class = "positive" if tr >= 0 else "negative"
    return f"""
    <div class=\"card-grid\">
        <div class=\"card\"><h3>Total Return</h3><p class=\"value {tr_class}\">{_fmt_pct(tr)}</p></div>
        <div class=\"card\"><h3>Annualized</h3><p class=\"value\">{_fmt_pct(metrics.get("annualized_return"))}</p></div>
        <div class=\"card\"><h3>Max DD</h3><p class=\"value negative\">{_fmt_pct(metrics.get("max_drawdown"))}</p></div>
        <div class=\"card\"><h3>Sharpe</h3><p class=\"value\">{_fmt_val(metrics.get("sharpe_ratio"), 2)}</p></div>
        <div class=\"card\"><h3>DSR</h3><p class=\"value\">{_fmt_val(metrics.get("dsr"), 3)}</p></div>
        <div class=\"card\"><h3>PSR</h3><p class=\"value\">{_fmt_val(metrics.get("psr"), 3)}</p></div>
    </div>
    """


def _wf_dsr_badge(dsr: float) -> str:
    if dsr >= 0.9:
        cls, label = "badge-excellent", "Excellent"
    elif dsr >= 0.7:
        cls, label = "badge-good", "High"
    elif dsr >= 0.5:
        cls, label = "badge-watch", "Medium"
    else:
        cls, label = "badge-poor", "Low"
    return f'<span class="badge {cls}">DSR: {dsr:.3f} ({label})</span>'


def _wf_config_html(wf_result: object | None, metrics: dict[str, Any]) -> str:
    if wf_result is None:
        return ""
    config = getattr(wf_result, "config", None)
    if not config:
        return ""
    return f"""
    <div class="config-panel">
        <h4>Configuration</h4>
        <table class="config-table">
            <tr><td>Train Window</td><td>{getattr(config, "train_window", "N/A")}</td></tr>
            <tr><td>Validate Window</td><td>{getattr(config, "validate_window", "N/A")}</td></tr>
            <tr><td>Test Window</td><td>{getattr(config, "test_window", "N/A")}</td></tr>
            <tr><td>Step</td><td>{getattr(config, "step", "N/A")}</td></tr>
            <tr><td>Min Train Size</td><td>{getattr(config, "min_train_size", "N/A")}</td></tr>
            <tr><td>Folds</td><td>{metrics.get("num_folds", "N/A")}</td></tr>
        </table>
    </div>
    """


def _wf_fold_table(folds: list[object]) -> str:
    if not folds:
        return "<p class=\"placeholder\">No fold details</p>"

    rows = []
    for i, fold in enumerate(folds):
        train_start = _esc(getattr(fold, "train_start", "N/A"))
        train_end = _esc(getattr(fold, "train_end", "N/A"))
        test_start = _esc(getattr(fold, "test_start", "N/A"))
        test_end = _esc(getattr(fold, "test_end", "N/A"))
        train_ret = _fmt_pct(getattr(fold, "train_return", None))
        test_ret = _fmt_pct(getattr(fold, "test_return", None))
        sharpe = _fmt_val(getattr(fold, "sharpe", None), 2)
        rows.append(f"""
        <tr>
            <td>{i+1}</td>
            <td>{train_start} - {train_end}</td>
            <td>{test_start} - {test_end}</td>
            <td>{train_ret}</td>
            <td>{test_ret}</td>
            <td>{sharpe}</td>
        </tr>
        """)

    return f"""
    <table class="fold-table">
        <thead><tr><th>#</th><th>Train Period</th><th>Test Period</th><th>Train Ret</th><th>Test Ret</th><th>Sharpe</th></tr></thead>
        <tbody>{"".join(rows)}</tbody>
    </table>
    """


def _wf_section(wf_result: object | None) -> str:
    metrics = _wf_metrics(wf_result)
    folds = getattr(wf_result, "folds", [])

    nav = getattr(wf_result, "nav", None)
    bench = getattr(wf_result, "benchmark_nav", None)
    equity_svg = _render_equity_svg(nav, bench) if nav else ""

    return f"""
    <div class="tab-panel" id="tab-wf">
        <h2>Walk-Forward Analysis {_wf_dsr_badge(metrics.get("dsr", 0.0))}</h2>
        {_wf_summary_cards(metrics)}
        {_wf_config_html(wf_result, metrics)}
        <div class="chart-container">
            <h3>Equity Curve</h3>
            <div class="svg-wrapper">{equity_svg}</div>
        </div>
        <div class="table-container">
            <h3>Fold Details</h3>
            {_wf_fold_table(folds)}
        </div>
    </div>
    """


def _render_wf_content(wf_result: object | None) -> str:
    return _wf_section(wf_result)


__all__ = ["_render_wf_content", "_wf_section", "_wf_metrics"]
