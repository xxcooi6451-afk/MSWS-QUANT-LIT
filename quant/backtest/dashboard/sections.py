"""Summary section rendering."""
from __future__ import annotations

from .theme import _esc, _fmt_pct, _fmt_val


def _render_summary_content(
    wf_result: object | None,
    mfa_result: object | None,
    strategy_runs: list[object] | None,
    similarity_analysis: object | None,
) -> str:
    parts = ['<div class="tab-panel" id="tab-summary"><h2>Summary</h2>']

    if wf_result:
        from .wf_tab import _wf_dsr_badge, _wf_metrics
        metrics = _wf_metrics(wf_result)
        badge = _wf_dsr_badge(metrics.get("dsr", 0.0))
        ann = _fmt_pct(metrics.get("annualized_return"))
        mdd = _fmt_pct(metrics.get("max_drawdown"))
        sharpe = _fmt_val(metrics.get("sharpe_ratio"), 2)
        dsr = _fmt_val(metrics.get("dsr"), 3)
        parts.append(f'''
        <div class="summary-section">
            <h3>Walk-Forward {badge}</h3>
            <div class="card-grid">
                <div class="card"><h3>Annualized</h3><p>{ann}</p></div>
                <div class="card"><h3>Max DD</h3><p class="negative">{mdd}</p></div>
                <div class="card"><h3>Sharpe</h3><p>{sharpe}</p></div>
                <div class="card"><h3>DSR</h3><p>{dsr}</p></div>
            </div>
        </div>
        ''')

    if mfa_result:
        from .mfa_tab import _mfa_metrics
        metrics = _mfa_metrics(mfa_result)
        alpha = metrics.get("cumulative_alpha", 0.0)
        coverage = 0.0
        active = metrics.get("cumulative_total_active", 0.0)
        factor_total = sum(metrics.get("cumulative_factor_contrib", {}).values())
        if abs(active) > 1e-12:
            coverage = abs(factor_total) / abs(active)
        alpha_cls = "positive" if alpha >= 0 else "negative"
        parts.append(f'''
        <div class="summary-section">
            <h3>Multi-Factor Attribution</h3>
            <div class="card-grid">
                <div class="card"><h3>Alpha</h3><p class="{alpha_cls}">{_fmt_pct(alpha)}</p></div>
                <div class="card"><h3>Factor Coverage</h3><p>{_fmt_pct(coverage)}</p></div>
                <div class="card"><h3>Trading Days</h3><p>{metrics.get("n_days", 0)}</p></div>
            </div>
        </div>
        ''')

    if strategy_runs:
        best = max(strategy_runs, key=lambda r: getattr(r, "sharpe_ratio", -999))
        best_name = _esc(getattr(best, "strategy_name", getattr(best, "name", "Unknown")))
        best_sharpe = _fmt_val(getattr(best, "sharpe_ratio", 0.0), 2)
        parts.append(f'''
        <div class="summary-section">
            <h3>Best Strategy</h3>
            <p><strong>{best_name}</strong> - Sharpe: {best_sharpe} ({len(strategy_runs)} strategies)</p>
        </div>
        ''')

    if similarity_analysis:
        from .similarity_tab import _similarity_summary_cards
        stats = getattr(similarity_analysis, "stats", None)
        parts.append(f'''
        <div class="summary-section">
            <h3>K-line Similarity</h3>
            {_similarity_summary_cards(stats)}
        </div>
        ''')

    if len(parts) == 1:
        parts.append('<div class="placeholder">No data available for summary</div>')

    parts.append('</div>')
    return "\n".join(parts)


__all__ = ["_render_summary_content"]
