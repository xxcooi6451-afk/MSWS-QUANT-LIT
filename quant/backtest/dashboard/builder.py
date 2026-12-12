"""Dashboard main builder and unified entry point."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from .layout import (
    _dashboard_footer,
    _dashboard_header,
    _dashboard_script,
    _dashboard_tab_bar,
    _html_head,
)
from .mfa_tab import _render_mfa_content
from .sections import _render_summary_content
from .similarity_tab import _render_similarity_content
from .strategy_tab import _render_strategy_content
from .wf_tab import _render_wf_content


def _build_html(
    title: str,
    subtitle: str,
    wf_result: object | None,
    mfa_result: object | None,
    strategy_runs: list[object] | None,
    similarity_analysis: object | None,
) -> str:
    parts = []

    parts.append(_html_head(title))
    parts.append(_dashboard_header(title, subtitle))
    parts.append(_dashboard_tab_bar())

    # Pre-render all panels for no-JS compatibility
    summary_html = _render_summary_content(wf_result, mfa_result, strategy_runs, similarity_analysis)
    parts.append(f'<div class="tab-panel active" id="tab-summary">{summary_html}</div>')

    wf_html = _render_wf_content(wf_result)
    parts.append(wf_html.replace('id="tab-wf"', 'id="tab-wf" style="display:none"'))

    mfa_html = _render_mfa_content(mfa_result)
    parts.append(mfa_html.replace('id="tab-mfa"', 'id="tab-mfa" style="display:none"'))

    strat_html = _render_strategy_content(strategy_runs)
    parts.append(strat_html.replace('id="tab-strategy"', 'id="tab-strategy" style="display:none"'))

    sim_html = _render_similarity_content(similarity_analysis)
    parts.append(sim_html.replace('id="tab-similarity"', 'id="tab-similarity" style="display:none"'))

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    parts.append(_dashboard_footer(timestamp))
    parts.append(_dashboard_script())

    return "\n".join(parts)


def render_unified_dashboard(
    wf_result: object | None = None,
    mfa_result: object | None = None,
    strategy_runs: list[object] | None = None,
    similarity_analysis: object | None = None,
    title: str = "Quantitative Backtest Dashboard",
    subtitle: str = "Walk-Forward | Multi-Factor Attribution | Strategy Comparison | K-line Similarity",
    output_path: Path | str | None = None,
) -> str:
    """
    Render unified HTML dashboard.

    Args:
        wf_result: WalkForwardResult object (optional)
        mfa_result: MultiFactorAttributionResult object (optional)
        strategy_runs: List of strategy backtest results (optional)
        similarity_analysis: K-line similarity analysis result (optional)
        title: Page title
        subtitle: Page subtitle
        output_path: Output file path (optional, writes to file if provided)

    Returns:
        HTML string
    """
    html = _build_html(title, subtitle, wf_result, mfa_result, strategy_runs, similarity_analysis)

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")

    return html


def render_dashboard(
    wf_result: object | None = None,
    mfa_result: object | None = None,
    strategy_runs: list[object] | None = None,
    similarity_analysis: object | None = None,
    *,
    title: str = "Quantitative Backtest Dashboard",
    subtitle: str = "Walk-Forward | Multi-Factor Attribution | Strategy Comparison | K-line Similarity",
    output_path: Path | str | None = None,
) -> str:
    """Legacy compatibility interface."""
    return render_unified_dashboard(wf_result, mfa_result, strategy_runs, similarity_analysis, title, subtitle, output_path)


__all__ = [
    "render_unified_dashboard", "render_dashboard", "_build_html",
]
