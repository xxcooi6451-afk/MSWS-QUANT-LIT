"""Dashboard package unified exports."""
from __future__ import annotations

from .builder import render_dashboard, render_unified_dashboard
from .layout import (
    _dashboard_footer,
    _dashboard_header,
    _dashboard_script,
    _dashboard_tab_bar,
    _dashboard_tab_content,
    _html_head,
)
from .mfa_tab import _mfa_metrics, _mfa_section, _render_mfa_content
from .sections import _render_summary_content
from .similarity_tab import _render_similarity_content, _similarity_section
from .strategy_tab import _render_strategy_content
from .svg import _EquityScale, _nav_to_chart_json, _render_equity_svg
from .theme import _C, _esc, _esc_json, _fmt_pct, _fmt_val
from .wf_tab import _render_wf_content, _wf_metrics, _wf_section

__all__ = [
    "render_unified_dashboard", "render_dashboard",
    "_C", "_esc", "_esc_json", "_fmt_pct", "_fmt_val",
    "_EquityScale", "_render_equity_svg", "_nav_to_chart_json",
    "_render_wf_content", "_wf_section", "_wf_metrics",
    "_render_mfa_content", "_mfa_section", "_mfa_metrics",
    "_render_strategy_content",
    "_render_similarity_content", "_similarity_section",
    "_render_summary_content",
    "_html_head", "_dashboard_header", "_dashboard_tab_bar", "_dashboard_tab_content", "_dashboard_footer", "_dashboard_script",
]
