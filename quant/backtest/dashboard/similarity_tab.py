"""K-line Similarity tab rendering."""
from __future__ import annotations

from typing import Any

from .theme import _esc, _fmt_pct, _fmt_val


def _similarity_summary_cards(stats: Any) -> str:
    if stats is None:
        return '<div class="placeholder">No similarity analysis data</div>'

    count = getattr(stats, "count", 0)
    avg_sim = _fmt_val(getattr(stats, "avg_similarity", 0.0) * 100, 1)
    max_sim = _fmt_val(getattr(stats, "max_similarity", 0.0) * 100, 1)
    min_sim = _fmt_val(getattr(stats, "min_similarity", 0.0) * 100, 1)

    return f"""
    <div class="card-grid">
        <div class="card"><h3>Match Count</h3><p class="value">{count}</p></div>
        <div class="card"><h3>Avg Similarity</h3><p class="value">{avg_sim}%</p></div>
        <div class="card"><h3>Max Similarity</h3><p class="value">{max_sim}%</p></div>
        <div class="card"><h3>Min Similarity</h3><p class="value">{min_sim}%</p></div>
    </div>
    """


def _similarity_config_html(config: dict[str, Any], results: list[Any]) -> str:
    if not config:
        return ""

    rows = []
    for k, v in config.items():
        rows.append(f"<tr><td>{_esc(k)}</td><td>{_esc(v)}</td></tr>")

    return f"""
    <div class="config-panel">
        <h4>Analysis Config</h4>
        <table class="config-table">
            {"".join(rows)}
            <tr><td>Results Count</td><td>{len(results) if results else 0}</td></tr>
        </table>
    </div>
    """


def _similarity_charts(similarity_analysis: Any) -> str:
    return "<div class=\"placeholder\">Similarity distribution chart (see interactive report)</div>"


def _similarity_common_dates(dates: list[str]) -> str:
    if not dates:
        return ""
    return f'<p class="common-dates">Common trading days: {_esc(dates[0])} - {_esc(dates[-1])} ({len(dates)} days)</p>'


def _similarity_table_rows(results: list[Any]) -> list[str]:
    rows = []
    for i, r in enumerate(results[:50]):
        date = _esc(getattr(r, "date", getattr(r, "match_date", "N/A")))
        sim = _fmt_val(getattr(r, "similarity", getattr(r, "score", 0.0)) * 100, 2)
        ret = _fmt_pct(getattr(r, "forward_return", getattr(r, "return_after", None)))
        fr = getattr(r, "forward_return", 0)
        ret_class = "positive" if fr >= 0 else "negative"
        rows.append(f"""
        <tr>
            <td>{i+1}</td>
            <td>{date}</td>
            <td>{sim}%</td>
            <td class=\"{ret_class}\">{ret}</td>
        </tr>
        """)
    return rows


def _similarity_table(results: list[Any]) -> str:
    if not results:
        return "<p class=\"placeholder\">No matching results</p>"

    rows = _similarity_table_rows(results)
    return f"""
    <table class="similarity-table">
        <thead><tr><th>#</th><th>Match Date</th><th>Similarity</th><th>Forward Return</th></tr></thead>
        <tbody>{"".join(rows)}</tbody>
    </table>
    """


def _similarity_section(
    similarity_analysis: Any,
    config: dict[str, Any] | None,
    results: list[Any],
    stats: Any
) -> str:
    return f"""
    <div class="tab-panel" id="tab-similarity">
        <h2>K-line Pattern Similarity Analysis</h2>
        {_similarity_summary_cards(stats)}
        {_similarity_config_html(config or {}, results)}
        <div class="chart-container">
            <h3>Similarity Distribution</h3>
            {_similarity_charts(similarity_analysis)}
        </div>
        {_similarity_common_dates(getattr(similarity_analysis, "common_dates", None) or [])}
        <div class="table-container">
            <h3>Top Matching Results</h3>
            {_similarity_table(results)}
        </div>
    </div>
    """


def _render_similarity_content(similarity_analysis: Any) -> str:
    config = getattr(similarity_analysis, "config", None)
    results = getattr(similarity_analysis, "results", [])
    stats = getattr(similarity_analysis, "stats", None)
    return _similarity_section(similarity_analysis, config, results, stats)


__all__ = ["_render_similarity_content", "_similarity_section"]
