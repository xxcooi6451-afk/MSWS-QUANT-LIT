"""Multi-Factor Attribution tab rendering."""
from __future__ import annotations

from typing import Any

from .theme import _esc, _fmt_pct, _fmt_val


def _mfa_metrics(mfa_result: Any) -> dict[str, Any]:
    if mfa_result is None:
        return {}
    try:
        return {
            "cumulative_alpha": getattr(mfa_result, "cumulative_alpha", 0.0),
            "cumulative_total_active": getattr(mfa_result, "cumulative_total_active", 0.0),
            "cumulative_factor_contrib": getattr(mfa_result, "cumulative_factor_contrib", {}),
            "factor_names": getattr(mfa_result, "factor_names", []),
            "n_days": getattr(mfa_result, "n_days", 0),
            "start_date": getattr(mfa_result, "start_date", ""),
            "end_date": getattr(mfa_result, "end_date", ""),
        }
    except Exception:
        return {}


def _mfa_regression_info(reg: Any) -> str:
    if reg is None:
        return ""
    r2 = getattr(reg, "r2", 0.0)
    adj_r2 = getattr(reg, "adj_r2", 0.0)
    return f"<p>R^2: {r2:.4f} | Adj R^2: {adj_r2:.4f}</p>"


def _mfa_factor_rows(sorted_contribs: list[tuple[str, float]], total_abs: float) -> str:
    if not sorted_contribs:
        return "<tr><td colspan=\"4\" class=\"placeholder\">No factor contribution data</td></tr>"

    rows = []
    for name, contrib in sorted_contribs:
        pct = abs(contrib) / total_abs if total_abs > 0 else 0.0
        cls = "positive" if contrib > 0 else "negative"
        rows.append(f"""
        <tr>
            <td>{_esc(name)}</td>
            <td class=\"{cls}\">{_fmt_pct(contrib)}</td>
            <td>{_fmt_val(pct * 100, 1)}%</td>
            <td><div class=\"bar\"><div class=\"bar-fill {cls}\" style=\"width: {pct*100}%\"></div></div></td>
        </tr>
        """)
    return "".join(rows)


def _mfa_cards(metrics: dict[str, Any]) -> str:
    alpha = metrics.get("cumulative_alpha", 0.0)
    active = metrics.get("cumulative_total_active", 0.0)
    factor_total = sum(metrics.get("cumulative_factor_contrib", {}).values())
    coverage = abs(factor_total) / abs(active) if abs(active) > 1e-12 else 0.0

    return f"""
    <div class="card-grid">
        <div class="card"><h3>Cumulative Alpha</h3><p class="value {'positive' if alpha >= 0 else 'negative'}">{_fmt_pct(alpha)}</p></div>
        <div class="card"><h3>Total Active</h3><p class="value">{_fmt_pct(active)}</p></div>
        <div class="card"><h3>Factor Explained</h3><p class="value">{_fmt_pct(factor_total)}</p></div>
        <div class="card"><h3>Coverage</h3><p class="value">{_fmt_pct(coverage)}</p></div>
        <div class="card"><h3>Trading Days</h3><p class="value">{metrics.get("n_days", 0)}</p></div>
        <div class="card"><h3>Period</h3><p class="value">{_esc(metrics.get("start_date", ""))} - {_esc(metrics.get("end_date", ""))}</p></div>
    </div>
    """


def _mfa_interpretation(metrics: dict[str, Any]) -> str:
    alpha = metrics.get("cumulative_alpha", 0.0)
    contrib = metrics.get("cumulative_factor_contrib", {})
    active = metrics.get("cumulative_total_active", 0.0)
    sum(abs(v) for v in contrib.values())

    parts = []
    if abs(alpha) < 1e-9:
        parts.append("Portfolio has no significant alpha; excess returns driven by factors.")
    elif alpha > 0:
        parts.append(f"Portfolio has positive alpha (+{alpha*100:.2f}%), demonstrating stock picking skill.")
    else:
        parts.append(f"Portfolio has negative alpha ({alpha*100:.2f}%), stock picking skill weak.")

    if contrib:
        sorted_contrib = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)
        top3 = sorted_contrib[:3]
        names = ", ".join(f[0] for f in top3)
        signs = []
        for _name, val in top3:
            signs.append("positive contribution" if val > 0 else "negative drag")
        parts.append(f"Top factors: {names}, respectively {', '.join(signs)}.")

    coverage = abs(sum(contrib.values())) / abs(active) if abs(active) > 1e-12 else 0.0
    if coverage >= 0.95:
        parts.append(f"Factor coverage {coverage*100:.1f}% very high, excess returns mainly explained by factors.")
    elif coverage >= 0.7:
        parts.append(f"Factor coverage {coverage*100:.1f}% good, {alpha*100:.2f}% from stock picking alpha.")
    else:
        parts.append(f"Factor coverage only {coverage*100:.1f}%, {alpha*100:.2f}% from stock picking alpha.")

    return " ".join(parts)


def _mfa_section(metrics: dict[str, Any], reg_info: str, factor_rows: str) -> str:
    contrib = metrics.get("cumulative_factor_contrib", {})
    sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)

    return f"""
    <div class="tab-panel" id="tab-mfa">
        <h2>Multi-Factor Attribution Analysis</h2>
        {_mfa_cards(metrics)}
        <div class="chart-container">
            <h3>Factor Contribution Breakdown</h3>
            <table class="factor-table">
                <thead>
                    <tr><th>Factor</th><th>Cumulative Contribution</th><th>Share</th><th>Visualization</th></tr>
                </thead>
                <tbody>
                    {factor_rows}
                </tbody>
            </table>
        </div>
        <div class="interpretation">
            <h3>Interpretation</h3>
            <p>{_esc(_mfa_interpretation(metrics))}</p>
        </div>
        <div class="regression-info">
            <h3>Regression Diagnostics</h3>
            {reg_info}
        </div>
    </div>
    """


def _render_mfa_content(mfa_result: Any) -> str:
    metrics = _mfa_metrics(mfa_result)
    reg_info = _mfa_regression_info(getattr(mfa_result, "regression", None))
    factor_rows = _mfa_factor_rows(
        sorted(metrics.get("cumulative_factor_contrib", {}).items(), key=lambda kv: abs(kv[1]), reverse=True),
        sum(abs(v) for v in metrics.get("cumulative_factor_contrib", {}).values())
    )
    return _mfa_section(metrics, reg_info, factor_rows)


__all__ = ["_render_mfa_content", "_mfa_section", "_mfa_metrics"]
