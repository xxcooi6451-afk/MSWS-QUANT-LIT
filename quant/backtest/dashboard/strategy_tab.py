"""Strategy Comparison tab rendering."""
from __future__ import annotations

from typing import Any

from .theme import _esc, _fmt_pct, _fmt_val


def _render_strategy_content(strategy_runs: list[Any] | None) -> str:
    if not strategy_runs:
        return """
        <div class="tab-panel" id="tab-strategy">
            <h2>Strategy Comparison</h2>
            <div class="placeholder">No strategy backtest data</div>
        </div>
        """

    headers: list[str] = ["Strategy", "Total Return", "Annualized", "Max DD", "Sharpe", "Win Rate", "Profit Factor", "Trades"]

    rows = []
    for run in strategy_runs:
        name = _esc(getattr(run, "strategy_name", getattr(run, "name", "Unknown")))
        total_ret = _fmt_pct(getattr(run, "total_return", None))
        ann_ret = _fmt_pct(getattr(run, "annualized_return", None))
        max_dd = _fmt_pct(getattr(run, "max_drawdown", None))
        sharpe = _fmt_val(getattr(run, "sharpe_ratio", None), 2)
        win_rate = _fmt_pct(getattr(run, "win_rate", None))
        profit_factor = _fmt_val(getattr(run, "profit_factor", None), 2)
        n_trades = _esc(getattr(run, "n_trades", 0))

        tr = getattr(run, "total_return", 0)
        tr_class = "positive" if tr >= 0 else "negative"

        rows.append(f"""
        <tr>
            <td><strong>{name}</strong></td>
            <td class="{tr_class}">{total_ret}</td>
            <td>{ann_ret}</td>
            <td class="negative">{max_dd}</td>
            <td>{sharpe}</td>
            <td>{win_rate}</td>
            <td>{profit_factor}</td>
            <td>{n_trades}</td>
        </tr>
        """)

    table_html = f"""
    <table class="strategy-table">
        <thead><tr>{"".join(f"<th>{h}</th>" for h in headers)}</tr></thead>
        <tbody>{"".join(rows)}</tbody>
    </table>
    """

    return f"""
    <div class="tab-panel" id="tab-strategy">
        <h2>Strategy Comparison ({len(strategy_runs)} strategies)</h2>
        <div class="table-container">
            {table_html}
        </div>
    </div>
    """


__all__ = ["_render_strategy_content"]
