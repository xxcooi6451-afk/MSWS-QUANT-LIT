"""Dashboard HTML layout components."""
from __future__ import annotations

from .theme import _C, _esc


def _html_head(title: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{_esc(title)}</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif; background: {_C['bg']}; color: #1a1a2e; line-height: 1.6; }}
        .container {{ max-width: 1400px; margin: 0 auto; padding: 20px; }}

        .dashboard-header {{ background: linear-gradient(135deg, {_C['primary']}, {_C['secondary']}); color: white; padding: 30px; border-radius: 12px; margin-bottom: 24px; box-shadow: 0 4px 20px rgba(42,53,128,0.3); }}
        .dashboard-header h1 {{ font-size: 1.8rem; font-weight: 600; margin-bottom: 8px; }}
        .dashboard-header .subtitle {{ opacity: 0.9; font-size: 0.95rem; }}

        .tab-bar {{ display: flex; gap: 4px; margin-bottom: 24px; background: {_C['white']}; padding: 4px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); flex-wrap: wrap; }}
        .tab-btn {{ flex: 1; min-width: 120px; padding: 12px 20px; border: none; background: transparent; color: {_C['neutral']}; font-size: 0.9rem; font-weight: 500; cursor: pointer; border-radius: 8px; transition: all 0.2s; }}
        .tab-btn:hover {{ background: {_C['bg']}; color: {_C['primary']}; }}
        .tab-btn.active {{ background: {_C['primary']}; color: white; box-shadow: 0 2px 8px rgba(42,53,128,0.3); }}

        .tab-panel {{ display: none; animation: fadeIn 0.3s ease; }}
        .tab-panel.active {{ display: block; }}
        @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(8px); }} to {{ opacity: 1; transform: translateY(0); }} }}

        .card-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }}
        .card {{ background: {_C['white']}; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); border: 1px solid {_C['border']}; }}
        .card h3 {{ font-size: 0.8rem; color: {_C['neutral']}; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 8px; }}
        .card .value {{ font-size: 1.5rem; font-weight: 600; }}
        .card .value.positive {{ color: {_C['accent']}; }}
        .card .value.negative {{ color: {_C['negative']}; }}

        .table-container {{ background: {_C['white']}; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); overflow: hidden; margin-bottom: 24px; }}
        table {{ width: 100%; border-collapse: collapse; }}
        th, td {{ padding: 12px 16px; text-align: left; border-bottom: 1px solid {_C['border']}; }}
        th {{ background: {_C['bg']}; color: {_C['primary']}; font-weight: 600; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.5px; }}
        tr:last-child td {{ border-bottom: none; }}
        tr:hover td {{ background: {_C['bg']}; }}
        td.positive {{ color: {_C['accent']}; font-weight: 500; }}
        td.negative {{ color: {_C['negative']}; font-weight: 500; }}

        .chart-container {{ background: {_C['white']}; border-radius: 10px; padding: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); margin-bottom: 24px; }}
        .chart-container h3 {{ color: {_C['primary']}; margin-bottom: 16px; font-size: 1.1rem; }}
        .svg-wrapper {{ width: 100%; overflow-x: auto; }}
        .svg-wrapper svg {{ width: 100%; height: auto; }}

        .config-panel {{ background: {_C['white']}; border-radius: 10px; padding: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); margin-bottom: 24px; }}
        .config-panel h4 {{ color: {_C['primary']}; margin-bottom: 12px; }}
        .config-table td {{ padding: 8px 16px; color: {_C['neutral']}; }}
        .config-table td:first-child {{ color: {_C['primary']}; font-weight: 500; }}

        .interpretation {{ background: {_C['white']}; border-radius: 10px; padding: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); margin-bottom: 24px; border-left: 4px solid {_C['accent']}; }}
        .interpretation h3 {{ color: {_C['primary']}; margin-bottom: 12px; }}
        .interpretation p {{ color: {_C['neutral']}; line-height: 1.8; }}

        .regression-info {{ background: {_C['bg']}; border-radius: 8px; padding: 16px; margin-top: 16px; }}

        .badge {{ display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; margin-left: 12px; vertical-align: middle; }}
        .badge-excellent {{ background: {_C['accent']}; color: white; }}
        .badge-good {{ background: {_C['accent_warm']}; color: white; }}
        .badge-watch {{ background: #ffc107; color: #1a1a2e; }}
        .badge-poor {{ background: {_C['negative']}; color: white; }}

        .summary-section {{ background: {_C['white']}; border-radius: 10px; padding: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.05); margin-bottom: 20px; }}
        .summary-section h3 {{ color: {_C['primary']}; margin-bottom: 16px; padding-bottom: 8px; border-bottom: 2px solid {_C['border']}; }}

        .bar {{ height: 8px; background: {_C['border']}; border-radius: 4px; overflow: hidden; }}
        .bar-fill {{ height: 100%; border-radius: 4px; transition: width 0.3s; }}
        .bar-fill.positive {{ background: {_C['accent']}; }}
        .bar-fill.negative {{ background: {_C['negative']}; }}

        .placeholder {{ text-align: center; padding: 60px 20px; color: {_C['neutral']}; font-size: 1.1rem; }}

        .common-dates {{ color: {_C['neutral']}; font-size: 0.9rem; margin: 12px 0; }}

        .dashboard-footer {{ text-align: center; padding: 24px; color: {_C['neutral']}; font-size: 0.85rem; border-top: 1px solid {_C['border']}; margin-top: 40px; }}

        @media (max-width: 768px) {{
            .container {{ padding: 12px; }}
            .dashboard-header h1 {{ font-size: 1.4rem; }}
            .tab-btn {{ padding: 10px 12px; font-size: 0.8rem; }}
            .card {{ padding: 16px; }}
            th, td {{ padding: 8px 12px; font-size: 0.85rem; }}
        }}
    </style>
</head>
<body>
    <div class="container">
"""


def _dashboard_header(title: str, subtitle: str = "") -> str:
    return f"""
    <header class="dashboard-header">
        <h1>{_esc(title)}</h1>
        <div class="subtitle">{_esc(subtitle)}</div>
    </header>
    """


def _dashboard_tab_bar() -> str:
    tabs = [
        ("summary", "Summary", "📊"),
        ("wf", "Walk-Forward", "📈"),
        ("mfa", "MFA", "🔬"),
        ("strategy", "Strategies", "⚔️"),
        ("similarity", "Similarity", "🔍"),
    ]
    btns = []
    for i, (tid, label, icon) in enumerate(tabs):
        active = " active" if i == 0 else ""
        btns.append(f'<button class="tab-btn{active}" data-tab="{tid}">{icon} {label}</button>')
    return f'<nav class="tab-bar" role="tablist">{"".join(btns)}</nav>'


def _dashboard_tab_content() -> str:
    tabs = ["summary", "wf", "mfa", "strategy", "similarity"]
    panels = []
    for i, tid in enumerate(tabs):
        active = " active" if i == 0 else ""
        panels.append(f'<div class="tab-panel{active}" id="tab-{tid}" role="tabpanel"></div>')
    return f'<main class="tab-content">{"".join(panels)}</main>'


def _dashboard_footer(timestamp: str) -> str:
    return f"""
    <footer class="dashboard-footer">
        Generated: {_esc(timestamp)} | vibe-trading Quantitative Research Platform
    </footer>
    </div>  <!-- container -->
"""


def _dashboard_script() -> str:
    return """
    <script>
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const tabId = btn.dataset.tab;
                document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
                document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
                btn.classList.add('active');
                document.getElementById('tab-' + tabId).classList.add('active');
            });
        });

        document.addEventListener('keydown', (e) => {
            if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
                const activeBtn = document.querySelector('.tab-btn.active');
                const buttons = Array.from(document.querySelectorAll('.tab-btn'));
                const idx = buttons.indexOf(activeBtn);
                const nextIdx = e.key === 'ArrowRight' ? (idx + 1) % buttons.length : (idx - 1 + buttons.length) % buttons.length;
                buttons[nextIdx].click();
                buttons[nextIdx].focus();
            }
        });

        window.addEventListener('resize', () => {
            document.querySelectorAll('.svg-wrapper svg').forEach(svg => {
                svg.style.width = '100%';
                svg.style.height = 'auto';
            });
        });
    </script>
    </body>
    </html>
"""


__all__ = [
    "_html_head", "_dashboard_header", "_dashboard_tab_bar",
    "_dashboard_tab_content", "_dashboard_footer", "_dashboard_script",
]
