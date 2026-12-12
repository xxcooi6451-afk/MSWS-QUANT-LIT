"""Compatibility entrypoint for Brinson and backtest report generation.

Rendering is split into focused layers:

- ``report_common``: safety, formatting, and chart-data extraction
- ``report_html``: HTML rendering
- ``report_markdown``: Markdown rendering
- ``report_pdf``: PDF rendering
- ``report_backtest``: plain backtest-run adapters
- ``report_cli``: command-line orchestration

The report footer intentionally keeps the KnownBiases contract visible here:
已知偏差与局限 includes 清算风险, T+1 限制, 滑点模型, 除权除息, and
价格限制. The rendered HTML and plain-backtest Markdown include the same five
items so reports and structured run records stay aligned.
"""
from __future__ import annotations

import sys

from quant.backtest.report_backtest import (
    generate_backtest_html,
    generate_backtest_markdown,
)
from quant.backtest.report_cli import _validate_run_id, main
from quant.backtest.report_common import (
    _extract_chart_data,
    _result_to_dict,
    _running_product,
    _safe_html,
    _safe_path,
    _safe_text,
)
from quant.backtest.report_html import (
    generate_html,
)
from quant.backtest.report_markdown import generate_markdown
from quant.backtest.report_pdf import (
    generate_pdf,
)

__all__ = [
    "generate_html",
    "generate_markdown",
    "generate_pdf",
    "generate_backtest_html",
    "generate_backtest_markdown",
    "main",
    "_safe_text",
    "_safe_html",
    "_safe_path",
    "_running_product",
    "_extract_chart_data",
    "_result_to_dict",
    "_validate_run_id",
]

if __name__ == "__main__":
    sys.exit(main())
