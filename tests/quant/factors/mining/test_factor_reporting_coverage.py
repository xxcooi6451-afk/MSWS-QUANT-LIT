"""Report rendering / persistence paths left uncovered by the library tests.

Covers ``FactorReporter._df_to_md`` (including expression pipe escaping) and the
``save_markdown`` / ``save_html`` writers, which create their parent directory.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from quant.factors.mining.factor_library import FactorStorage
from quant.factors.mining.factor_library.reporting import FactorReporter


def test_df_to_md_handles_empty_frame():
    assert FactorReporter._df_to_md(pd.DataFrame()) == "_无数据_"


def test_df_to_md_escapes_pipes_in_expressions():
    frame = pd.DataFrame([{
        "name": "mom",
        "status": "strong",
        "icir": 0.5,
        "stability": 0.6,
        "expression": "ts_mean(close|volume)",
    }])

    rendered = FactorReporter._df_to_md(frame)

    assert "`ts_mean(close\\|volume)`" in rendered
    assert rendered.startswith("| ")
    assert rendered.count("\n") == 2  # header + separator + one row


def test_save_markdown_and_html_create_missing_parent_dirs(tmp_path):
    storage = FactorStorage(str(tmp_path / "report.db"))
    try:
        reporter = FactorReporter(storage)
        md_path = tmp_path / "nested" / "deep" / "report.md"
        html_path = tmp_path / "nested" / "deep" / "report.html"

        assert reporter.save_markdown(str(md_path)) == str(md_path)
        assert reporter.save_html(str(html_path)) == str(html_path)

        assert md_path.read_text(encoding="utf-8").startswith("# ")
        assert "html" in html_path.read_text(encoding="utf-8").lower()
    finally:
        storage.close()
