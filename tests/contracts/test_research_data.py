"""Contracts for research data providers: news, fundamentals, macro."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from quant.data.research.fundamentals import (
    FundamentalMetrics,
    fetch_fundamentals,
    fetch_fundamentals_detailed,
)
from quant.data.research.fundamentals import (
    _clear_cache as _clear_fund_cache,
)
from quant.data.research.macro import (
    MacroIndicators,
    fetch_macro_indicators,
    fetch_macro_indicators_detailed,
)
from quant.data.research.macro import (
    _clear_cache as _clear_macro_cache,
)
from quant.data.research.news import (
    NewsItem,
    fetch_recent_news,
    fetch_recent_news_detailed,
)
from quant.data.research.news import (
    _clear_cache as _clear_news_cache,
)


@pytest.fixture(autouse=True)
def _clean_caches():
    _clear_news_cache()
    _clear_fund_cache()
    _clear_macro_cache()
    yield
    _clear_news_cache()
    _clear_fund_cache()
    _clear_macro_cache()


class TestNewsItem:
    def test_frozen(self):
        item = NewsItem(title="T", source="S", published_at="2024-01-01")
        with pytest.raises(AttributeError):
            item.title = "X"

    def test_defaults(self):
        item = NewsItem(title="T", source="S", published_at="D")
        assert item.url == ""
        assert item.sentiment == 0.0


class TestFetchNews:
    def test_mock_fetcher(self):
        def mock_fetch(_symbol):
            return [
                {"新闻标题": "Good news", "文章来源": "Reuters",
                 "发布时间": "2024-01-02", "新闻链接": "http://a"},
                {"新闻标题": "Bad news", "文章来源": "Bloomberg",
                 "发布时间": "2024-01-01", "新闻链接": "http://b"},
            ]

        items = fetch_recent_news("600519", fetcher=mock_fetch)
        assert len(items) == 2
        assert items[0].title == "Good news"  # newest first
        assert items[0].source == "Reuters"

    def test_cache_hit(self):
        call_count = [0]

        def mock_fetch(_symbol):
            call_count[0] += 1
            return [{"新闻标题": "News", "文章来源": "S", "发布时间": "2024-01-01"}]

        fetch_recent_news("600519", fetcher=mock_fetch)
        fetch_recent_news("600519", fetcher=mock_fetch)
        assert call_count[0] == 1  # second call hits cache

    def test_dataframe_fetcher(self):
        frame = pd.DataFrame([{
            "新闻标题": "Good news", "文章来源": "Reuters",
            "发布时间": "2026-01-30", "新闻链接": "http://a",
        }])

        items = fetch_recent_news_detailed(
            "600519", fetcher=lambda _symbol: frame,
            as_of=date(2026, 1, 31),
        )

        assert items.status == "ok"
        assert items.data is not None and items.data[0].title == "Good news"

    def test_failure_returns_empty(self):
        def bad_fetch(_symbol):
            raise ConnectionError("network down")

        items = fetch_recent_news("600519", fetcher=bad_fetch)
        assert items == []

    def test_empty_fetcher(self):
        items = fetch_recent_news("600519", fetcher=lambda _s: [])
        assert items == []

    def test_detailed_result_distinguishes_failure_empty_stale_and_ok(self):
        def bad_fetch(_symbol):
            raise ConnectionError("network down")

        failed = fetch_recent_news_detailed(
            "600519", fetcher=bad_fetch, as_of=date(2026, 1, 31),
        )
        empty = fetch_recent_news_detailed(
            "000001", fetcher=lambda _symbol: [], as_of=date(2026, 1, 31),
        )
        stale = fetch_recent_news_detailed(
            "000002",
            fetcher=lambda _symbol: [{
                "新闻标题": "Old", "发布时间": "2025-12-01",
            }],
            as_of=date(2026, 1, 31),
        )
        fresh = fetch_recent_news_detailed(
            "000003",
            fetcher=lambda _symbol: [{
                "新闻标题": "Fresh", "发布时间": "2026-01-30",
            }],
            as_of=date(2026, 1, 31),
        )

        assert failed.status == "source_unavailable"
        assert empty.status == "empty"
        assert stale.status == "stale"
        assert fresh.status == "ok"
        assert fresh.data is not None and fresh.data[0].title == "Fresh"


class TestFundamentalMetrics:
    def test_frozen(self):
        m = FundamentalMetrics(
            symbol="600519", pe_ratio=30.0, pb_ratio=10.0, roe=25.0,
            revenue_growth=15.0, debt_to_equity=20.0, report_date="2024-Q3",
        )
        with pytest.raises(AttributeError):
            m.symbol = "X"


class TestFetchFundamentals:
    def test_mock_fetcher(self):
        def mock_fetch(_symbol):
            return [{
                "市盈率(动态)": "35.5", "市净率": "11.2",
                "净资产收益率(%)": "28.0", "营收同比增长率(%)": "18.5",
                "资产负债率(%)": "22.1", "报告期": "2024-09-30",
            }]

        result = fetch_fundamentals("600519", fetcher=mock_fetch)
        assert result is not None
        assert result.pe_ratio == pytest.approx(35.5)
        assert result.roe == pytest.approx(28.0)
        assert result.report_date == "2024-09-30"

    def test_empty_returns_none(self):
        assert fetch_fundamentals("600519", fetcher=lambda _s: []) is None

    def test_dataframe_fetcher(self):
        frame = pd.DataFrame([{
            "市盈率(动态)": "12", "市净率": "1.5",
            "净资产收益率(%)": "18", "营收同比增长率(%)": "20",
            "资产负债率(%)": "30", "报告期": "2025-12-31",
        }])

        result = fetch_fundamentals_detailed(
            "600519", fetcher=lambda _symbol: frame,
            as_of=date(2026, 1, 31),
        )

        assert result.status == "ok"
        assert result.data is not None and result.data.roe == 18.0

    def test_current_akshare_schema_and_chronological_order(self):
        rows = [
            {"日期": "2026-06-30", "净资产收益率(%)": 17.72,
             "主营业务收入增长率(%)": 1.47, "资产负债率(%)": 15.19},
            {"日期": "2026-09-30", "净资产收益率(%)": 23.77,
             "主营业务收入增长率(%)": 1.96, "资产负债率(%)": 11.90},
        ]

        result = fetch_fundamentals_detailed(
            "600519", fetcher=lambda _symbol: rows,
            as_of=date(2026, 11, 21),
        )

        assert result.status == "ok"
        assert result.data is not None
        assert result.data.report_date == "2026-09-30"
        assert result.data.roe == 23.77
        assert result.data.revenue_growth == 1.96
        assert result.data.debt_to_equity == 11.90

    def test_failure_returns_none(self):
        def bad_fetch(_symbol):
            raise ConnectionError("down")
        assert fetch_fundamentals("600519", fetcher=bad_fetch) is None

    def test_detailed_result_distinguishes_failure_empty_stale_and_ok(self):
        def row(report_date):
            return [{
                "市盈率(动态)": "12", "市净率": "1.5",
                "净资产收益率(%)": "18", "营收同比增长率(%)": "20",
                "资产负债率(%)": "30", "报告期": report_date,
            }]

        def bad_fetch(_symbol):
            raise ConnectionError("down")

        failed = fetch_fundamentals_detailed(
            "600519", fetcher=bad_fetch, as_of=date(2026, 1, 31),
        )
        empty = fetch_fundamentals_detailed(
            "000001", fetcher=lambda _symbol: [], as_of=date(2026, 1, 31),
        )
        stale = fetch_fundamentals_detailed(
            "000002", fetcher=lambda _symbol: row("2024-01-01"),
            as_of=date(2026, 1, 31),
        )
        fresh = fetch_fundamentals_detailed(
            "000003", fetcher=lambda _symbol: row("2025-12-31"),
            as_of=date(2026, 1, 31),
        )

        assert failed.status == "source_unavailable"
        assert empty.status == "empty"
        assert stale.status == "stale"
        assert fresh.status == "ok"
        assert fresh.data is not None and fresh.data.pe_ratio == 12.0


class TestMacroIndicators:
    def test_frozen(self):
        m = MacroIndicators(cpi_yoy=0.5, pmi=50.1, lpr_1y=3.45,
                            usd_cny=7.1, date="2024-09")
        with pytest.raises(AttributeError):
            m.cpi_yoy = 1.0


class TestFetchMacro:
    def test_mock_fetchers(self):
        def mock_cpi():
            return [{"月份": "2024-09", "同比增长": "0.4"}]

        def mock_pmi():
            return [{"月份": "2024-09", "制造业-Large": "49.8"}]

        def mock_lpr():
            return [{"月份": "2024-09", "1年(LPR)": "3.35"}]

        result = fetch_macro_indicators(
            cpi_fetcher=mock_cpi,
            pmi_fetcher=mock_pmi,
            lpr_fetcher=mock_lpr,
        )
        assert result is not None
        assert result.cpi_yoy == pytest.approx(0.4)
        assert result.pmi == pytest.approx(49.8)
        assert result.lpr_1y == pytest.approx(3.35)

    def test_all_fail_returns_none(self):
        def bad_fetch():
            raise ConnectionError("down")

        result = fetch_macro_indicators(
            cpi_fetcher=bad_fetch,
            pmi_fetcher=bad_fetch,
            lpr_fetcher=bad_fetch,
        )
        assert result is None

    def test_dataframe_fetchers(self):
        result = fetch_macro_indicators_detailed(
            cpi_fetcher=lambda: pd.DataFrame([
                {"月份": "2026-01", "同比增长": "1.0"},
            ]),
            pmi_fetcher=lambda: pd.DataFrame([
                {"月份": "2026-01", "制造业-Large": "51.0"},
            ]),
            lpr_fetcher=lambda: pd.DataFrame([
                {"月份": "2026-01", "1年(LPR)": "3.0"},
            ]),
            as_of=date(2026, 1, 31),
        )

        assert result.status == "ok"
        assert result.data is not None and result.data.pmi == 51.0

    def test_current_akshare_schema_and_mixed_ordering(self):
        result = fetch_macro_indicators_detailed(
            cpi_fetcher=lambda: [
                {"月份": "2026年10月份", "全国-同比增长": 0.7},
                {"月份": "2026年9月份", "全国-同比增长": 0.5},
            ],
            pmi_fetcher=lambda: [
                {"月份": "2026年10月份", "制造业-指数": 49.3},
                {"月份": "2026年9月份", "制造业-指数": 49.8},
            ],
            lpr_fetcher=lambda: [
                {"TRADE_DATE": "2026-10-20", "LPR1Y": 3.0},
                {"TRADE_DATE": "2026-11-20", "LPR1Y": 3.0},
            ],
            as_of=date(2026, 11, 21),
        )

        assert result.status == "ok"
        assert result.data is not None
        assert result.data.cpi_yoy == 0.7
        assert result.data.pmi == 49.3
        assert result.data.lpr_1y == 3.0
        assert result.data.date == "2026-11-20"

    def test_detailed_result_distinguishes_failure_empty_stale_and_ok(self):
        def bad_fetch():
            raise ConnectionError("down")

        def empty_fetch():
            return []

        def rows(value_col, month):
            return lambda: [{"月份": month, value_col: "1"}]

        failed = fetch_macro_indicators_detailed(
            cpi_fetcher=bad_fetch,
            pmi_fetcher=rows("制造业-Large", "2026-01"),
            lpr_fetcher=rows("1年(LPR)", "2026-01"),
            as_of=date(2026, 1, 31),
        )
        empty = fetch_macro_indicators_detailed(
            cpi_fetcher=empty_fetch,
            pmi_fetcher=empty_fetch,
            lpr_fetcher=empty_fetch,
            as_of=date(2026, 1, 31),
        )
        stale = fetch_macro_indicators_detailed(
            cpi_fetcher=rows("同比增长", "2024-09"),
            pmi_fetcher=rows("制造业-Large", "2024-09"),
            lpr_fetcher=rows("1年(LPR)", "2024-09"),
            as_of=date(2026, 1, 31),
        )
        fresh = fetch_macro_indicators_detailed(
            cpi_fetcher=rows("同比增长", "2026-01"),
            pmi_fetcher=rows("制造业-Large", "2026-01"),
            lpr_fetcher=rows("1年(LPR)", "2026-01"),
            as_of=date(2026, 1, 31),
        )

        assert failed.status == "source_unavailable"
        assert empty.status == "empty"
        assert stale.status == "stale"
        assert fresh.status == "ok"
        assert fresh.data is not None and fresh.data.usd_cny is None
