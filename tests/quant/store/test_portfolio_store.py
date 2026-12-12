"""直测 quant.store.portfolio_store（此前 0% 覆盖）。

覆盖：快照 upsert/查询/最新、持仓 upsert/查询/历史、成交写入与过滤、
统计摘要。用临时 DuckDB 文件，不触碰 deploy/data。
"""
from datetime import datetime, timedelta

import pytest

# duckdb is a declared runtime dependency but is not installed in every
# environment; skip cleanly where it is missing instead of erroring at import.
duckdb = pytest.importorskip("duckdb")

from quant.store.portfolio_store import PortfolioStore  # noqa: E402


@pytest.fixture()
def store(tmp_path):
    s = PortfolioStore(str(tmp_path / "portfolio.duckdb"))
    yield s
    s.close()


def _holdings():
    return [
        {"code": "600519", "name": "贵州茅台", "shares": 100, "cost": 1600.0,
         "price": 1700.0, "value": 170000.0, "pnl": 10000.0, "pnl_pct": 6.25,
         "day_pct": 1.2},
        {"code": "000001", "name": "平安银行", "shares": 500, "cost": 10.0,
         "price": 11.0, "value": 5500.0, "pnl": 500.0, "pnl_pct": 10.0,
         "day_pct": -0.5},
    ]


class TestSnapshots:
    def test_upsert_and_get_snapshot(self, store):
        store.upsert_snapshot("2026-01-02", 175500.0, 500.0, 175000.0,
                              5500.0, 3.2, _holdings())
        snap = store.get_snapshot("2026-01-02")
        assert snap is not None
        assert snap["date"] == "2026-01-02"
        assert snap["total_value"] == pytest.approx(175500.0)
        assert snap["cash"] == pytest.approx(500.0)
        # holdings 必须被反序列化为列表
        assert isinstance(snap["holdings"], list)
        assert len(snap["holdings"]) == 2
        assert snap["holdings"][0]["code"] == "600519"

    def test_get_snapshot_missing_returns_none(self, store):
        assert store.get_snapshot("1999-01-01") is None

    def test_upsert_snapshot_is_idempotent_per_date(self, store):
        store.upsert_snapshot("2026-01-02", 100.0, 100.0, 0.0, 0.0, 0.0, [])
        store.upsert_snapshot("2026-01-02", 200.0, 50.0, 150.0, 5.0, 1.0, _holdings())
        snaps = store.get_snapshots()
        assert len(snaps) == 1                    # 同日期只有一行
        assert snaps[0]["total_value"] == pytest.approx(200.0)

    def test_get_snapshots_range_and_order(self, store):
        for d, v in [("2026-01-01", 100.0), ("2026-01-02", 110.0), ("2026-01-03", 120.0)]:
            store.upsert_snapshot(d, v, 0.0, v, 0.0, 0.0, [])
        got = store.get_snapshots(start="2026-01-02")
        dates = [r["date"] for r in got]
        assert dates == ["2026-01-03", "2026-01-02"]      # DESC
        got2 = store.get_snapshots(end="2026-01-02")
        assert [r["date"] for r in got2] == ["2026-01-02", "2026-01-01"]
        assert len(store.get_snapshots(limit=1)) == 1

    def test_get_latest_snapshot(self, store):
        assert store.get_latest_snapshot() is None
        store.upsert_snapshot("2026-01-01", 1.0, 0.0, 1.0, 0.0, 0.0, [])
        store.upsert_snapshot("2026-02-01", 2.0, 0.0, 2.0, 0.0, 0.0, [])
        latest = store.get_latest_snapshot()
        assert latest["date"] == "2026-02-01"
        assert isinstance(latest["holdings"], list)


class TestPositions:
    def test_upsert_and_get_positions_sorted_by_value(self, store):
        store.upsert_positions("2026-01-02", _holdings())
        rows = store.get_positions("2026-01-02")
        assert len(rows) == 2
        assert [r["code"] for r in rows] == ["600519", "000001"]   # value DESC
        assert rows[0]["shares"] == 100

    def test_upsert_positions_replaces_same_date_code(self, store):
        store.upsert_positions("2026-01-02", _holdings())
        store.upsert_positions("2026-01-02", [
            {"code": "600519", "name": "贵州茅台", "shares": 200, "cost": 1600.0,
             "price": 1700.0, "value": 340000.0, "pnl": 20000.0, "pnl_pct": 6.25,
             "day_pct": 1.2},
        ])
        rows = store.get_positions("2026-01-02")
        assert len(rows) == 2                                     # 仍是两行
        maotai = [r for r in rows if r["code"] == "600519"][0]
        assert maotai["shares"] == 200                            # 被替换

    def test_get_positions_empty(self, store):
        assert store.get_positions("1999-01-01") == []

    def test_get_position_history(self, store):
        store.upsert_positions("2026-01-01", _holdings())
        store.upsert_positions("2026-01-02", _holdings())
        hist = store.get_position_history("600519")
        assert [r["date"] for r in hist] == ["2026-01-02", "2026-01-01"]   # DESC
        assert store.get_position_history("不存在") == []


class TestTrades:
    def _trade(self, **kw):
        base = {"date": "2026-01-02", "code": "600519", "name": "贵州茅台",
                "action": "buy", "shares": 100, "price": 1700.0,
                "amount": 170000.0, "fee": 51.0, "strategy": "multi_factor",
                "run_id": "run-1"}
        base.update(kw)
        return base

    def test_insert_trade_returns_rowid(self, store):
        first = store.insert_trade(self._trade())
        second = store.insert_trade(self._trade(code="000001"))
        assert isinstance(first, int)
        assert second > first                      # 自增

    def test_get_trades_filters(self, store):
        store.insert_trade(self._trade())
        store.insert_trade(self._trade(code="000001", date="2026-01-03"))
        assert len(store.get_trades()) == 2
        assert len(store.get_trades(code="600519")) == 1
        assert len(store.get_trades(start="2026-01-03")) == 1
        assert store.get_trades(code="不存在") == []

    def test_get_trades_by_run(self, store):
        store.insert_trade(self._trade(run_id="run-A"))
        store.insert_trade(self._trade(run_id="run-B"))
        assert len(store.get_trades_by_run("run-A")) == 1
        assert store.get_trades_by_run("run-X") == []

    def test_default_fee_is_zero(self, store):
        t = self._trade()
        t.pop("fee")
        store.insert_trade(t)
        rows = store.get_trades()
        assert rows[0]["fee"] == 0


class TestSummaryStats:
    def test_summary_without_data(self, store):
        stats = store.get_summary_stats(days=30)
        assert stats["start_value"] is None
        assert stats["current_value"] == 0
        assert stats["period_return_pct"] == 0

    def test_summary_period_return(self, store):
        today = datetime.now().strftime("%Y-%m-%d")
        old = (datetime.now() - timedelta(days=5)).strftime("%Y-%m-%d")
        store.upsert_snapshot(old, 100000.0, 0.0, 100000.0, 0.0, 0.0, [])
        store.upsert_snapshot(today, 110000.0, 0.0, 110000.0, 10000.0, 10.0, [])
        stats = store.get_summary_stats(days=30)
        assert stats["start_value"] == pytest.approx(100000.0)
        assert stats["current_value"] == pytest.approx(110000.0)
        assert stats["period_return_pct"] == pytest.approx(10.0)
        assert stats["total_pnl"] == pytest.approx(10000.0)
