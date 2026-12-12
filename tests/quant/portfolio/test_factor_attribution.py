"""因子归因的测试（此前 0% 覆盖）。

覆盖：买入按因子拆股数、卖出按 FIFO 消耗因子批次、盈亏拆到买入因子、
退出因子统计、未匹配/未归因量。
"""
from __future__ import annotations

import pytest

from quant.portfolio.factor_attribution import factor_pnl_attribution


def _buy(sid, date, price, qty, entry_factors=None, entry_factor=None):
    trade = {"security_id": date, "date": date, "side": "buy",
             "price": price, "qty": qty, "fee": 1.0}
    if entry_factors:
        trade["entry_factors"] = entry_factors
    elif entry_factor:
        trade["entry_factor"] = entry_factor
    return trade


def _sell(sid, price=11.0, qty=100, date="2024-01-03", exit_factor=None, exit_factors=None):
    trade = {"security_id": "A", "date": date, "side": "sell",
             "price": price, "qty": qty, "fee": 1.0}
    if exit_factors:
        trade["exit_factors"] = exit_factors
    elif exit_factor:
        trade["exit_factor"] = exit_factor
    return trade


class TestFactorAttribution:
    def test_single_entry_single_exit(self):
        trades = [
            {"security_id": "A", "date": "2024-01-02", "side": "buy",
             "price": 10.0, "qty": 100, "fee": 1.0,
             "entry_factor": "f1"},
            {"security_id": "A", "date": "2024-01-03", "side": "sell",
             "price": 12.0, "qty": 100, "fee": 1.0,
             "exit_factor": "e1"},
        ]
        res = factor_pnl_attribution(trades)
        assert res["by_entry_factor"]["f1"]["trades"] == 1
        assert res["by_entry_factor"]["f1"]["qty"] == 100.0
        assert res["by_entry_factor"]["f1"]["pnl"] == pytest.approx(198.0)
        assert res["by_exit_factor"]["e1"]["pnl"] == pytest.approx(198.0)
        assert res["total_pnl"] == pytest.approx(198.0)

    def test_weighted_entry_factors(self):
        # 入场时两个因子按 3:1 分配股数
        trades = [
            {"security_id": "A", "date": "2024-01-02", "side": "buy",
             "price": 10.0, "qty": 100, "fee": 1.0,
             "entry_factors": {"f1": 75, "f2": 25}},
            {"security_id": "A", "date": "2024-01-03", "side": "sell",
             "price": 12.0, "qty": 100, "fee": 1.0,
             "exit_factor": "e1"},
        ]
        res = factor_pnl_attribution(trades)
        assert res["by_entry_factor"]["f1"]["qty"] == 75.0
        assert res["by_entry_factor"]["f2"]["qty"] == 25.0
        # 入场费 f1: 1.0 * (75/100) = 0.75，出场费同理
        # pnl = (12-10)*75 - 0.75 - 0.75 + (12-10)*25 - 0.25 - 0.25
        #     = 150 - 1.5 + 50 - 0.5 = 198.0
        assert res["by_entry_factor"]["f1"]["pnl"] == pytest.approx(148.5)
        assert res["by_entry_factor"]["f2"]["pnl"] == pytest.approx(49.5)
        assert res["by_exit_factor"]["e1"]["pnl"] == pytest.approx(198.0)

    def test_fifo_matching_across_batches(self):
        # 两批买入（不同因子），一次卖出跨两批
        trades = [
            {"security_id": "A", "date": "2024-01-02", "side": "buy",
             "price": 10.0, "qty": 100, "fee": 1.0, "entry_factor": "f1"},
            {"security_id": "A", "date": "2024-01-03", "side": "buy",
             "price": 10.5, "qty": 50, "fee": 1.0, "entry_factor": "f2"},
            {"security_id": "A", "date": "2024-01-05", "side": "sell",
             "price": 12.0, "qty": 75, "fee": 1.0, "exit_factor": "e1"},
        ]
        res = factor_pnl_attribution(trades)
        # 先清 f1 的 75，再清 f2 的 0（因为只卖 75，f1 有 100）
        assert res["by_entry_factor"]["f1"]["qty"] == 75.0
        assert res["by_entry_factor"]["f2"]["qty"] == 0.0

    def test_fifo_matching_across_batches_continues(self):
        # 卖出量大于第一批，继续吃第二批
        trades = [
            {"security_id": "A", "date": "2024-01-02", "side": "buy",
             "price": 10.0, "qty": 100, "fee": 1.0, "entry_factor": "f1"},
            {"security_id": "A", "date": "2024-01-03", "side": "buy",
             "price": 10.5, "qty": 50, "fee": 1.0, "entry_factor": "f2"},
            {"security_id": "A", "date": "2024-01-05", "side": "sell",
             "price": 12.0, "qty": 120, "fee": 1.0, "exit_factor": "e1"},
        ]
        res = factor_pnl_attribution(trades)
        assert res["by_entry_factor"]["f1"]["qty"] == 100.0
        assert res["by_entry_factor"]["f2"]["qty"] == 20.0

    def test_three_batches_fifo(self):
        trades = [
            {"security_id": "A", "date": "2024-01-02", "side": "buy",
             "price": 10.0, "qty": 100, "fee": 1.0, "entry_factor": "f1"},
            {"security_id": "A", "date": "2024-01-03", "side": "buy",
             "price": 10.5, "qty": 50, "fee": 1.0, "entry_factor": "f2"},
            {"security_id": "A", "date": "2024-01-04", "side": "buy",
             "price": 11.0, "qty": 50, "fee": 1.0, "entry_factor": "f3"},
            {"security_id": "A", "date": "2024-01-05", "side": "sell",
             "price": 12.0, "qty": 150, "fee": 1.0, "exit_factor": "e1"},
        ]
        res = factor_pnl_attribution(trades)
        assert res["by_entry_factor"]["f1"]["qty"] == 100.0
        assert res["by_entry_factor"]["f2"]["qty"] == 50.0
        assert res["by_entry_factor"]["f3"]["qty"] == 0.0

    def test_partial_sell_fifo(self):
        # 买入 200 股，分两次卖出
        trades = [
            {"security_id": "A", "date": "2024-01-02", "side": "buy",
             "price": 10.0, "qty": 200, "fee": 1.0, "entry_factor": "f1"},
            {"security_id": "A", "date": "2024-01-03", "side": "sell",
             "price": 11.0, "qty": 50, "fee": 1.0, "exit_factor": "e1"},
            {"security_id": "A", "date": "2024-01-04", "side": "sell",
             "price": 12.0, "qty": 150, "fee": 1.0, "exit_factor": "e2"},
        ]
        res = factor_pnl_attribution(trades)
        assert res["by_entry_factor"]["f1"]["qty"] == 200.0
        assert res["by_exit_factor"]["e1"]["qty"] == 50.0
        assert res["by_exit_factor"]["e2"]["qty"] == 150.0

    def test_exit_factor_weighted(self):
        # 卖出时两个出场因子按 3:2 分配
        trades = [
            {"security_id": "A", "date": "2024-01-02", "side": "buy",
             "price": 10.0, "qty": 100, "fee": 1.0, "entry_factor": "f1"},
            {"security_id": "A", "date": "2024-01-03", "side": "sell",
             "price": 12.0, "qty": 100, "fee": 1.0,
             "exit_factors": {"e1": 60, "e2": 40}},
        ]
        res = factor_pnl_attribution(trades)
        assert res["by_exit_factor"]["e1"]["qty"] == 60.0
        assert res["by_exit_factor"]["e2"]["qty"] == 40.0

    def test_unmatched_sell_recorded(self):
        # 卖出时没仓位，记入 unmatched
        trades = [
            {"security_id": "A", "date": "2024-01-03", "side": "sell",
             "price": 10.0, "qty": 100, "fee": 1.0, "exit_factor": "e1"},
        ]
        res = factor_pnl_attribution(trades)
        assert res["unmatched_qty"] == 100.0

    def test_unattributed_when_no_entry_factor(self):
        # 买入没带因子，卖出有因子，归因到 unattributed
        trades = [
            {"security_id": "A", "date": "2024-01-02", "side": "buy",
             "price": 10.0, "qty": 100, "fee": 1.0},
            {"security_id": "A", "date": "2024-01-03", "side": "sell",
             "price": 11.0, "qty": 100, "fee": 1.0, "exit_factor": "e1"},
        ]
        res = factor_pnl_attribution(trades)
        assert res["unattributed_qty"] == 100.0
        assert res["by_entry_factor"] == {}

    def test_sorted_by_date(self):
        # 输入乱序也能正确按日期排序
        trades = [
            {"security_id": "A", "date": "2024-01-03", "side": "sell",
             "price": 12.0, "qty": 100, "fee": 1.0, "exit_factor": "e1"},
            {"security_id": "A", "date": "2024-01-02", "side": "buy",
             "price": 10.0, "qty": 100, "fee": 1.0, "entry_factor": "f1"},
        ]
        res = factor_pnl_attribution(trades)
        assert res["by_entry_factor"]["f1"]["pnl"] == pytest.approx(198.0)
