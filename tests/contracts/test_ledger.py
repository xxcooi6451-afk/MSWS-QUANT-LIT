"""A1 Ledger 子包契约测试。

口径（见 docs/superpowers/specs/2026-09-12-a1-ledger-design.md）：
  - 多标的现金池；qty >= 0（A 股无做空）
  - 买入校现金（qty*price + commission <= cash），卖出校持仓
  - mark_to_market 不触碰现金；I1 equity == cash + market_value
  - snapshot() 字段与 PerformanceEngine 兼容；只读
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from quant.events import Fill  # noqa: E402
from quant.ledger import Ledger, LedgerViolation  # noqa: E402


def _fill(fid, sid, side, qty, price, fee=0.0, time='2024-01-02 09:30:00'):
    return Fill(fill_id=fid, run_id='r1', order_id='o-' + fid,
                fill_time=time, fill_price=price, quantity=qty,
                commission=fee, security_id=sid, side=side,
                direction=1 if side == 'buy' else -1)


class TestInit:
    def test_initial_state(self):
        led = Ledger(100000.0)
        snap = led.snapshot()
        assert snap['cash'] == 100000.0
        assert snap['market_value'] == 0.0
        assert snap['equity'] == 100000.0
        assert snap['realized_pnl'] == 0.0
        assert snap['positions'] == {}

    def test_negative_cash_rejected(self):
        with pytest.raises(LedgerViolation):
            Ledger(-1.0)


class TestApplyFill:
    def test_buy_reduces_cash_by_price_and_fee(self):
        led = Ledger(100000.0)
        led.apply_fill(_fill('f1', 'AAA', 'buy', 1000, 10.0, fee=3.0))
        snap = led.snapshot()
        assert snap['cash'] == pytest.approx(100000.0 - 10000.0 - 3.0)
        assert snap['positions']['AAA']['qty'] == 1000
        assert snap['positions']['AAA']['avg_cost'] == pytest.approx(10.0)

    def test_buy_insufficient_cash_rejected(self):
        led = Ledger(5000.0)
        with pytest.raises(LedgerViolation):
            led.apply_fill(_fill('f1', 'AAA', 'buy', 1000, 10.0))

    def test_buy_exact_cash_allowed(self):
        led = Ledger(10003.0)
        led.apply_fill(_fill('f1', 'AAA', 'buy', 1000, 10.0, fee=3.0))
        assert led.snapshot()['cash'] == pytest.approx(0.0)

    def test_avg_cost_on_pyramid(self):
        led = Ledger(100000.0)
        led.apply_fill(_fill('f1', 'AAA', 'buy', 100, 10.0))
        led.apply_fill(_fill('f2', 'AAA', 'buy', 100, 12.0))
        pos = led.snapshot()['positions']['AAA']
        assert pos['qty'] == 200
        assert pos['avg_cost'] == pytest.approx(11.0)

    def test_sell_realizes_pnl_and_releases_cash(self):
        led = Ledger(100000.0)
        led.apply_fill(_fill('f1', 'AAA', 'buy', 1000, 10.0, fee=3.0))
        led.apply_fill(_fill('f2', 'AAA', 'sell', 400, 12.0, fee=1.5,
                             time='2024-01-03 09:30:00'))
        snap = led.snapshot()
        # 现金：-10003 + 4800 - 1.5
        assert snap['cash'] == pytest.approx(100000.0 - 10003.0 + 4800.0 - 1.5)
        # 已实现盈亏（净额）：(12-10)*400 - 卖出费 1.5 ；买入费按 3*(400/1000) 摊入卖出成本
        assert snap['realized_pnl'] == pytest.approx(800.0 - 1.5 - 3.0 * 0.4)
        assert snap['positions']['AAA']['qty'] == 600

    def test_sell_without_position_rejected(self):
        led = Ledger(100000.0)
        with pytest.raises(LedgerViolation):
            led.apply_fill(_fill('f1', 'AAA', 'sell', 100, 10.0))

    def test_sell_exceeding_qty_rejected(self):
        led = Ledger(100000.0)
        led.apply_fill(_fill('f1', 'AAA', 'buy', 100, 10.0))
        with pytest.raises(LedgerViolation):
            led.apply_fill(_fill('f2', 'AAA', 'sell', 101, 10.0,
                                 time='2024-01-03 09:30:00'))

    def test_full_close_resets_position(self):
        led = Ledger(100000.0)
        led.apply_fill(_fill('f1', 'AAA', 'buy', 100, 10.0))
        led.apply_fill(_fill('f2', 'AAA', 'sell', 100, 11.0,
                             time='2024-01-03 09:30:00'))
        pos = led.snapshot()['positions']['AAA']
        assert pos['qty'] == 0
        assert pos['avg_cost'] == 0.0
        assert abs(pos.get('last_price', 0.0)) == 0.0  # 平仓后价格残留清零

    def test_multi_security_independent(self):
        led = Ledger(100000.0)
        led.apply_fill(_fill('f1', 'AAA', 'buy', 100, 10.0))
        led.apply_fill(_fill('f2', 'BBB', 'buy', 50, 20.0,
                             time='2024-01-03 09:30:00'))
        snap = led.snapshot()
        assert snap['positions']['AAA']['qty'] == 100
        assert snap['positions']['BBB']['qty'] == 50
        assert snap['cash'] == pytest.approx(100000.0 - 1000.0 - 1000.0)

    def test_nonpositive_price_rejected(self):
        led = Ledger(100000.0)
        with pytest.raises(LedgerViolation):
            led.apply_fill(_fill('f1', 'AAA', 'buy', 100, 0.0))


class TestMarkToMarket:
    def test_mark_updates_value_not_cash(self):
        led = Ledger(100000.0)
        led.apply_fill(_fill('f1', 'AAA', 'buy', 1000, 10.0))
        cash_before = led.snapshot()['cash']
        led.mark_to_market('AAA', 12.0, date='2024-01-02')
        snap = led.snapshot()
        assert snap['cash'] == cash_before
        assert snap['market_value'] == pytest.approx(12000.0)
        assert snap['equity'] == pytest.approx(cash_before + 12000.0)
        assert snap['unrealized_pnl'] == pytest.approx(2000.0)

    def test_mark_unknown_security_rejected(self):
        led = Ledger(100000.0)
        with pytest.raises(LedgerViolation):
            led.mark_to_market('NOPE', 10.0)

    def test_mark_closed_position_is_noop(self):
        led = Ledger(100000.0)
        led.apply_fill(_fill('f1', 'AAA', 'buy', 100, 10.0))
        led.apply_fill(_fill('f2', 'AAA', 'sell', 100, 11.0,
                             time='2024-01-03 09:30:00'))
        led.mark_to_market('AAA', 999.0, date='2024-01-04')
        assert led.snapshot()['market_value'] == 0.0

    def test_nonpositive_mark_rejected(self):
        led = Ledger(100000.0)
        led.apply_fill(_fill('f1', 'AAA', 'buy', 100, 10.0))
        with pytest.raises(LedgerViolation):
            led.mark_to_market('AAA', -1.0)


class TestEquityCurve:
    def test_curve_grows_with_marks(self):
        led = Ledger(100000.0)
        led.apply_fill(_fill('f1', 'AAA', 'buy', 100, 10.0,
                             time='2024-01-02 09:30:00'))
        led.mark_to_market('AAA', 11.0, date='2024-01-02')
        led.mark_to_market('AAA', 12.0, date='2024-01-03')
        curve = led.equity_curve()
        assert [p['date'] for p in curve] == ['2024-01-02', '2024-01-03']
        assert curve[0]['equity'] == pytest.approx(100000.0 - 1000.0 + 1100.0)
        assert curve[1]['equity'] == pytest.approx(100000.0 - 1000.0 + 1200.0)

    def test_snapshot_is_readonly_copy(self):
        led = Ledger(100000.0)
        snap = led.snapshot()
        snap['cash'] = -1.0
        assert led.snapshot()['cash'] == 100000.0


class TestInvariants:
    """随机成交流不变量压测（seed 固定）。"""

    def test_random_fills_invariants_hold(self):
        from random import Random
        rng = Random(42)
        led = Ledger(10_000_000.0)
        sid_pool = ['A', 'B', 'C', 'D']
        for i in range(2000):
            sid = rng.choice(sid_pool)
            price = round(rng.uniform(5.0, 50.0), 2)
            held = led.snapshot()['positions'].get(sid, {}).get('qty', 0)
            side = 'buy' if rng.random() < 0.6 or held == 0 else 'sell'
            if side == 'buy':
                qty = rng.randrange(100, 500, 100)
                affordable = int(led.snapshot()['cash'] // (price * 1.001))
                if affordable < qty * 100:
                    continue
            else:
                qty = min(held // 100, rng.randrange(1, 6)) * 100
                if qty == 0:
                    continue
            led.apply_fill(_fill('f%d' % i, sid, side, qty, price, fee=qty * price * 0.0003,
                                 time='2024-01-%02d 09:30:00' % (i % 28 + 1)))
            snap = led.snapshot()
            assert snap['equity'] == pytest.approx(snap['cash'] + snap['market_value'])
            assert snap['cash'] >= -1e-6
            for pos in snap['positions'].values():
                assert pos['qty'] >= 0
                if pos['qty'] == 0:
                    assert pos['avg_cost'] == 0.0
