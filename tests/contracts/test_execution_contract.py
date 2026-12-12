"""IFC-R3 §1.4 / P0-R2 §5.3：Execution 时间偏序契约。

signal_time <= submitted_time < fill_time <= valuation_time
仅 submitted < fill 为严格不等；缺 bar 判不可成交且不回写证券状态。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quant.engine_v2 import run_next_open  # noqa: E402
from quant.events import check_partial_order  # noqa: E402
from quant.exceptions import LookAheadViolation  # noqa: E402
from quant.policies import CostPolicy, ExecutionPolicy  # noqa: E402


def test_signal_eq_submitted_is_legal():
    check_partial_order("2026-01-05T15:00:00", "2026-01-05T15:00:00",
                        "2026-01-06T09:30:00", "2026-01-06T15:00:00")


def test_submitted_must_precede_fill_strictly():
    with pytest.raises(LookAheadViolation):
        check_partial_order("2026-01-05T15:00:00", "2026-01-06T09:30:00",
                            "2026-01-06T09:30:00", "2026-01-06T15:00:00")


def test_fill_must_not_exceed_valuation():
    with pytest.raises(LookAheadViolation):
        check_partial_order("2026-01-05T15:00:00", "2026-01-05T15:00:00",
                            "2026-01-07T09:30:00", "2026-01-06T15:00:00")


def _bars(n=6):
    out = []
    for i in range(n):
        d = "2026-01-%02d" % (i + 1)
        out.append({"date": d, "open": 100.0 + i, "high": 101.0 + i,
                    "low": 99.0 + i, "close": 100.0 + i, "volume": 10000})
    return out


def test_next_open_fill_times_strictly_after_signal():
    bars = _bars()
    signals = [1] + [0] * (len(bars) - 1)
    cost = CostPolicy(fee_rate=0.0003, slippage_rate=0.001)
    exe = ExecutionPolicy(timing="next_open", delay_bars=1, max_wait_bars=10)
    _, trades = run_next_open(bars, signals, cost, exe, 100000.0)
    assert trades, "应至少成交一笔"
    for t in trades:
        assert t["signal_time"] <= t["submitted_time"] < t["fill_time"]
        assert t["fill_time"].startswith("2026-01-02")


def test_next_open_buy_price_uses_next_bar_open_with_slippage():
    bars = _bars()
    signals = [1] + [0] * (len(bars) - 1)
    cost = CostPolicy(fee_rate=0.0003, slippage_rate=0.001)
    exe = ExecutionPolicy(timing="next_open", delay_bars=1, max_wait_bars=10)
    _, trades = run_next_open(bars, signals, cost, exe, 100000.0)
    expected_px = round(bars[1]["open"] * 1.001, 3)
    assert trades[0]["price"] == expected_px
    assert trades[0]["side"] == "buy"


def test_sell_uses_counter_slippage_direction():
    bars = _bars()
    signals = [1, 0, -1] + [0] * (len(bars) - 3)
    cost = CostPolicy(fee_rate=0.0003, slippage_rate=0.001)
    exe = ExecutionPolicy(timing="next_open", delay_bars=1, max_wait_bars=10)
    _, trades = run_next_open(bars, signals, cost, exe, 100000.0)
    sells = [t for t in trades if t["side"] == "sell"]
    assert sells, "应有一笔卖出"
    expected_px = round(bars[3]["open"] * (1 - 0.001), 3)
    assert sells[0]["price"] == expected_px


# ── F27 【PR-08】BacktestEngineV2 入口：defer / cancel / 硬失败 ────────────
from quant.context import BacktestContext  # noqa: E402
from quant.engine_v2 import BacktestEngineV2  # noqa: E402
from quant.events import Fill  # noqa: E402
from quant.integrity import LookAheadDetector  # noqa: E402
from quant.lineage import RunLineage  # noqa: E402

FEE = 0.0003
SLIP = 0.001


def _ubars(dates, *, unavailable=()):
    return [{"date": d, "open": 10.0 + i, "close": 10.0 + i,
             "available": d not in unavailable} for i, d in enumerate(dates)]


def _ucontext(bars, max_wait_bars=10):
    return BacktestContext(
        run_id="F27", strategy_id="s", strategy_version="1",
        snapshot_id="SNAP-F27", universe_id="U", universe_version="1",
        calendar_id="CN_A", timezone="Asia/Shanghai",
        start_date=bars[0]["date"], end_date=bars[-1]["date"],
        execution_policy=ExecutionPolicy(max_wait_bars=max_wait_bars),
        cost_policy=CostPolicy(fee_rate=FEE, slippage_rate=SLIP),
        random_seed=0, simulation_time=bars[0]["date"] + "T15:00:00",
        data={"bars": bars},
        lineage=RunLineage(run_id="F27", created_at=bars[0]["date"] + "T00:00:00"),
    )


def _urun(bars, signals, max_wait_bars=10, cash=100000):
    return BacktestEngineV2().run(
        context=_ucontext(bars, max_wait_bars),
        strategy_config={"signals": signals, "cash": cash})


def test_engine_fill_at_next_bar_open_with_slip():
    bars = _ubars(["2018-01-02", "2018-01-03", "2018-01-04"])
    res = _urun(bars, [1, 0, 0])
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t["signal_time"] == "2018-01-02T15:00:00"
    assert t["submitted_time"] == "2018-01-02T15:00:00"
    assert t["fill_time"] == "2018-01-03T09:30:00"
    assert t["price"] == round(bars[1]["open"] * (1 + SLIP), 3)


def test_engine_never_fills_on_signal_bar():
    bars = _ubars(["2018-01-02", "2018-01-03"])
    res = _urun(bars, [1, 0])
    for t in res.trades:
        assert t["fill_time"][:10] != t["signal_time"][:10]


def test_signal_equals_fill_fails_via_detector():
    f = Fill(fill_id="x", run_id="F27", order_id="o1",
             fill_time="2018-01-02T15:00:00", fill_price=10.0,
             quantity=100, commission=1.0,
             security_id="600519", side="buy", direction=1,
             submitted_time="2018-01-02T15:00:00",
             signal_time="2018-01-02T15:00:00")
    with pytest.raises(LookAheadViolation):
        LookAheadDetector().validate_fill(f)


def test_fill_price_timestamp_not_matching_bar_fails():
    f = Fill(fill_id="x", run_id="F27", order_id="o1",
             fill_time="2018-01-03T09:30:00", fill_price=99.9,
             quantity=100, commission=1.0,
             security_id="600519", side="buy", direction=1,
             submitted_time="2018-01-02T15:00:00",
             signal_time="2018-01-02T15:00:00")
    with pytest.raises(LookAheadViolation, match="bar"):
        LookAheadDetector().validate_fill(
            f, allowed_bar_times=["2018-01-04T09:30:00"])


def test_t1_no_bar_defers_to_t2():
    bars = _ubars(["2018-01-02", "2018-01-03", "2018-01-04"],
                  unavailable={"2018-01-03"})
    res = _urun(bars, [1, 0, 0], max_wait_bars=3)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t["fill_time"] == "2018-01-04T09:30:00"
    assert t["price"] == round(bars[2]["open"] * (1 + SLIP), 3)
    assert res.cancelled == ()


def test_exceeding_max_wait_bars_cancels():
    bars = _ubars(["2018-01-0%d" % d for d in range(2, 10)],
                  unavailable={"2018-01-03", "2018-01-04", "2018-01-05"})
    res = _urun(bars, [1, 0, 0, 0, 0, 0, 0, 0], max_wait_bars=2)
    assert res.trades == ()
    assert len(res.cancelled) == 1
    c = res.cancelled[0]
    assert c["reason"] == "max_wait_bars_exceeded"
    assert c["signal_time"] == "2018-01-02T15:00:00"


def test_pending_survives_until_end_when_no_bar_and_no_limit_hit():
    bars = _ubars(["2018-01-02", "2018-01-03"], unavailable={"2018-01-03"})
    res = _urun(bars, [1, 0], max_wait_bars=10)
    assert res.trades == ()
