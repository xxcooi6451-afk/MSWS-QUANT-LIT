"""通达信多信号转换策略冒烟测试。"""
from __future__ import annotations

import copy

from quant.backtest.strategies.event_driven.tdx_conversion_multi import (
    apply_execution_lag,
    compute_accum_gate,
    compute_signal_flags,
    signals,
)
from quant.backtest.strategies.registry import STRATEGIES


def _bars(n: int = 160) -> list[dict[str, float]]:
    out = []
    price = 12.0
    for i in range(n):
        # 温和上行 + 后段制造一次跳空高开收阳
        if i == n - 5:
            o, h, l, c, v = price, price * 1.06, price * 0.99, price * 1.055, 3.5e6
            price = c
        else:
            o = price
            c = price * (1.002 if i % 3 else 0.999)
            h = max(o, c) * 1.01
            l = min(o, c) * 0.99
            v = 1.2e6 + (i % 7) * 1e4
            price = c
        out.append({"open": o, "high": h, "low": l, "close": c, "volume": v})
    return out


def test_registered_in_strategies():
    assert "tdx_conversion_multi" in STRATEGIES


def test_signals_length_and_values():
    bars = _bars()
    out = signals(bars)
    assert len(out) == len(bars)
    assert set(out) <= {0, 1}


def test_flags_keys():
    flags = compute_signal_flags(_bars())
    assert set(flags) == {"sig2", "sig6", "sig7", "sig8", "sig9", "sig10"}
    assert all(len(v) == len(_bars()) for v in flags.values())


def test_execution_lag_shifts_one_bar():
    raw = [0, 1, 0, 1, 1]
    assert apply_execution_lag(raw, 1) == [0, 0, 1, 0, 1]
    assert apply_execution_lag(raw, 0) == raw


def test_no_lookahead_future_bars_mutation():
    """改未来 K 线不应改变已确认区间的信号（含 lag=1）。"""
    bars = _bars(180)
    base = signals(bars, {"execution_lag": 1, "min_bars": 120})
    cut = 150
    mutated = copy.deepcopy(bars)
    for j in range(cut + 1, len(mutated)):
        mutated[j]["close"] *= 3.0
        mutated[j]["high"] *= 3.0
        mutated[j]["low"] *= 3.0
        mutated[j]["volume"] *= 5.0
    alt = signals(mutated, {"execution_lag": 1, "min_bars": 120})
    # lag=1 时，下标 ≤ cut 的输出只依赖 ≤ cut-1 的收盘确认，故 ≤ cut 应一致
    assert base[: cut + 1] == alt[: cut + 1]


def test_accum_gate_disabled_passthrough():
    bars = _bars(40)
    gate = compute_accum_gate(bars, {"require_accum_gate": 0})
    assert gate == [True] * len(bars)


def test_accum_soft_mode_dry_up_only_stricter_than_allow():
    bars = _bars(40)
    bars[-1]["volume"] = 1.5e6
    allow = compute_accum_gate(
        bars, {"require_accum_gate": 1, "accum_soft_mode": "allow"}
    )
    strict = compute_accum_gate(
        bars, {"require_accum_gate": 1, "accum_soft_mode": "dry_up_only"}
    )
    assert allow[-1] is True
    assert sum(strict) <= sum(allow)


def test_accum_soft_allow_passes_high_volume_if_not_weak_close():
    bars = _bars(40)
    bars[-1]["volume"] = 8e6
    bars[-1]["high"] = 15.0
    bars[-1]["low"] = 12.0
    bars[-1]["close"] = 14.8  # 收盘偏强
    gate = compute_accum_gate(
        bars,
        {
            "require_accum_gate": 1,
            "accum_soft_mode": "allow",
            "accum_climax_vol_z": 2.0,
            "accum_close_loc_min": 0.45,
        },
    )
    assert gate[-1] is True


def test_accum_gate_blocks_climax_weak_close():
    bars = _bars(40)
    # 末根天量 + 收在低位
    bars[-1]["volume"] = 1e8
    bars[-1]["high"] = 20.0
    bars[-1]["low"] = 10.0
    bars[-1]["close"] = 10.5
    bars[-1]["open"] = 19.0
    gate = compute_accum_gate(
        bars,
        {
            "require_accum_gate": 1,
            "accum_vol_window": 20,
            "accum_climax_vol_z": 2.0,
            "accum_close_loc_min": 0.45,
        },
    )
    assert gate[-1] is False


def test_accum_gate_fund_streak_pass():
    bars = _bars(40)
    for i, b in enumerate(bars):
        b["amount"] = 1e9
        b["main_force_inflow"] = 1e7 if i >= len(bars) - 3 else -1e6
        b["retail_inflow"] = -5e6
    gate = compute_accum_gate(
        bars,
        {"require_accum_gate": 1, "accum_streak_min": 2, "accum_mrs_min": 99.0},
    )
    assert gate[-1] is True


def test_accum_gate_blocks_chip_distribution():
    bars = _bars(40)
    bars[-1]["chip_phase"] = "派发"
    gate = compute_accum_gate(bars, {"require_accum_gate": 1, "accum_block_chip_dist": 1})
    assert gate[-1] is False


def test_accum_gate_filters_buy_signal():
    """门控关闭 vs 开启：派发阶段应滤掉买入。"""
    bars = _bars(180)
    # 强制门控关闭时的原始输出
    raw_off = signals(bars, {"execution_lag": 0, "require_accum_gate": 0, "min_bars": 120})
    if not any(raw_off):
        return  # 合成数据无信号时跳过交集断言
    # 在所有有信号的 bar 打上派发，门控应清零
    barred = copy.deepcopy(bars)
    for i, s in enumerate(raw_off):
        if s:
            barred[i]["chip_phase"] = "派发"
    raw_on = signals(
        barred,
        {
            "execution_lag": 0,
            "require_accum_gate": 1,
            "accum_block_chip_dist": 1,
            "min_bars": 120,
        },
    )
    for i, s in enumerate(raw_off):
        if s:
            assert raw_on[i] == 0
