"""P0-3: KDJ 信号契约（路径一致性 + 长度不变式）。

deploy.core.signals_kdj 的规范语义：
  - K/D 自 i=0 起用截断窗口演化（i < n-1 时窗口为 bars[0:i+1]）
  - 前 n+1 根不产生信号；sig 长度恒等于 len(bars)
  - 任何实现路径（纯 Python / numpy 优化）必须产生完全一致的信号
    （100 根以上曾启用 numpy 路径，与纯 Python 路径产生分叉——本契约防止回退）
"""
from __future__ import annotations

import random

import pytest

from deploy.core import signals_kdj


def _bars(count, seed=7):
    """确定性 K 线：前 3 根平价（覆盖 hi==lo 分支），其余随机游走。"""
    rng = random.Random(seed)
    bars = []
    px = 100.0
    for i in range(count):
        if i < 3:
            o = h = l = c = 100.0
        else:
            px *= 1 + rng.uniform(-0.03, 0.03)
            o = px * (1 + rng.uniform(-0.01, 0.01))
            h = max(px, o) * (1 + rng.uniform(0.0, 0.01))
            l = min(px, o) * (1 - rng.uniform(0.0, 0.01))
            c = px
        bars.append({"date": f"2024-{i % 12 + 1:02d}-{i % 28 + 1:02d}",
                     "open": o, "high": h, "low": l, "close": c})
    return bars


def _ref_kdj(bars, n=9, m1=3, m2=3):
    """参考实现：KDJ 规范语义（截断窗口自 i=0 演化）。"""
    k, d_ = 50.0, 50.0
    ks, ds = [], []
    for i in range(len(bars)):
        w = bars[max(0, i - n + 1): i + 1]
        lo = min(x["low"] for x in w)
        hi = max(x["high"] for x in w)
        rsv = 0.0 if hi == lo else (bars[i]["close"] - lo) / (hi - lo) * 100.0
        k = k * (m1 - 1) / m1 + rsv / m1
        d_ = d_ * (m2 - 1) / m2 + k / m2
        ks.append(k)
        ds.append(d_)
    sig = [0] * min(len(bars), n + 1)
    for i in range(n + 1, len(bars)):
        if ks[i - 1] <= ds[i - 1] and ks[i] > ds[i]:
            sig.append(1)
        elif ks[i - 1] >= ds[i - 1] and ks[i] < ds[i]:
            sig.append(-1)
        else:
            sig.append(0)
    return sig


@pytest.mark.parametrize("count", [1, 5, 9, 10, 11, 60, 100, 101, 150, 250])
def test_signal_length_always_equals_bars(count):
    bars = _bars(count)
    sig = signals_kdj(bars)
    assert len(sig) == count, f"{count} 根 bars 返回了 {len(sig)} 个信号"


@pytest.mark.parametrize("count", [11, 60, 100, 101, 150, 250])
def test_matches_reference_across_numpy_threshold(count):
    bars = _bars(count)
    assert signals_kdj(bars) == _ref_kdj(bars)


def test_custom_params_match_reference():
    bars = _bars(150, seed=13)
    assert signals_kdj(bars, n=5, m1=2, m2=3) == _ref_kdj(bars, n=5, m1=2, m2=3)
