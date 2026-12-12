"""W3.3 Slippage 压测 + 兼容性压测。"""
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.abspath("."))
from quant.backtest.slippage import (
    SlippageConfig,
    SlippageTracker,
    compute_fill_price,
    compute_slippage_rate,
    upgrade_cost_policy,
)
from quant.engine_v2 import run_next_open
from quant.policies import CostPolicy, ExecutionPolicy

PASSED = 0
FAILED = 0


def check(name, ok, detail=""):
    global PASSED, FAILED
    if ok:
        PASSED += 1
        print(f"  [PASS] {name}  {detail}")
    else:
        FAILED += 1
        print(f"  [FAIL] {name}  {detail}")


def _bar(volume=1_000_000, **kw):
    base = {"open": 10.0, "close": 10.5, "high": 11.0, "low": 9.5, "volume": volume}
    base.update(kw)
    return base


# ── 1. 计算吞吐 ──
print("=" * 70)
print("[1] 计算吞吐")
print("=" * 70)

cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001, eta=0.10)
t0 = time.perf_counter()
for _ in range(100_000):
    compute_slippage_rate(50_000, _bar(), cfg)
elapsed = time.perf_counter() - t0
check("sqrt_100k", elapsed < 1.0, f"{elapsed*1000:.1f}ms (100k calcs)")

cfg_layered = SlippageConfig(model="layered")
t0 = time.perf_counter()
for _ in range(100_000):
    compute_slippage_rate(50_000, _bar(), cfg_layered)
elapsed = time.perf_counter() - t0
check("layered_100k", elapsed < 2.0, f"{elapsed*1000:.1f}ms")


# ── 2. 并发安全 ──
print("\n" + "=" * 70)
print("[2] 并发安全（50 线程 × 1000）")
print("=" * 70)

t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=50) as ex:
    futs = [ex.submit(compute_slippage_rate, 50_000, _bar(), cfg) for _ in range(10_000)]
    results = [f.result() for f in futs]
elapsed = time.perf_counter() - t0
check("concurrent_safe", elapsed < 5.0, f"{elapsed*1000:.1f}ms")
check("results_consistent", len(set(results)) == 1, f"unique={len(set(results))}")


# ── 3. fill_price 吞吐 ──
print("\n" + "=" * 70)
print("[3] 成交价计算吞吐")
print("=" * 70)

bar = _bar()
t0 = time.perf_counter()
for _ in range(100_000):
    compute_fill_price(10.0, 1, 50_000, bar, cfg)
elapsed = time.perf_counter() - t0
check("fill_price_100k", elapsed < 2.0, f"{elapsed*1000:.1f}ms")


# ── 4. 引擎集成：sqrt vs fixed 差异 ──
print("\n" + "=" * 70)
print("[4] 引擎集成：sqrt vs fixed 数值差异")
print("=" * 70)

bars = []
v = 100.0
for i in range(50):
    cycle = math.sin(2 * math.pi * i / 20) * 0.02
    v *= (1 + cycle + 0.0005)
    bars.append({"date": f"2023-{(i // 25) + 1:02d}-{(i % 25) + 1:02d}",
                 "open": round(v, 2), "close": round(v * 1.005, 2),
                 "high": round(v * 1.02, 2), "low": round(v * 0.98, 2),
                 "volume": 1_000_000 + i * 1000, "available": True})

sigs = [0] * 50
sigs[10] = 1
sigs[30] = -1

cp_fixed = CostPolicy(fee_rate=0.0003, slippage_rate=0.001)
cp_sqrt = upgrade_cost_policy(
    cp_fixed,
    SlippageConfig(model="sqrt_impact", base_rate=0.001, eta=0.10),
)
exe = ExecutionPolicy()

t0 = time.perf_counter()
_, t1 = run_next_open(bars, sigs, cp_fixed, exe, 100_000)
elapsed_fixed = time.perf_counter() - t0

t0 = time.perf_counter()
_, t2 = run_next_open(bars, sigs, cp_sqrt, exe, 100_000)
elapsed_sqrt = time.perf_counter() - t0

check("performance_overhead", elapsed_sqrt < elapsed_fixed * 1.5,
      f"fixed={elapsed_fixed*1000:.1f}ms, sqrt={elapsed_sqrt*1000:.1f}ms")

# 数值差异
b1 = next(t for t in t1 if t["side"] == "buy")["price"]
b2 = next(t for t in t2 if t["side"] == "buy")["price"]
check("buy_price_higher", b2 > b1, f"fixed={b1}, sqrt={b2}")

s1 = next(t for t in t1 if t["side"] == "sell")["price"]
s2 = next(t for t in t2 if t["side"] == "sell")["price"]
check("sell_price_lower", s2 < s1, f"fixed={s1}, sqrt={s2}")


# ── 5. 极端订单 / 大资金 ──
print("\n" + "=" * 70)
print("[5] 极端订单（max_impact 截断）")
print("=" * 70)

cfg_capped = SlippageConfig(model="sqrt_impact", base_rate=0.001,
                              eta=1.0, max_impact=0.005)
for order_value in [10_000_000, 50_000_000, 100_000_000]:
    rate = compute_slippage_rate(order_value, _bar(volume=1_000_000), cfg_capped)
    check(f"cap_{order_value//1_000_000}M", rate <= 0.005, f"rate={rate:.4f}")


# ── 6. Tracker 性能 ──
print("\n" + "=" * 70)
print("[6] Tracker 性能")
print("=" * 70)

tracker = SlippageTracker(cfg)
t0 = time.perf_counter()
for _ in range(10_000):
    tracker.record(50_000, _bar())
elapsed = time.perf_counter() - t0
check("tracker_10k", elapsed < 2.0, f"{elapsed*1000:.1f}ms")
check("tracker_count", tracker.breakdown().total_orders == 10_000, "")


# ── 7. 1000 笔订单的回测 ──
print("\n" + "=" * 70)
print("[7] 1000 笔订单回测（性能基线）")
print("=" * 70)

bars_long = []
v = 100.0
for i in range(2500):
    cycle = math.sin(2 * math.pi * i / 30) * 0.02
    v *= (1 + cycle + 0.001)
    bars_long.append({"date": f"2018-{(i // 100) + 1:02d}-{(i % 25) + 1:02d}",
                      "open": round(v, 2), "close": round(v * 1.005, 2),
                      "high": round(v * 1.02, 2), "low": round(v * 0.98, 2),
                      "volume": 1_000_000, "available": True})

sigs_long = [0] * 2500
for i in range(50, 2500, 40):
    sigs_long[i] = 1
for i in range(70, 2500, 40):
    sigs_long[i] = -1
# 应该有较多交易
t0 = time.perf_counter()
nav, trades = run_next_open(bars_long, sigs_long, cp_sqrt, exe, 100_000)
elapsed = time.perf_counter() - t0
check("long_backtest_perf", elapsed < 5.0, f"{elapsed:.2f}s, {len(trades)} trades")
check("trades_count", len(trades) > 50, f"{len(trades)} trades")


# ── 汇总 ──
print("\n" + "=" * 70)
print(f"汇总：PASSED={PASSED}, FAILED={FAILED}")
print("=" * 70)
if __name__ == "__main__":
    sys.exit(0 if FAILED == 0 else 1)
