"""W3.2 Walk-Forward 回测压测。"""
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

sys.path.insert(0, os.path.abspath("."))
from quant.backtest.walk_forward import (
    _grid_size,
    _stitch_oos_equity,
    deflated_sharpe_ratio,
    generate_windows,
    walk_forward,
)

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


# ── 1. 窗口生成吞吐 ──
print("=" * 70)
print("[1] 窗口生成吞吐")
print("=" * 70)

t0 = time.perf_counter()
for _ in range(1000):
    generate_windows("2018-01-01", "2024-12-31",
                     train_months=24, test_months=6, step_months=3)
elapsed = time.perf_counter() - t0
check("generate_windows_1k", elapsed < 1.0, f"{elapsed*1000:.1f}ms")


# ── 2. 大量窗口生成 ──
print("\n" + "=" * 70)
print("[2] 大量窗口（30 年日级数据）")
print("=" * 70)

t0 = time.perf_counter()
ws = generate_windows("2000-01-01", "2030-12-31",
                       train_months=120, test_months=12, step_months=6)
elapsed = time.perf_counter() - t0
check("large_range", elapsed < 0.5, f"{len(ws)} windows in {elapsed*1000:.1f}ms")


# ── 3. DSR 计算吞吐 ──
print("\n" + "=" * 70)
print("[3] DSR 计算吞吐")
print("=" * 70)

returns = [0.001 + (math.sin(i / 10) * 0.005) for i in range(500)]
t0 = time.perf_counter()
for _ in range(1000):
    deflated_sharpe_ratio(returns, n_trials=100)
elapsed = time.perf_counter() - t0
# DSR 涉及偏度/峰度/期望最大 SR 计算，1k×100trials < 2.5s 即可用
check("dsr_1k", elapsed < 2.5, f"{elapsed*1000:.1f}ms (n_trials=100)")


# ── 4. DSR 并发安全 ──
print("\n" + "=" * 70)
print("[4] DSR 并发安全")
print("=" * 70)

t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=50) as ex:
    futs = [ex.submit(deflated_sharpe_ratio, returns, 100) for _ in range(1000)]
    results = [f.result() for f in futs]
elapsed = time.perf_counter() - t0
check("dsr_concurrent_1k", elapsed < 5.0, f"{elapsed*1000:.1f}ms (50 threads)")
check("dsr_concurrent_results_valid", all(-3 <= r <= 3 for r in results), "")


# ── 5. 参数网格规模 ──
print("\n" + "=" * 70)
print("[5] 参数网格规模计算")
print("=" * 70)

check("small_grid", _grid_size({"a": [1, 2, 3]}) == 3, "")
check("medium_grid", _grid_size({"a": [1, 2], "b": [3, 4, 5]}) == 6, "")
check("large_grid_1k", _grid_size({
    "short": [3, 5, 7, 10, 15],
    "long": [10, 20, 30, 40, 50],
    "signal_pct": [0.01, 0.02, 0.03, 0.04],
}) == 100, "")


# ── 6. 净值拼接吞吐 ──
print("\n" + "=" * 70)
print("[6] 净值拼接吞吐")
print("=" * 70)

# mock folds
from quant.backtest.walk_forward import WFFoldResult, WFWindow


def make_fold(i):
    w = WFWindow(index=i, train_start=date(2020+i, 1, 1),
                 train_end=date(2020+i, 12, 31),
                 test_start=date(2021+i, 1, 2),
                 test_end=date(2021+i, 6, 30))
    nav = [{"date": (date(2021+i, 1, 2) + timedelta(days=d)).isoformat(),
            "value": 100000 + d * 100} for d in range(180)]
    return WFFoldResult(
        window=w,
        is_metrics={"sharpe": 1.5, "total_return": 30, "annual_return": 30,
                    "max_drawdown": 5, "win_rate": 60, "days": 365, "final_value": 130000},
        oos_metrics={"sharpe": 1.0, "total_return": 20, "annual_return": 20,
                     "max_drawdown": 5, "win_rate": 55, "days": 180, "final_value": 120000},
        is_run={"metrics": {}, "trades": []},
        oos_run={"metrics": {}, "trades": []},
        oos_full_nav=nav,
    )

folds = [make_fold(i) for i in range(10)]
t0 = time.perf_counter()
for _ in range(100):
    eq, rets = _stitch_oos_equity(folds, {"cash": 100000})
elapsed = time.perf_counter() - t0
check("stitch_10x100", elapsed < 0.5, f"{elapsed*1000:.1f}ms (10 folds × 100 iters)")


# ── 7. Walk-Forward 小型 E2E 压测 ──
print("\n" + "=" * 70)
print("[7] Walk-Forward E2E 压测（mock K 线）")
print("=" * 70)

def make_oscillating_bars(s, e, base=100.0):
    bars = []
    v = base
    d = s
    i = 0
    while d <= e:
        cycle = math.sin(2 * math.pi * i / 30) * 0.03
        v = v * (1 + cycle + 0.0005)
        bars.append({"date": d.isoformat(), "close": round(v, 2),
                     "open": v, "high": v * 1.01, "low": v * 0.99,
                     "volume": 1000000})
        d += timedelta(days=1)
        i += 1
    return bars

t0 = time.perf_counter()
result = walk_forward(
    config={"code": "000001", "type": "ma_cross",
            "params": {"short": 5, "long": 20},
            "start": "2020-01-01", "end": "2022-06-30",
            "cash": 100000, "fee_rate": 0.0003, "slippage_rate": 0.001},
    bar_slices_fn=make_oscillating_bars,
    train_months=12, test_months=3, step_months=3,
)
elapsed = time.perf_counter() - t0
check("wf_e2e", elapsed < 10.0, f"{elapsed:.2f}s, n_windows={result.n_windows}")


# ── 8. 异常边界 ──
print("\n" + "=" * 70)
print("[8] 异常边界")
print("=" * 70)

# 空数据
try:
    walk_forward(
        config={"code": "000001", "type": "ma_cross",
                "params": {"short": 5, "long": 20},
                "start": "2024-01-01", "end": "2024-03-01", "cash": 100000},
        bar_slices_fn=lambda s, e: [],
        train_months=12, test_months=3,
    )
    check("insufficient_data_raises", False, "未抛异常")
except ValueError as e:
    check("insufficient_data_raises", "不足以生成" in str(e), str(e)[:50])

# 负数参数
try:
    generate_windows("2020-01-01", "2024-01-01",
                     train_months=-1, test_months=6)
    check("negative_train_raises", False, "未抛异常")
except ValueError:
    check("negative_train_raises", True, "正确拒绝")

# 无效 start/end
try:
    generate_windows("2024-01-01", "2020-01-01", 24, 6)
    check("inverted_dates_raises", False, "未抛异常")
except ValueError:
    check("inverted_dates_raises", True, "正确拒绝")


# ── 汇总 ──
print("\n" + "=" * 70)
print(f"汇总：PASSED={PASSED}, FAILED={FAILED}")
print("=" * 70)
if __name__ == "__main__":
    sys.exit(0 if FAILED == 0 else 1)
