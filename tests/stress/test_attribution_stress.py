"""W3.4 Brinson 业绩归因压测。"""
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.abspath("."))
from quant.backtest.attribution import (
    AttributionEngine,
    _normalize_weights,
    holdings_to_weights,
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


# ── 1. 大量行业归因 ──
print("=" * 70)
print("[1] 大量行业归因（100 行业 × 252 天）")
print("=" * 70)

random.seed(42)
n_sectors = 100
n_days = 252

sectors = [f"S{i:03d}" for i in range(n_sectors)]
days = [f"2024-{(i // 21) + 1:02d}-{(i % 21) + 1:02d}" for i in range(n_days)]

# 构造权重（基准等权，组合轻微扰动）
wb = dict.fromkeys(sectors, 1.0 / n_sectors)
wp = {}
for s in sectors:
    # 组合权重偏离基准 ±50%
    delta = random.uniform(-0.5, 0.5) * (1.0 / n_sectors)
    wp[s] = max(0, 1.0 / n_sectors + delta)
# 归一
total = sum(wp.values())
wp = {s: v / total for s, v in wp.items()}

# 构造收益
rp_map = {d: {} for d in days}
rb_map = {d: {} for d in days}
for d in days:
    for s in sectors:
        rp_map[d][s] = random.gauss(0.0005, 0.02)
        rb_map[d][s] = random.gauss(0.0003, 0.015)

t0 = time.perf_counter()
result = AttributionEngine.compute_brinson(
    dict.fromkeys(days, wp), dict.fromkeys(days, wb),
    rp_map, rb_map,
)
elapsed = time.perf_counter() - t0

check("100sectors_252days", elapsed < 5.0, f"{elapsed:.2f}s")
check("len_per_day", len(result.per_day) == 252, f"{len(result.per_day)}")
check("len_sector_summary", len(result.sector_summary) == 100, f"{len(result.sector_summary)}")
check("cumulative_active", abs(result.cumulative_active) > 0, f"{result.cumulative_active:.6f}")


# ── 2. 并发安全 ──
print("\n" + "=" * 70)
print("[2] 并发安全（20 线程）")
print("=" * 70)

wp_simple = {"A": 0.6, "B": 0.4}
wb_simple = {"A": 0.5, "B": 0.5}
days_simple = [f"2024-01-{i+2:02d}" for i in range(50)]
rp_simple = {d: {"A": random.gauss(0.001, 0.02), "B": random.gauss(0.001, 0.015)}
              for d in days_simple}
rb_simple = {d: {"A": 0.001, "B": 0.001} for d in days_simple}

def call_brinson():
    return AttributionEngine.compute_brinson(
        dict.fromkeys(days_simple, wp_simple),
        dict.fromkeys(days_simple, wb_simple),
        rp_simple, rb_simple,
    )

t0 = time.perf_counter()
with ThreadPoolExecutor(max_workers=20) as ex:
    futs = [ex.submit(call_brinson) for _ in range(100)]
    results = [f.result() for f in futs]
elapsed = time.perf_counter() - t0

check("concurrent_100x", elapsed < 5.0, f"{elapsed:.2f}s")
check("consistent_active", len({r.cumulative_active for r in results}) == 1,
      f"unique={len({r.cumulative_active for r in results})}")


# ── 3. 极端规模 ──
print("\n" + "=" * 70)
print("[3] 极端规模（500 行业 × 1000 天）")
print("=" * 70)

big_sectors = [f"S{i:04d}" for i in range(500)]
big_days = [f"2018-{(i // 100) + 1:02d}-{(i % 25) + 1:02d}" for i in range(1000)]

wp_big = {s: random.uniform(0, 1) for s in big_sectors}
total = sum(wp_big.values())
wp_big = {s: v / total for s, v in wp_big.items()}
wb_big = {s: 1.0 / len(big_sectors) for s in big_sectors}

# 抽样构造（避免 O(500k) 内存）
rp_big = {}
rb_big = {}
for i, d in enumerate(big_days):
    if i % 10 != 0:  # 每天只有 10% 概率有数据（稀疏）
        continue
    rp_big[d] = {s: random.gauss(0.0005, 0.015) for s in big_sectors}
    rb_big[d] = {s: random.gauss(0.0003, 0.012) for s in big_sectors}

t0 = time.perf_counter()
result_big = AttributionEngine.compute_brinson(
    {d: wp_big for d in big_days if d in rp_big},
    {d: wb_big for d in big_days if d in rp_big},
    rp_big, rb_big,
)
elapsed = time.perf_counter() - t0

check("big_500sectors_100days", elapsed < 10.0, f"{elapsed:.2f}s")
check("big_per_day", len(result_big.per_day) >= 50, f"{len(result_big.per_day)} days")


# ── 4. compute_daily 单日性能 ──
print("\n" + "=" * 70)
print("[4] compute_daily 单日性能")
print("=" * 70)

t0 = time.perf_counter()
for _ in range(10_000):
    AttributionEngine.compute_daily(
        {"A": 0.6, "B": 0.4}, {"A": 0.5, "B": 0.5},
        {"A": 0.04, "B": 0.01}, {"A": 0.02, "B": 0.01},
    )
elapsed = time.perf_counter() - t0
check("compute_daily_10k", elapsed < 1.0, f"{elapsed*1000:.1f}ms")


# ── 5. normalize 吞吐 ──
print("\n" + "=" * 70)
print("[5] _normalize_weights 吞吐")
print("=" * 70)

t0 = time.perf_counter()
for _ in range(100_000):
    _normalize_weights({"A": 0.5, "B": 0.5, "C": 0.5})
elapsed = time.perf_counter() - t0
check("normalize_100k", elapsed < 2.0, f"{elapsed*1000:.1f}ms")


# ── 6. holdings_to_weights ──
print("\n" + "=" * 70)
print("[6] holdings_to_weights 大量持仓")
print("=" * 70)

big_holdings = [{"code": f"C{i:04d}", "shares": 100, "price": 10.0} for i in range(1000)]
big_sector_map = {f"C{i:04d}": f"S{i % 30:02d}" for i in range(1000)}
t0 = time.perf_counter()
weights = holdings_to_weights(big_holdings, 1000 * 100 * 10.0, big_sector_map)
elapsed = time.perf_counter() - t0
check("holdings_1000", elapsed < 1.0, f"{elapsed*1000:.1f}ms")
check("holdings_sectors", len(weights) == 30, f"{len(weights)} sectors")


# ── 7. 退化场景 ──
print("\n" + "=" * 70)
print("[7] 退化场景")
print("=" * 70)

# 空
r = AttributionEngine.compute_brinson({}, {}, {}, {})
check("empty_returns_zero", r.cumulative_active == 0, "")

# 单天
r = AttributionEngine.compute_brinson(
    {"2024-01-02": {"X": 1.0}},
    {"2024-01-02": {"X": 1.0}},
    {"2024-01-02": {"X": 0.01}},
    {"2024-01-02": {"X": 0.005}},
)
check("single_day", len(r.per_day) == 1, "")

# 全 0 权重
r = AttributionEngine.compute_brinson(
    {"2024-01-02": {}}, {"2024-01-02": {}},
    {"2024-01-02": {}}, {"2024-01-02": {}},
)
check("zero_weights_no_crash", r.cumulative_active == 0, "")


# ── 汇总 ──
print("\n" + "=" * 70)
print(f"汇总：PASSED={PASSED}, FAILED={FAILED}")
print("=" * 70)

if __name__ == "__main__":
    sys.exit(0 if FAILED == 0 else 1)
