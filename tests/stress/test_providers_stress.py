"""W3.5 DataFeed 压测。"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath("."))
from quant.data.provider import (
    DataFeed,
    FeedConfig,
    FetchResult,
    _detect_market,
    _strip_market_prefix,
    filter_trading_days,
    is_trading_day,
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


# ── 1. 工具函数吞吐 ──
print("=" * 70)
print("[1] 工具函数吞吐")
print("=" * 70)

t0 = time.perf_counter()
for _ in range(100_000):
    _strip_market_prefix("sh600519")
elapsed = time.perf_counter() - t0
check("strip_prefix_100k", elapsed < 1.0, f"{elapsed*1000:.1f}ms")

t0 = time.perf_counter()
for _ in range(100_000):
    _detect_market("600519")
elapsed = time.perf_counter() - t0
check("detect_market_100k", elapsed < 1.0, f"{elapsed*1000:.1f}ms")

t0 = time.perf_counter()
for d in ["2024-01-02", "2024-01-06", "2024-10-01"] * 33_333:
    is_trading_day(d)
elapsed = time.perf_counter() - t0
check("is_trading_day_100k", elapsed < 2.0, f"{elapsed*1000:.1f}ms")


# ── 2. filter_trading_days 吞吐（替代 normalize_bars） ──
print("\n" + "=" * 70)
print("[2] filter_trading_days 吞吐")
print("=" * 70)

raw = [{"date": f"2024-{(i // 21) + 1:02d}-{(i % 21) + 1:02d}",
        "open": 10, "close": 11, "high": 12, "low": 9, "volume": 1000}
       for i in range(252)]
t0 = time.perf_counter()
for _ in range(1000):
    filter_trading_days(raw)
elapsed = time.perf_counter() - t0
check("filter_252x1000", elapsed < 2.0, f"{elapsed*1000:.1f}ms")


# ── 4. DataFeed 构造 ──
print("\n" + "=" * 70)
print("[4] DataFeed 构造（100 次）")
print("=" * 70)

t0 = time.perf_counter()
for _ in range(100):
    DataFeed()
elapsed = time.perf_counter() - t0
check("datafeed_construct_100", elapsed < 1.0, f"{elapsed*1000:.1f}ms")


# ── 5. FeedConfig 灵活性 ──
print("\n" + "=" * 70)
print("[5] FeedConfig 灵活性")
print("=" * 70)

# 只用 tencent
feed_t = DataFeed(FeedConfig(providers=("tencent",)))
check("only_tencent", feed_t.list_providers() == ["tencent"], str(feed_t.list_providers()))

# 空
feed_e = DataFeed(FeedConfig(providers=()))
check("empty_providers", feed_e.list_providers() == [], str(feed_e.list_providers()))

# 不可用 provider（mock name）
feed_x = DataFeed(FeedConfig(providers=("nonexistent", "tencent")))
check("skip_invalid", feed_x.list_providers() == ["tencent"], str(feed_x.list_providers()))


# ── 6. FetchResult 边界 ──
print("\n" + "=" * 70)
print("[6] FetchResult 边界")
print("=" * 70)

r1 = FetchResult(bars=[{"x": 1}], provider="akshare")
check("ok_with_bars", r1.ok is True, "")

r2 = FetchResult(bars=[], provider="tencent")
check("not_ok_empty", r2.ok is False, "")

r3 = FetchResult(bars=[1, 2, 3], provider="x", error="y")
check("not_ok_with_error", r3.ok is False, "")


# ── 7. 并发：FeedConfig 不可变 ──
print("\n" + "=" * 70)
print("[7] 并发：FeedConfig 不可变")
print("=" * 70)

# FeedConfig 是 dataclass 但 mutable；验证 list_providers 返回新 list（无共享）
feed1 = DataFeed()
providers1 = feed1.list_providers()
providers1.append("HACK")
providers2 = feed1.list_providers()
check("no_shared_list", "HACK" not in providers2, str(providers2))


# ── 汇总 ──
print("\n" + "=" * 70)
print(f"汇总：PASSED={PASSED}, FAILED={FAILED}")
print("=" * 70)
if __name__ == "__main__":
    sys.exit(0 if FAILED == 0 else 1)
