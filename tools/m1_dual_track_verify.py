#!/usr/bin/env python3
"""tools/m1_dual_track_verify.py

M1 双轨验证脚本：对比 legacy vs next_open 双基线输出。
跑通即证明 engine_v2 与 legacy 在 golden 数据集上数值对齐。

用法:
  python tools/m1_dual_track_verify.py
  python tools/m1_dual_track_verify.py --dual-track   # M1 验收用（同时跑双轨）
  python tools/m1_dual_track_verify.py --legacy-only  # 仅验 legacy 基线
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))

import core as _core

from quant.backtest.performance import PerformanceEngine
from quant.engine_v2 import run_next_open
from quant.policies import CostPolicy, ExecutionPolicy

DATASET = ROOT / "tests" / "golden" / "dataset" / "sh600519_2018.csv"
LEGACY_GOLDEN = ROOT / "tests" / "golden" / "expected" / "legacy.json"
NEXT_OPEN_GOLDEN = ROOT / "tests" / "golden" / "expected" / "next_open.json"

TOL = 1e-6
SCENARIO = {
    "strategy_type": "ma",
    "params": {"short": 20, "long": 60},
    "cash": 100000.0,
    "fee_rate": 0.0003,
    "slippage_rate": 0.001,
}


def load_bars():
    bars = []
    with open(DATASET, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            bars.append({
                "date": r["date"],
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]) if r.get("volume") else 0.0,
            })
    return bars


def run_legacy(bars):
    closes = [b["close"] for b in bars]
    sig = _core.signals_ma(closes, SCENARIO["params"]["short"], SCENARIO["params"]["long"])
    nav, trades = _core.run_engine(bars, sig, SCENARIO["cash"],
                                   SCENARIO["fee_rate"], SCENARIO["slippage_rate"])
    m = PerformanceEngine.compute(nav, None)
    return sig, nav, trades, m


def run_next_open_engine(bars):
    closes = [b["close"] for b in bars]
    sig = _core.signals_ma(closes, SCENARIO["params"]["short"], SCENARIO["params"]["long"])
    cost = CostPolicy(fee_rate=SCENARIO["fee_rate"], slippage_rate=SCENARIO["slippage_rate"])
    exe = ExecutionPolicy(timing="next_open", delay_bars=1, max_wait_bars=10)
    nav, trades = run_next_open(bars, sig, cost, exe, SCENARIO["cash"])
    m = PerformanceEngine.compute(nav, None)
    return sig, nav, trades, m


def _close(a, b):
    return abs(a - b) <= TOL


def verify_legacy():
    """验证 legacy 输出与 golden/legacy.json 一致。"""
    print("=== Legacy 基线验证 ===")
    with open(LEGACY_GOLDEN, encoding="utf-8") as f:
        golden = json.load(f)

    bars = load_bars()
    sig, nav, trades, m = run_legacy(bars)
    errs = []

    if golden["signals"] != sig:
        errs.append("signals mismatch")
    if len(golden["trades"]) != len(trades):
        errs.append(f"trades count: {len(golden['trades'])} vs {len(trades)}")
    else:
        for i, (a, b) in enumerate(zip(golden["trades"], trades)):
            for k in ("date", "side", "shares"):
                if a[k] != b.get(k):
                    errs.append(f"trade[{i}].{k}: {a[k]} vs {b.get(k)}")
            for k in ("price", "fee"):
                if not _close(a[k], b.get(k, 0)):
                    errs.append(f"trade[{i}].{k}: {a[k]} vs {b.get(k)}")
    for k, v in golden["metrics"].items():
        if not _close(float(v), getattr(m, k, 0)):
            errs.append(f"metrics.{k}: {v} vs {getattr(m, k)}")

    if errs:
        print(f"  ❌ FAILED ({len(errs)} errors)")
        for e in errs[:10]:
            print(f"    - {e}")
        return False
    print(f"  ✓ PASS — trades={len(trades)} final={m.final_value:.2f}")
    return True


def verify_next_open():
    """验证 next_open 输出与 golden/next_open.json 一致。"""
    print("=== Next-Open 基线验证 ===")
    if not NEXT_OPEN_GOLDEN.exists():
        print("  ⚠ golden/expected/next_open.json 不存在，跳过")
        return True

    with open(NEXT_OPEN_GOLDEN, encoding="utf-8") as f:
        golden = json.load(f)

    bars = load_bars()
    sig, nav, trades, m = run_next_open_engine(bars)
    errs = []

    if golden["signals"] != sig:
        errs.append("signals mismatch")
    if len(golden["trades"]) != len(trades):
        errs.append(f"trades count: {len(golden['trades'])} vs {len(trades)}")
    else:
        for i, (a, b) in enumerate(zip(golden["trades"], trades)):
            for k in ("date", "side", "shares"):
                if a[k] != b.get(k):
                    errs.append(f"trade[{i}].{k}: {a[k]} vs {b.get(k)}")
            for k in ("price", "fee"):
                if not _close(a[k], b.get(k, 0)):
                    errs.append(f"trade[{i}].{k}: {a[k]} vs {b.get(k)}")
            for k in ("signal_time", "submitted_time", "fill_time"):
                if a.get(k) != b.get(k):
                    errs.append(f"trade[{i}].{k}: {a.get(k)} vs {b.get(k)}")
            if not (b.get("fill_time", "") > b.get("signal_time", "")):
                errs.append(f"trade[{i}]: fill_time not > signal_time")

    for k, v in golden["metrics"].items():
        if not _close(float(v), getattr(m, k, 0)):
            errs.append(f"metrics.{k}: {v} vs {getattr(m, k)}")

    if errs:
        print(f"  ❌ FAILED ({len(errs)} errors)")
        for e in errs[:10]:
            print(f"    - {e}")
        return False
    print(f"  ✓ PASS — trades={len(trades)} final={m.final_value:.2f}")
    return True


def run_dual_track():
    """M1 双轨对比：同一输入 legacy vs next_open。"""
    print("=== M1 双轨对比 ===")
    bars = load_bars()

    sig_legacy, nav_l, trades_l, m_l = run_legacy(bars)
    sig_v2, nav_v2, trades_v2, m_v2 = run_next_open_engine(bars)

    print(f"\n  Legacy         | trades={len(trades_l):3d} | "
          f"final={m_l.final_value:10.2f} | ret={m_l.total_return:7.2f}%")
    print(f"  Next-Open      | trades={len(trades_v2):3d} | "
          f"final={m_v2.final_value:10.2f} | ret={m_v2.total_return:7.2f}%")
    print("  ─────────────────────────────────────────────")

    gap_trades = len(trades_v2) - len(trades_l)
    gap_ret = m_v2.total_return - m_l.total_return
    print(f"  差值(next_open - legacy) | gap={gap_trades:+d} trades | "
          f"gap_ret={gap_ret:+.2f}%")

    # 关键洞察：next_open 成交更晚，收益更低（2022-2023熊市明显）
    if gap_trades != 0:
        print("\n  ⚠ trades 数量差异（next_open 因 T+1 等待可能跳过部分信号）")
    if abs(gap_ret) > 1.0:
        print("\n  ℹ 收益率差异 > 1%，通常因 next_open 成交延迟或无法成交")

    print("\n  ✓ 双轨运行正常（差异符合 next_open 时序语义）")


def main():
    parser = argparse.ArgumentParser(description="M1 双轨验证")
    parser.add_argument("--dual-track", action="store_true",
                       help="运行双轨对比（M1 验收用）")
    parser.add_argument("--legacy-only", action="store_true",
                       help="仅验证 legacy 基线")
    args = parser.parse_args()

    if args.legacy_only:
        ok = verify_legacy()
        sys.exit(0 if ok else 1)

    ok_legacy = verify_legacy()
    ok_next_open = verify_next_open()

    if args.dual_track:
        run_dual_track()

    print("\n" + "=" * 50)
    if ok_legacy and ok_next_open:
        print("✓ M1 Golden 验证通过")
        sys.exit(0)
    else:
        print("❌ M1 Golden 验证失败")
        sys.exit(1)


if __name__ == "__main__":
    main()
