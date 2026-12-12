#!/usr/bin/env python3
"""tools/run_verification.py

V2.1 系统完整验证脚本：3 个级别，逐级递进。

运行方式：
  python tools/run_verification.py              # 默认 Level 1
  python tools/run_verification.py --level all  # 全跑
  python tools/run_verification.py --level 3    # 仅冒烟测试

Level 1：模块静态导入（10秒）
  验证所有 quant 模块导入无 ImportError / AttributeError。
  失败 = 任何模块缺符号、循环 import、sys.path 错。

Level 2：pytest 全量（30秒-2分）
  contracts/ + e2e/ + golden/ 全套测试。
  失败 = 单元/契约/集成测试不通过。

Level 3：Golden 双基线验证（10秒）
  对比 legacy + next_open 双基线，确认零回归。

用法：
  0) 确保 Python 环境（仅需标准库 + pytest）
  1) cd D:\\vibe-trading
  2) python tools/run_verification.py --level all
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# ── 调色板 ──────────────────────────────────────────────────────────────────

GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
RESET = "\033[0m"


def print_step(label, color=BLUE):
    print(f"\n{color}{'=' * 70}\n{label}\n{'=' * 70}{RESET}")


def print_pass(msg, n=1):
    del n  # 输出样式由调用方决定，保留旧签名。
    print(f"  {GREEN}\u2713{RESET} {msg}")


def print_fail(msg):
    print(f"  {RED}\u2717{RESET} {msg}")


def print_warn(msg):
    print(f"  {YELLOW}\u26a0{RESET} {msg}")


# ── Level 1：模块导入验证 ───────────────────────────────────────────────────

def level_1_imports():
    """验证 quant/* 所有关键模块可正常导入。"""
    print_step("Level 1: 模块导入验证", BLUE)
    failed = []
    mods = [
        "quant",
        "quant.db",
        "quant.exceptions",
        "quant.lineage",
        "quant.policies",
        "quant.universe",
        "quant.events",
        "quant.context",
        "quant.integrity",
        "quant.engine_v2",
        "quant.run_service",
        "quant.data",
        "quant.data.snapshot",
        "quant.data.provider",
        "quant.backtest",
        "quant.backtest.runrecord",
        "quant.backtest.performance",
        "quant.backtest.strategy",
        "quant.backtest.corporate_actions",
        "quant.store",
        "quant.store.run_store",
        "quant.store.pit_store",
        "quant.store.universe_store",
        "quant.store.legacy_adapter",
        "quant.services",
        "quant.services.backtest_service",
    ]
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "deploy"))
    for mod in mods:
        try:
            __import__(mod)
            print_pass(mod)
        except Exception as e:
            print_fail(f"{mod}: {type(e).__name__}: {e}")
            failed.append(mod)
    if failed:
        print(f"\n{RED}Level 1 FAILED: {len(failed)} 个模块导入失败{RESET}")
        return False
    print(f"\n{GREEN}Level 1 PASS: {len(mods)} 个模块全部 OK{RESET}")
    return True


# ── Level 2：pytest 测试 ────────────────────────────────────────────────────

def level_2_pytest():
    """运行所有 pytest 测试。"""
    print_step("Level 2: pytest 全量", BLUE)

    # 准备 sys.path（deploy/ 也放进去）
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        str(ROOT) + os.pathsep + str(ROOT / "deploy"))

    cmd = [
        sys.executable, "-m", "pytest",
        "tests/contracts/", "tests/e2e/", "tests/golden/",
        "-v", "--tb=short", "--no-header",
        "-x",   # 首次失败即停
    ]
    if os.environ.get("VIBE_VERIFY_SLOW", "") != "1":
        # 快道：默认跳过 slow 标记用例；VIBE_VERIFY_SLOW=1 切全量
        cmd += ["-m", "not slow"]
    print(f"  $ {' '.join(cmd[:6])}… (PYTHONPATH 已设置)")
    timeout = int(os.environ.get('VIBE_VERIFY_TIMEOUT', '900') or 900)
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=timeout)
        dt = time.time() - t0
        print(r.stdout[-4000:] if len(r.stdout) > 4000 else r.stdout)
        if r.returncode == 0:
            print(f"\n{GREEN}Level 2 PASS ({dt:.1f}s){RESET}")
        print(f"\n{RED}Level 2 FAILED ({dt:.1f}s){RESET}")
        if r.stderr:
            print(r.stderr[-2000:])
        return False
    except subprocess.TimeoutExpired:
        print_fail(f"pytest 超过 {timeout} 秒超时（可用 VIBE_VERIFY_TIMEOUT 环境变量调整）")
        return False
    else:
        return True


# ── Level 3：Golden 验证 ────────────────────────────────────────────────────

def level_3_golden():
    """运行 Golden 双基线 verify。"""
    print_step("Level 3: Golden 双基线验证", BLUE)
    cmd = [sys.executable, "tests/golden/run_golden.py", "verify"]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=str(ROOT),
                          capture_output=True, text=True, timeout=60)
        dt = time.time() - t0
        print(r.stdout)
        if r.returncode == 0:
            print(f"\n{GREEN}Level 3 PASS ({dt:.1f}s){RESET}")
        print(f"\n{RED}Level 3 FAILED ({dt:.1f}s){RESET}")
        print(r.stderr[-1500:])
        return False
    except subprocess.TimeoutExpired:
        print_fail("Golden 验证超过 60 秒超时")
        return False
    else:
        return True


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="V2.1 系统完整验证（3 个 Level 逐级递进）")
    parser.add_argument(
        "--level", type=int, default=1,
        help="运行级别（1=imports, 2=pytest, 3=golden, 99=all）")
    parser.add_argument(
        "--skip-level-1", action="store_true",
        help="跳过 Level 1（module imports）")
    parser.add_argument(
        "--skip-level-2", action="store_true",
        help="跳过 Level 2（pytest）")
    parser.add_argument(
        "--skip-level-3", action="store_true",
        help="跳过 Level 3（golden）")
    args = parser.parse_args()

    print(f"{BLUE}V2.1 系统验证 - ROOT: {ROOT}{RESET}")
    results = {}

    if args.level == 99:
        # Run all levels
        if not args.skip_level_1:
            results[1] = level_1_imports()
        if not args.skip_level_2:
            results[2] = level_2_pytest()
        if not args.skip_level_3:
            results[3] = level_3_golden()
    else:
        # Single level
        runner = {1: level_1_imports, 2: level_2_pytest, 3: level_3_golden}
        if args.level not in runner:
            print(f"{RED}--level 必须是 1 / 2 / 3 / 99{RESET}")
            sys.exit(2)
        results[args.level] = runner[args.level]()

    # Summary
    print(f"\n{BLUE}{'=' * 70}\n验证总结\n{'=' * 70}{RESET}")
    for level, ok in sorted(results.items()):
        status = f"{GREEN}PASS{RESET}" if ok else f"{RED}FAIL{RESET}"
        print(f"  Level {level}: {status}")

    if all(results.values()) and results:
        print(f"\n{GREEN}=== 系统验证全部通过 ==={RESET}")
        sys.exit(0)
    else:
        print(f"\n{RED}=== 系统验证失败，检查上方输出 ==={RESET}")
        sys.exit(1)


if __name__ == "__main__":
    main()
