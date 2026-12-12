#!/usr/bin/env python3
"""tools/migrate_legacy_attic.py

MIG §3.7：将死代码移入 deploy/_legacy_attic/。
运行一次即可，幂等（已移动的文件跳过）。
"""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPLOY = os.path.join(ROOT, "deploy")
ATTIC = os.path.join(DEPLOY, "_legacy_attic")

DEAD_CODE = [
    "server2.py",
    "server3.py",
    "_dbg_arch.py",
    "_dbg_e2e5.py",
    "_dbg_sel.py",
    "_dbg_bt.py",
]


def main():
    os.makedirs(ATTIC, exist_ok=True)

    moved = []
    skipped = []
    for fname in DEAD_CODE:
        src = os.path.join(DEPLOY, fname)
        dst = os.path.join(ATTIC, fname)
        if not os.path.exists(src):
            skipped.append(f"{fname} (不存在，跳过)")
            continue
        if os.path.exists(dst):
            # 已移过，删原位置
            os.remove(src)
            skipped.append(f"{fname} (已移过，删除原文件)")
        else:
            shutil.move(src, dst)
            moved.append(fname)

    print("\n[MIG §3.7] 死代码清理完成")
    if moved:
        print(f"  已移动 {len(moved)} 个文件 → deploy/_legacy_attic/:")
        for f in moved:
            print(f"    - {f}")
    if skipped:
        print(f"  已处理 {len(skipped)} 个文件:")
        for f in skipped:
            print(f"    - {f}")
    print(f"\n_attic 目录: {ATTIC}")

    # 验证核心文件仍在
    critical = ["app_server.py", "core.py", "run.py"]
    missing = [f for f in critical if not os.path.exists(os.path.join(DEPLOY, f))]
    if missing:
        print(f"\n⚠️  关键文件缺失: {missing}")
        sys.exit(1)
    print("✓ 核心文件验证通过 (app_server.py / core.py / run.py)")


if __name__ == "__main__":
    main()
