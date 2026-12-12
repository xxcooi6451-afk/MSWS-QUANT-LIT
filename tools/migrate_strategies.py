#!/usr/bin/env python3
"""tools/migrate_strategies.py

MIG §3.3：为 deploy/strategies.json 补写 strategy_version / parameter_hash / created_at / migrated_from。
幂等：已迁移字段跳过，可多次运行。
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STRAT_PATH = os.path.join(ROOT, "deploy", "strategies.json")

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from quant.backtest.hashes import parameter_hash


def migrate():
    if not os.path.exists(STRAT_PATH):
        print(f"[migrate_strategies] 文件不存在，跳过: {STRAT_PATH}")
        return

    with open(STRAT_PATH, encoding="utf-8") as f:
        data = json.load(f)

    items = data.get("items", [])
    if not items:
        print("[migrate_strategies] strategies.json 中无 items，跳过")
        return

    migrated = 0
    untouched = 0
    for item in items:
        # 幂等：已迁移字段跳过
        if "strategy_version" in item and "parameter_hash" in item:
            untouched += 1
            continue

        item.setdefault("strategy_version", "v1")
        item.setdefault("parameter_hash", parameter_hash(item.get("params", {})))
        item.setdefault("created_at", item.get("created_at", int(time.time())))
        item.setdefault("migrated_from", "legacy")
        migrated += 1

    with open(STRAT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print("[migrate_strategies] 完成")
    print(f"  已迁移: {migrated} 个策略")
    print(f"  已是新格式: {untouched} 个策略")


if __name__ == "__main__":
    migrate()
