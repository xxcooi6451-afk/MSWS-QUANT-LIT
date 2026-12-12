"""IFC-R3 §6：依赖方向 + DB Access 契约。

- quant/ 内模块只能通过 Store/Repository 层访问 DB（禁止引擎直连 sqlite3）。
- legacy deploy/core.py（引擎语义）不得 import sqlite3。
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SQLITE_IMPORT = re.compile(r"^\s*(import sqlite3|from sqlite3)", re.MULTILINE)

# Store/Repository 层白名单（IFC §6）
STORE_WHITELIST = {
    "quant/db.py",
    "quant/store/__init__.py",
    "quant/store/pit_store.py",
    "quant/store/snapshot_store.py",
    "quant/store/run_store.py",
    "quant/store/sector_db.py",
    "quant/store/universe_store.py",
    "quant/data/tdx_concept_store.py",
    "quant/evidence/store.py",
    "quant/research/global_ledger.py",
    "quant/theme/master/db.py",  # 主题主数据连接工厂
    "quant/theme/master/theme_master.py",  # ThemeMasterStore 持久层
    "quant/valuation/data_loader.py",  # 估值数据加载器：读取本地概念数据库
    "quant/valuation/core_db.py",  # 估值 CORE 事实表 Repository（DDL/连接/查询）
}


def _scan(base, whitelist):
    offenders = []
    if not base.exists():
        return offenders
    for path in base.rglob("*.py"):
        rel = path.relative_to(ROOT).as_posix()
        if rel in whitelist:
            continue
        if SQLITE_IMPORT.search(path.read_text(encoding="utf-8", errors="ignore")):
            offenders.append(rel)
    return offenders


def test_engine_semantics_has_no_db_access():
    offenders = _scan(ROOT / "deploy", whitelist=set())
    assert not offenders, f"legacy 引擎层禁止直接访问 DB（IFC §6）: {offenders}"


def test_quant_db_access_only_via_store():
    quant = ROOT / "quant"
    if not quant.exists():
        return  # quant/ 未建，规则待激活；deploy 层已由上一测试守护
    offenders = _scan(quant, whitelist=STORE_WHITELIST)
    assert not offenders, (
        f"DB 写入必须经 Store/Repository 层（IFC §6），越权文件: {offenders}"
    )
