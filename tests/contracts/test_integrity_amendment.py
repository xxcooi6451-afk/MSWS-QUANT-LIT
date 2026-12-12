"""审计修正条款护栏测试（G6 立法）。

IFC §10 审计修正条款：回测记录仅允许修正审计三字段
（integrity_status / integrity_score / integrity_reasons），
其余事实字段禁止 UPDATE；每次修正必须显式留痕（reasons 落库）。
"""
import inspect
import json
import re
from pathlib import Path

import pytest

from quant.db import init_all
from quant.store.run_store import RunStore

ROOT = Path(__file__).resolve().parents[2]
STORE_DIR = ROOT / "quant" / "store"

AUDIT_FIELDS = {"integrity_status", "integrity_score", "integrity_reasons", "status"}
UNIVERSE_SOFT_DELETE_WHITELIST = {"remove_date"}


@pytest.mark.parametrize("py_file", sorted(STORE_DIR.rglob("*.py")),
                         ids=lambda p: p.name)
def test_store_update_only_touches_whitelist(py_file):
    """静态扫描：Store 层所有 UPDATE 语句只允许写白名单字段。"""
    for stmt in re.findall(r'UPDATE\s+\w+\s+SET\s+([^"]+?)\s+WHERE',
                           py_file.read_text(encoding="utf-8"), re.DOTALL):
        cols = {c.strip().split("=")[0] for c in stmt.split(",")}
        allowed = AUDIT_FIELDS | UNIVERSE_SOFT_DELETE_WHITELIST
        illegal = cols - allowed
        assert not illegal, (
            f"{py_file.name} 出现非审计白名单字段 UPDATE: {illegal} "
            f"（铁律3 审计修正条款只允许 {AUDIT_FIELDS}，universe 软删 {UNIVERSE_SOFT_DELETE_WHITELIST}）")


def test_audit_reasons_persisted(tmp_path):
    """修正必须留痕：update_integrity 传 reasons 后落库并可读回。"""
    db = tmp_path / "t.db"
    init_all(db)
    store = RunStore(str(db))
    run_id = store.insert_run({
        "strategy_id": "ma_cross",
        "integrity_status": "UNKNOWN", "integrity_score": 0.0,
    })
    store.update_integrity(run_id, "VERIFIED", 100.0,
                           reasons=["补齐 snapshot/universe 证据"])
    run = store.get_run(run_id)
    assert run["integrity_status"] == "VERIFIED"
    reasons = json.loads(run["integrity_reasons"])
    assert reasons == ["补齐 snapshot/universe 证据"]


def test_amendment_no_reasons_keeps_null(tmp_path):
    """未提供 reasons 时落 NULL（而不是造假理由），由上层负责提供留痕。"""
    db = tmp_path / "t.db"
    init_all(db)
    store = RunStore(str(db))
    run_id = store.insert_run({"strategy_id": "s"})
    store.update_integrity(run_id, "FAILED", 0.0)
    run = store.get_run(run_id)
    assert run["integrity_reasons"] is None


def test_update_integrity_signature_is_audit_only():
    """API 形态白名单：update_integrity 不暴露任何业务事实字段参数。"""
    params = set(inspect.signature(RunStore.update_integrity).parameters)
    forbidden = {"start_date", "end_date", "execution_timing", "engine_version",
                 "parameter_hash", "config_hash", "random_seed", "snapshot_id"}
    assert not (params & forbidden), f"update_integrity 不应允许修改: {params & forbidden}"
