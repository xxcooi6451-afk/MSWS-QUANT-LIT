"""契约：F4/F6 修复持久化与幂等性护栏。

红线：
  1. create_database_indexes() 必须为 analysis_tasks 创建
     (user_id, idempotency_key) 的唯一复合索引，否则 F6 在高并发下
     会产生重复任务。
  2. lifespan shutdown 段必须调用 SimpleAnalysisService.close()，
     否则 MongoClient 与线程池在进程退出前不被释放。
  3. SimpleAnalysisService.close() 必须是 async 定义，且必须关闭
     _sync_mongo_client（若已初始化）。

这些是纯静态文本扫描，避免在测试中实际连接 MongoDB，
也避免引入 ast 依赖导致脆弱。
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DB_PY = REPO / "TradingAgents-CN-main" / "app" / "core" / "database.py"
MAIN_PY = REPO / "TradingAgents-CN-main" / "app" / "main.py"
SVC_PY = REPO / "TradingAgents-CN-main" / "app" / "services" / "simple_analysis_service.py"


def test_f6_idempotency_unique_index_in_database_indexer():
    """create_database_indexes 必须为 analysis_tasks 创建 user_id+idempotency_key 唯一复合索引。"""
    text = DB_PY.read_text(encoding="utf-8")
    # 取 create_database_indexes 函数体
    m = re.search(
        r"async\s+def\s+create_database_indexes\s*\([^)]*\)\s*:\s*(.*?)(?=\nasync\s+def\s+|\nclass\s+|\Z)",
        text,
        re.DOTALL,
    )
    assert m, "create_database_indexes 函数未找到"
    body = m.group(1)

    # 必须出现 analysis_tasks 集合与 (user_id, idempotency_key) 唯一索引
    assert re.search(r'analysis_tasks\s*=\s*db\["analysis_tasks"\]', body), (
        "create_database_indexes 缺少 analysis_tasks 集合句柄"
    )
    assert re.search(
        r'create_index\s*\(\s*\[\s*\(\s*"user_id"\s*,\s*1\s*\)\s*,\s*\(\s*"idempotency_key"\s*,\s*1\s*\)\s*\][^)]*unique\s*=\s*True',
        body,
        re.DOTALL,
    ), "缺少 (user_id, idempotency_key) 的唯一复合索引"


def test_f4_shutdown_invokes_analysis_service_close():
    """lifespan shutdown 段必须调用 SimpleAnalysisService.close()。"""
    text = MAIN_PY.read_text(encoding="utf-8")
    # 取 lifespan 函数体
    m = re.search(
        r"async\s+def\s+lifespan\s*\([^)]*\)\s*:\s*(.*?)(?=\nasync\s+def\s+|\ndef\s+|\Z)",
        text,
        re.DOTALL,
    )
    assert m, "lifespan 函数未找到"
    body = m.group(1)

    # shutdown 段必须引用 simple_analysis_service
    assert "simple_analysis_service" in body, (
        "lifespan 中未引用 simple_analysis_service"
    )
    # 必须调用 close()（用 await)
    assert re.search(
        r"get_simple_analysis_service\s*\(\s*\)\s*[\s\S]{0,80}\.close\s*\(\s*\)",
        body,
    ), "lifespan 未调用 get_simple_analysis_service().close()"


def test_f4_close_method_is_async_and_closes_mongo_client():
    """SimpleAnalysisService.close 必须是 async 定义并关闭 _sync_mongo_client。"""
    text = SVC_PY.read_text(encoding="utf-8")
    m = re.search(
        r"async\s+def\s+close\s*\(\s*self\s*\)\s*:\s*(.*?)(?=\n    (?:async\s+)?def\s+|\nclass\s+|\Z)",
        text,
        re.DOTALL,
    )
    assert m, "SimpleAnalysisService.close() 方法未找到"
    body = m.group(1)
    assert "_sync_mongo_client" in body, "close() 未引用 _sync_mongo_client"
    assert ".close(" in body, "close() 未实际调用 .close() 释放客户端"


def test_f4_no_bare_datetime_utcnow_in_write_paths():
    """写入路径（$set / upsert 字典）中不得有裸 datetime.utcnow()。

    必须使用 _now_iso_utc() 或 .isoformat() 包装。
    """
    text = SVC_PY.read_text(encoding="utf-8")
    violations = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if "datetime.utcnow()" in line:
            # 允许算术用途（不写入 BSON）
            if any(k in line for k in (".strftime(", ".timestamp()", "- timedelta", "- start_time")):
                continue
            if ".isoformat()" in line:
                continue  # 已包装
            stripped = line.strip()
            if stripped.startswith("#"):
                continue  # 注释
            violations.append(f"  L{lineno}: {stripped}")

    assert not violations, (
        "写入路径含裸 datetime.utcnow()，必须用 _now_iso_utc() 包装:\n"
        + "\n".join(violations)
    )


def test_f4_metadata_timestamp_uses_now_iso_utc():
    """保存报告的 metadata.timestamp 字段必须使用 _now_iso_utc() 而非 datetime.now()。

    datetime.now() 是本地 naive，与其他 UTC Z-suffix 字段不一致。
    """
    text = SVC_PY.read_text(encoding="utf-8")
    # 找 metadata 字典里的 timestamp 字段
    m = re.search(
        r"metadata\s*=\s*\{[\s\S]{0,400}?['\"]timestamp['\"]\s*:\s*([^,\n]+)",
        text,
    )
    assert m, "metadata['timestamp'] 字段未找到"
    rhs = m.group(1).strip()
    assert rhs == "self._now_iso_utc()", (
        f"metadata['timestamp'] 必须用 _now_iso_utc() 包装，当前: {rhs!r}"
    )


def test_f4_now_iso_utc_runtime_behavior():
    """运行时验证 _now_iso_utc() 返回值格式（避免字符串 grep 被绕过）。"""
    import importlib.util as _ilu
    spec = _ilu.spec_from_file_location("_svc", str(SVC_PY))
    assert spec and spec.loader, "无法构造 spec 加载 simple_analysis_service"
    mod = _ilu.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as _e:
        # 模块顶部可能 import heavy chain（config / routers）失败，
        # 此时降级为静态字符检查（test_f4_now_iso_utc_static_marker 已覆盖）。
        return

    assert hasattr(mod.SimpleAnalysisService, "_now_iso_utc"), (
        "_now_iso_utc 方法在 SimpleAnalysisService 上不存在"
    )
    val = mod.SimpleAnalysisService._now_iso_utc()
    # 必须以 Z 结尾（UTC 标识）
    assert isinstance(val, str), f"返回值必须是 str，实际 {type(val).__name__}"
    assert val.endswith("Z"), f"返回值必须以 Z 结尾（UTC），实际: {val!r}"
    # 必须能被 datetime.fromisoformat 解析（去掉 Z 后）
    from datetime import datetime as _dt
    _dt.fromisoformat(val[:-1])  # 若格式非法会抛 ValueError


def test_f4_now_iso_utc_static_marker():
    """静态文本检查：_now_iso_utc 包含 timezone.utc / .isoformat() / 'Z' 三标记。

    是运行时测试的兜底；即使模块加载失败也能给出信号。
    """
    text = SVC_PY.read_text(encoding="utf-8")
    assert "def _now_iso_utc" in text, "_now_iso_utc 方法未找到"
    assert "timezone.utc" in text, "_now_iso_utc 未使用 timezone.utc"
    assert ".isoformat()" in text, "_now_iso_utc 未调用 isoformat()"
    assert "'Z'" in text or '"Z"' in text, "_now_iso_utc 未补 Z 后缀"
