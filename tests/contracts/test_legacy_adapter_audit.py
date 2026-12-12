"""V2.1-MIG §2.6：LegacyRunAdapter 审计契约。

A1: integrity_status 锁定 REFERENCE_ONLY
A2: snapshot_id 标记为 LEGACY-ARCHIVE-*
A3: 适配器不写磁盘（禁止 json.dump / sqlite3.execute）
A4: 统一查询返回 legacy + v2，source 字段区分来源
"""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from datetime import UTC  # noqa: E402

from quant.store.legacy_adapter import (
    BacktestRunRecord,
    LegacyArchiveError,
    LegacyRunAdapter,
    parameter_hash_from_params,
)

# ── Fixtures ─────────────────────────────────────────────────────────────────

LEGACY_PAYLOAD = {
    "strategy": {"type": "ma", "version": "v1"},
    "params": {"short": 5, "long": 20},
    "metrics": {"total_return": 10.0, "sharpe": 1.0},
    "NAV": [{"date": "2018-01-01", "value": 100000.0}],
    "trades": [],
}


# ── A1：integrity_status 锁定 REFERENCE_ONLY ─────────────────────────────────

class TestLegacyIntegrityStatusLocked:
    """Legacy 记录的 integrity_status 永远锁定 REFERENCE_ONLY（ACC §双基线地位）。"""

    def test_record_integrity_status_is_reference_only(self):
        record = BacktestRunRecord(
            run_id="TEST-001",
            strategy_id="ma",
            integrity_status="REFERENCE_ONLY",
        )
        assert record.integrity_status == "REFERENCE_ONLY"

    def test_record_integrity_score_is_zero(self):
        record = BacktestRunRecord(
            run_id="TEST-001",
            strategy_id="ma",
            integrity_score=0.0,
        )
        assert record.integrity_score == 0.0

    def test_frozen_record_immutable(self):
        """BacktestRunRecord 是 frozen dataclass，禁止运行时修改字段。"""
        record = BacktestRunRecord(run_id="TEST-001", strategy_id="ma")
        with pytest.raises(Exception):  # frozen dataclass 不可修改
            record.integrity_status = "CORRECTNESS_BASELINE"

    def test_adapter_yields_reference_only(self, tmp_path):
        """适配器输出的每条记录 integrity_status 必须为 REFERENCE_ONLY。"""
        run_file = tmp_path / "legacy_run_001.json"
        run_file.write_text(json.dumps(LEGACY_PAYLOAD), encoding="utf-8")
        adapter = LegacyRunAdapter(tmp_path)
        records = list(adapter.list_runs())
        assert len(records) == 1
        assert records[0].integrity_status == "REFERENCE_ONLY"
        assert records[0].engine_version == "legacy"
        assert records[0].execution_semantics == "same_bar_close"


# ── A2：snapshot_id 标记为 LEGACY-ARCHIVE ────────────────────────────────────

class TestLegacySnapshotIdMarker:
    """Legacy 记录的 snapshot_id/universe_id 必须以 LEGACY-ARCHIVE 标记（MIG §3.4）。"""

    def test_snapshot_id_legacy_archive_prefix(self, tmp_path):
        run_file = tmp_path / "legacy_run_002.json"
        run_file.write_text(json.dumps(LEGACY_PAYLOAD), encoding="utf-8")
        adapter = LegacyRunAdapter(tmp_path)
        records = list(adapter.list_runs())
        assert len(records) == 1
        assert records[0].snapshot_id == "LEGACY-ARCHIVE"
        assert records[0].universe_id == "LEGACY-ARCHIVE"
        assert records[0].universe_version == "UNKNOWN"

    def test_source_is_legacy_archive(self, tmp_path):
        run_file = tmp_path / "legacy_run_003.json"
        run_file.write_text(json.dumps(LEGACY_PAYLOAD), encoding="utf-8")
        adapter = LegacyRunAdapter(tmp_path)
        records = list(adapter.list_runs())
        assert records[0].source == "legacy_archive"


# ── A3：适配器不写磁盘 ─────────────────────────────────────────────────────

class TestAdapterReadOnly:
    """LegacyRunAdapter 是只读层，任何写操作触发 FAIL（MIG §3.4 + IFC §10）。"""

    def test_adapter_does_not_write_json(self, tmp_path):
        adapter = LegacyRunAdapter(tmp_path)
        write_attempts = []

        original_dump = json.dump

        def tracking_dump(obj, fp, **kwargs):
            write_attempts.append(fp.name)
            return original_dump(obj, fp, **kwargs)

        with patch.object(json, "dump", tracking_dump):
            list(adapter.list_runs())  # 触发扫描

        assert write_attempts == [], (
            f"LegacyRunAdapter 执行了写操作: {write_attempts}"
            "（适配器只读，禁止 json.dump）"
        )

    def test_adapter_does_not_use_sqlite(self, tmp_path):
        """适配器仅读 JSON，不导入/使用 sqlite3。"""
        adapter = LegacyRunAdapter(tmp_path)
        import sqlite3 as sqlite3_module
        connect_calls = []

        original_connect = sqlite3_module.connect

        def tracking_connect(*args, **kwargs):
            connect_calls.append(args)
            return original_connect(*args, **kwargs)

        with patch.object(sqlite3_module, "connect", tracking_connect):
            list(adapter.list_runs())

        assert connect_calls == [], (
            f"LegacyRunAdapter 调用了 sqlite3.connect: {connect_calls}"
            "（LegacyRunAdapter 禁止使用 DB）"
        )

    def test_list_runs_returns_iterator_not_list(self, tmp_path):
        """list_runs() 返回生成器/迭代器（非列表），防止意外全量加载。"""
        adapter = LegacyRunAdapter(tmp_path)
        result = adapter.list_runs()
        assert hasattr(result, "__next__"), \
            "list_runs() 必须返回迭代器，禁止全量加载到内存"


# ── A4：统一查询 source 区分 ────────────────────────────────────────────────

class TestLegacyFieldSources:
    """Legacy 适配记录字段来源正确标注（MIG §7：source=legacy_archive）。"""

    def test_parameter_hash_computed(self):
        params = {"short": 5, "long": 20}
        h = parameter_hash_from_params(params)
        assert len(h) == 64  # SHA-256 hex = 64 chars
        # 同参数同 hash
        assert h == parameter_hash_from_params({"long": 20, "short": 5})  # sort_keys=True

    def test_adapter_preserves_strategy_id(self, tmp_path):
        payload = dict(LEGACY_PAYLOAD)
        payload["strategy"] = {"type": "boll", "version": "v2"}
        run_file = tmp_path / "legacy_boll.json"
        run_file.write_text(json.dumps(payload), encoding="utf-8")
        adapter = LegacyRunAdapter(tmp_path)
        records = list(adapter.list_runs())
        assert records[0].strategy_id == "boll"
        assert records[0].strategy_version == "v2"

    def test_missing_fields_raises_not_silent(self, tmp_path):
        """缺必需字段时抛 LegacyArchiveError，不静默丢弃。

        list_runs 跳过损坏记录（保证批量扫描可用），但损坏本身必须可被识别：
        get_run 返回 None 之外，直接 _parse 必抛 LegacyArchiveError。
        旧版断言 `all(...) or len==0` 是永真式，已废除。
        """
        broken = {"strategy": {}, "params": {}}  # 缺 metrics/NAV/trades
        run_file = tmp_path / "broken.json"
        run_file.write_text(json.dumps(broken), encoding="utf-8")
        adapter = LegacyRunAdapter(tmp_path)
        # 批量扫描：损坏记录被跳过
        assert list(adapter.list_runs()) == []
        # 单点解析：损坏必抛，不得静默
        with pytest.raises(LegacyArchiveError):
            adapter._parse(run_file)

    def test_created_at_is_shanghai_time(self, tmp_path):
        """created_at 回归：mtime(UTC 纪元秒) 必须正确换算为 UTC+8 并贴 +08:00。

        历史 bug：UTC 时刻直接贴 +08:00 标签，落后真实上海时间 8 小时。
        """
        from datetime import datetime, timedelta

        run_file = tmp_path / "tz_check.json"
        run_file.write_text(json.dumps(LEGACY_PAYLOAD), encoding="utf-8")
        epoch = 1700000000  # 2023-11-14T22:13:20Z
        import os
        os.utime(run_file, (epoch, epoch))
        adapter = LegacyRunAdapter(tmp_path)
        rec = adapter.get_run("tz_check")
        expect_utc = datetime.fromtimestamp(epoch, tz=UTC)
        expect = (expect_utc + timedelta(hours=8)).strftime("%Y-%m-%dT%H:%M:%S+08:00")
        assert rec.created_at == expect
        assert rec.created_at.endswith("+08:00")

    def test_runquery_protocol_satisfied(self, tmp_path):
        """LegacyRunAdapter 必须完整满足 RunQuery Protocol（含 get_lineage）。"""
        from quant.store.legacy_adapter import RunQuery

        adapter = LegacyRunAdapter(tmp_path)
        assert isinstance(adapter, RunQuery)
        assert adapter.get_lineage("missing_id") is None

    def test_get_run_returns_record_or_none(self, tmp_path):
        adapter = LegacyRunAdapter(tmp_path)
        run_file = tmp_path / "get_test.json"
        run_file.write_text(json.dumps(LEGACY_PAYLOAD), encoding="utf-8")
        result = adapter.get_run("get_test")
        assert result is not None
        assert result.run_id == "get_test"
        assert result.source == "legacy_archive"

    def test_get_run_nonexistent_returns_none(self, tmp_path):
        adapter = LegacyRunAdapter(tmp_path)
        assert adapter.get_run("non_existent_run_id") is None

    def test_get_payload_returns_raw_json(self, tmp_path):
        adapter = LegacyRunAdapter(tmp_path)
        run_file = tmp_path / "payload_test.json"
        run_file.write_text(json.dumps(LEGACY_PAYLOAD), encoding="utf-8")
        payload = adapter.get_payload("payload_test")
        assert payload is not None
        assert payload["strategy"]["type"] == "ma"
        assert "NAV" in payload
