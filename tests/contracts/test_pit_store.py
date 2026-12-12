"""P0-03 PITStore 集成契约测试。

覆盖 quant/store/pit_store.py 全 API：
  insert / insert_bulk / query / query_range / get_latest / DataTypePolicy
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quant.db import init_all
from quant.exceptions import DataLookAheadError, PITViolation
from quant.store.pit_store import DataTypePolicy, PITRecord, PITStore


@pytest.fixture
def pit_db(tmp_path):
    db_path = str(tmp_path / "pit.db")
    init_all(db_path)
    return PITStore(db_path)


def _make_record(record_id, entity="sh600519",
                 obs="2018-06-30", ann="2018-08-19T18:00:00",
                 avail="2018-08-20T08:00:00", version=1,
                 correction=False, **kwargs) -> PITRecord:
    return PITRecord(
        record_id=record_id,
        entity_id=entity,
        observation_time=obs,
        announcement_time=ann,
        available_time=avail,
        ingestion_time="2018-08-20T08:00:01",
        value_json=json.dumps({"value": 10.0}),
        version=version,
        is_correction=correction,
        source_id="src",
        confidence=1.0,
        **kwargs,
    )


class TestPITStoreInsert:
    def test_insert_and_query(self, pit_db):
        rec = _make_record("v1", avail="2018-08-20T08:00:00", version=1)
        pit_db.insert(rec)
        result = pit_db.query("sh600519", "2018-06-30", "2018-08-20T12:00:00",
                               "2018-08-20T12:00:00")
        assert result is not None
        assert result.record_id == "v1"
        assert result.version == 1

    def test_insert_idempotent(self, pit_db):
        rec = _make_record("v1")
        pit_db.insert(rec)
        pit_db.insert(rec)  # 不抛异常（OR IGNORE）
        # 仍只有一条
        rows = pit_db.query_range("sh600519", "2018-06-30", "2018-06-30",
                                    "2018-08-20T12:00:00", "2018-08-20T12:00:00")
        assert len(rows) == 1

    def test_insert_bulk(self, pit_db):
        records = [
            _make_record("bulk1", avail="2018-08-20T08:00:00", version=1),
            _make_record("bulk2", avail="2018-08-21T08:00:00", version=1),
        ]
        n = pit_db.insert_bulk(records)
        assert n == 2

    def test_query_as_of_sees_only_available(self, pit_db):
        """as_of 在 v1 可用后、v2 可用前 → 只能看到 v1。"""
        pit_db.insert(_make_record("v1", avail="2018-08-20T08:00:00", version=1))
        pit_db.insert(_make_record("v2", avail="2018-08-21T08:00:00", version=2))
        result = pit_db.query("sh600519", "2018-06-30", "2018-08-20T12:00:00",
                               "2018-08-20T12:00:00")
        assert result.record_id == "v1"

    def test_query_returns_latest_version(self, pit_db):
        pit_db.insert(_make_record("v1", avail="2018-08-20T08:00:00", version=1))
        pit_db.insert(_make_record("v2", avail="2018-08-21T08:00:00", version=2))
        result = pit_db.query("sh600519", "2018-06-30", "2018-08-22T09:00:00",
                               "2018-08-22T09:00:00")
        assert result.record_id == "v2"
        assert result.version == 2

    def test_query_returns_none_when_not_available(self, pit_db):
        pit_db.insert(_make_record("v1", avail="2018-08-20T08:00:00"))
        result = pit_db.query("sh600519", "2018-06-30", "2018-08-19T23:59:59",
                               "2018-08-19T23:59:59")
        assert result is None

    def test_announcement_before_available_not_visible(self, pit_db):
        """公告发生但 available 未到 → 不可见（IFC 铁律2）。"""
        pit_db.insert(_make_record("v1", ann="2018-08-19T18:00:00",
                                   avail="2018-08-20T08:00:00"))
        result = pit_db.query("sh600519", "2018-06-30", "2018-08-20T00:00:00",
                               "2018-08-20T00:00:00")
        assert result is None

    def test_as_of_exceeds_simulation_raises(self, pit_db):
        pit_db.insert(_make_record("v1"))
        with pytest.raises(DataLookAheadError, match="as_of.*simulation_time"):
            pit_db.query("sh600519", "2018-06-30",
                          "2026-01-06", "2026-01-05T15:00:00")


class TestPITStoreQueryRange:
    def test_query_range(self, pit_db):
        pit_db.insert(_make_record("r1", obs="2018-06-30",
                                   avail="2018-08-20T08:00:00", version=1))
        pit_db.insert(_make_record("r2", obs="2018-07-31",
                                   avail="2018-08-21T08:00:00", version=1))
        pit_db.insert(_make_record("r3", obs="2018-08-31",
                                   avail="2018-08-22T08:00:00", version=1))
        rows = pit_db.query_range("sh600519", "2018-06-30", "2018-07-31",
                                   "2018-08-21T23:59:59", "2018-08-21T23:59:59")
        assert len(rows) == 2
        assert [r.record_id for r in rows] == ["r1", "r2"]


class TestDataTypePolicy:
    def test_financial_report_policy_ok(self):
        rec = _make_record("fin1")
        policy = DataTypePolicy(DataTypePolicy.FINANCIAL_REPORT)
        policy.validate(rec)  # 无异常

    def test_financial_report_announcement_before_observation_raises(self):
        rec = _make_record("fin1", ann="2018-01-01", obs="2018-12-31")
        policy = DataTypePolicy(DataTypePolicy.FINANCIAL_REPORT)
        with pytest.raises(PITViolation, match="时间偏序违规"):
            policy.validate(rec)

    def test_realtime_policy_requires_available(self):
        rec = _make_record("rt1", avail="")
        policy = DataTypePolicy(DataTypePolicy.REALTIME)
        with pytest.raises(PITViolation, match="REALTIME 数据缺少 available_time"):
            policy.validate(rec)

    def test_realtime_passes_without_announcement(self):
        rec = _make_record("rt2", ann="", avail="2018-08-20T08:00:00")
        policy = DataTypePolicy(DataTypePolicy.REALTIME)
        policy.validate(rec)  # 无异常


class TestNormalizeNoMutation:
    """F-4 防回归：normalize_record_available_time 不得修改入参 dict。"""

    def test_input_dict_not_mutated(self):
        from quant.store.pit_store import normalize_record_available_time
        from quant.store.trade_calendar import DEFAULT_CN_CALENDAR as cal
        rec = {'entity_id': 'E', 'observation_time': '2024-03-31',
               'announcement_time': '2024-05-17 18:00:00'}
        out = normalize_record_available_time(rec, cal)
        assert 'available_time' not in rec            # 入参未被改
        assert out['available_time'] == '2024-05-20 09:00:00'
        assert out is not rec                          # 返回副本


class _TradingDayGiven:
    """最小交易日历桩：周一~周五为交易日。"""

    def is_trading_day(self, d):
        return d.weekday() < 5

    def next_trading_day(self, d):
        from datetime import timedelta
        d = d + timedelta(days=1)
        while not self.is_trading_day(d):
            d = d + timedelta(days=1)
        return d


class TestAppendRevisions:
    """F-1 批量入口契约：语义对齐 append_revision，单事务批量落库。"""

    def _rec(self, i, ann=None, avail=None):
        return {'entity_id': f'B{i}', 'observation_time': '2024-03-31',
                'announcement_time': ann, 'available_time': avail,
                'ingestion_time': '2024-04-01 00:00:00', 'value': i}

    def test_batch_insert_and_query(self, tmp_path):
        store = PITStore(str(tmp_path / 's.db'), calendar=_TradingDayGiven())
        n = store.append_revisions([
            self._rec(0, ann='2024-05-17 18:00:00'),
            self._rec(1, ann='2024-05-16 10:00:00'),
            self._rec(2),  # REALTIME 双空
        ])
        assert n == 3
        # 盘后发公告 → 次一交易日 09:00 可见
        got = store.query('B0', '2024-03-31', '2024-05-20 09:00:00')
        assert got is not None and got['value'] == 0
        # 时段内公告 → 当日 15:00 可见
        got = store.query('B1', '2024-03-31', '2024-05-16 15:00:00')
        assert got is not None
        # REALTIME 立即可见
        assert store.query('B2', '2024-03-31', '2024-03-31 00:00:01') is not None

    def test_normalize_failure_rolls_back_all(self, tmp_path):
        """任一条记录需派生而无日历 → 整体 PITViolation，零写入。"""
        store = PITStore(str(tmp_path / 's.db'))   # 无日历
        with pytest.raises(PITViolation):
            store.append_revisions([
                self._rec(0),                       # REALTIME，本来可写
                self._rec(1, ann='2024-05-17 18:00:00'),  # 需派生 → 失败
            ])
        assert store.query('B0', '2024-03-31', '2024-03-31 00:00:01') is None

    def test_duplicate_record_id_skipped(self, tmp_path):
        store = PITStore(str(tmp_path / 's.db'))
        rid = store.append_revision(self._rec(0))
        n = store.append_revisions([dict(self._rec(0), record_id=rid),
                                    self._rec(1)])
        assert n == 1  # 重复 record_id 跳过

    def test_throughput_smoke(self, tmp_path):
        """批量 5000 条应在秒级完成（F-1 口径：远快于逐条 append）。"""
        import time
        store = PITStore(str(tmp_path / 's.db'), calendar=_TradingDayGiven())
        recs = [self._rec(i, ann='2024-05-16 10:00:00') for i in range(5000)]
        t0 = time.perf_counter()
        n = store.append_revisions(recs)
        dt = time.perf_counter() - t0
        assert n == 5000 and dt < 5.0


class TestTimestampCanonicalization:
    """F-2：写入侧与查询侧时间戳格式归一，'T'/小数秒等异构格式不破坏门径。"""

    def test_t_separator_write_matches_plain_query(self, tmp_path):
        store = PITStore(str(tmp_path / 's.db'))
        store.append_revision({
            'entity_id': 'T1', 'observation_time': '2024-03-31',
            'announcement_time': '2024-04-10T10:00:00',
            'available_time': '2024-04-10T15:00:00',
            'ingestion_time': '2024-04-10T15:30:00', 'value': 1})
        # 空格格式 as_of 应命中 T 分隔写入的记录
        got = store.query('T1', '2024-03-31', '2024-04-10 15:00:00')
        assert got is not None
        assert got.announcement_time == '2024-04-10 10:00:00'  # 已归一
        assert got.available_time == '2024-04-10 15:00:00'

    def test_fractional_seconds_normalized(self, tmp_path):
        store = PITStore(str(tmp_path / 's.db'))
        store.append_revision({
            'entity_id': 'T2', 'observation_time': '2024-03-31',
            'announcement_time': '2024-04-10 10:00:00.123456',
            'available_time': '2024-04-10 15:00:00.999',
            'ingestion_time': '2024-04-10 15:30:00', 'value': 1})
        got = store.query('T2', '2024-03-31', '2024-04-10 15:00:00')
        assert got is not None
        assert got.available_time == '2024-04-10 15:00:00'

    def test_t_separator_query_as_of(self, tmp_path):
        """查询侧：as_of 传 'T' 格式与空格格式结果一致。"""
        store = PITStore(str(tmp_path / 's.db'))
        store.append_revision({
            'entity_id': 'T3', 'observation_time': '2024-03-31',
            'announcement_time': '2024-04-10 10:00:00',
            'available_time': '2024-04-10 15:00:00',
            'ingestion_time': '2024-04-10 15:30:00', 'value': 1})
        assert store.query('T3', '2024-03-31', '2024-04-10T15:00:00') is not None
        assert store.query('T3', '2024-03-31', '2024-04-10T14:59:59') is None
