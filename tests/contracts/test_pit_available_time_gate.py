"""PR-05b 契约测试：available_time 门径（EXEC-03 修订① / 审计 Finding-1）。

新文件名，不覆盖既有 test_pit_contract.py（覆盖事故铁律）。
核心场景：收盘后公告当日不可见、时段内公告当日 15:00 前不可见、
无日历拒绝派生、REALTIME 豁免。

注：本文件为有意改名。语义上对应旧名 test_pit_available_time_contract.py，
但因覆盖事故铁律改为 _gate.py 后缀，避免触发 test_pit_contract.py 的误覆盖保护。
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from quant.common.errors import PITViolation  # noqa: E402
from quant.store.pit_store import (  # noqa: E402
    PITStore,
    derive_available_time,
    normalize_record_available_time,
)


# 2020-04-20 周一、2020-04-21 周二均为交易日；2020-04-25 周六非交易日
class _StubCalendar:
    HOLIDAYS = set()

    def is_trading_day(self, d):
        return d.weekday() < 5 and d.isoformat() not in self.HOLIDAYS

    def next_trading_day(self, d):
        from datetime import timedelta
        d = d + timedelta(days=1)
        while not self.is_trading_day(d):
            d = d + timedelta(days=1)
        return d


@pytest.fixture()
def store(tmp_path):
    # 构造签名以仓库实际为准；若 PITStore 构造不同，仅改本 fixture
    return PITStore(db_path=str(tmp_path / 'pit.db'))


def _record(entity, obs, ann=None, avail=None, version=1, value='X'):
    return {'entity_id': entity, 'observation_time': obs, 'announcement_time': ann,
            'available_time': avail, 'version': version, 'ingestion_time': obs,
            'value': value, 'supersedes': None}


def _append(store, record, calendar=None):
    rec = normalize_record_available_time(dict(record), calendar)
    store.append_revision(rec)          # 若实际方法名不同（如 append），仅改此处
    return rec


def test_after_close_announcement_invisible_until_next_trading_day(store):
    """Finding-1 核心：收盘后 23:00 公告，当日 15:00 的信号不可见，次日 09:00 可见。"""
    cal = _StubCalendar()
    rec = _append(store, _record('EPS', '2019-12-31', ann='2020-04-20 23:00:00'), cal)
    assert rec['available_time'].startswith('2020-04-21')   # 派生为次一交易日 09:00

    assert store.query(entity_id='EPS', observation_time='2019-12-31',
                       as_of='2020-04-20 15:00:00') is None
    assert store.query(entity_id='EPS', observation_time='2019-12-31',
                       as_of='2020-04-20 23:59:59') is None
    got = store.query(entity_id='EPS', observation_time='2019-12-31',
                      as_of='2020-04-21 09:00:00')
    assert got is not None and got['value'] == 'X'


def test_intraday_announcement_available_at_1500(store):
    """时段内 10:00 公告 → 当日 14:59 不可见，15:00 可见。"""
    cal = _StubCalendar()
    rec = _append(store, _record('REV', '2020-03-31', ann='2020-04-20 10:00:00'), cal)
    assert rec['available_time'].startswith('2020-04-20')

    assert store.query(entity_id='REV', observation_time='2020-03-31',
                       as_of='2020-04-20 14:59:59') is None
    assert store.query(entity_id='REV', observation_time='2020-03-31',
                       as_of='2020-04-20 15:00:00') is not None


def test_append_without_available_and_without_calendar_fails(store):
    """有公告但缺 available_time 且无日历 → PITViolation，拒绝猜测（IFC-EXEC §17）。"""
    with pytest.raises(PITViolation):
        _append(store, _record('CF', '2020-03-31', ann='2020-04-20 10:00:00'),
                calendar=None)


def test_realtime_record_exempt_from_available_gate(store):
    """REALTIME（announcement 与 available 双空）→ 立即可见，不被 available 门径阻挡。"""
    _append(store, _record('PX', '2020-04-20'), calendar=None)   # 双空，无日历也允许
    got = store.query(entity_id='PX', observation_time='2020-04-20',
                      as_of='2020-04-20 09:31:00')
    assert got is not None


def test_derive_unit_rules():
    """派生函数单元规则：周五收盘后 → 下周一 09:00；非交易日公告 → 下一交易日。"""
    cal = _StubCalendar()
    fri_close = derive_available_time('2020-04-24 20:00:00', cal)   # 周五
    assert fri_close.isoformat(sep=' ') == '2020-04-27 09:00:00'
    sat_ann = derive_available_time('2020-04-25 10:00:00', cal)     # 周六
    assert sat_ann.isoformat(sep=' ') == '2020-04-27 09:00:00'
    assert derive_available_time(None, cal) is None
    assert derive_available_time('', cal) is None
