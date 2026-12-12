"""P1 契约测试：TradeCalendar（A 股交易日历）。

覆盖：周末休市、法定节假日休市、调休周末不开市、next/previous 严格口径、
自定义注入与 JSON 覆盖、与 pit_store.derive_available_time 的协议对接。
"""
from datetime import date

import pytest

from quant.store import DEFAULT_CN_CALENDAR, TradeCalendar
from quant.store.pit_store import derive_available_time


@pytest.fixture()
def cal():
    return DEFAULT_CN_CALENDAR


def test_weekend_not_trading(cal):
    assert not cal.is_trading_day(date(2024, 5, 18))   # 周六
    assert not cal.is_trading_day(date(2024, 5, 19))   # 周日


def test_weekday_trading(cal):
    assert cal.is_trading_day(date(2024, 5, 20))       # 周一，普通交易日


def test_holiday_not_trading(cal):
    assert not cal.is_trading_day(date(2024, 2, 12))   # 2024 春节（周一）
    assert not cal.is_trading_day(date(2024, 10, 3))   # 2024 国庆
    assert not cal.is_trading_day(date(2025, 1, 28))   # 2025 除夕（周二）


def test_makeup_weekend_still_closed(cal):
    """调休补班的周末（2024 春节前 02-04 周日、节后 02-18 周日）股市不开。"""
    assert not cal.is_trading_day(date(2024, 2, 4))
    assert not cal.is_trading_day(date(2024, 2, 18))


def test_next_trading_day_strictly_after(cal):
    assert cal.next_trading_day(date(2024, 5, 17)) == date(2024, 5, 20)   # 周五→周一
    assert cal.next_trading_day(date(2024, 2, 9)) == date(2024, 2, 19)    # 除夕→春节后开市
    assert cal.next_trading_day(date(2024, 5, 20)) == date(2024, 5, 21)   # 交易日也不含自身


def test_previous_trading_day_strictly_before(cal):
    assert cal.previous_trading_day(date(2024, 5, 20)) == date(2024, 5, 17)
    assert cal.previous_trading_day(date(2024, 2, 19)) == date(2024, 2, 9)   # 除夕当日有交易


def test_custom_holidays_injection():
    cal = TradeCalendar(holidays={"2024-05-20"})
    assert not cal.is_trading_day(date(2024, 5, 20))
    assert cal.next_trading_day(date(2024, 5, 17)) == date(2024, 5, 21)


def test_from_json(tmp_path):
    p = tmp_path / "holidays.json"
    p.write_text('{"holidays": ["2030-01-02"]}', encoding="utf-8")
    cal = TradeCalendar.from_json(p)
    assert not cal.is_trading_day(date(2030, 1, 2))


def test_integrates_with_derive_available_time(cal):
    """协议对接：收盘后周五公告 → 下周一 09:00；春节前收盘后 → 节后首日 09:00。"""
    assert derive_available_time("2024-05-17 18:00:00", cal).isoformat(" ") \
        == "2024-05-20 09:00:00"
    assert derive_available_time("2024-02-09 16:00:00", cal).isoformat(" ") \
        == "2024-02-19 09:00:00"
    assert derive_available_time("2024-05-20 10:00:00", cal).isoformat(" ") \
        == "2024-05-20 15:00:00"
