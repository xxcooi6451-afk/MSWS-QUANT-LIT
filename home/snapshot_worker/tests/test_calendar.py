"""calendar 模块单元测试。"""
from datetime import datetime

from home.snapshot_worker.calendar import (
    is_trading_day,
    next_trading_day,
    previous_trading_day,
    snapshot_id_for,
    today_str,
)


class TestIsTradingDay:
    """交易日判断。"""

    def test_weekday_is_trading_day(self):
        """周一~周五且不在节假日 → 是交易日。"""
        # 2026-09-14 是周一，2026-09-15 是周二
        assert is_trading_day(datetime(2026, 9, 14)) is True
        assert is_trading_day(datetime(2026, 9, 15)) is True

    def test_weekend_is_not_trading_day(self):
        """周六周日 → 不是交易日。"""
        # 2026-09-12 是周六，2026-09-13 是周日
        assert is_trading_day(datetime(2026, 9, 12)) is False
        assert is_trading_day(datetime(2026, 9, 13)) is False

    def test_holiday_is_not_trading_day(self):
        """2026 年节假日 → 不是交易日。"""
        assert is_trading_day(datetime(2026, 10, 1)) is False  # 国庆
        assert is_trading_day(datetime(2026, 2, 16)) is False  # 春节

    def test_default_arg_is_today(self):
        """不传参时默认检查今天。"""
        result = is_trading_day()
        assert isinstance(result, bool)


class TestNextTradingDay:
    """下一交易日计算。"""

    def test_friday_next_is_friday_itself(self):
        """周五调用 next_trading_day → 返回自身（含自身若是交易日）。"""
        result = next_trading_day(datetime(2026, 9, 11))
        assert result.weekday() == 4  # 周五
        assert result.day == 11

    def test_saturday_next_is_monday(self):
        """周六 → 跳到下周一。"""
        result = next_trading_day(datetime(2026, 9, 12))
        assert result.weekday() == 0
        assert result.day == 14

    def test_monday_next_is_monday_itself(self):
        """周一 → 返回自身（含自身若是交易日）。"""
        result = next_trading_day(datetime(2026, 9, 14))
        assert result == datetime(2026, 9, 14)


class TestPreviousTradingDay:
    """上一交易日计算。"""

    def test_monday_prev_is_monday_itself(self):
        """周一调用 previous_trading_day → 返回自身（含自身若是交易日）。"""
        result = previous_trading_day(datetime(2026, 9, 14))
        assert result.weekday() == 0  # 周一
        assert result.day == 14

    def test_saturday_prev_is_friday(self):
        """周六 → 上一交易日是本周五。"""
        result = previous_trading_day(datetime(2026, 9, 12))
        assert result.weekday() == 4
        assert result.day == 11


class TestSnapshotId:
    """snapshot_id 生成。"""

    def test_format(self):
        """YYYYMMDD-001 格式。"""
        sid = snapshot_id_for(datetime(2026, 9, 11))
        assert sid == "SNAP-20260911-001"

    def test_same_day_same_id(self):
        """同一日多次调用 → 同一 ID（幂等）。"""
        sid1 = snapshot_id_for(datetime(2026, 9, 11))
        sid2 = snapshot_id_for(datetime(2026, 9, 11))
        assert sid1 == sid2


class TestTodayStr:
    """today_str 函数。"""

    def test_format(self):
        """返回 YYYY-MM-DD 格式。"""
        result = today_str()
        assert len(result) == 10
        assert result[4] == "-" and result[7] == "-"
