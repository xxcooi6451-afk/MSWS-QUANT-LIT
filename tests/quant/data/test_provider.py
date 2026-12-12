from quant.data.provider import filter_trading_days, is_trading_day


class TestCalendar:
    def test_weekday(self):
        assert is_trading_day('2024-01-02')  # 周二
        assert not is_trading_day('2024-01-06') # 周六

    def test_holiday(self):
        assert not is_trading_day('2024-02-10') # 春节

    def test_filter(self):
        # filter_trading_days 接受包含 date 字段的字典列表
        bars = [
            {'date': '2024-01-01'},
            {'date': '2024-01-02'},
            {'date': '2024-01-03'},
            {'date': '2024-01-06'}
        ]
        filtered = filter_trading_days(bars)
        dates = [b['date'] for b in filtered]
        assert '2024-01-02' in dates
        assert '2024-01-06' not in dates
