"""P2 Task1：粒度工具函数契约。"""
import pytest

from quant.data.bars import (
    VALID_GRANULARITIES,
    bar_time,
    is_intraday,
    normalize_bar_datetime,
    validate_granularity,
)


def test_valid_granularities_membership():
    assert "1d" in VALID_GRANULARITIES
    for g in ("5m", "15m", "30m", "60m"):
        assert g in VALID_GRANULARITIES


def test_validate_granularity_pass_through():
    assert validate_granularity("1d") == "1d"
    assert validate_granularity("5m") == "5m"


def test_validate_granularity_rejects_unknown():
    with pytest.raises(ValueError, match="granularity"):
        validate_granularity("1m")


def test_is_intraday():
    assert is_intraday("5m") is True
    assert is_intraday("1d") is False


def test_bar_time_daily_uses_date():
    bar = {"date": "2026-09-15", "close": 10.0}
    assert bar_time(bar, "1d") == "2026-09-15"


def test_bar_time_intraday_prefers_datetime():
    bar = {"date": "2026-09-15", "datetime": "2026-09-15 14:55", "close": 10.0}
    assert bar_time(bar, "5m") == "2026-09-15 14:55"


def test_bar_time_intraday_missing_datetime_raises():
    with pytest.raises(KeyError):
        bar_time({"date": "2026-09-15"}, "5m")


def test_normalize_bar_datetime_truncates_seconds():
    assert normalize_bar_datetime("2026-09-15 09:35:00") == "2026-09-15 09:35"


def test_normalize_bar_datetime_passes_minute_format():
    assert normalize_bar_datetime("2026-09-15 09:35") == "2026-09-15 09:35"


def test_normalize_bar_datetime_rejects_bad_shape():
    with pytest.raises(ValueError):
        normalize_bar_datetime("2026/09/15 09:35")
    with pytest.raises(ValueError):
        normalize_bar_datetime("2026-09-15")
    with pytest.raises(ValueError):
        normalize_bar_datetime("")
