"""IFC-R3 §1.4 / ACC §8：LookAheadDetector 独立契约。

Fill 必须严格晚于 Signal（铁律2/铁律6；IFC §1.4 偏序）。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quant.integrity import LookAheadDetector


def _trade(signal, submitted, fill, valuation=None):
    t = {
        "signal_time": signal,
        "submitted_time": submitted,
        "fill_time": fill,
    }
    if valuation:
        t["valuation_time"] = valuation
    return t


class TestLookAheadDetectorClean:
    """无 violation 时 ok() == True。"""

    def test_empty_trades_is_clean(self):
        det = LookAheadDetector()
        assert det.ok() is True
        assert det.violations == []

    def test_legal_next_open_sequence(self):
        """signal=2026-01-05T15:00 → submitted=2026-01-05T15:00 → fill=2026-01-06T09:30（合法）。"""
        det = LookAheadDetector()
        det.check_signals_vs_fills(
            [_trade("2026-01-05T15:00:00", "2026-01-05T15:00:00",
                     "2026-01-06T09:30:00", "2026-01-06T15:00:00")],
            ["2026-01-01", "2026-01-06"],
        )
        assert det.ok() is True
        assert det.violations == []


class TestLookAheadDetectorViolation:
    """任何违规记录 → violation + ok() == False（IFC §8 硬项）。"""

    def test_fill_equals_signal_is_violation(self):
        det = LookAheadDetector()
        det.check_signals_vs_fills(
            [_trade("2026-01-05T15:00:00", "2026-01-05T15:00:00",
                     "2026-01-05T15:00:00")],
            ["2026-01-05"],
        )
        assert det.ok() is False
        assert len(det.violations) == 1

    def test_fill_before_signal_is_violation(self):
        det = LookAheadDetector()
        det.check_signals_vs_fills(
            [_trade("2026-01-06T09:30:00", "2026-01-06T09:30:00",
                     "2026-01-05T15:00:00")],
            ["2026-01-05", "2026-01-06"],
        )
        assert det.ok() is False
        assert len(det.violations) >= 1

    def test_valuation_before_fill_is_violation(self):
        """fill=2026-01-06 09:30 → valuation=2026-01-05 15:00（倒流）。"""
        det = LookAheadDetector()
        det.check_signals_vs_fills(
            [_trade("2026-01-05T15:00:00", "2026-01-05T15:00:00",
                     "2026-01-06T09:30:00", "2026-01-05T15:00:00")],
            ["2026-01-05", "2026-01-06"],
        )
        assert det.ok() is False

    def test_signal_time_beyond_data_range(self):
        """signal_time 超出 bar_dates 范围 → violation（IFC §2.2）。"""
        det = LookAheadDetector()
        det.check_signals_vs_fills(
            [_trade("2026-01-10T15:00:00", "2026-01-10T15:00:00",
                     "2026-01-11T09:30:00")],
            ["2026-01-01", "2026-01-06"],   # 数据截止 01-06
        )
        assert det.ok() is False
        assert any("超出数据范围" in v for v in det.violations)

    def test_multiple_violations_accumulate(self):
        det = LookAheadDetector()
        det.check_signals_vs_fills(
            [
                _trade("2026-01-05T15:00:00", "2026-01-05T15:00:00",
                       "2026-01-05T15:00:00"),   # fill == signal
                _trade("2026-01-06T15:00:00", "2026-01-06T15:00:00",
                       "2026-01-06T09:30:00"),   # fill before signal
            ],
            ["2026-01-05", "2026-01-06"],
        )
        assert det.ok() is False
        assert len(det.violations) >= 2
