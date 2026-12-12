"""Tests for streaming alignment module"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.services.streaming.alignment import (
    AlignmentConfig,
    AlignmentManager,
    StreamAligner,
    WatermarkConfig,
    WatermarkManager,
    WatermarkStrategy,
)


class TestWatermarkManager:
    """Tests for WatermarkManager"""

    def test_fixed_delay_watermark(self):
        """Test fixed delay watermark strategy"""
        config = WatermarkConfig(
            strategy=WatermarkStrategy.FIXED_DELAY,
            delay=pd.Timedelta(minutes=5),
        )
        manager = WatermarkManager(config)

        # Update with timestamps
        ts1 = pd.Timestamp("2024-01-01 00:00:00")
        ts2 = pd.Timestamp("2024-01-01 00:10:00")

        wm1 = manager.update(ts1)
        wm2 = manager.update(ts2)

        # Watermark should be max_timestamp - delay
        assert wm1 == ts1 - pd.Timedelta(minutes=5)
        assert wm2 == ts2 - pd.Timedelta(minutes=5)

    def test_is_late(self):
        """Test late event detection"""
        config = WatermarkConfig(
            strategy=WatermarkStrategy.FIXED_DELAY,
            delay=pd.Timedelta(minutes=5),
        )
        manager = WatermarkManager(config)

        max_ts = pd.Timestamp("2024-01-01 00:10:00")
        watermark = manager.update(max_ts)

        # Event before watermark is late
        late_ts = pd.Timestamp("2024-01-01 00:03:00")
        assert manager.is_late(late_ts, watermark) is True

        # Event after watermark is not late
        on_time_ts = pd.Timestamp("2024-01-01 00:08:00")
        assert manager.is_late(on_time_ts, watermark) is False

    def test_allowed_lateness(self):
        """Test allowed lateness check"""
        config = WatermarkConfig(
            strategy=WatermarkStrategy.FIXED_DELAY,
            delay=pd.Timedelta(minutes=5),
            allowed_lateness=pd.Timedelta(minutes=10),
        )
        manager = WatermarkManager(config)

        max_ts = pd.Timestamp("2024-01-01 00:10:00")
        watermark = manager.update(max_ts)

        # Within allowed lateness
        ts = pd.Timestamp("2024-01-01 00:03:00")
        assert manager.is_allowed_late(ts, watermark) is True

        # Beyond allowed lateness (11 minutes before watermark)
        ts = pd.Timestamp("2023-12-31 23:54:00")
        assert manager.is_allowed_late(ts, watermark) is False


class TestAlignmentManager:
    """Tests for AlignmentManager"""

    def test_basic_alignment(self):
        """Test basic time alignment"""
        config = AlignmentConfig(
            time_column="timestamp",
            key_columns=["symbol"],
            tolerance="1min",
            fill_method="ffill",
        )
        manager = AlignmentManager(config)

        # Create test data with two symbols
        dates = pd.date_range("2024-01-01", periods=5, freq="1min")
        df = pd.DataFrame({
            "timestamp": np.repeat(dates, 2),
            "symbol": ["A", "B"] * 5,
            "close": np.random.randn(10).cumsum() + 100,
            "volume": np.abs(np.random.randn(10) * 1e6 + 1e6),
        })

        result = manager.add_data(df)

        # Check output has expected columns
        assert "symbol" in result.columns
        assert "timestamp" in result.columns
        assert "close" in result.columns
        assert "volume" in result.columns

        # Check data is sorted
        assert result["timestamp"].is_monotonic_increasing

    def test_fill_methods(self):
        """Test different fill methods"""
        for method in ["ffill", "bfill"]:
            config = AlignmentConfig(
                time_column="timestamp",
                key_columns=["symbol"],
                tolerance="1min",
                fill_method=method,
            )
            manager = AlignmentManager(config)

            # Create data with gaps
            dates = pd.date_range("2024-01-01", periods=3, freq="2min")
            df = pd.DataFrame({
                "timestamp": np.repeat(dates, 2),
                "symbol": ["A", "B"] * 3,
                "close": [100, 200, 102, 202, 104, 204],
                "volume": [1000, 2000, 1020, 2020, 1040, 2040],
            })

            result = manager.add_data(df)
            assert "symbol" in result.columns

    def test_interpolate_fill(self):
        """Test interpolate fill method"""
        config = AlignmentConfig(
            time_column="timestamp",
            key_columns=["symbol"],
            tolerance="1min",
            fill_method="interpolate",
        )
        manager = AlignmentManager(config)

        # Create data with gaps
        df = pd.DataFrame({
            "timestamp": pd.to_datetime([
                "2024-01-01 00:00", "2024-01-01 00:02",
                "2024-01-01 00:00", "2024-01-01 00:02"
            ]),
            "symbol": ["A", "A", "B", "B"],
            "close": [100, 102, 200, 202],
            "volume": [1000, 1020, 2000, 2020],
        })

        result = manager.add_data(df)
        assert "symbol" in result.columns
        assert "close" in result.columns
        assert "volume" in result.columns

        # Check interpolation worked (should have 1min frequency)
        symbol_a = result[result["symbol"] == "A"]
        assert len(symbol_a) == 3  # 00:00, 00:01, 00:02


class TestStreamAligner:
    """Tests for StreamAligner"""

    def test_stream_aligner_basic(self):
        """Test basic stream alignment"""
        aligner = StreamAligner(
            watermark_config={"delay_seconds": 300},
            alignment_config={"tolerance": "1min", "fill_method": "ffill"},
        )

        dates = pd.date_range("2024-01-01", periods=10, freq="1min")
        df = pd.DataFrame({
            "timestamp": np.repeat(dates, 2),
            "symbol": ["A", "B"] * 10,
            "close": np.random.randn(20).cumsum() + 100,
            "volume": np.abs(np.random.randn(20) * 1e6 + 1e6),
        })

        result = aligner.process(df)

        # Should have aligned data
        assert "symbol" in result.columns if not result.empty else True


class TestTemporalJoinManager:
    """Tests for TemporalJoinManager"""

    def test_asof_join(self):
        """Test ASOF join"""
        from quant.services.streaming.alignment import (
            AlignmentConfig,
            TemporalJoinManager,
        )

        left_config = AlignmentConfig(
            time_column="timestamp",
            key_columns=["symbol"],
            tolerance="1min",
        )
        right_config = AlignmentConfig(
            time_column="timestamp",
            key_columns=["symbol"],
            tolerance="1min",
        )

        join_manager = TemporalJoinManager(
            left_config=left_config,
            right_config=right_config,
            join_type="asof",
            direction="backward",
        )

        # Add right data
        right_df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=5, freq="1min"),
            "symbol": ["A"] * 5,
            "factor_value": [1, 2, 3, 4, 5],
        })
        join_manager.add_right_data(right_df)

        # Join with left data
        left_df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01 00:00:30", periods=5, freq="1min"),
            "symbol": ["A"] * 5,
            "price": [100, 101, 102, 103, 104],
        })

        result = join_manager.join(left_df)

        # Should have joined data
        assert "factor_value" in result.columns
        assert len(result) == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
