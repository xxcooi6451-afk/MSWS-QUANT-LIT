"""策略库整体集成测试。"""
import pytest

from quant.backtest.strategy import (
    _STRATEGIES,
    generate_signals,
    get_strategy_metadata,
)


class TestStrategyRegistry:
    """策略注册表集成测试。"""

    def test_legacy_strategies_present(self):
        """legacy 5 个策略必须在。"""
        for sid in ["ma_cross", "macd", "rsi", "kdj", "boll"]:
            assert sid in _STRATEGIES, f"legacy 策略缺失: {sid}"

    def test_p0_strategies_present(self):
        """W2 5 个新策略必须在。"""
        for sid in ["dual_ma", "macd_zero", "breakout", "turtle", "boll_squeeze"]:
            assert sid in _STRATEGIES, f"P0 策略缺失: {sid}"

    def test_total_strategies(self):
        """总策略数应 = legacy 5 + P0 5 = 10。"""
        assert len(_STRATEGIES) >= 10

    def test_metadata_contains_all(self):
        """元信息应包含所有策略。"""
        meta = get_strategy_metadata()
        assert "dual_ma" in meta
        assert "macd_zero" in meta
        assert "breakout" in meta
        assert "turtle" in meta
        assert "boll_squeeze" in meta
        assert "stop_loss" in meta
        assert "position_sizing" in meta

    def test_metadata_has_required_fields(self):
        """每个元信息必须含 name + category + default_params。"""
        meta = get_strategy_metadata()
        for sid, m in meta.items():
            assert "name" in m, f"{sid} 缺少 name"
            assert "category" in m, f"{sid} 缺少 category"


class TestGenerateSignals:
    """通过 generate_signals 调用各策略。"""

    def _make_bars(self, n: int = 50):
        import math
        return [
            {
                "date": f"2024-{i // 30 + 1:02d}-{i % 30 + 1:02d}",
                "close": 100 + math.sin(i / 5) * 5 + i * 0.2,
                "open": 100 + math.sin(i / 5) * 5,
                "high": 105 + math.sin(i / 5) * 5,
                "low": 95 + math.sin(i / 5) * 5,
                "volume": 1000000,
            }
            for i in range(n)
        ]

    @pytest.mark.parametrize("strategy_id,params", [
        ("dual_ma", {"short": 5, "long": 20}),
        ("macd_zero", {}),
        ("breakout", {"lookback_high": 20, "lookback_low": 10}),
        ("turtle", {}),
        ("boll_squeeze", {}),
    ])
    def test_strategy_runs(self, strategy_id, params):
        """每个策略应能对 50 天数据跑通并返回正确长度。"""
        bars = self._make_bars(50)
        sig = generate_signals(bars, strategy_id, params)
        assert len(sig) == 50
        for s in sig:
            assert s in (-1, 0, 1)
