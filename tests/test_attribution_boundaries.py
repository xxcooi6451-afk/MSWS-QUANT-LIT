"""边界条件测试（无需 hypothesis，可独立运行）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from quant.backtest.attribution import AttributionEngine
from quant.exceptions import ContractViolation


class TestBrinsonBoundaryConditions:
    """边界条件测试。"""

    def test_empty_data(self):
        """空数据：应返回零值而非崩溃。"""
        engine = AttributionEngine()
        result = engine.compute_brinson({}, {}, {}, {})
        assert result.cumulative_allocation == 0
        assert result.cumulative_selection == 0
        assert result.cumulative_interaction == 0
        assert result.cumulative_active == 0
        assert result.per_day == ()  # tuple（immutable）

    def test_single_day_single_sector(self):
        """单日单行业：Allocation=0，Active = Selection。"""
        engine = AttributionEngine()
        result = engine.compute_brinson(
            portfolio_weights={"2024-01-01": {"S0": 1.0}},
            benchmark_weights={"2024-01-01": {"S0": 1.0}},
            sector_returns_portfolio={"2024-01-01": {"S0": 0.10}},
            sector_returns_benchmark={"2024-01-01": {"S0": 0.05}},
        )
        assert abs(result.cumulative_allocation) < 1e-10
        assert abs(result.cumulative_active - 0.05) < 1e-6

    def test_single_day_different_weights(self):
        """单日不同权重：验证恒等式成立。"""
        engine = AttributionEngine()
        result = engine.compute_brinson(
            portfolio_weights={"2024-01-01": {"S0": 1.0}},
            benchmark_weights={"2024-01-01": {"S0": 0.5, "S1": 0.5}},
            sector_returns_portfolio={"2024-01-01": {"S0": 0.1, "S1": 0.05}},
            sector_returns_benchmark={"2024-01-01": {"S0": 0.05, "S1": 0.03}},
        )
        computed = (result.cumulative_allocation
                    + result.cumulative_selection
                    + result.cumulative_interaction)
        assert abs(computed - result.cumulative_active) < 1e-8

    def test_zero_return_day(self):
        """收益率为 0：所有因子应为 0。"""
        engine = AttributionEngine()
        result = engine.compute_brinson(
            portfolio_weights={"2024-01-01": {"S0": 1.0}},
            benchmark_weights={"2024-01-01": {"S0": 1.0}},
            sector_returns_portfolio={"2024-01-01": {"S0": 0.0}},
            sector_returns_benchmark={"2024-01-01": {"S0": 0.0}},
        )
        assert abs(result.cumulative_allocation) < 1e-10
        assert abs(result.cumulative_selection) < 1e-10
        assert abs(result.cumulative_interaction) < 1e-10

    def test_negative_returns(self):
        """负收益：符号处理正确。"""
        engine = AttributionEngine()
        result = engine.compute_brinson(
            portfolio_weights={"2024-01-01": {"S0": 1.0}},
            benchmark_weights={"2024-01-01": {"S0": 1.0}},
            sector_returns_portfolio={"2024-01-01": {"S0": -0.2}},
            sector_returns_benchmark={"2024-01-01": {"S0": -0.1}},
        )
        assert result.cumulative_active < 0
        computed = (result.cumulative_allocation
                    + result.cumulative_selection
                    + result.cumulative_interaction)
        assert abs(computed - result.cumulative_active) < 1e-8

    def test_multi_day_accumulation(self):
        """多日累计：每日因子之和 = 累计因子。"""
        engine = AttributionEngine()
        dates = [f"2024-01-{d:02d}" for d in range(2, 10)]
        pw = {d: {"S0": 1.0} for d in dates}
        bw = {d: {"S0": 1.0} for d in dates}
        rp = {d: {"S0": 0.01} for d in dates}
        rb = {d: {"S0": 0.005} for d in dates}
        result = engine.compute_brinson(pw, bw, rp, rb)
        daily_sum = sum(d.active_return for d in result.per_day)
        assert abs(daily_sum - result.cumulative_active) < 1e-8


class TestContractBoundaries:
    """契约边界测试。"""

    def test_kline_date_format_validation(self):
        """KLine 日期格式校验。"""
        from quant.data.contract import KLine
        # 非法格式
        with pytest.raises(ContractViolation, match="date 格式非法"):
            KLine(date="2024/01/02", symbol="S0", open=100, high=110,
                  low=90, close=105, volume=1000, amount=105000)
        with pytest.raises(ContractViolation, match="date 格式非法"):
            KLine(date="2024-1-2", symbol="S0", open=100, high=110,
                  low=90, close=105, volume=1000, amount=105000)

    def test_kline_negative_price(self):
        """价格/成交量不能为负。"""
        from quant.data.contract import KLine
        with pytest.raises(ContractViolation):
            KLine(date="2024-01-02", symbol="S0", open=-100, high=110,
                  low=90, close=105, volume=1000, amount=105000)
        with pytest.raises(ContractViolation):
            KLine(date="2024-01-02", symbol="S0", open=100, high=110,
                  low=90, close=105, volume=-1000, amount=105000)

    def test_symbol_normalize(self):
        """Symbol 标准化。"""
        from quant.data.contract import normalize_symbol
        assert str(normalize_symbol("600519")) == "sh600519"
        assert str(normalize_symbol("SZ000001")) == "sz000001"
        assert str(normalize_symbol("sh.600519")) == "sh600519"
        # 非法
        with pytest.raises(ContractViolation):
            normalize_symbol("<script>")
        with pytest.raises(ContractViolation):
            normalize_symbol("")

    def test_provider_error_hierarchy(self):
        """Provider 异常体系。"""
        from quant.data.contract import (
            ProviderDataError,
            ProviderError,
            ProviderNetworkError,
            ProviderNotFoundError,
        )
        assert issubclass(ProviderNetworkError, ProviderError)
        assert issubclass(ProviderDataError, ProviderError)
        assert issubclass(ProviderNotFoundError, ProviderError)
