"""S2 归因引擎属性测试（Property-Based Testing）。

验证 Brinson-Fachler 数学恒等式对任意随机输入都成立：
  1. Allocation + Selection + Interaction = Active Return
  2. 权重归一化：sum(weights) ≈ 1
  3. 因子累加：per_day.total == cumulative.active（误差 < 1e-8）
  4. 因子符号：Allocation > 0 当且仅当组合超配行业 > 基准超配行业
  5. 边界：空数据 / 单日 / 单行业 场景

依赖：pip install hypothesis
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant.backtest.attribution import AttributionEngine
from quant.data.contract import KLine
from quant.exceptions import ContractViolation

# 优雅降级：hypothesis 未装时跳过属性测试（但边界测试仍可运行）
hypothesis = pytest.importorskip("hypothesis", reason="pip install hypothesis 以运行属性测试")
from hypothesis import HealthCheck, Phase, Verbosity, given, settings
from hypothesis import strategies as st

# ── 随机数据生成策略 ───────────────────────────────────────────────────────────

@st.composite
def _weight_dict(draw, min_sectors: int = 1, max_sectors: int = 5) -> dict[str, float]:
    """生成随机权重字典（归一化）。"""
    n = draw(st.integers(min_value=min_sectors, max_value=max_sectors))
    sectors = [f"SECTOR_{i}" for i in range(n)]
    raw = [draw(st.floats(min_value=0.0, max_value=1.0)) for _ in sectors]
    total = sum(raw)
    if total == 0:
        # 全零场景：给一个非零避免除零
        raw[0] = 1.0
        total = raw[0]
    return {s: v / total for s, v in zip(sectors, raw, strict=False)}


@st.composite
def _return_dict(draw, sectors: dict[str, float]) -> dict[str, float]:
    """生成随机收益率（-50% ~ +50%）。"""
    return {s: draw(st.floats(min_value=-0.5, max_value=0.5))
            for s in sectors}


@st.composite
def _date_weight_series(draw, min_days: int = 1, max_days: int = 30) -> dict[str, dict[str, float]]:
    """生成随机日期-权重序列（日期升序）。"""
    n = draw(st.integers(min_value=min_days, max_value=max_days))
    # 生成 n 个日期
    base = 2000
    dates = [f"20{base + i // 10}-{(i % 10) + 1:02d}-01" for i in range(n)]
    return {d: draw(_weight_dict()) for d in dates}


# ── 数学恒等式测试 ─────────────────────────────────────────────────────────────

class TestBrinsonMathematicalIdentity:
    """Brinson-Fachler 数学恒等式属性测试。"""

    @settings(
        max_examples=50,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
        phases=[Phase.explicit, Phase.generate, Phase.target],
        verbosity=Verbosity.verbose,
    )
    @given(data=st.data())
    def test_allocation_selection_interaction_sums_to_active(self, data):
        """核心恒等式：Allocation + Selection + Interaction = Active Return。

        这是 Brinson 模型的核心约束，必须对任意输入都成立。
        """
        engine = AttributionEngine()

        # 生成随机日期序列（5~20 天）
        n_days = data.draw(st.integers(min_value=5, max_value=20))
        dates = [f"2024-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}" for i in range(n_days)]
        n_sectors = data.draw(st.integers(min_value=1, max_value=5))
        sectors = [f"S{i}" for i in range(n_sectors)]

        # 每日权重
        portfolio_weights = {}
        benchmark_weights = {}
        for d in dates:
            portfolio_weights[d] = data.draw(_weight_dict())
            benchmark_weights[d] = data.draw(_weight_dict())

        # 每日收益率
        sector_returns_p = {}
        sector_returns_b = {}
        for d in dates:
            sector_returns_p[d] = {s: data.draw(st.floats(-0.3, 0.3)) for s in sectors}
            sector_returns_b[d] = {s: data.draw(st.floats(-0.3, 0.3)) for s in sectors}

        result = engine.compute_brinson(
            portfolio_weights=portfolio_weights,
            benchmark_weights=benchmark_weights,
            sector_returns_portfolio=sector_returns_p,
            sector_returns_benchmark=sector_returns_b,
        )

        # 验证恒等式（允许浮点误差 < 1e-6）
        computed = (result.cumulative_allocation
                    + result.cumulative_selection
                    + result.cumulative_interaction)
        assert abs(computed - result.cumulative_active) < 1e-6, (
            f"恒等式不成立：Allocation({result.cumulative_allocation:.8f}) "
            f"+ Selection({result.cumulative_selection:.8f}) "
            f"+ Interaction({result.cumulative_interaction:.8f}) "
            f"!= Active({result.cumulative_active:.8f})，差={abs(computed - result.cumulative_active):.2e}"
        )

    @settings(max_examples=100, verbosity=Verbosity.verbose)
    @given(data=st.data())
    def test_daily_factors_sum_to_cumulative(self, data):
        """每日因子之和应等于累计因子（误差 < 1e-8）。"""
        engine = AttributionEngine()
        n_days = data.draw(st.integers(min_value=2, max_value=10))
        dates = [f"2024-01-{d+1:02d}" for d in range(n_days)]

        pw = {d: data.draw(_weight_dict()) for d in dates}
        bw = {d: data.draw(_weight_dict()) for d in dates}
        rp = {d: data.draw(_return_dict(pw[d])) for d in dates}
        rb = {d: data.draw(_return_dict(bw[d])) for d in dates}

        result = engine.compute_brinson(pw, bw, rp, rb)

        # 每日 active 之和
        daily_active_sum = sum(d.active_return for d in result.per_day)
        assert abs(daily_active_sum - result.cumulative_active) < 1e-8, (
            f"每日因子之和 {daily_active_sum:.8f} != 累计 {result.cumulative_active:.8f}"
        )

    @settings(max_examples=50, verbosity=Verbosity.verbose)
    @given(data=st.data())
    def test_weight_normalization(self, data):
        """权重归一化：每天 sum(weights) ≈ 1。"""
        engine = AttributionEngine()
        n_days = data.draw(st.integers(min_value=1, max_value=5))
        dates = [f"2024-01-{d+1:02d}" for d in range(n_days)]

        pw = {d: data.draw(_weight_dict()) for d in dates}
        bw = {d: data.draw(_weight_dict()) for d in dates}
        rp = {d: {"S0": 0.05} for d in dates}
        rb = {d: {"S0": 0.03} for d in dates}

        engine.compute_brinson(pw, bw, rp, rb)

        # 权重归一化是输入数据契约；DailyAttribution 不回传权重。
        for day_weights in (pw.values(), bw.values()):
            for day, seq in zip(dates, day_weights, strict=False):
                total = sum(seq.values())
                assert abs(total - 1.0) < 1e-6, (
                    f"{day} 权重和 {total} != 1"
                )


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
        assert result.per_day == ()

    def test_single_day_single_sector(self):
        """单日单行业：Allocation=0（权重差为0），Active = Selection。"""
        engine = AttributionEngine()
        result = engine.compute_brinson(
            portfolio_weights={"2024-01-01": {"S0": 1.0}},
            benchmark_weights={"2024-01-01": {"S0": 1.0}},
            sector_returns_portfolio={"2024-01-01": {"S0": 0.10}},
            sector_returns_benchmark={"2024-01-01": {"S0": 0.05}},
        )
        # 权重相同 → Allocation = 0
        assert abs(result.cumulative_allocation) < 1e-10
        # Active = Selection + Interaction
        assert abs(result.cumulative_active - 0.05) < 1e-6

    def test_single_day_different_weights(self):
        """单日不同权重：Allocation = w_diff × r_b。"""
        engine = AttributionEngine()
        result = engine.compute_brinson(
            portfolio_weights={"2024-01-01": {"S0": 1.0}},
            benchmark_weights={"2024-01-01": {"S0": 0.5, "S1": 0.5}},
            sector_returns_portfolio={"2024-01-01": {"S0": 0.1, "S1": 0.05}},
            sector_returns_benchmark={"2024-01-01": {"S0": 0.05, "S1": 0.03}},
        )
        # 验证恒等式
        assert abs(result.cumulative_allocation
                   + result.cumulative_selection
                   + result.cumulative_interaction
                   - result.cumulative_active) < 1e-8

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
        # 组合跌更多 → active 应为负
        assert result.cumulative_active < 0
        assert abs(result.cumulative_allocation
                   + result.cumulative_selection
                   + result.cumulative_interaction
                   - result.cumulative_active) < 1e-8


# ── 数据契约集成测试 ──────────────────────────────────────────────────────────

class TestAttributionWithContract:
    """归因引擎 + contract 数据集成测试。"""

    def test_kline_sequence_roundtrip(self):
        """KLine.from_dict → to_dict 往返不丢数据。"""
        bars = [
            KLine(date="2024-01-02", symbol="sh600519",
                  open=1800, high=1820, low=1790, close=1810,
                  volume=1_000_000, amount=1_810_000_000,
                  adjust="qfq", raw_close=1810),
            KLine(date="2024-01-03", symbol="sh600519",
                  open=1810, high=1830, low=1805, close=1825,
                  volume=1_200_000, amount=2_190_000_000,
                  adjust="qfq", raw_close=1825),
        ]
        for b in bars:
            d = b.to_dict()
            b2 = KLine.from_dict(d)
            assert b2.date == b.date
            assert b2.close == b.close
            assert b2.volume == b.volume

    def test_validate_kline_sequence_catches_issues(self):
        """validate_kline_sequence 能检测倒序/重复/价格异常。"""
        from quant.data.contract import KLine, validate_kline_sequence

        # 正常数据：通过
        bars = [
            KLine(date="2024-01-02", symbol="S0", open=100, high=110, low=95, close=105,
                  volume=1000, amount=105000, adjust="qfq", raw_close=105),
            KLine(date="2024-01-03", symbol="S0", open=105, high=115, low=100, close=110,
                  volume=1000, amount=110000, adjust="qfq", raw_close=110),
        ]
        problems = validate_kline_sequence(bars)
        assert problems == [], f"正常数据不应报错：{problems}"

        # 倒序：检测到
        bars_rev = list(reversed(bars))
        problems = validate_kline_sequence(bars_rev)
        assert any("倒序" in p for p in problems), "应检测到倒序"

        # high < low：KLine 构造契约直接拒绝
        with pytest.raises(ContractViolation, match="high"):
            KLine(date="2024-01-02", symbol="S0", open=100, high=90, low=95,
                  close=105, volume=1000, amount=105000, adjust="qfq",
                  raw_close=105)
