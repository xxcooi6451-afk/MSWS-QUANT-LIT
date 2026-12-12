"""W3.3 Slippage 模型单元测试 + 引擎集成测试。

覆盖：
  1. SlippageConfig dataclass
  2. compute_slippage_rate 三模型（fixed / sqrt_impact / layered）
  3. 上限 / 缺失 volume / 零订单 / 异常输入
  4. compute_fill_price 买卖方向
  5. engine_v2 集成：CostPolicy._slippage_config 注入 vs 不注入（向后兼容）
  6. 与固定滑点的数值差异（验证新模型**真实生效**）
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quant.backtest.slippage import (
    DEFAULT_ETA,
    DEFAULT_MAX_IMPACT,
    DEFAULT_VOLATILITY_BETA,
    SlippageConfig,
    SlippageTracker,
    _get_daily_volume,
    _sqrt_impact,
    _volatility_premium,
    compute_fill_price,
    compute_slippage_rate,
    cost_policy_to_slippage_config,
    upgrade_cost_policy,
)
from quant.engine_v2 import run_next_open
from quant.policies import CostPolicy, ExecutionPolicy


def _bar(volume: float = 1_000_000, **kwargs) -> dict:
    """构造标准 K 线 dict。"""
    base = {
        "volume": volume,
        "open": 10.0, "close": 10.5,
        "high": 11.0, "low": 9.5,
        "date": "2024-01-02",
    }
    base.update(kwargs)
    return base


# ─────────────────── SlippageConfig ───────────────────

class TestSlippageConfig:

    def test_defaults(self):
        cfg = SlippageConfig()
        assert cfg.model == "fixed"
        assert cfg.base_rate == 0.001
        assert cfg.eta == DEFAULT_ETA
        assert cfg.volatility_beta == DEFAULT_VOLATILITY_BETA
        assert cfg.max_impact == DEFAULT_MAX_IMPACT

    def test_to_dict(self):
        cfg = SlippageConfig(model="sqrt_impact", base_rate=0.002)
        d = cfg.to_dict()
        assert d["model"] == "sqrt_impact"
        assert d["base_rate"] == 0.002

    def test_frozen(self):
        cfg = SlippageConfig()
        with pytest.raises(Exception):  # FrozenInstanceError
            cfg.model = "layered"  # type: ignore


# ─────────────────── compute_slippage_rate ───────────────────

class TestFixedModel:

    def test_basic(self):
        cfg = SlippageConfig(model="fixed", base_rate=0.001)
        rate = compute_slippage_rate(50_000, _bar(), cfg)
        assert rate == 0.001

    def test_fixed_ignores_volume(self):
        """fixed 模型不读 bar 数据。"""
        cfg = SlippageConfig(model="fixed", base_rate=0.005)
        rate_no_vol = compute_slippage_rate(50_000, {"open": 10.0}, cfg)
        rate_with_vol = compute_slippage_rate(50_000, _bar(), cfg)
        assert rate_no_vol == rate_with_vol

    def test_respects_max_impact(self):
        cfg = SlippageConfig(model="fixed", base_rate=0.01, max_impact=0.005)
        rate = compute_slippage_rate(50_000, _bar(), cfg)
        assert rate == 0.005


class TestSqrtImpactModel:

    def test_small_order_low_impact(self):
        """小订单（1% 日量）→ impact ≈ 1%。"""
        cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001, eta=0.10)
        rate = compute_slippage_rate(10_000, _bar(volume=1_000_000), cfg)
        # sqrt_impact = 0.10 * sqrt(10000/1000000) = 0.10 * 0.1 = 0.01
        # total = 0.001 + 0.01 = 0.011
        assert abs(rate - 0.011) < 0.0001, f"unexpected: {rate}"

    def test_large_order_high_impact(self):
        """大订单（10% 日量）→ impact ≈ 3.16%。"""
        cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001, eta=0.10)
        rate = compute_slippage_rate(100_000, _bar(volume=1_000_000), cfg)
        # sqrt_impact = 0.10 * sqrt(0.1) = 0.10 * 0.3162 = 0.03162
        # total ≈ 0.033
        assert 0.03 < rate < 0.035, f"unexpected: {rate}"

    def test_monotonic_with_order_size(self):
        """订单越大，滑点越高。"""
        cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001, eta=0.10)
        rates = [compute_slippage_rate(x, _bar(), cfg)
                 for x in [10_000, 50_000, 100_000, 500_000]]
        for i in range(len(rates) - 1):
            assert rates[i] < rates[i + 1]

    def test_eta_scaling(self):
        """eta 越大，冲击越大（线性）。"""
        bar = _bar(volume=1_000_000)
        rate_low = compute_slippage_rate(50_000, bar,
                                          SlippageConfig(model="sqrt_impact", eta=0.05))
        rate_high = compute_slippage_rate(50_000, bar,
                                           SlippageConfig(model="sqrt_impact", eta=0.20))
        assert rate_high > rate_low
        # 增长率约 = eta_high / eta_low
        # sqrt_impact 线性：base+eta*sqrt → delta ≈ (0.20-0.05)*sqrt(0.05) ≈ 0.0335
        expected_growth = (0.20 - 0.05) * math.sqrt(0.05)
        actual_growth = rate_high - rate_low
        assert abs(actual_growth - expected_growth) < 0.001


class TestLayeredModel:

    def test_includes_all_three(self):
        """layered = base + sqrt + volatility。"""
        bar = _bar()
        cfg_fixed = SlippageConfig(model="fixed", base_rate=0.001)
        cfg_layered = SlippageConfig(model="layered", base_rate=0.001,
                                     eta=0.10, volatility_beta=0.5)
        rate_f = compute_slippage_rate(50_000, bar, cfg_fixed)
        rate_l = compute_slippage_rate(50_000, bar, cfg_layered)
        assert rate_l > rate_f

    def test_volatility_premium_high(self):
        """高波动日额外滑点更大。"""
        bar_calm = _bar(high=10.1, low=9.9, close=10.0)
        bar_volatile = _bar(high=12.0, low=8.0, close=10.0)

        cfg = SlippageConfig(model="layered", base_rate=0.001,
                              eta=0.10, volatility_beta=1.0)
        rate_c = compute_slippage_rate(50_000, bar_calm, cfg)
        rate_v = compute_slippage_rate(50_000, bar_volatile, cfg)
        assert rate_v > rate_c

    def test_volatility_beta_zero(self):
        """volatility_beta=0 → 不附加波动溢价。"""
        bar = _bar()
        cfg_no_vol = SlippageConfig(model="layered", base_rate=0.001,
                                     eta=0.10, volatility_beta=0.0)
        cfg_sqrt = SlippageConfig(model="sqrt_impact", base_rate=0.001, eta=0.10)
        r1 = compute_slippage_rate(50_000, bar, cfg_no_vol)
        r2 = compute_slippage_rate(50_000, bar, cfg_sqrt)
        assert abs(r1 - r2) < 1e-9


class TestEdgeCases:

    def test_zero_order(self):
        """订单金额 = 0 → base_rate（无订单时仍需记录）。"""
        cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001)
        rate = compute_slippage_rate(0, _bar(), cfg)
        assert rate == 0.001

    def test_negative_order(self):
        """负数订单（理论上不会发生）→ base_rate。"""
        cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001)
        rate = compute_slippage_rate(-100, _bar(), cfg)
        assert rate == 0.001

    def test_missing_volume(self):
        """bar 缺 volume → fallback 到 base_rate。"""
        bar = {"open": 10.0}
        cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001)
        rate = compute_slippage_rate(50_000, bar, cfg)
        assert rate == 0.001

    def test_zero_volume(self):
        """bar.volume = 0 → fallback。"""
        bar = {"open": 10.0, "volume": 0}
        cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001)
        rate = compute_slippage_rate(50_000, bar, cfg)
        assert rate == 0.001

    def test_max_impact_cap(self):
        """巨额订单滑点被 max_impact 截断。"""
        cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001,
                              eta=1.0, max_impact=0.02)
        rate = compute_slippage_rate(10_000_000, _bar(), cfg)
        assert rate <= 0.02

    def test_extreme_bar_fields(self):
        """异常 bar 字段（high < low）不应抛错。"""
        bar = {"open": 10.0, "high": 9.0, "low": 11.0, "close": 10.0, "volume": 1_000_000}
        cfg = SlippageConfig(model="layered", base_rate=0.001)
        rate = compute_slippage_rate(50_000, bar, cfg)
        # 不抛错即可
        assert rate >= cfg.base_rate

    def test_volume_alias(self):
        """支持 vol / amount 字段别名。"""
        bar_v = _bar()
        bar_v["volume"] = None  # 主键清空
        bar_v["vol"] = 1_000_000
        cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001, eta=0.10)
        rate = compute_slippage_rate(50_000, bar_v, cfg)
        # 应正确读 vol 字段
        assert rate > 0.001


class TestComputeFillPrice:

    def test_buy(self):
        cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001, eta=0.10)
        bar = _bar(volume=1_000_000)
        px = compute_fill_price(10.0, 1, 50_000, bar, cfg)
        assert px > 10.0  # 买入价上浮

    def test_sell(self):
        cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001, eta=0.10)
        bar = _bar(volume=1_000_000)
        px = compute_fill_price(10.0, -1, 50_000, bar, cfg)
        assert px < 10.0  # 卖出价下浮

    def test_zero_direction(self):
        """direction=0 → 返回基准价。"""
        cfg = SlippageConfig(model="sqrt_impact")
        px = compute_fill_price(10.0, 0, 50_000, _bar(), cfg)
        assert px == 10.0


# ─────────────────── _sqrt_impact / _volatility_premium helpers ───────────────────

class TestHelpers:

    def test_sqrt_impact_zero_volume(self):
        assert _sqrt_impact(50_000, 0, 0.1) == 0.0

    def test_sqrt_impact_zero_order(self):
        assert _sqrt_impact(0, 1_000_000, 0.1) == 0.0

    def test_volatility_premium_high_low_inverted(self):
        """high < low 异常 → 返回 0（不抛错）。"""
        bar = {"high": 9, "low": 11, "close": 10}
        assert _volatility_premium(bar, 0.5) == 0.0

    def test_volatility_premium_zero_range(self):
        bar = {"high": 10, "low": 10, "close": 10}
        assert _volatility_premium(bar, 0.5) == 0.0

    def test_volatility_premium_uses_prev_bar_when_provided(self):
        """Round 4 audit fix: prev_bar high/low should take precedence."""
        current = {"high": 110.0, "low": 90.0, "close": 100.0, "volume": 1_000_000}
        previous = {"high": 101.0, "low": 99.0, "close": 100.0, "volume": 1_000_000}
        # Without prev_bar: uses current bar (20% range → 0.5×0.2×0.01=0.001)
        assert _volatility_premium(current, 0.5) == pytest.approx(0.001)
        # With prev_bar: uses previous bar (2% range → 0.5×0.02×0.01=0.0001)
        assert _volatility_premium(current, 0.5, previous) == pytest.approx(0.0001)

    def test_get_daily_volume_aliases(self):
        """volume / vol / amount 任一字段有效即可。"""
        assert _get_daily_volume({"volume": 100}) == 100
        assert _get_daily_volume({"vol": 200}) == 200
        assert _get_daily_volume({"amount": 300}) == 300
        assert _get_daily_volume({"volume": -1, "amount": 500}) == 500  # 负数跳过
        assert _get_daily_volume({"volume": 0}) == 0


# ─────────────────── CostPolicy 兼容性 ───────────────────

class TestCostPolicyCompat:

    def test_extract_default_fixed(self):
        cp = CostPolicy(fee_rate=0.0003, slippage_rate=0.002)
        cfg = cost_policy_to_slippage_config(cp)
        assert cfg.model == "fixed"
        assert cfg.base_rate == 0.002

    def test_upgrade_preserves_fee(self):
        cp = CostPolicy(fee_rate=0.0005, slippage_rate=0.001)
        new_cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001, eta=0.15)
        new_cp = upgrade_cost_policy(cp, new_cfg)
        assert new_cp.fee_rate == 0.0005  # fee 保留
        assert new_cp._slippage_config is new_cfg

    def test_upgrade_field_detection(self):
        """upgraded CostPolicy 携带 _slippage_config，可被 _fill_pending 读取。"""
        cp = CostPolicy(fee_rate=0.0003, slippage_rate=0.001)
        new_cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001)
        new_cp = upgrade_cost_policy(cp, new_cfg)
        assert getattr(new_cp, "_slippage_config", None) is new_cfg


# ─────────────────── SlippageTracker ───────────────────

class TestTracker:

    def test_basic_tracking(self):
        cfg = SlippageConfig(model="sqrt_impact", base_rate=0.001, eta=0.10)
        tracker = SlippageTracker(cfg)
        tracker.record(50_000, _bar())
        tracker.record(100_000, _bar())
        bd = tracker.breakdown()
        assert bd.total_orders == 2
        assert bd.avg_slippage_rate > 0
        assert bd.total_impact_cost > 0

    def test_empty_breakdown(self):
        cfg = SlippageConfig()
        tracker = SlippageTracker(cfg)
        bd = tracker.breakdown()
        assert bd.total_orders == 0
        assert bd.base_rate == cfg.base_rate

    def test_to_dict(self):
        cfg = SlippageConfig(model="layered")
        tracker = SlippageTracker(cfg)
        tracker.record(50_000, _bar())
        d = tracker.breakdown().to_dict()
        assert "avg_slippage_rate" in d
        assert "max_slippage_rate" in d


# ─────────────────── 引擎集成：与固定滑点对比 ───────────────────

def _bars_with_volume(n: int = 50, base: float = 100.0):
    """构造带 volume 的 mock K 线（震荡走势）。"""
    bars = []
    v = base
    for i in range(n):
        cycle = math.sin(2 * math.pi * i / 20) * 0.02
        v *= (1 + cycle + 0.0005)
        bars.append({
            "date": f"2023-{(i // 25) + 1:02d}-{(i % 25) + 1:02d}",
            "open": round(v, 2),
            "close": round(v * 1.005, 2),
            "high": round(v * 1.02, 2),
            "low": round(v * 0.98, 2),
            "volume": 1_000_000 + i * 1000,
            "available": True,
        })
    return bars


def _simple_signals(n: int = 50):
    """5/20 均线交叉信号。"""
    sigs = [0] * n
    sigs[20] = 1   # buy
    sigs[40] = -1  # sell
    return sigs


class TestEngineIntegration:

    def test_fixed_slippage_baseline(self):
        """无 _slippage_config → V1 行为完全保持。"""
        cp = CostPolicy(fee_rate=0.0003, slippage_rate=0.001)
        exe = ExecutionPolicy()
        bars = _bars_with_volume()
        sigs = _simple_signals(len(bars))
        nav1, trades1 = run_next_open(bars, sigs, cp, exe, 100_000)

        # 验证 buy price = open * 1.001
        buy_trade = next(t for t in trades1 if t["side"] == "buy")
        expected = round(bars[21]["open"] * 1.001, 3)  # buy at bar 21 (signal 20 + 1 bar wait)
        assert abs(buy_trade["price"] - expected) < 0.005

    def test_slippage_config_increases_cost(self):
        """启用 sqrt_impact → 总成本应高于固定滑点。"""
        bars = _bars_with_volume()
        sigs = _simple_signals(len(bars))

        cp_fixed = CostPolicy(fee_rate=0.0003, slippage_rate=0.001)
        cp_sqrt = upgrade_cost_policy(
            cp_fixed,
            SlippageConfig(model="sqrt_impact", base_rate=0.001, eta=0.10),
        )
        exe = ExecutionPolicy()

        _, trades_fixed = run_next_open(bars, sigs, cp_fixed, exe, 100_000)
        _, trades_sqrt = run_next_open(bars, sigs, cp_sqrt, exe, 100_000)

        # 买入价：sqrt 应更贵
        buy_fixed = next(t for t in trades_fixed if t["side"] == "buy")["price"]
        buy_sqrt = next(t for t in trades_sqrt if t["side"] == "buy")["price"]
        assert buy_sqrt > buy_fixed, \
            f"sqrt({buy_sqrt}) 应高于 fixed({buy_fixed})"

        # 卖出价：sqrt 应更低
        sell_fixed = next(t for t in trades_fixed if t["side"] == "sell")["price"]
        sell_sqrt = next(t for t in trades_sqrt if t["side"] == "sell")["price"]
        assert sell_sqrt < sell_fixed

    def test_max_impact_caps_extreme_orders(self):
        """巨额资金订单受 max_impact 上限约束。"""
        bars = _bars_with_volume(n=30)
        # 信号自适应 bar 长度
        sigs = [0] * len(bars)
        sigs[20] = 1   # buy
        sigs[25] = -1  # sell

        cp = upgrade_cost_policy(
            CostPolicy(fee_rate=0.0003, slippage_rate=0.001),
            SlippageConfig(model="sqrt_impact", base_rate=0.001,
                          eta=0.5, max_impact=0.005),  # cap at 0.5%
        )
        exe = ExecutionPolicy(max_wait_bars=20)
        # 大资金下单（1000 万）→ 应被截断
        _, trades = run_next_open(bars, sigs, cp, exe, 10_000_000)
        buy = next(t for t in trades if t["side"] == "buy")
        # 找到 buy 成交的 bar（T+1 open = signal_bar + 1）
        buy_date = buy["date"]
        buy_bar = next(b for b in bars if b["date"] == buy_date)
        ref = buy_bar["open"]
        # 滑点 ≤ max_impact (0.005)，允许 0.1% 浮点容差
        assert (buy["price"] / ref - 1) <= 0.005 + 0.001, \
            f"max_impact={0.005}, actual={buy['price']/ref - 1:.6f}"

    def test_no_volume_falls_back(self):
        """bar 缺 volume → 走 fixed 路径（不影响价格）。"""
        cp_fixed = CostPolicy(fee_rate=0.0003, slippage_rate=0.002)
        cp_sqrt = upgrade_cost_policy(
            cp_fixed,
            SlippageConfig(model="sqrt_impact", base_rate=0.002, eta=0.10),
        )
        # 构造 K 线，无 volume
        bars = [{
            "date": f"2023-01-{i+1:02d}",
            "open": 100.0 + i, "close": 100.5 + i,
            "high": 101.0 + i, "low": 99.5 + i,
            "available": True,
            # 缺 volume
        } for i in range(50)]

        sigs = [0] * 50
        sigs[20] = 1
        sigs[40] = -1

        _, t_fixed = run_next_open(bars, sigs, cp_fixed, ExecutionPolicy(), 100_000)
        _, t_sqrt = run_next_open(bars, sigs, cp_sqrt, ExecutionPolicy(), 100_000)

        # 无 volume → 走 base_rate → 数值应一致
        buy_fixed = next(t for t in t_fixed if t["side"] == "buy")["price"]
        buy_sqrt = next(t for t in t_sqrt if t["side"] == "buy")["price"]
        assert abs(buy_fixed - buy_sqrt) < 0.001, \
            f"无 volume 时两模型应一致：{buy_fixed} vs {buy_sqrt}"
