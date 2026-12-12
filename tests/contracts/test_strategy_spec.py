"""Contracts for the StrategySpec assembly model (abu-style composition)."""
from __future__ import annotations

import numpy as np
import pytest

from quant.backtest.strategies.adapters import (
    combine_strategy_config,
    combine_strategy_targets,
    make_entry,
    make_exit,
    make_overlay,
    spec_to_strategy_config,
    spec_to_targets,
    spec_to_targets_with_attribution,
)
from quant.backtest.strategies.spec import (
    EntrySpec,
    ExitSpec,
    OverlaySpec,
    SizingSpec,
    StrategySpec,
)
from quant.exceptions import ConfigurationError


def _bars(closes: list[float]) -> dict[str, list[dict]]:
    return {"sh600519": [
        {"date": f"2026-01-{i + 1:02d}", "close": c, "open": c}
        for i, c in enumerate(closes)
    ]}


def _pulse(idx: int, value: int = 1):
    def fn(bars, params):
        out = [0] * len(bars)
        if 0 <= idx < len(out):
            out[idx] = value
        return out
    return fn


def test_make_entry_and_exit_wrap_registered_strategy():
    entry = make_entry("dual_ma", {"short": 3, "long": 8})
    exit_spec = make_exit("stop_loss")

    assert entry.name == "dual_ma"
    assert entry.params == {"short": 3, "long": 8}
    assert callable(entry.signals)
    assert exit_spec.name == "stop_loss"
    assert callable(exit_spec.signals)


def test_make_entry_rejects_unknown_key():
    with pytest.raises(ConfigurationError):
        make_entry("does_not_exist")


def test_spec_requires_entry_and_sell_side():
    with pytest.raises(ConfigurationError):
        StrategySpec(name="s", style="trend", entries=())

    entry = EntrySpec(name="e", signals=_pulse(0))
    with pytest.raises(ConfigurationError):
        StrategySpec(name="s", style="trend", entries=(entry,))

    # 专属卖出因子可替代全局 exits
    guarded = EntrySpec(
        name="e", signals=_pulse(0),
        private_exits=(ExitSpec(name="x", signals=_pulse(2, -1)),),
    )
    spec = StrategySpec(name="s", style="trend", entries=(guarded,))
    assert spec.exit_names == ("x",)


def test_spec_to_targets_follows_entry_and_exit():
    entry = EntrySpec(name="e", signals=_pulse(1))
    exit_spec = ExitSpec(name="x", signals=_pulse(4, -1))
    spec = StrategySpec(
        name="s", style="trend", entries=(entry,), exits=(exit_spec,),
        sizing=SizingSpec(lot_size=100), cash=1_000_000.0,
    )

    targets = spec_to_targets(spec, _bars([10.0] * 6))

    # 10 元 / 100 股整手 → 100_000 股；bar1 建仓，bar4 平仓
    assert targets["sh600519"] == [0, 100_000, 100_000, 100_000, 0, 0]


def test_private_exit_only_closes_own_entry():
    a = EntrySpec(name="A", signals=_pulse(0),
                  private_exits=(ExitSpec(name="xA", signals=_pulse(2, -1)),))
    b = EntrySpec(name="B", signals=_pulse(0),
                  private_exits=(ExitSpec(name="xB", signals=_pulse(4, -1)),))
    spec = StrategySpec(name="s", style="trend", entries=(a, b),
                        cash=1_000_000.0)

    targets = spec_to_targets(spec, _bars([10.0] * 6))["sh600519"]

    half = 50_000  # 各 50% 资金 × 10 元 × 100 股整手
    assert targets == [2 * half, 2 * half, half, half, 0, 0]


def test_multi_entry_splits_capital_by_weight():
    a = EntrySpec(name="A", signals=_pulse(0), weight=1.0,
                  private_exits=(ExitSpec(name="xA", signals=_pulse(5, -1)),))
    b = EntrySpec(name="B", signals=_pulse(0), weight=3.0,
                  private_exits=(ExitSpec(name="xB", signals=_pulse(5, -1)),))
    spec = StrategySpec(name="s", style="trend", entries=(a, b),
                        cash=1_000_000.0)

    targets = spec_to_targets(spec, _bars([10.0] * 6))["sh600519"]

    # 权重 1:3 → 25% / 75%，整手后合计 100_000 股
    assert targets[0] == 25_000 + 75_000


def test_spec_to_strategy_config_shape():
    entry = EntrySpec(name="e", signals=_pulse(0),
                      private_exits=(ExitSpec(name="x", signals=_pulse(3, -1)),))
    spec = StrategySpec(name="dual", style="trend", entries=(entry,),
                        cash=500_000.0)

    config = spec_to_strategy_config(spec, _bars([10.0] * 5))

    assert config["cash"] == 500_000.0
    assert config["strategy_type"] == "trend"
    assert config["strategy_name"] == "dual"
    assert config["exit_names"] == ["x"]
    assert "sh600519" in config["targets"]


def test_spec_to_targets_supports_multiple_symbols():
    """多标的：资金在标的间等分，每个标的自走一遍买卖逻辑。"""
    entry = EntrySpec(name="e", signals=_pulse(0),
                      private_exits=(ExitSpec(name="x", signals=_pulse(2, -1)),))
    spec = StrategySpec(name="s", style="trend", entries=(entry,),
                        cash=200_000.0)
    bars = {"AAA": _flat_bars(4), "BBB": _flat_bars(4)}

    targets, factor_map = spec_to_targets_with_attribution(spec, bars)

    # 200k / 2 标的 = 各 100k → 10 元 100 股整手 → 10_000 股
    assert set(targets) == {"AAA", "BBB"}
    # bar0 建仓、bar2 平仓 → [10000, 10000, 0, 0]
    assert targets["AAA"] == [10_000, 10_000, 0, 0]
    assert targets["BBB"] == [10_000, 10_000, 0, 0]
    assert factor_map["AAA"][0]["entry_factor"] == "e"
    assert factor_map["BBB"][0]["entry_factor"] == "e"


def test_spec_to_targets_rejects_empty_bars_map():
    entry = EntrySpec(name="e", signals=_pulse(0),
                      private_exits=(ExitSpec(name="x", signals=_pulse(1, -1)),))
    spec = StrategySpec(name="s", style="trend", entries=(entry,))

    with pytest.raises(ConfigurationError):
        spec_to_targets(spec, {})


def test_multi_symbol_spec_runs_through_portfolio_engine():
    """端到端：多标的装配策略接进组合引擎，两个标的都产生成交。"""
    from quant.context import BacktestContext
    from quant.lineage import RunLineage
    from quant.policies import CostPolicy, ExecutionPolicy
    from quant.portfolio.engine import PortfolioEngine

    bars = _flat_bars(4)
    bars_map = {"AAA": bars, "BBB": bars}
    dates = [b["date"] for b in bars]
    context = BacktestContext(
        run_id="r-multi", strategy_id="st", strategy_version="1",
        snapshot_id="s", universe_id="u", universe_version="1",
        calendar_id="CN_A", timezone="Asia/Shanghai",
        start_date=dates[0], end_date=dates[-1],
        execution_policy=ExecutionPolicy(timing="same_close", max_wait_bars=5),
        cost_policy=CostPolicy(fee_rate=0.0, slippage_rate=0.0,
                               max_order_value_pct=1.0),
        random_seed=0, simulation_time=dates[0] + "T15:00:00",
        data={"bars": bars_map},
        lineage=RunLineage(run_id="r-multi",
                           created_at=dates[0] + "T00:00:00"),
    )
    entry = EntrySpec(name="e", signals=_pulse(0),
                      private_exits=(ExitSpec(name="x", signals=_pulse(2, -1)),))
    spec = StrategySpec(name="multi", style="trend", entries=(entry,),
                        cash=200_000.0)
    config = spec_to_strategy_config(spec, bars_map)
    config["max_position_pct"] = 1.0

    result = PortfolioEngine().run(context=context, strategy_config=config)

    assert {t["security_id"] for t in result.trades} == {"AAA", "BBB"}
    assert result.metrics["factor_activity"]["entries"] == {"e": 2}


def _volatile_bars() -> dict[str, list[dict]]:
    """前段有波动（ATR>0），bar3 入场，bar4 跌破 ATR 止损价。"""
    rows = [
        {"date": "d0", "high": 100.0, "low": 100.0, "close": 100.0},
        {"date": "d1", "high": 102.0, "low": 98.0, "close": 100.0},
        {"date": "d2", "high": 102.0, "low": 98.0, "close": 100.0},
        {"date": "d3", "high": 100.0, "low": 100.0, "close": 100.0},
        {"date": "d4", "high": 100.0, "low": 95.0, "close": 96.0},
        {"date": "d5", "high": 100.0, "low": 96.0, "close": 99.0},
    ]
    return {"sh600519": rows}


def test_atr_stop_overlay_actually_fires():
    """apply_atr_stop 此前从未接入引擎；叠加层必须让它真正生效。"""
    from quant.backtest.strategies.risk.atr_stop import apply_atr_stop

    entry = EntrySpec(name="e", signals=_pulse(3))
    spec = StrategySpec(
        name="s", style="trend", entries=(entry,),
        overlays=(make_overlay(apply_atr_stop, {"atr_period": 2, "multiplier": 1.0},
                               name="atr_stop"),),
        exits=(ExitSpec(name="never", signals=_pulse(99, -1)),),
        cash=1_000_000.0,
    )

    targets = spec_to_targets(spec, _volatile_bars())["sh600519"]

    # 100 元 100 股整手 → 10_000 股；bar3 建仓，bar4 被 ATR 止损打掉
    assert targets[:5] == [0, 0, 0, 10_000, 0]


def test_overlay_length_mismatch_is_rejected():
    def bad_overlay(bars, signals_in, params):
        return signals_in[:-1]

    entry = EntrySpec(name="e", signals=_pulse(0))
    spec = StrategySpec(
        name="s", style="trend", entries=(entry,),
        exits=(ExitSpec(name="x", signals=_pulse(1, -1)),),
        overlays=(OverlaySpec(name="bad", apply=bad_overlay),),
    )

    with pytest.raises(ConfigurationError):
        spec_to_targets(spec, _bars([10.0] * 4))


def test_adapter_output_is_engine_consumable():
    """架构边界：spec 由调用方换算，引擎只接受 targets/factor_map。"""
    import types

    from quant.portfolio.engine_config import validate_targets

    entry = EntrySpec(name="e", signals=_pulse(0),
                      private_exits=(ExitSpec(name="x", signals=_pulse(3, -1)),))
    spec = StrategySpec(name="s", style="trend", entries=(entry,),
                        cash=1_000_000.0)
    bars = _bars([10.0] * 5)
    context = types.SimpleNamespace(data={"bars": bars})
    config = spec_to_strategy_config(spec, bars)

    targets, bars_map = validate_targets(context, config)

    assert list(targets["sh600519"]) == [100_000, 100_000, 100_000, 0, 0]
    assert "sh600519" in bars_map


def test_engine_config_still_accepts_explicit_targets():
    """向后兼容：显式 targets 路径不受 spec 支持影响。"""
    import types

    from quant.portfolio.engine_config import validate_targets

    bars = _bars([10.0] * 3)
    context = types.SimpleNamespace(data={"bars": bars})
    config = {"targets": {"sh600519": [0, 100, 100]}}

    targets, _ = validate_targets(context, config)

    assert list(targets["sh600519"]) == [0, 100, 100]


def test_single_factor_spec_sets_attribution_metadata():
    entry = EntrySpec(name="dual_ma_entry", signals=_pulse(0))
    exit_spec = ExitSpec(name="atr_stop_sell", signals=_pulse(2, -1))
    spec = StrategySpec(name="s", style="trend", entries=(entry,),
                        exits=(exit_spec,))

    config = spec_to_strategy_config(spec, _bars([10.0] * 4))

    assert config["entry_factor"] == "dual_ma_entry"
    assert config["exit_factor"] == "atr_stop_sell"


def test_trade_records_carry_factor_attribution():
    """端到端：spec 装配的策略，成交明细必须带因子归属字段。"""
    from quant.context import BacktestContext
    from quant.lineage import RunLineage
    from quant.policies import CostPolicy, ExecutionPolicy
    from quant.portfolio.engine import PortfolioEngine

    dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
    bars = [{"date": d, "open": 10.0, "close": 10.0, "available": True}
            for d in dates]
    context = BacktestContext(
        run_id="r-spec", strategy_id="st", strategy_version="1",
        snapshot_id="s", universe_id="u", universe_version="1",
        calendar_id="CN_A", timezone="Asia/Shanghai",
        start_date="2024-01-01", end_date="2024-01-03",
        execution_policy=ExecutionPolicy(timing="next_open", max_wait_bars=5),
        cost_policy=CostPolicy(fee_rate=0.0, slippage_rate=0.0,
                               max_order_value_pct=1.0),
        random_seed=0, simulation_time="2024-01-01T15:00:00",
        data={"bars": {"AAA": bars}},
        lineage=RunLineage(run_id="r-spec", created_at="2024-01-01T00:00:00"),
    )
    entry = EntrySpec(name="dual_ma_entry", signals=_pulse(0))
    exit_spec = ExitSpec(name="atr_stop_sell", signals=_pulse(1, -1))
    spec = StrategySpec(name="s", style="trend", entries=(entry,),
                        exits=(exit_spec,), cash=100_000.0)
    config = spec_to_strategy_config(spec, {"AAA": bars})
    config["max_position_pct"] = 1.0

    result = PortfolioEngine().run(context=context, strategy_config=config)

    assert result.trades, "应产生成交"
    assert all(t["entry_factor"] == "dual_ma_entry" for t in result.trades)
    assert all(t["exit_factor"] == "atr_stop_sell" for t in result.trades)


def _run_config(bars, config, *, timing="same_close"):
    """用给定 strategy_config 跑一次组合引擎，返回 PortfolioResult。"""
    from quant.context import BacktestContext
    from quant.lineage import RunLineage
    from quant.policies import CostPolicy, ExecutionPolicy
    from quant.portfolio.engine import PortfolioEngine

    dates = [b["date"] for b in bars]
    context = BacktestContext(
        run_id="r-per-factor", strategy_id="st", strategy_version="1",
        snapshot_id="s", universe_id="u", universe_version="1",
        calendar_id="CN_A", timezone="Asia/Shanghai",
        start_date=dates[0], end_date=dates[-1],
        execution_policy=ExecutionPolicy(timing=timing, max_wait_bars=5),
        cost_policy=CostPolicy(fee_rate=0.0, slippage_rate=0.0,
                               max_order_value_pct=1.0),
        random_seed=0, simulation_time=dates[0] + "T15:00:00",
        data={"bars": {"AAA": bars}},
        lineage=RunLineage(run_id="r-per-factor",
                           created_at=dates[0] + "T00:00:00"),
    )
    config["max_position_pct"] = 1.0
    return PortfolioEngine().run(context=context, strategy_config=config)


def _run_spec(spec, bars, *, timing="same_close"):
    return _run_config(bars, spec_to_strategy_config(spec, {"AAA": bars}),
                       timing=timing)


def _flat_bars(n: int = 6):
    return [{"date": f"2024-01-{i + 1:02d}", "open": 10.0, "close": 10.0,
             "available": True} for i in range(n)]


def test_per_factor_attribution_and_activity_report():
    """两个买入因子在不同 bar 开仓，各自的专属卖出因子分别生效。"""
    entry_a = EntrySpec(
        name="A", signals=_pulse(0),
        private_exits=(ExitSpec(name="xA", signals=_pulse(4, -1)),))
    entry_b = EntrySpec(
        name="B", signals=_pulse(2),
        private_exits=(ExitSpec(name="xB", signals=_pulse(99, -1)),))
    spec = StrategySpec(name="s", style="trend", entries=(entry_a, entry_b),
                        cash=200_000.0)

    result = _run_spec(spec, _flat_bars(6))

    buys = [t for t in result.trades if t["side"] == "buy"]
    assert {t["entry_factor"] for t in buys} == {"A", "B"}

    sells = [t for t in result.trades if t["side"] == "sell"]
    assert sells, "A 的专属卖出应在 bar4 生效"
    assert all(t["exit_factor"] == "xA" for t in sells)

    activity = result.metrics["factor_activity"]
    assert activity["entries"] == {"A": 1, "B": 1}
    assert activity["exits"] == {"xA": 1}
    assert activity["entry_ratio"] == {"A": 0.5, "B": 0.5}


def test_factor_map_shape_is_validated():
    from quant.portfolio.engine_config import validate_factor_map

    with pytest.raises(ConfigurationError):
        validate_factor_map({"AAA": [{}]}, {"AAA": [0, 0]})
    with pytest.raises(ConfigurationError):
        validate_factor_map({"AAA": [{}, {}], "BBB": [{}, {}]},
                            {"AAA": [0, 0]})
    assert validate_factor_map(None, {"AAA": [0, 0]}) is None


def test_metrics_have_no_factor_activity_without_attribution():
    """未提供归属时不得凭空多出 factor_activity 字段（保护既有结果形状）。"""
    from quant.context import BacktestContext
    from quant.lineage import RunLineage
    from quant.policies import CostPolicy, ExecutionPolicy
    from quant.portfolio.engine import PortfolioEngine

    bars = _flat_bars(3)
    context = BacktestContext(
        run_id="r-plain", strategy_id="st", strategy_version="1",
        snapshot_id="s", universe_id="u", universe_version="1",
        calendar_id="CN_A", timezone="Asia/Shanghai",
        start_date=bars[0]["date"], end_date=bars[-1]["date"],
        execution_policy=ExecutionPolicy(timing="same_close", max_wait_bars=5),
        cost_policy=CostPolicy(fee_rate=0.0, slippage_rate=0.0,
                               max_order_value_pct=1.0),
        random_seed=0, simulation_time=bars[0]["date"] + "T15:00:00",
        data={"bars": {"AAA": bars}},
        lineage=RunLineage(run_id="r-plain",
                           created_at=bars[0]["date"] + "T00:00:00"),
    )
    result = PortfolioEngine().run(
        context=context,
        strategy_config={"targets": {"AAA": [0, 100, 100]}, "cash": 100_000.0},
    )

    assert "factor_activity" not in result.metrics


def test_combine_strategies_splits_capital_and_keeps_attribution():
    """多策略并行：按权重切分资金，归属信息不丢。"""
    a = EntrySpec(name="A", signals=_pulse(0),
                  private_exits=(ExitSpec(name="xA", signals=_pulse(99, -1)),))
    b = EntrySpec(name="B", signals=_pulse(3),
                  private_exits=(ExitSpec(name="xB", signals=_pulse(99, -1)),))
    spec_a = StrategySpec(name="SA", style="trend", entries=(a,), cash=100_000.0)
    spec_b = StrategySpec(name="SB", style="trend", entries=(b,), cash=100_000.0)

    targets, factor_map = combine_strategy_targets(
        [(spec_a, 1.0), (spec_b, 3.0)], {"AAA": _flat_bars(6)})

    # 权重 1:3，资金池 200_000 → A 50_000(5_000 股) / B 150_000(15_000 股)
    assert targets["AAA"][0] == 5_000
    assert targets["AAA"][3] == 20_000
    assert factor_map["AAA"][0]["entry_factor"] == "A"
    assert factor_map["AAA"][3]["entry_factor"] == "B"


def test_combine_strategies_rejects_bad_weight():
    entry = EntrySpec(name="A", signals=_pulse(0),
                      private_exits=(ExitSpec(name="x", signals=_pulse(9, -1)),))
    spec = StrategySpec(name="SA", style="trend", entries=(entry,))

    with pytest.raises(ConfigurationError):
        combine_strategy_targets([(spec, 0.0)], {"AAA": _flat_bars(3)})
    with pytest.raises(ConfigurationError):
        combine_strategy_targets([], {"AAA": _flat_bars(3)})


def test_combined_config_runs_and_reports_both_factors():
    a = EntrySpec(name="A", signals=_pulse(0),
                  private_exits=(ExitSpec(name="xA", signals=_pulse(99, -1)),))
    b = EntrySpec(name="B", signals=_pulse(3),
                  private_exits=(ExitSpec(name="xB", signals=_pulse(99, -1)),))
    spec_a = StrategySpec(name="SA", style="trend", entries=(a,), cash=100_000.0)
    spec_b = StrategySpec(name="SB", style="trend", entries=(b,), cash=100_000.0)
    bars = _flat_bars(6)

    config = combine_strategy_config([(spec_a, 1.0), (spec_b, 1.0)],
                                     {"AAA": bars})
    result = _run_config(bars, config)

    activity = result.metrics["factor_activity"]
    assert activity["entries"] == {"A": 1, "B": 1}


def test_service_layer_converts_spec_before_engine_call():
    """spec → strategy_config 的换算发生在 service 层（引擎保持纯执行层）。"""
    from quant.services.backtest_service_execution import BacktestExecutionMixin

    entry = EntrySpec(name="A", signals=_pulse(0),
                      private_exits=(ExitSpec(name="xA", signals=_pulse(3, -1)),))
    spec = StrategySpec(name="SA", style="trend", entries=(entry,),
                        cash=100_000.0)
    bars = _flat_bars(5)
    prepared = {
        "port": {"spec": spec},
        "cash0": 100_000.0,
        "max_position_pct": 1.0,
        "bars_map": {"AAA": bars},
    }
    service = object.__new__(BacktestExecutionMixin)

    config = service._build_portfolio_strategy_config(None, prepared)

    assert config["cash"] == 100_000.0
    assert config["max_position_pct"] == 1.0
    assert config["targets"]["AAA"][0] == 10_000
    assert config["factor_map"]["AAA"][0]["entry_factor"] == "A"


def test_service_layer_converts_multi_strategy_before_engine_call():
    from quant.services.backtest_service_execution import BacktestExecutionMixin

    a = EntrySpec(name="A", signals=_pulse(0),
                  private_exits=(ExitSpec(name="xA", signals=_pulse(99, -1)),))
    b = EntrySpec(name="B", signals=_pulse(2),
                  private_exits=(ExitSpec(name="xB", signals=_pulse(99, -1)),))
    spec_a = StrategySpec(name="SA", style="trend", entries=(a,), cash=100_000.0)
    spec_b = StrategySpec(name="SB", style="trend", entries=(b,), cash=100_000.0)
    bars = _flat_bars(5)
    prepared = {
        "port": {"strategies": [(spec_a, 1.0), (spec_b, 3.0)]},
        "cash0": 200_000.0,
        "max_position_pct": 1.0,
        "bars_map": {"AAA": bars},
    }
    service = object.__new__(BacktestExecutionMixin)

    config = service._build_portfolio_strategy_config(None, prepared)

    # 权重 1:3：A 5_000 股 + B 15_000 股
    assert config["targets"]["AAA"][0] == 5_000
    assert config["targets"]["AAA"][2] == 20_000


# ── 参数自适应（阶段 3） ──────────────────────────────────────────────────

def _regime_bars(calm: int = 120, wild: int = 120) -> list[dict]:
    """前段低波动、后段高波动，价格整体上行（便于均线产生交叉）。"""
    rows: list[dict] = []
    price = 100.0
    for i in range(calm + wild):
        amp = 0.001 if i < calm else 0.02
        step = 0.002 + amp * np.sin(i * 0.7)
        price *= (1 + step)
        rows.append({
            "date": f"2026-{i:04d}",
            "open": price,
            "high": price * (1 + amp),
            "low": price * (1 - amp),
            "close": price,
            "available": True,
        })
    return rows


def test_volatility_adaptive_params_switch_by_regime():
    from quant.backtest.strategies.adapters import volatility_adaptive_params

    adapt = volatility_adaptive_params(
        lookback=10, threshold=0.01,
        high_vol_ma=(3, 8), low_vol_ma=(20, 60))
    bars = _regime_bars()

    calm_params = adapt(bars[:120], 119, {})
    wild_params = adapt(bars, len(bars) - 1, {})

    assert calm_params == {"short": 20, "long": 60}
    assert wild_params == {"short": 3, "long": 8}


def test_adaptive_signals_never_look_ahead():
    """只改未来数据，历史信号必须逐个不变（阶段 3 的硬性验收）。"""
    from quant.backtest.strategies.adapters import (
        adaptive_signals,
        volatility_adaptive_params,
    )
    from quant.backtest.strategies.trend.dual_ma import signals as dual_ma

    bars = _regime_bars()
    adapt = volatility_adaptive_params(lookback=10, threshold=0.01)
    before = adaptive_signals(bars, dual_ma, {"short": 5, "long": 20}, adapt,
                              min_history=30)

    mutated = [dict(b) for b in bars]
    for i in range(150, len(mutated)):        # 只改动"未来"部分
        mutated[i]["close"] *= 1.5
    after = adaptive_signals(mutated, dual_ma, {"short": 5, "long": 20}, adapt,
                             min_history=30)

    assert before[:150] == after[:150]
    assert len(before) == len(bars)


def test_adaptive_entry_runs_through_spec():
    from quant.backtest.strategies.adapters import volatility_adaptive_params

    adapt = volatility_adaptive_params(lookback=10, threshold=0.01)
    entry = EntrySpec(name="dual_ma_adaptive", signals=make_entry("dual_ma").signals,
                      params={"short": 5, "long": 20}, adaptive=adapt,
                      min_history=30,
                      private_exits=(ExitSpec(name="x", signals=_pulse(999, -1)),))
    spec = StrategySpec(name="s", style="trend", entries=(entry,),
                        cash=1_000_000.0)
    bars = _regime_bars()

    targets = spec_to_targets(spec, {"AAA": bars})["AAA"]

    assert len(targets) == len(bars)
    assert targets[:29] == [0] * 29          # min_history 之前不出信号
    assert any(qty > 0 for qty in targets), "自适应策略应产生持仓"


def test_adaptive_entry_rejects_bad_hook():
    with pytest.raises(ConfigurationError):
        EntrySpec(name="e", signals=_pulse(0), adaptive="not-callable")


def test_static_and_adaptive_signals_differ_on_regime_switch():
    """同一策略在自适应与静态参数下应给出不同信号（证明参数真的在切换）。"""
    from quant.backtest.strategies.adapters import (
        adaptive_signals,
        volatility_adaptive_params,
    )
    from quant.backtest.strategies.trend.dual_ma import signals as dual_ma

    bars = _regime_bars()
    base = {"short": 5, "long": 20}
    adapt = volatility_adaptive_params(lookback=10, threshold=0.01,
                                       high_vol_ma=(3, 8), low_vol_ma=(20, 60))

    static = list(dual_ma(bars, base))
    dynamic = adaptive_signals(bars, dual_ma, base, adapt, min_history=30)

    assert static != dynamic


# ── 阶段 3 扩展：趋势强度 / 换手活跃度自适应 ────────────────────────────

def _trend_bars(step: float, n: int = 80, *, volume_step: float = 0.0):
    price = 100.0
    rows = []
    for i in range(n):
        price *= (1 + step)
        rows.append({"date": f"d{i:03d}", "open": price, "high": price,
                     "low": price, "close": price,
                     "volume": 1_000_000 + volume_step * i})
    return rows


def test_trend_strength_adaptive_switches_window_by_trend():
    from quant.backtest.strategies.adapters import (
        trend_strength_adaptive_params,
    )

    adapt = trend_strength_adaptive_params(
        lookback=60, threshold=0.05, strong_ma=(5, 20), weak_ma=(20, 60))

    strong = _trend_bars(0.002)      # 60 根累计约 +12.7% → 强趋势
    flat = _trend_bars(0.0)          # 完全走平 → 弱趋势

    assert adapt(strong, len(strong) - 1, {}) == {"short": 5, "long": 20}
    assert adapt(flat, len(flat) - 1, {}) == {"short": 20, "long": 60}


def test_turnover_adaptive_switches_window_by_volume():
    from quant.backtest.strategies.adapters import turnover_adaptive_params

    adapt = turnover_adaptive_params(
        lookback=20, threshold=1.5, active_ma=(5, 20), calm_ma=(20, 60))

    # 后 20 日均量 / 前 20 日均量 ≈ 1.58（> 阈值 1.5）
    surging = _trend_bars(0.0, n=60, volume_step=200_000)
    steady = _trend_bars(0.0, n=60, volume_step=0.0)

    assert adapt(surging, len(surging) - 1, {}) == {"short": 5, "long": 20}
    assert adapt(steady, len(steady) - 1, {}) == {"short": 20, "long": 60}


def test_turnover_adaptive_falls_back_without_volume():
    from quant.backtest.strategies.adapters import turnover_adaptive_params

    adapt = turnover_adaptive_params(active_ma=(5, 20), calm_ma=(20, 60))
    bars = [{"date": f"d{i}", "close": 10.0 + i} for i in range(60)]

    assert adapt(bars, len(bars) - 1, {}) == {"short": 20, "long": 60}


def test_new_adaptive_factories_have_no_lookahead():
    """新增自适应维度同样只能看到历史：改动未来不改变早先的信号。"""
    from quant.backtest.strategies.adapters import (
        adaptive_signals,
        trend_strength_adaptive_params,
        turnover_adaptive_params,
    )

    base = {"short": 5, "long": 20}
    mutated = [dict(b) for b in _regime_bars()]
    for i in range(150, len(mutated)):
        mutated[i]["close"] *= 1.5
        mutated[i]["volume"] = 9_000_000

    for adapt in (trend_strength_adaptive_params(lookback=20, threshold=0.03),
                  turnover_adaptive_params(lookback=10, threshold=1.3)):
        before = adaptive_signals(_regime_bars(), dual_ma_signals(), base, adapt,
                                  min_history=30)
        after = adaptive_signals(mutated, dual_ma_signals(), base, adapt,
                                 min_history=30)
        assert before[:150] == after[:150]


def dual_ma_signals():
    from quant.backtest.strategies.trend.dual_ma import signals

    return signals


# ── 阶段 4：同一 bar 多因子按数量拆分归属 ────────────────────────────────

def test_same_bar_multi_entry_is_qty_weighted():
    """两个买入因子同一根 bar 开仓 → 单笔买单按股数拆分归属。"""
    a = EntrySpec(name="A", signals=_pulse(0), weight=1.0,
                  private_exits=(ExitSpec(name="xA", signals=_pulse(99, -1)),))
    b = EntrySpec(name="B", signals=_pulse(0), weight=3.0,
                  private_exits=(ExitSpec(name="xB", signals=_pulse(99, -1)),))
    spec = StrategySpec(name="s", style="trend", entries=(a, b),
                        cash=200_000.0)

    result = _run_spec(spec, _flat_bars(5))

    buys = [t for t in result.trades if t["side"] == "buy"]
    assert len(buys) == 1, "同一 bar 的合并目标应只产生一笔买单"
    trade = buys[0]
    assert trade["entry_factors"] == {"A": 5_000, "B": 15_000}
    assert trade["entry_factor"] == "A"          # 兼容字段仍为首次出现的因子

    activity = result.metrics["factor_activity"]
    assert activity["entries"] == {"A": 1, "B": 1}
    assert activity["entry_qty_ratio"] == {"A": 0.25, "B": 0.75}


def test_sizing_cash_buffer_shrinks_order_size():
    entry = EntrySpec(name="A", signals=_pulse(0),
                      private_exits=(ExitSpec(name="x", signals=_pulse(99, -1)),))
    full = StrategySpec(name="full", style="trend", entries=(entry,),
                        sizing=SizingSpec(fraction=1.0, cash_buffer=1.0),
                        cash=100_000.0)
    buffered = StrategySpec(name="buffered", style="trend", entries=(entry,),
                            sizing=SizingSpec(fraction=1.0, cash_buffer=0.5),
                            cash=100_000.0)
    bars = {"AAA": _flat_bars(4)}

    full_qty = spec_to_targets(full, bars)["AAA"][0]
    buffered_qty = spec_to_targets(buffered, bars)["AAA"][0]

    assert full_qty == 10_000
    assert buffered_qty == 5_000


def test_cash_buffer_is_validated():
    with pytest.raises(ConfigurationError):
        SizingSpec(cash_buffer=0.0)
    with pytest.raises(ConfigurationError):
        SizingSpec(cash_buffer=1.5)


# ── equity 感知定量：fixed_fraction vs equity_fraction ────────────────────

def _multi_pulse(indices, value: int = 1):
    def fn(bars, params):
        out = [0] * len(bars)
        for idx in indices:
            if 0 <= idx < len(out):
                out[idx] = value
        return out
    return fn


def _two_leg_bars(closes: list[float]) -> list[dict]:
    """两根腿的行情：bar0 开 → bar2 平 → bar3 再开 → bar5 平。"""
    return [{"date": f"2024-02-{i + 1:02d}", "open": c, "close": c,
             "available": True} for i, c in enumerate(closes)]


def _two_leg_spec(*, mode: str, cash_buffer: float = 1.0) -> StrategySpec:
    """同一个买入因子连开两腿，共享一份资金切片（因此会复利/衰减）。"""
    entry = EntrySpec(
        name="A", signals=_multi_pulse([0, 3]),
        private_exits=(ExitSpec(name="x", signals=_multi_pulse([2, 5], -1)),),
    )
    return StrategySpec(
        name=f"two-leg-{mode}", style="trend", entries=(entry,),
        sizing=SizingSpec(mode=mode, fraction=1.0, lot_size=100,
                          cash_buffer=cash_buffer),
        cash=100_000.0,
    )


def test_sizing_defaults_to_fixed_fraction():
    assert SizingSpec().mode == "fixed_fraction"


def test_sizing_mode_is_validated():
    with pytest.raises(ConfigurationError):
        SizingSpec(mode="kelly")


def test_equity_fraction_shrinks_position_after_a_loss():
    """亏过一次后 equity 定量按缩水的现金下单，fixed 仍按初始资金。"""
    bars = {"AAA": _two_leg_bars([100.0, 100.0, 70.0, 100.0, 100.0, 100.0])}

    fixed = spec_to_targets(_two_leg_spec(mode="fixed_fraction"), bars)["AAA"]
    equity = spec_to_targets(_two_leg_spec(mode="equity_fraction"), bars)["AAA"]

    assert fixed == [1000, 1000, 0, 1000, 1000, 0]
    # 10 万按 100 元买满 1000 股 → 70 元卖出剩 7 万 → 只能买 700 股
    assert equity == [1000, 1000, 0, 700, 700, 0]


def test_equity_fraction_compounds_gains():
    bars = {"AAA": _two_leg_bars([100.0, 100.0, 150.0, 100.0, 100.0, 100.0])}

    fixed = spec_to_targets(_two_leg_spec(mode="fixed_fraction"), bars)["AAA"]
    equity = spec_to_targets(_two_leg_spec(mode="equity_fraction"), bars)["AAA"]

    assert fixed == [1000, 1000, 0, 1000, 1000, 0]
    # 10 万 → 1000 股 → 150 元卖出变 15 万 → 可买 1500 股
    assert equity == [1000, 1000, 0, 1500, 1500, 0]


def test_equity_fraction_is_affordable_at_every_entry():
    """定量后的每一笔买入都不超过该因子切片当时的现金。"""
    bars = {"AAA": _two_leg_bars([100.0, 100.0, 70.0, 100.0, 100.0, 100.0])}

    targets = spec_to_targets(_two_leg_spec(mode="equity_fraction"), bars)["AAA"]

    # 第一腿：1000 股 × 100 元 = 10 万（刚好用完）；第二腿：700 股 × 100 元 = 7 万
    assert targets[0] * 100.0 <= 100_000.0
    assert targets[3] * 100.0 <= 70_000.0


def test_equity_fraction_avoids_insufficient_cash_after_losses():
    """真实缺陷回归：亏损后 fixed 定量被引擎拒单，equity 定量不会。"""
    bars = _two_leg_bars([100.0, 100.0, 70.0, 100.0, 100.0, 100.0])

    fixed = _run_spec(_two_leg_spec(mode="fixed_fraction", cash_buffer=0.95),
                      bars)
    equity = _run_spec(_two_leg_spec(mode="equity_fraction", cash_buffer=0.95),
                       bars)

    assert any(c["reason"] == "insufficient_cash" for c in fixed.cancelled)
    assert not any(c["reason"] == "insufficient_cash"
                   for c in equity.cancelled)


# ── 每个买入因子自带仓位策略（对标 abu 的 position_class）────────────────

def test_entry_sizing_overrides_strategy_sizing():
    entry = EntrySpec(name="A", signals=_pulse(0),
                      private_exits=(ExitSpec(name="x", signals=_pulse(3, -1)),),
                      sizing=SizingSpec(fraction=0.5))
    spec = StrategySpec(name="s", style="trend", entries=(entry,),
                        sizing=SizingSpec(fraction=1.0), cash=100_000.0)

    targets = spec_to_targets(spec, _bars([10.0] * 5))["sh600519"]

    # 用买入因子自己的 0.5：10 万 × 0.5 = 5 万 → 10 元整手 → 5000 股
    assert targets[0] == 5_000


def test_entry_sizing_falls_back_to_strategy_sizing():
    entry = EntrySpec(name="A", signals=_pulse(0),
                      private_exits=(ExitSpec(name="x", signals=_pulse(3, -1)),))
    spec = StrategySpec(name="s", style="trend", entries=(entry,),
                        sizing=SizingSpec(fraction=0.5), cash=100_000.0)

    targets = spec_to_targets(spec, _bars([10.0] * 5))["sh600519"]

    assert targets[0] == 5_000


def test_entries_can_mix_sizing_modes():
    """同一策略里 A 用 equity 定量、B 用 fixed 定量，互不干扰。"""
    a = EntrySpec(
        name="A", signals=_multi_pulse([0, 3]),
        private_exits=(ExitSpec(name="xA", signals=_multi_pulse([2, 5], -1)),),
        sizing=SizingSpec(mode="equity_fraction"),
    )
    b = EntrySpec(
        name="B", signals=_multi_pulse([0, 3]),
        private_exits=(ExitSpec(name="xB", signals=_multi_pulse([2, 5], -1)),),
        sizing=SizingSpec(mode="fixed_fraction"),
    )
    spec = StrategySpec(name="mix", style="trend", entries=(a, b),
                        cash=100_000.0)

    targets = spec_to_targets(
        spec, {"AAA": _two_leg_bars(
            [100.0, 100.0, 70.0, 100.0, 100.0, 100.0])})["AAA"]

    # 每因子各 5 万：A 亏 30% 后只剩 3.5 万 → 300 股；B 仍按 5 万 → 500 股
    assert targets[0] == 1_000
    assert targets[3] == 800


def test_entry_sizing_is_validated():
    with pytest.raises(ConfigurationError):
        EntrySpec(name="A", signals=_pulse(0), sizing="half")


# ── vol_target 定量（目标波动 / 近期已实现波动）───────────────────────────

def _vol_bars(closes: list[float]) -> list[dict]:
    return [{"date": f"2024-{1 + i // 28:02d}-{1 + i % 28:02d}",
             "open": c, "close": c, "available": True}
            for i, c in enumerate(closes)]


def _oscillating_closes(amp: float, n: int = 30,
                        level: float = 100.0) -> list[float]:
    """在 ``level`` 附近正负交替波动；最后一根回到 level，便于比较整手数量。"""
    closes = [level]
    for i in range(1, n - 1):
        sign = 1.0 if i % 2 else -1.0
        closes.append(level * (1.0 + sign * amp))
    closes.append(level)
    return closes


def _entry_at(index: int, exit_index: int) -> EntrySpec:
    return EntrySpec(
        name="A", signals=_pulse(index),
        private_exits=(ExitSpec(name="x", signals=_pulse(exit_index, -1)),),
    )


def _vol_target_spec(**overrides) -> StrategySpec:
    return StrategySpec(
        name="vt", style="trend", entries=(_entry_at(29, 35),),
        sizing=SizingSpec(mode="vol_target", **overrides), cash=100_000.0,
    )


def test_vol_target_sizes_down_when_recent_volatility_is_high():
    quiet = {"AAA": _vol_bars(_oscillating_closes(0.002))}
    mid = {"AAA": _vol_bars(_oscillating_closes(0.02))}
    wild = {"AAA": _vol_bars(_oscillating_closes(0.06))}

    quiet_qty = spec_to_targets(_vol_target_spec(), quiet)["AAA"][29]
    mid_qty = spec_to_targets(_vol_target_spec(), mid)["AAA"][29]
    wild_qty = spec_to_targets(_vol_target_spec(), wild)["AAA"][29]

    assert quiet_qty == 1_000       # 已实现波动低于目标 → 顶到 max_scale
    assert mid_qty == 500           # 已实现波动 ≈ 目标波动 → 半仓
    assert wild_qty == 200          # 高波动 → 缩到 min_scale
    assert quiet_qty > mid_qty > wild_qty


def test_vol_target_clamps_scale_to_max():
    quiet = {"AAA": _vol_bars(_oscillating_closes(0.002))}

    qty = spec_to_targets(_vol_target_spec(target_vol=0.10), quiet)["AAA"][29]

    assert qty == 1_000             # 想放大到目标波动 → 被 max_scale=1.0 截住


def test_vol_target_clamps_scale_to_min():
    wild = {"AAA": _vol_bars(_oscillating_closes(0.06))}

    qty = spec_to_targets(
        _vol_target_spec(target_vol=0.0001, min_scale=0.4), wild)["AAA"][29]

    assert qty == 400               # 极端缩量需求 → 被 min_scale=0.4 截住


def test_vol_target_has_no_lookahead():
    closes = _oscillating_closes(0.05, n=40)
    spec = StrategySpec(name="vt", style="trend", entries=(_entry_at(29, 35),),
                        sizing=SizingSpec(mode="vol_target"), cash=100_000.0)

    before = spec_to_targets(spec, {"AAA": _vol_bars(closes)})["AAA"][29]

    mutated = list(closes)
    for i in range(30, len(mutated)):
        mutated[i] *= 3.0
    after = spec_to_targets(spec, {"AAA": _vol_bars(mutated)})["AAA"][29]

    assert before == after


def test_vol_target_falls_back_without_enough_history():
    closes = [100.0, 100.0, 100.0, 100.0]
    spec = StrategySpec(name="vt", style="trend", entries=(_entry_at(1, 3),),
                        sizing=SizingSpec(mode="vol_target", vol_lookback=20,
                                          target_vol=0.001),
                        cash=100_000.0)

    qty = spec_to_targets(spec, {"AAA": _vol_bars(closes)})["AAA"][1]

    assert qty == 1_000             # 历史不足 → 中性 scale=1.0，不缩量


def test_vol_target_params_are_validated():
    with pytest.raises(ConfigurationError):
        SizingSpec(mode="vol_target", target_vol=0.0)
    with pytest.raises(ConfigurationError):
        SizingSpec(mode="vol_target", vol_lookback=1)
    with pytest.raises(ConfigurationError):
        SizingSpec(mode="vol_target", min_scale=0.8, max_scale=0.5)


# ── 阶段 4：因子级盈亏归因 ────────────────────────────────────────────────

def test_factor_pnl_attribution_splits_by_entry_factor():
    from quant.portfolio.factor_attribution import factor_pnl_attribution

    trades = [
        {"security_id": "AAA", "date": "d1", "side": "buy", "qty": 20_000,
         "price": 10.0, "fee": 0.0,
         "entry_factors": {"A": 5_000, "B": 15_000}},
        {"security_id": "AAA", "date": "d2", "side": "sell", "qty": 20_000,
         "price": 11.0, "fee": 0.0, "exit_factors": {"xA": 20_000}},
    ]

    report = factor_pnl_attribution(trades)

    assert report["by_entry_factor"]["A"]["pnl"] == 5_000.0
    assert report["by_entry_factor"]["B"]["pnl"] == 15_000.0
    assert report["by_entry_factor"]["A"]["qty"] == 5_000.0
    assert report["by_exit_factor"]["xA"]["qty"] == 20_000.0
    assert report["total_pnl"] == 20_000.0
    assert report["unmatched_qty"] == 0.0


def test_factor_pnl_attribution_falls_back_to_single_name():
    from quant.portfolio.factor_attribution import factor_pnl_attribution

    trades = [
        {"security_id": "AAA", "date": "d1", "side": "buy", "qty": 100,
         "price": 10.0, "fee": 0.0, "entry_factor": "solo"},
        {"security_id": "AAA", "date": "d2", "side": "sell", "qty": 100,
         "price": 9.0, "fee": 0.0, "exit_factor": "stop"},
    ]

    report = factor_pnl_attribution(trades)

    assert report["by_entry_factor"]["solo"]["pnl"] == -100.0
    assert report["by_exit_factor"]["stop"]["pnl"] == -100.0


def test_factor_pnl_attribution_end_to_end_from_engine():
    """引擎产出的真实成交可直接做因子级归因，且盈亏自洽。"""
    from quant.portfolio.factor_attribution import factor_pnl_attribution

    a = EntrySpec(name="A", signals=_pulse(0), weight=1.0,
                  private_exits=(ExitSpec(name="xA", signals=_pulse(3, -1)),))
    b = EntrySpec(name="B", signals=_pulse(0), weight=3.0,
                  private_exits=(ExitSpec(name="xB", signals=_pulse(3, -1)),))
    spec = StrategySpec(name="s", style="trend", entries=(a, b),
                        cash=200_000.0)
    bars = _flat_bars(6)

    result = _run_spec(spec, bars)
    report = factor_pnl_attribution(result.trades)

    assert set(report["by_entry_factor"]) == {"A", "B"}
    assert report["by_entry_factor"]["A"]["qty"] == 5_000.0
    assert report["by_entry_factor"]["B"]["qty"] == 15_000.0
    # 平价买卖 → 总盈亏为 0（不含费用）
    assert report["total_pnl"] == 0.0
    assert report["unmatched_qty"] == 0.0
