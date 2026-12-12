"""契约：只接受通过验证的策略注册表（阶段 5 的关卡化）。"""
from __future__ import annotations

import numpy as np
import pytest

from quant.backtest.strategies.adapters import make_entry, make_exit
from quant.backtest.strategies.spec import SizingSpec, StrategySpec
from quant.backtest.strategies.validated_registry import (
    StrategyDescriptor,
    ValidatedStrategyRegistry,
    key_of,
)
from quant.backtest.strategy_validation import validate_strategy
from quant.exceptions import ConfigurationError


class _StubReport:
    """只用于注册表逻辑的轻量报告桩。"""

    def __init__(self, passed: bool):
        self.passed = passed

    def to_dict(self) -> dict:
        return {"passed": self.passed, "checks": []}


def _spec(name: str = "dual-demo") -> StrategySpec:
    return StrategySpec(
        name=name, style="trend",
        entries=(make_entry("dual_ma", {"short": 5, "long": 20}),),
        exits=(make_exit("stop_loss"),),
        cash=500_000.0,
    )


def test_key_of_resolves_registered_signals():
    assert key_of(make_entry("dual_ma").signals) == "dual_ma"
    assert key_of(make_exit("stop_loss").signals) == "stop_loss"


def test_key_of_rejects_unregistered_signals():
    with pytest.raises(ConfigurationError):
        key_of(lambda bars, params: [0] * len(bars))


def test_descriptor_roundtrip_preserves_structure():
    spec = _spec()

    descriptor = StrategyDescriptor.from_spec(spec)
    rebuilt = descriptor.to_spec()

    assert rebuilt.name == spec.name
    assert rebuilt.style == spec.style
    assert rebuilt.cash == spec.cash
    assert [e.name for e in rebuilt.entries] == [e.name for e in spec.entries]
    assert [x.name for x in rebuilt.exits] == [x.name for x in spec.exits]
    assert rebuilt.entries[0].params == {"short": 5, "long": 20}
    # 描述符本身必须可 JSON 化
    import json
    json.dumps(descriptor.to_dict())


def test_descriptor_preserves_sizing_at_both_levels():
    """策略级与买入因子级的仓位策略都要能被描述符存档并原样重建。"""
    entry = make_entry("dual_ma", {"short": 5, "long": 20},
                       sizing=SizingSpec(mode="equity_fraction", fraction=0.5))
    spec = StrategySpec(
        name="sized", style="trend", entries=(entry,),
        exits=(make_exit("stop_loss"),),
        sizing=SizingSpec(mode="vol_target", target_vol=0.015,
                          vol_lookback=30, min_scale=0.3),
        cash=500_000.0,
    )

    rebuilt = StrategyDescriptor.from_spec(spec).to_spec()

    assert rebuilt.sizing == spec.sizing
    assert rebuilt.entries[0].sizing == spec.entries[0].sizing
    assert rebuilt.entries[0].sizing.mode == "equity_fraction"
    assert rebuilt.sizing.mode == "vol_target"


def test_registry_build_keeps_per_entry_sizing(tmp_path):
    """买入因子级定量必须能穿过「注册 → 落盘 → 重建」，不能悄悄丢。"""
    entry = make_entry("dual_ma", {"short": 5, "long": 20},
                       sizing=SizingSpec(mode="vol_target", vol_lookback=10))
    spec = StrategySpec(name="sized", style="trend", entries=(entry,),
                        exits=(make_exit("stop_loss"),), cash=100_000.0)
    registry = ValidatedStrategyRegistry()
    registry.register(StrategyDescriptor.from_spec(spec), _StubReport(passed=True))
    path = registry.dump(tmp_path / "validated.json")

    rebuilt = ValidatedStrategyRegistry.load(path).build("sized")

    sizing = rebuilt.entries[0].sizing
    assert sizing is not None
    assert sizing.mode == "vol_target" and sizing.vol_lookback == 10


def test_register_rejects_failed_validation():
    registry = ValidatedStrategyRegistry()

    with pytest.raises(ConfigurationError) as excinfo:
        registry.register(StrategyDescriptor.from_spec(_spec()),
                          _StubReport(passed=False))

    assert "拒绝入库" in str(excinfo.value)
    assert registry.names() == []


def test_register_accepts_passed_validation_and_builds_spec():
    registry = ValidatedStrategyRegistry()
    registry.register(StrategyDescriptor.from_spec(_spec()),
                      _StubReport(passed=True))

    assert registry.names() == ["dual-demo"]
    built = registry.build("dual-demo")
    assert built.name == "dual-demo"
    assert built.entries[0].params == {"short": 5, "long": 20}
    assert registry.report_of("dual-demo")["passed"] is True


def test_registry_dump_load_roundtrip(tmp_path):
    registry = ValidatedStrategyRegistry()
    registry.register(StrategyDescriptor.from_spec(_spec()),
                      _StubReport(passed=True))

    path = registry.dump(tmp_path / "validated.json")
    reloaded = ValidatedStrategyRegistry.load(path)

    assert reloaded.names() == registry.names()
    assert reloaded.build("dual-demo").entries[0].params == {"short": 5, "long": 20}
    assert reloaded.report_of("dual-demo") == registry.report_of("dual-demo")


def test_unknown_strategy_is_rejected():
    registry = ValidatedStrategyRegistry()

    with pytest.raises(ConfigurationError):
        registry.build("nope")
    with pytest.raises(ConfigurationError):
        registry.report_of("nope")


def test_from_validations_is_all_or_nothing():
    good, bad = _spec("good"), _spec("bad")

    with pytest.raises(ConfigurationError):
        ValidatedStrategyRegistry.from_validations([
            (good, _StubReport(passed=True)),
            (bad, _StubReport(passed=False)),
        ])


def test_registry_accepts_a_real_validation_report():
    """端到端：真实跑一次验证，通过后入库并可重建。"""
    rng = np.random.default_rng(3)   # 与 validation 契约同源，序列强度足够过门禁
    price = 100.0
    bars = []
    for i in range(600):
        price *= (1 + 0.001 + rng.normal(0, 0.005))
        bars.append({"date": f"2026-{i:05d}", "open": price, "high": price * 1.01,
                     "low": price * 0.99, "close": price, "available": True,
                     "volume": 1_000_000})

    def _always_long(bars_, params):
        out = [0] * len(bars_)
        out[0] = 1
        return out

    report = validate_strategy(bars, signals=_always_long,
                               param_grid=({"n": 5}, {"n": 20}),
                               train_bars=250, test_bars=60)
    assert report.passed

    registry = ValidatedStrategyRegistry()
    spec = StrategySpec(
        name="validated-trend", style="trend",
        entries=(make_entry("dual_ma", {"short": 5, "long": 20}),),
        exits=(make_exit("stop_loss"),), cash=1_000_000.0)

    registry.register(StrategyDescriptor.from_spec(spec), report)

    assert registry.names() == ["validated-trend"]
    assert registry.build("validated-trend").entries[0].params == {
        "short": 5, "long": 20}
    assert registry.report_of("validated-trend")["passed"] is True
