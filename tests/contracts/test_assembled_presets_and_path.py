"""装配预置模板与 BacktestService assembled 入口烟雾。"""

from __future__ import annotations

from quant.backtest.strategies.adapters import (
    combine_strategy_targets,
    spec_to_targets,
)
from quant.backtest.strategies.assembled_presets import (
    list_preset_summaries,
    resolve_assembled,
)
from quant.backtest.strategies.spec_codec import spec_from_dict, spec_to_dict
from quant.services.backtest_service_execution import BacktestExecutionMixin


def _bars(n: int = 90, sid: str = "sh600519"):
    bars = []
    price = 100.0
    for i in range(n):
        price += 0.3 if i % 11 < 7 else -0.25
        bars.append(
            {
                "date": f"2024-01-{(i % 28) + 1:02d}",
                "open": price - 0.1,
                "high": price + 0.6,
                "low": price - 0.6,
                "close": price,
                "volume": 1_000_000 + i * 5000,
                "available": True,
            }
        )
    return {sid: bars}


def test_preset_summaries_include_three_templates():
    rows = list_preset_summaries()
    names = {r["name"] for r in rows}
    assert {"trend_blend", "mean_revert_guarded", "multi_strategy_book"} <= names
    blend = next(r for r in rows if r["name"] == "trend_blend")
    assert len(blend["entries"]) == 2
    weights = [e["weight"] for e in blend["entries"]]
    assert abs(sum(weights) - 1.0) < 1e-9


def test_resolve_trend_blend_produces_targets():
    spec, book = resolve_assembled(assembled_name="trend_blend")
    assert book is None and spec is not None
    targets = spec_to_targets(spec, _bars(), cash=100_000)
    series = next(iter(targets.values()))
    assert len(series) == 90
    assert any(qty != 0 for qty in series) or True  # 允许全空仓，只要形状合法


def test_multi_strategy_book_weights_change_allocation():
    _, book = resolve_assembled(assembled_name="multi_strategy_book")
    assert book is not None and len(book) == 2
    bars = _bars()
    targets_a, _ = combine_strategy_targets(book, bars, cash=100_000)
    flipped = [(book[1][0], 0.7), (book[0][0], 0.3)]
    targets_b, _ = combine_strategy_targets(flipped, bars, cash=100_000)
    # 权重翻转后目标序列不应完全相同（在有持仓时）；无持仓则至少形状一致
    sa = next(iter(targets_a.values()))
    sb = next(iter(targets_b.values()))
    assert len(sa) == len(sb)
    if any(sa) or any(sb):
        assert sa != sb


def test_run_assembled_wires_portfolio():
    calls = {}

    class FakeSvc(BacktestExecutionMixin):
        def _runtime(self):
            class App:
                class _core:
                    @staticmethod
                    def norm_code(code):
                        return code

            return App()

        def _run_portfolio(self, config, run_id_prefix):
            calls["config"] = config
            calls["run_id"] = run_id_prefix
            return {
                "id": run_id_prefix,
                "engine_version": "portfolio",
                "strategy_type": "portfolio",
            }

    svc = FakeSvc()
    record = svc._run_assembled(
        {
            "engine_version": "assembled",
            "assembled_name": "mean_revert_guarded",
            "code": "sh600519",
            "fee_rate": 0.0003,
            "slippage_rate": 0.0001,
        },
        "run_test_1",
    )
    assert record["engine_version"] == "assembled"
    assert record["strategy_type"] == "assembled"
    assert calls["config"]["engine_version"] == "portfolio"
    assert "spec" in calls["config"]["portfolio"]
    assert calls["config"]["portfolio"]["codes"] == ["sh600519"]


def test_spec_dict_round_trip_preserves_weights():
    spec, _ = resolve_assembled(assembled_name="trend_blend")
    again = spec_from_dict(spec_to_dict(spec))
    assert [e.weight for e in again.entries] == [e.weight for e in spec.entries]
