"""ML selection strategy integration with the production portfolio engine."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import pytest

from quant.context import BacktestContext
from quant.exceptions import ConfigurationError
from quant.lineage import RunLineage
from quant.ml import create_ml_strategy, run_ml_backtest
from quant.policies import CostPolicy, ExecutionPolicy
from quant.portfolio.risk import PositionCap

if TYPE_CHECKING:
    from quant.portfolio.engine import PortfolioResult

DATES = ["2024-01-02", "2024-01-03", "2024-01-04"]


class _FixedTargetStrategy:
    """Keep engine integration tests independent of model fitting."""

    def __init__(self, targets: dict[str, list[int]]):
        self.targets = targets

    def build_strategy_config(
        self,
        universe: list[str],
        panel: dict[str, pd.DataFrame],
        prices: pd.DataFrame,
        *,
        as_of: str | None = None,
        **extra: object,
    ) -> dict[str, object]:
        del universe, panel, prices, as_of
        return {
            "targets": self.targets,
            "cash": 100_000.0,
            "max_position_pct": 1.0,
            **extra,
        }


def _bars(dates: list[str] | None = None) -> dict[str, list[dict[str, object]]]:
    return {
        "AAA": [
            {"date": date, "open": 10.0, "close": 10.0, "volume": 1_000}
            for date in (dates or DATES)
        ]
    }


def _context(bars: dict[str, list[dict[str, object]]]) -> BacktestContext:
    return BacktestContext(
        run_id="ml-integration",
        strategy_id="ml-selection",
        strategy_version="1",
        snapshot_id="snapshot-1",
        universe_id="universe-1",
        universe_version="1",
        calendar_id="CN_A",
        timezone="Asia/Shanghai",
        start_date=DATES[0],
        end_date=DATES[-1],
        execution_policy=ExecutionPolicy(timing="next_open", max_wait_bars=1),
        cost_policy=CostPolicy(
            fee_rate=0.0,
            slippage_rate=0.0,
            max_order_value_pct=1.0,
        ),
        random_seed=0,
        simulation_time="2024-01-02T15:00:00",
        data={"bars": bars},
        lineage=RunLineage(
            run_id="ml-integration",
            created_at="2024-01-02T00:00:00",
        ),
    )


def _prices(dates: list[str] | None = None) -> pd.DataFrame:
    index = pd.DatetimeIndex(dates or DATES)
    return pd.DataFrame({"AAA": [10.0] * len(index)}, index=index)


def _run(
    *,
    targets: dict[str, list[int]],
    bars: dict[str, list[dict[str, object]]] | None = None,
    prices: pd.DataFrame | None = None,
    panel: dict[str, pd.DataFrame] | None = None,
    risk_chain: object = None,
) -> PortfolioResult:
    price_frame = _prices() if prices is None else prices
    if panel is None:
        panel = {"close": price_frame}
    return run_ml_backtest(
        context=_context(bars or _bars()),
        strategy=_FixedTargetStrategy(targets),
        universe=["AAA"],
        panel=panel,
        prices=price_frame,
        risk_chain=risk_chain,
    )


def test_ml_backtest_fills_target_on_next_open() -> None:
    result = _run(targets={"AAA": [100, 100, 100]})

    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade["signal_time"] == "2024-01-02T15:00:00"
    assert trade["date"] == "2024-01-03"
    assert trade["price"] == 10.0
    assert trade["qty"] == 100


def test_ml_backtest_records_risk_rejection() -> None:
    result = _run(
        targets={"AAA": [100, 100, 100]},
        risk_chain=[PositionCap(50)],
    )

    assert result.trades == ()
    assert result.metrics["rejected"] == [
        {
            "security_id": "AAA",
            "plugin": "position_cap",
            "reason": "position_cap",
            "date": "2024-01-03",
        }
    ]


def test_ml_backtest_rejects_target_length_mismatch() -> None:
    with pytest.raises(ConfigurationError, match="长度"):
        _run(targets={"AAA": [100, 100]})


def test_ml_backtest_rejects_price_calendar_mismatch() -> None:
    prices = _prices(["2024-01-03", "2024-01-04", "2024-01-05"])

    with pytest.raises(ConfigurationError, match="日期序列"):
        _run(targets={"AAA": [100, 100, 100]}, prices=prices)


def test_ml_backtest_preserves_strategy_sizing_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strategy = create_ml_strategy(factor_ids=[], cash=100_000.0)

    def generate_targets(*args: object, **kwargs: object) -> dict[str, list[int]]:
        del args, kwargs
        return {"AAA": [3_000, 3_000, 3_000]}

    monkeypatch.setattr(strategy, "generate_targets", generate_targets)
    prices = _prices()

    result = run_ml_backtest(
        strategy,
        context=_context(_bars()),
        universe=["AAA"],
        panel={"close": prices},
        prices=prices,
    )

    assert len(result.trades) == 1
    assert result.trades[0]["qty"] == 3_000
    assert result.cancelled == ()


def test_ml_backtest_enforces_explicit_position_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strategy = create_ml_strategy(factor_ids=[], cash=100_000.0)

    def generate_targets(*args: object, **kwargs: object) -> dict[str, list[int]]:
        del args, kwargs
        return {"AAA": [3_000, 3_000, 3_000]}

    monkeypatch.setattr(strategy, "generate_targets", generate_targets)
    prices = _prices()

    result = run_ml_backtest(
        strategy,
        context=_context(_bars()),
        universe=["AAA"],
        panel={"close": prices},
        prices=prices,
        max_position_pct=0.2,
    )

    assert result.trades == ()
    assert [item["reason"] for item in result.cancelled] == ["max_position_pct"]


def test_ml_backtest_rejects_panel_calendar_mismatch() -> None:
    prices = _prices(["2024-01-02", "2024-01-03", "2024-01-04"])
    # Panel close has different dates (shifted by 1 day)
    panel_close = pd.DataFrame(
        {"AAA": [10.0, 10.1, 10.2]},
        index=pd.DatetimeIndex(["2024-01-03", "2024-01-04", "2024-01-05"]),
    )

    with pytest.raises(ConfigurationError, match="panel.*日期序列"):
        _run(
            targets={"AAA": [100, 100, 100]},
            prices=prices,
            panel={"close": panel_close},
        )


def test_ml_backtest_allows_panel_rows_after_as_of() -> None:
    prices = _prices([*DATES, "2024-01-05"])

    result = run_ml_backtest(
        _FixedTargetStrategy({"AAA": [100, 100, 100]}),
        context=_context(_bars()),
        universe=["AAA"],
        panel={"close": prices},
        prices=prices,
        as_of="2024-01-04",
    )

    assert len(result.trades) == 1
    assert result.trades[0]["date"] == "2024-01-03"
