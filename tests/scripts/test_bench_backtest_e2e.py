"""Small-scale correctness checks for the M4 backtest benchmark."""
from __future__ import annotations

import json

import pytest

from scripts.bench_backtest_e2e import (
    main,
    make_market,
    make_targets,
    run_benchmark,
)


def test_market_is_deterministic_and_aligned():
    bars, close, codes = make_market(2, 20)
    assert bars == make_market(2, 20)[0]
    assert close.shape == (20, 2)
    assert codes == ["S0000", "S0001"]
    assert all(len(rows) == 20 for rows in bars.values())
    assert bars["S0000"][0]["date"] == "2021-01-04"
    assert bars["S0000"][4]["date"] == "2021-01-08"


def test_targets_are_causal_and_use_board_lots():
    _, close, codes = make_market(3, 30)
    targets = make_targets(close, codes, cash=300_000, lookback=5, rebalance=5)
    matrix = [targets[code] for code in codes]
    assert all(all(value == 0 for value in rows[:5]) for rows in matrix)
    assert all(value % 100 == 0 for rows in matrix for value in rows[5:])

    changed_future = close.copy()
    changed_future[20:] *= 5.0
    changed = make_targets(
        changed_future, codes, cash=300_000, lookback=5, rebalance=5)
    assert all(rows[:20] == changed[code][:20] for code, rows in targets.items())


def test_benchmark_executes_complete_portfolio_path():
    report = run_benchmark(assets=4, days=45, lookback=5, rebalance=5)
    assert report["bars"] == 180
    assert report["days"] == 45
    assert report["trades"] > 0
    assert report["final_value"] > 0
    assert report["peak_rss_mb"] > 0
    assert report["within_10_minutes"] is True
    assert report["core_seconds"] == pytest.approx(
        report["target_seconds"] + report["engine_seconds"]
        + report["metrics_seconds"], abs=0.0002)
    assert report["total_seconds"] == pytest.approx(
        report["setup_seconds_excluded"] + report["core_seconds"], abs=0.0002)


def test_cli_emits_machine_readable_report(capsys):
    assert main(["--assets", "2", "--days", "30",
                 "--lookback", "3", "--rebalance", "5"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["assets"] == 2
    assert report["days"] == 30
    assert report["lookback"] == 3


@pytest.mark.parametrize("assets,days", [(0, 20), (1, 1)])
def test_invalid_scale_is_rejected(assets, days):
    with pytest.raises(ValueError):
        run_benchmark(assets=assets, days=days)


@pytest.mark.parametrize("lookback,rebalance", [(0, 5), (30, 5), (5, 0)])
def test_invalid_target_schedule_is_rejected(lookback, rebalance):
    _, close, codes = make_market(2, 30)
    with pytest.raises(ValueError):
        make_targets(close, codes, 100_000, lookback, rebalance)
