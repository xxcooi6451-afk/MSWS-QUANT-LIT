"""Small-scale contracts for the reproducible M4 backtest benchmark."""
import json

import numpy as np
import pytest

from scripts.bench_backtest_e2e import main, make_market, make_targets, run_benchmark


def test_market_and_targets_are_aligned_and_causal():
    bars, close, codes = make_market(assets=6, days=30, seed=7)
    targets = make_targets(close, codes, cash=600_000, lookback=5, rebalance=5)

    assert set(bars) == set(targets) == set(codes)
    assert all(len(bars[code]) == len(targets[code]) == 30 for code in codes)
    assert all(qty == 0 for code in codes for qty in targets[code][:5])
    assert all(qty % 100 == 0 for code in codes for qty in targets[code][5:])
    assert any(qty > 0 for code in codes for qty in targets[code][5:])


def test_small_benchmark_runs_the_complete_core_path():
    result = run_benchmark(assets=8, days=45, lookback=5, rebalance=5)

    assert result["bars"] == 8 * 45
    assert result["trades"] > 0
    assert result["core_seconds"] == pytest.approx(
        result["target_seconds"] + result["engine_seconds"] + result["metrics_seconds"],
        abs=0.0002,
    )
    assert result["total_seconds"] == pytest.approx(
        result["setup_seconds_excluded"] + result["core_seconds"], abs=0.0002
    )
    assert result["within_10_minutes"] is True
    assert result["peak_rss_mb"] > 0
    assert np.isfinite(result["final_value"])


def test_cli_writes_the_same_json_result(tmp_path, capsys):
    output = tmp_path / "benchmark.json"

    assert main([
        "--assets", "4", "--days", "30", "--lookback", "5",
        "--rebalance", "5", "--json", str(output),
    ]) == 0

    written = json.loads(output.read_text(encoding="utf-8"))
    printed = json.loads(capsys.readouterr().out)
    assert written == printed
    assert written["assets"] == 4
    assert written["days"] == 30
