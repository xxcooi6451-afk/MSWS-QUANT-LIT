"""Contracts for parameter grid search optimization."""

from __future__ import annotations

import pytest

from quant.services.param_optimizer import (
    OptimizationReport,
    OptimizationResult,
    generate_combinations,
    report_to_dict,
    run_grid_search,
    validate_grid,
)


class TestGenerateCombinations:
    def test_single_param(self):
        grid = {"short": [3, 5, 8]}
        combos = generate_combinations(grid)
        assert len(combos) == 3
        assert {"short": 3} in combos
        assert {"short": 8} in combos

    def test_two_params(self):
        grid = {"short": [3, 5], "long": [10, 20]}
        combos = generate_combinations(grid)
        assert len(combos) == 4
        assert {"short": 3, "long": 10} in combos
        assert {"short": 5, "long": 20} in combos

    def test_three_params(self):
        grid = {"a": [1, 2], "b": [3, 4], "c": [5, 6]}
        combos = generate_combinations(grid)
        assert len(combos) == 8

    def test_empty(self):
        assert generate_combinations({}) == []

    def test_single_value(self):
        grid = {"param": [42]}
        combos = generate_combinations(grid)
        assert len(combos) == 1
        assert combos[0] == {"param": 42}


class TestValidateGrid:
    def test_valid_grid(self):
        grid = {"short": [3, 5], "long": [10, 20]}
        assert validate_grid(grid) == []

    def test_empty_grid(self):
        assert validate_grid({}) != []

    def test_empty_param_values(self):
        grid = {"param": []}
        assert validate_grid(grid) != []

    def test_too_many_combinations(self):
        grid = {f"p{i}": list(range(10)) for i in range(3)}  # 1000 combinations
        errors = validate_grid(grid, max_combinations=100)
        assert any("combinations" in e.lower() for e in errors)

    def test_too_many_values_per_param(self):
        grid = {"param": list(range(25))}
        errors = validate_grid(grid)
        assert any("too many" in e.lower() for e in errors)


class TestRunGridSearch:
    def _mock_backtest(self, params):
        """Mock backtest that returns metrics based on params."""
        score = params.get("short", 0) * params.get("long", 1)
        return {
            "total_return": score / 1000.0,
            "sharpe": score / 100.0,
            "max_drawdown": -score / 2000.0,
            "win_rate": min(0.9, score / 500.0),
        }

    def test_sorts_by_sharpe(self):
        grid = {"short": [3, 5, 8], "long": [10, 20]}
        report = run_grid_search(
            "dual_ma", grid, self._mock_backtest, sort_by="sharpe"
        )

        assert isinstance(report, OptimizationReport)
        assert report.total_combinations == 6
        assert len(report.results) == 6
        assert report.results[0].rank == 1
        assert report.results[0].sharpe >= report.results[-1].sharpe

    def test_sorts_by_total_return(self):
        grid = {"short": [3, 5]}
        report = run_grid_search(
            "test", grid, self._mock_backtest, sort_by="total_return"
        )
        assert report.results[0].total_return >= report.results[-1].total_return

    def test_best_params(self):
        grid = {"short": [3, 5, 8], "long": [10, 20]}
        report = run_grid_search("dual_ma", grid, self._mock_backtest)

        # Best should have the highest sharpe
        best = report.results[0]
        assert report.best_params == best.params
        assert best.sharpe == max(r.sharpe for r in report.results)

    def test_empty_grid(self):
        report = run_grid_search("test", {}, self._mock_backtest)
        assert report.total_combinations == 0
        assert report.results == []
        assert report.best_params is None

    def test_backtest_failure_ignored(self):
        def failing_backtest(params):
            if params.get("short") == 3:
                raise ValueError("intentional failure")
            return {"sharpe": 1.0, "total_return": 0.1, "max_drawdown": -0.05, "win_rate": 0.6}

        grid = {"short": [3, 5]}
        report = run_grid_search("test", grid, failing_backtest)
        # Only one result (the failing one is skipped)
        assert len(report.results) == 1


class TestReportToDict:
    def test_serializable(self):
        report = OptimizationReport(
            strategy_type="test",
            sort_by="sharpe",
            total_combinations=1,
            results=[
                OptimizationResult(
                    params={"short": 5},
                    total_return=0.1,
                    sharpe=1.5,
                    max_drawdown=-0.05,
                    win_rate=0.6,
                    rank=1,
                )
            ],
            best_params={"short": 5},
        )

        d = report_to_dict(report)
        assert d["strategy_type"] == "test"
        assert d["best_params"] == {"short": 5}
        assert d["results"][0]["rank"] == 1
        assert d["results"][0]["sharpe"] == 1.5


class TestDataclasses:
    def test_optimization_result_frozen(self):
        result = OptimizationResult(
            params={}, total_return=0, sharpe=0,
            max_drawdown=0, win_rate=0,
        )
        with pytest.raises(AttributeError):
            result.sharpe = 100

    def test_optimization_report_frozen(self):
        report = OptimizationReport(
            strategy_type="t", sort_by="sharpe",
            total_combinations=0, results=[], best_params=None,
        )
        with pytest.raises(AttributeError):
            report.strategy_type = "other"
