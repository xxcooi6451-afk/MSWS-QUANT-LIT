"""S3: 回测结果 diff 契约测试。"""
import pytest

from quant.backtest.run_diff import diff_runs


def _run(rid="a", sharpe=1.0, ret=0.10, nav=None, trades=None):
    return {
        "id": rid,
        "strategy_type": "ma_cross",
        "params": {"short": 5, "long": 20},
        "metrics": {"sharpe": sharpe, "total_return": ret,
                    "max_drawdown": -0.05, "win_rate": 0.5},
        "nav": nav if nav is not None else [1.0, 1.05, 1.10],
        "trades": trades if trades is not None else [
            {"date": "2026-01-05", "side": "buy", "qty": 100,
             "price": 10.0}],
        "created": "2026-09-01T00:00:00",
    }


def test_identical_runs_have_empty_diff():
    rep = diff_runs(_run("a"), _run("b"))
    assert rep.run_a == "a" and rep.run_b == "b"
    assert rep.identical is True
    assert rep.metric_diffs == ()
    assert rep.nav_diff["max_abs_deviation"] == 0.0
    assert rep.trade_diff["only_in_a"] == []
    assert rep.trade_diff["only_in_b"] == []


def test_metric_diff_reports_delta():
    rep = diff_runs(_run("a", sharpe=1.0, ret=0.10),
                    _run("b", sharpe=1.6, ret=0.50))
    assert rep.identical is False
    by_name = {d["metric"]: d for d in rep.metric_diffs}
    assert by_name["sharpe"]["a"] == 1.0
    assert by_name["sharpe"]["b"] == 1.6
    assert by_name["sharpe"]["delta"] == pytest.approx(0.6)
    assert "win_rate" not in by_name


def test_tol_suppresses_noise():
    rep = diff_runs(_run("a", sharpe=1.0), _run("b", sharpe=1.0 + 1e-9))
    assert rep.identical is True
    rep2 = diff_runs(_run("a", sharpe=1.0), _run("b", sharpe=1.0 + 1e-4),
                     tol=1e-3)
    assert rep2.identical is True


def test_nav_diff_summarizes_curve():
    rep = diff_runs(_run("a", nav=[1.0, 1.0, 1.0]),
                    _run("b", nav=[1.0, 1.1, 0.9]))
    assert rep.nav_diff["points"] == 3
    assert rep.nav_diff["max_abs_deviation"] == pytest.approx(0.1)
    assert rep.identical is False


def test_trade_diff_by_date_side_qty():
    a = _run("a", trades=[{"date": "D1", "side": "buy", "qty": 100},
                          {"date": "D2", "side": "sell", "qty": 100}])
    b = _run("b", trades=[{"date": "D1", "side": "buy", "qty": 100},
                          {"date": "D3", "side": "buy", "qty": 50}])
    rep = diff_runs(a, b)
    assert rep.trade_diff["only_in_a"] == ["D2:sell:100"]
    assert rep.trade_diff["only_in_b"] == ["D3:buy:50"]


def test_mismatched_nav_lengths():
    rep = diff_runs(_run("a", nav=[1.0, 1.1]), _run("b", nav=[1.0]))
    assert rep.nav_diff["points"] == 1
    assert rep.nav_diff["length_mismatch"] is True
