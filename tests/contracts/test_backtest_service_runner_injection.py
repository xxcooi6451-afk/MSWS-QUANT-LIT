"""Runner extraction and injection contracts for BacktestService."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVICE = ROOT / "quant" / "services" / "backtest_service.py"
RUNNER_FILES = {
    "v2": ROOT / "quant" / "services" / "backtest_service_v2_runner.py",
    "portfolio": ROOT / "quant" / "services" / "backtest_service_portfolio_runner.py",
    "attribution": ROOT / "quant" / "services" / "backtest_service_attribution_runner.py",
    "agent": ROOT / "quant" / "services" / "backtest_service_agent_runner.py",
}


def test_backtest_service_facade_is_thin_and_runner_modules_exist():
    source = SERVICE.read_text(encoding="utf-8")
    assert len(source.splitlines()) < 100, (
        "BacktestService compatibility facade must stay below 100 lines"
    )
    for name, path in RUNNER_FILES.items():
        assert path.is_file(), f"missing BacktestService runner module: {name}"
        assert len(path.read_text(encoding="utf-8").splitlines()) <= 200


def test_backtest_service_uses_injected_v2_and_portfolio_runners():
    from quant.services.backtest_service import BacktestService

    v2_calls: list[tuple] = []
    portfolio_calls: list[tuple] = []

    def run_v2(service, bars, strategy_type, params, cash0, fee, slip,
               config, run_id_prefix):
        v2_calls.append((service, strategy_type, run_id_prefix))
        return {"runner": "v2"}

    def run_portfolio(service, config, run_id_prefix):
        portfolio_calls.append((service, config, run_id_prefix))
        return {"runner": "portfolio"}

    service = BacktestService(runners={
        "v2": type("V2Spy", (), {"run": staticmethod(run_v2)})(),
        "portfolio": type("PortfolioSpy", (), {"run": staticmethod(run_portfolio)})(),
    })
    bars = [{"date": "2024-01-01", "close": 1.0}]

    assert service._run_v2(
        bars, "ma_cross", {}, 1000.0, 0.0, 0.0, {"injected": True}, "run-v2"
    ) == {"runner": "v2"}
    assert service._run_portfolio({"injected": True}, "run-portfolio") == {
        "runner": "portfolio"
    }
    assert v2_calls[0][1:] == ("ma_cross", "run-v2")
    assert portfolio_calls[0][1:] == ({"injected": True}, "run-portfolio")


def test_backtest_service_uses_injected_attribution_runner():
    from quant.services.backtest_service import BacktestService

    compute_calls: list[tuple] = []
    run_calls: list[tuple] = []

    service = BacktestService(runners={"attribution": type(
        "AttributionSpy",
        (),
        {
            "compute": staticmethod(
                lambda service, run_id, **kwargs: compute_calls.append(
                    (run_id, kwargs)
                ) or {"runner": "compute"}
            ),
            "run_with": staticmethod(
                lambda service, config, **kwargs: run_calls.append(
                    (config, kwargs)
                ) or {"runner": "run_with"}
            ),
        },
    )()})

    assert service.compute_attribution("run-1", sector_map={"X": 1.0}) == {
        "runner": "compute"
    }
    assert service.run_with_attribution(
        {"code": "600519"}, factor_returns={"market": {}}
    ) == {"runner": "run_with"}
    assert compute_calls == [
        ("run-1", {
            "sector_map": {"X": 1.0}, "benchmark_code": "sh000001",
            "runs_dir": None,
        })
    ]
    assert run_calls == [
        ({"code": "600519"}, {
            "factor_returns": {"market": {}}, "attribution_dir": None,
            "attach_to_run": True})
    ]


def test_agent_runner_delegates_to_the_injected_agent():
    from quant.services.backtest_service_agent_runner import AgentRunner

    calls: list[tuple[str, str]] = []

    class Agent:
        def run(self, tool_name: str, raw: str) -> str:
            calls.append((tool_name, raw))
            return "agent-result"

    runner = AgentRunner(Agent())
    assert runner.run("quote", "600519 现价") == "agent-result"
    assert calls == [("quote", "600519 现价")]
