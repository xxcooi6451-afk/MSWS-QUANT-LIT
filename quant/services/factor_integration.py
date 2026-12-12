"""Factor → Backtest → Paper Trading Integration Service.

Connects factor mining results directly to backtest and paper trading workflows.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from quant.common.errors import QuantError
from quant.data.factor_store import load_factor_panel, load_price_panel
from quant.data.providers.tencent import default_daily_klines
from quant.services.backtest_service import get_backtest_service
from quant.services.factor_mining import (
    get_default_task_manager,
    mine_generated_factors_async,
)


@dataclass
class FactorBacktestConfig:
    """Configuration for factor → backtest pipeline."""
    factor_name: str
    strategy_type: str = "factor_long_short"
    params: dict[str, Any] = field(default_factory=dict)
    start_date: str = ""
    end_date: str = ""
    cash0: float = 1_000_000
    fee: float = 0.0003
    slippage: float = 0.001
    engine_version: str = "portfolio"
    execution_timing: str = "next_open"
    top_n: int = 5
    rebalance_freq: str = "weekly"
    benchmark: str = "sh000001"


@dataclass
class PaperTradingConfig:
    """Configuration for paper trading deployment."""
    factor_name: str
    strategy_type: str = "factor_long_short"
    params: dict[str, Any] = field(default_factory=dict)
    initial_cash: float = 1_000_000
    max_positions: int = 10
    rebalance_freq: str = "daily"
    fee: float = 0.0003
    slippage: float = 0.001


class FactorIntegrationService:
    """Integrates factor mining, backtesting, and paper trading."""

    def __init__(self) -> None:
        self.backtest_service = get_backtest_service()
        self.task_manager = get_default_task_manager()
        self.logger = logging.getLogger(__name__)

    def run_factor_backtest_pipeline(
        self,
        config: FactorBacktestConfig,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Run complete factor → backtest pipeline.

        1. Load factor data
        2. Generate signals based on factor
        3. Run backtest with factor-based strategy (portfolio engine)
        4. Return run_id and results
        """
        del task_id
        self.logger.info(f"Starting factor backtest pipeline for {config.factor_name}")

        # Load factor and price data
        factor_panel = load_factor_panel(config.factor_name)
        if factor_panel is None or factor_panel.empty:
            raise QuantError(f"Factor {config.factor_name} not found or empty")

        price_panel = load_price_panel(factor_panel.columns.tolist())
        if price_panel is None or price_panel.empty:
            raise QuantError("Price data not available for factor universe")

        # Determine date range
        end_date = config.end_date or date.today().isoformat()
        start_date = config.start_date or (date.today() - timedelta(days=365)).isoformat()

        # Get factor universe (top N stocks by latest factor value)
        latest_factor = factor_panel.iloc[-1].dropna()
        top_stocks = latest_factor.nlargest(config.top_n).index.tolist()

        # Build backtest config for portfolio engine
        bt_config = {
            "strategy_name": f"Factor: {config.factor_name}",
            "strategy_type": "alpha_screen",
            "params": {
                "factor_name": config.factor_name,
                "alphas": config.factor_name,  # Use the factor as alpha
                "top_n": config.top_n,
                "rebalance_freq": config.rebalance_freq,
                "benchmark": config.benchmark,
                **config.params,
            },
            "start_date": start_date,
            "end_date": end_date,
            "cash0": config.cash0,
            "fee": config.fee,
            "slippage": config.slippage,
            "engine_version": "portfolio",
            "execution_timing": config.execution_timing,
            "portfolio": {
                "codes": top_stocks,
            },
            "snapshot_id": None,
        }

        # Run backtest
        run_id = f"factor_bt_{config.factor_name}_{int(time.time())}"
        try:
            result = self.backtest_service.run(bt_config)
            self.logger.info(f"Factor backtest completed: {run_id}")
            return {
                "ok": True,
                "run_id": result.get("id"),
                "factor_name": config.factor_name,
                "config": bt_config,
                "metrics": result.get("metrics"),
                "trades_count": len(result.get("trades", [])),
                "nav": result.get("nav"),
                "universe": top_stocks,
            }
        except Exception as e:
            self.logger.exception(f"Factor backtest failed for {config.factor_name}")
            return {"ok": False, "error": str(e), "factor_name": config.factor_name}

    def run_factor_mining_then_backtest(
        self,
        symbols: list[str],
        days: int = 365,
        forward_days: int = 5,
        max_factors: int = 5,
        min_icir: float = 0.15,
        bt_config: FactorBacktestConfig | None = None,
    ) -> dict[str, Any]:
        """
        Complete pipeline: Mine factors → Select best → Backtest.

        1. Mine factors asynchronously
        2. Wait for completion
        3. Select top factors
        4. Run backtest on each
        """
        self.logger.info(f"Starting mining + backtest pipeline for {symbols}")

        # Fetch data
        end = date.today()
        start = end - timedelta(days=days)
        bars = {}
        for symbol in symbols:
            bars[symbol] = default_daily_klines(symbol, start.isoformat(), end.isoformat())

        # Build panels
        close_parts = {}
        volume_parts = {}
        for symbol, rows in bars.items():
            frame = pd.DataFrame(rows)
            index = pd.to_datetime(frame["date"])
            close_parts[symbol] = pd.Series(pd.to_numeric(frame["close"]).to_numpy(), index=index)
            volume_parts[symbol] = pd.Series(pd.to_numeric(frame["volume"]).to_numpy(), index=index)

        close = pd.concat(close_parts, axis=1, join="inner").sort_index()
        volume = pd.concat(volume_parts, axis=1, join="inner").sort_index()
        close = close.dropna(how="any")
        volume = volume.loc[close.index]
        panel = {"close": close, "volume": volume}
        forward_returns = close.pct_change(forward_days).shift(-forward_days)

        # Run mining
        task_id = mine_generated_factors_async(
            panel=panel,
            forward_returns=forward_returns,
            max_factors=max_factors,
            min_icir=min_icir,
            max_pair_corr=0.7,
            window_step=10,
            validation_ratio=0.2,
            preprocessing="winsorize+standardize",
            holding_periods=(1, 5, 10, 20),
            rolling_window=252,
            root=None,
            task_manager=self.task_manager,
        )

        # Wait for completion (polling)
        result = self._wait_for_mining(task_id)
        if not result.get("ok"):
            return result

        # Get saved factors
        saved_factors = result.get("saved", [])
        if not saved_factors:
            return {"ok": False, "error": "No factors passed criteria"}

        # Run backtest on each saved factor
        bt_results = []
        default_bt_config = bt_config or FactorBacktestConfig(
            factor_name="",
            strategy_type="factor_long_short",
        )

        for f in saved_factors[:3]:  # Test top 3
            factor_name = f["name"]
            config = FactorBacktestConfig(
                factor_name=factor_name,
                strategy_type=default_bt_config.strategy_type,
                params=default_bt_config.params,
                start_date=default_bt_config.start_date,
                end_date=default_bt_config.end_date,
                cash0=default_bt_config.cash0,
                fee=default_bt_config.fee,
                slippage=default_bt_config.slippage,
                engine_version=default_bt_config.engine_version,
                execution_timing=default_bt_config.execution_timing,
                top_n=default_bt_config.top_n,
                rebalance_freq=default_bt_config.rebalance_freq,
                benchmark=default_bt_config.benchmark,
            )
            bt_result = self.run_factor_backtest_pipeline(config)
            bt_results.append(bt_result)

        return {
            "ok": True,
            "mining_task_id": task_id,
            "factors_found": len(saved_factors),
            "backtest_results": bt_results,
        }

    def _wait_for_mining(self, task_id: str, timeout: int = 300) -> dict[str, Any]:
        """Wait for mining task to complete."""
        start = time.time()
        while time.time() - start < timeout:
            task = self.task_manager.get_task(task_id)
            if not task:
                return {"ok": False, "error": "Task not found"}
            if task.status == "completed":
                return {"ok": True, "result": task.result}
            if task.status == "failed":
                return {"ok": False, "error": task.error}
            time.sleep(2)
        return {"ok": False, "error": "Mining timeout"}

    def deploy_to_paper_trading(
        self,
        config: PaperTradingConfig,
    ) -> dict[str, Any]:
        """
        Deploy a factor strategy to paper trading.

        Creates a paper trading configuration based on factor backtest results.
        """
        self.logger.info(f"Deploying {config.factor_name} to paper trading")

        # Load factor for signal generation
        factor_panel = load_factor_panel(config.factor_name)
        if factor_panel is None or factor_panel.empty:
            return {"ok": False, "error": f"Factor {config.factor_name} not found"}

        # Create paper trading config
        paper_config = {
            "factor_name": config.factor_name,
            "strategy_type": config.strategy_type,
            "params": config.params,
            "initial_cash": config.initial_cash,
            "max_positions": config.max_positions,
            "rebalance_freq": config.rebalance_freq,
            "fee": config.fee,
            "slippage": config.slippage,
            "created_at": datetime.now().isoformat(),
            "status": "active",
        }

        # In a real implementation, this would register with a paper trading engine
        # For now, return the config that the frontend can use
        return {
            "ok": True,
            "paper_config": paper_config,
            "message": "Paper trading config created. Frontend can start simulation.",
        }

    def get_factor_backtest_history(
        self,
        factor_name: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Get backtest history for a specific factor."""
        # Query backtest runs for this factor
        runs_dir = Path(__file__).resolve().parents[2] / "deploy" / "runs"
        runs: list[dict[str, Any]] = []
        if runs_dir.exists():
            for file in sorted(runs_dir.glob("*.json"), reverse=True):
                if len(runs) >= limit:
                    break
                try:
                    import json
                    with file.open(encoding="utf-8") as f:
                        run = json.load(f)
                        # Check if this run used our factor
                        params = run.get("params", {})
                        if params.get("factor_name") == factor_name:
                            runs.append({
                                "run_id": run.get("id"),
                                "created": run.get("created"),
                                "total_return": run.get("metrics", {}).get("total_return"),
                                "sharpe": run.get("metrics", {}).get("sharpe"),
                                "max_drawdown": run.get("metrics", {}).get("max_drawdown"),
                                "trades_count": len(run.get("trades", [])),
                            })
                except Exception:
                    continue
        return runs


# Singleton instance
_instance: FactorIntegrationService | None = None


def get_factor_integration_service() -> FactorIntegrationService:
    global _instance
    if _instance is None:
        _instance = FactorIntegrationService()
    return _instance
