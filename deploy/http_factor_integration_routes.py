"""HTTP route handlers for Factor Integration API."""
from __future__ import annotations

import logging
from urllib.parse import parse_qs

from quant.data.factor_store import load_factor_panel
from quant.services.factor_integration import (
    FactorBacktestConfig,
    PaperTradingConfig,
    get_factor_integration_service,
)


class FactorIntegrationRouteMixin:
    """HTTP routes for factor integration workflows."""

    def _handle_factor_backtest(self, u):
        """Run backtest for a single factor."""
        q = parse_qs(u.query)
        factor_name = q.get("name", [""])[0]
        if not factor_name:
            return self._err(400, "name 参数必填")

        try:
            # Parse optional parameters
            config = FactorBacktestConfig(
                factor_name=factor_name,
                strategy_type=q.get("strategy_type", ["factor_long_short"])[0],
                start_date=q.get("start_date", [""])[0],
                end_date=q.get("end_date", [""])[0],
                cash0=float(q.get("cash0", ["1000000"])[0]),
                fee=float(q.get("fee", ["0.0003"])[0]),
                slippage=float(q.get("slippage", ["0.001"])[0]),
                engine_version=q.get("engine_version", ["next_open"])[0],
                execution_timing=q.get("execution_timing", ["next_open"])[0],
                top_n=int(q.get("top_n", ["5"])[0]),
                rebalance_freq=q.get("rebalance_freq", ["weekly"])[0],
                benchmark=q.get("benchmark", ["sh000001"])[0],
            )

            service = get_factor_integration_service()
            result = service.run_factor_backtest_pipeline(config)

            if result.get("ok"):
                self._json({"ok": True, "result": result})
            else:
                self._json({"ok": False, "error": result.get("error")}, 500)

        except ValueError as ve:
            return self._err(400, str(ve))
        except Exception:
            logging.exception("factor backtest failed for %s", factor_name)
            return self._err(500, "internal_error")

    def _handle_factor_mining_backtest(self, u):
        """Run complete mining + backtest pipeline."""
        q = parse_qs(u.query)
        symbols_str = q.get("symbols", [""])[0]
        if not symbols_str:
            return self._err(400, "symbols 参数必填")

        symbols = [s.strip() for s in symbols_str.split(",") if s.strip()]
        if len(symbols) < 3:
            return self._err(400, "至少需要 3 个标的")

        try:
            days = int(q.get("days", ["365"])[0])
            forward_days = int(q.get("forward_days", ["5"])[0])
            max_factors = int(q.get("max_factors", ["5"])[0])
            min_icir = float(q.get("min_icir", ["0.15"])[0])

            bt_config = None
            if q.get("bt_strategy_type"):
                bt_config = FactorBacktestConfig(
                    factor_name="",
                    strategy_type=q.get("bt_strategy_type", ["factor_long_short"])[0],
                    start_date=q.get("bt_start_date", [""])[0],
                    end_date=q.get("bt_end_date", [""])[0],
                    cash0=float(q.get("bt_cash0", ["1000000"])[0]),
                    fee=float(q.get("bt_fee", ["0.0003"])[0]),
                    slippage=float(q.get("bt_slippage", ["0.001"])[0]),
                    engine_version=q.get("bt_engine_version", ["next_open"])[0],
                    execution_timing=q.get("bt_execution_timing", ["next_open"])[0],
                    top_n=int(q.get("bt_top_n", ["5"])[0]),
                    rebalance_freq=q.get("bt_rebalance_freq", ["weekly"])[0],
                    benchmark=q.get("bt_benchmark", ["sh000001"])[0],
                )

            service = get_factor_integration_service()
            result = service.run_factor_mining_then_backtest(
                symbols=symbols,
                days=days,
                forward_days=forward_days,
                max_factors=max_factors,
                min_icir=min_icir,
                bt_config=bt_config,
            )

            if result.get("ok"):
                self._json({"ok": True, "result": result})
            else:
                self._json({"ok": False, "error": result.get("error")}, 500)

        except ValueError as ve:
            return self._err(400, str(ve))
        except Exception:
            logging.exception("factor mining backtest failed")
            return self._err(500, "internal_error")

    def _handle_factor_paper_deploy(self, u):
        """Deploy factor strategy to paper trading."""
        q = parse_qs(u.query)
        factor_name = q.get("name", [""])[0]
        if not factor_name:
            return self._err(400, "name 参数必填")

        try:
            config = PaperTradingConfig(
                factor_name=factor_name,
                strategy_type=q.get("strategy_type", ["factor_long_short"])[0],
                initial_cash=float(q.get("initial_cash", ["1000000"])[0]),
                max_positions=int(q.get("max_positions", ["10"])[0]),
                rebalance_freq=q.get("rebalance_freq", ["daily"])[0],
                fee=float(q.get("fee", ["0.0003"])[0]),
                slippage=float(q.get("slippage", ["0.001"])[0]),
            )

            service = get_factor_integration_service()
            result = service.deploy_to_paper_trading(config)

            if result.get("ok"):
                self._json({"ok": True, "result": result})
            else:
                self._json({"ok": False, "error": result.get("error")}, 500)

        except ValueError as ve:
            return self._err(400, str(ve))
        except Exception:
            logging.exception("factor paper deploy failed for %s", factor_name)
            return self._err(500, "internal_error")

    def _handle_factor_bt_history(self, u):
        """Get backtest history for a factor."""
        q = parse_qs(u.query)
        factor_name = q.get("name", [""])[0]
        if not factor_name:
            return self._err(400, "name 参数必填")

        try:
            limit = int(q.get("limit", ["20"])[0])
            service = get_factor_integration_service()
            history = service.get_factor_backtest_history(factor_name, limit)
            self._json({"ok": True, "factor": factor_name, "count": len(history), "history": history})
        except ValueError as ve:
            return self._err(400, str(ve))
        except Exception:
            logging.exception("factor bt history failed for %s", factor_name)
            return self._err(500, "internal_error")

    def _handle_factor_signal_latest(self, u):
        """Get latest factor signals for paper trading."""
        q = parse_qs(u.query)
        factor_name = q.get("name", [""])[0]
        if not factor_name:
            return self._err(400, "name 参数必填")

        try:
            # Load factor panel
            factor_panel = load_factor_panel(factor_name)
            if factor_panel is None or factor_panel.empty:
                return self._err(404, "因子数据不存在或为空")

            # Get latest factor values
            latest_date = factor_panel.index[-1]
            latest_values = factor_panel.loc[latest_date].dropna()

            # Rank and select top/bottom
            ranked = latest_values.sort_values(ascending=False)
            top_n = 10
            signals = {
                "date": latest_date.isoformat(),
                "factor": factor_name,
                "top_long": [
                    {"code": code, "value": float(val)}
                    for code, val in ranked.head(top_n).items()
                ],
                "bottom_short": [
                    {"code": code, "value": float(val)}
                    for code, val in ranked.tail(top_n).items()
                ],
            }

            self._json({"ok": True, "signals": signals})

        except KeyError:
            return self._err(404, "因子不存在")
        except Exception:
            logging.exception("factor signal latest failed for %s", factor_name)
            return self._err(500, "internal_error")
