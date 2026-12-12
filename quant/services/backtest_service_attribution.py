"""Attribution mixins for BacktestService."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class BacktestAttributionMixin:
    def _runtime(self) -> Any:
        """Get the runtime service instance."""
        raise NotImplementedError("Subclasses must implement _runtime()")

    def run(self, config: dict[str, Any]) -> dict[str, Any]:
        """Run a backtest with the given config."""
        raise NotImplementedError("Subclasses must implement run()")

    def compute_attribution(
        self,
        run_id: str,
        *,
        sector_map: dict[str, Any] | None = None,
        benchmark_code: str = "sh000001",
        runs_dir: str | None = None,
    ) -> dict[str, Any]:
        """Compute Brinson attribution for an existing run without mutating it."""
        del benchmark_code  # 保留公开签名；基准优先取 run.bench 日收益。
        app = self._runtime()
        base_dir = Path(runs_dir) if runs_dir is not None else Path(app.RUNS_D)
        run_path = base_dir / f"{run_id}.json"
        if not run_path.exists():
            raise FileNotFoundError(f"run not found: {run_id}")
        with run_path.open(encoding="utf-8") as f:
            record = json.load(f)

        symbol = record.get("symbol", "UNKNOWN")
        from quant.backtest.attribution import build_brinson_inputs_from_run

        inputs = build_brinson_inputs_from_run(
            record, sector_map=sector_map if isinstance(sector_map, dict) else None
        )
        if inputs is None:
            return {"error": "insufficient_nav", "run_id": run_id, "symbol": symbol}

        portfolio_weights, benchmark_weights, sector_returns_p, sector_returns_b = inputs
        result = app.AttributionEngine.compute_brinson(
            portfolio_weights=portfolio_weights,
            benchmark_weights=benchmark_weights,
            sector_returns_portfolio=sector_returns_p,
            sector_returns_benchmark=sector_returns_b,
        )
        return {
            "run_id": run_id,
            "symbol": symbol,
            "attribution": result.to_dict(),
        }

    def _build_daily_weights(
        self, nav: list[dict[str, Any]], trades: list[dict[str, Any]], sector_map: dict[str, Any] | None
    ) -> dict[str, dict[str, float]]:
        del sector_map  # 兼容旧调用；当前交易记录未提供板块代码。
        daily_deltas: dict[str, dict[str, Any]] = {}
        for trade in trades:
            date = trade.get("date")
            if date is None:
                continue
            delta = daily_deltas.setdefault(
                date, {"cash_delta": 0.0, "shares_delta": {}}
            )
            code = "UNKNOWN"
            shares_delta = trade.get("shares", 0)
            if trade.get("side") == "buy":
                delta["cash_delta"] -= trade.get("price", 0) * shares_delta + trade.get(
                    "fee", 0
                )
                delta["shares_delta"][code] = (
                    delta["shares_delta"].get(code, 0) + shares_delta
                )
            elif trade.get("side") == "sell":
                delta["cash_delta"] += trade.get("price", 0) * shares_delta - trade.get(
                    "fee", 0
                )
                delta["shares_delta"][code] = (
                    delta["shares_delta"].get(code, 0) - shares_delta
                )

        holdings: dict[str, int] = {}
        cash = float(nav[0]["value"]) if nav else 0.0
        nav_by_date = {n["date"]: n for n in nav}
        weights_by_date: dict[str, dict[str, float]] = {}
        for n in nav:
            date = n["date"]
            if date in daily_deltas:
                cash += daily_deltas[date]["cash_delta"]
                for code, delta_shares in daily_deltas[date]["shares_delta"].items():
                    holdings[code] = holdings.get(code, 0) + delta_shares
                    if holdings[code] == 0:
                        del holdings[code]
            total_value = nav_by_date[date]["value"]
            if total_value <= 0:
                weights_by_date[date] = {"CASH": 1.0}
                continue
            stock_weight = max(0.0, 1.0 - cash / total_value)
            weights = {"UNKNOWN": stock_weight}
            if cash > 0:
                weights["CASH"] = cash / total_value
            weights_by_date[date] = weights
        return weights_by_date

    def _build_daily_returns(self, weights: dict[str, dict[str, float]], nav: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
        nav_by_date = {n["date"]: n for n in nav}
        returns: dict[str, dict[str, float]] = {}
        previous_value = None
        for date in sorted(weights.keys()):
            row = nav_by_date.get(date)
            if row is None:
                continue
            value = row["value"]
            daily_return = (
                0.0
                if previous_value is None or previous_value == 0
                else value / previous_value - 1
            )
            previous_value = value
            returns[date] = dict.fromkeys(weights[date], daily_return)
        return returns

    @staticmethod
    def _daily_return(nav: list[dict[str, Any]], i: int) -> float:
        if i == 0:
            return 0.0
        previous = nav[i - 1]["value"]
        current = nav[i]["value"]
        return 0.0 if previous == 0 else current / previous - 1

    def _prepare_attribution_returns(
        self, record: dict[str, Any], logger: logging.Logger
    ) -> tuple[dict[str, float], dict[str, float], list[str], dict[str, Any] | None]:
        nav = record.get("nav", [])
        bench = record.get("bench", [])
        if not nav or len(nav) < 2:
            logger.warning("[MFA] nav 数据不足（%d 条），跳过归因", len(nav))
            return {}, {}, [], {"error": "insufficient_nav"}

        portfolio_returns: dict[str, float] = {}
        for i, row in enumerate(nav):
            if i == 0:
                portfolio_returns[row["date"]] = 0.0
                continue
            previous = nav[i - 1]["value"]
            current = row["value"]
            portfolio_returns[row["date"]] = (
                0.0 if previous == 0 else current / previous - 1
            )

        dates = [row["date"] for row in sorted(nav, key=lambda x: x["date"])]
        if bench:
            bench_sorted = sorted(bench, key=lambda x: x["date"])
            benchmark_returns: dict[str, float] = {}
            for i, row in enumerate(bench_sorted):
                if i == 0:
                    benchmark_returns[row["date"]] = 0.0
                    continue
                previous = bench_sorted[i - 1]["value"]
                current = row["value"]
                benchmark_returns[row["date"]] = (
                    0.0 if previous == 0 else current / previous - 1
                )
        else:
            benchmark_returns = dict.fromkeys(dates, 0.0)

        common_dates = sorted(set(portfolio_returns) & set(benchmark_returns))
        if len(common_dates) < 10:
            logger.warning("[MFA] 日期交集不足（%d 天），跳过归因", len(common_dates))
            return {}, {}, [], {"error": "insufficient_dates"}
        return (
            {date: portfolio_returns[date] for date in common_dates},
            {date: benchmark_returns[date] for date in common_dates},
            common_dates,
            None,
        )

    def _injected_factor_returns(
        self, factor_returns: dict[str, dict[str, float]] | None, start_date: str, end_date: str
    ) -> Any:
        if not factor_returns:
            return None
        from quant.backtest.multi_factor_model import FactorReturns

        all_dates = sorted(
            set().union(*(set(values) for values in factor_returns.values()))
        )
        sub_dates = [date for date in all_dates if start_date <= date <= end_date]
        names = list(factor_returns.keys())
        values = [
            tuple(float(factor_returns[name].get(date, 0.0)) for name in names)
            for date in sub_dates
        ]
        return FactorReturns(
            dates=tuple(sub_dates),
            values=tuple(values),
            factor_names=tuple(names),
        )

    def _compute_mfa(
        self, app: Any, factor_returns: dict[str, dict[str, float]] | None,
        portfolio_returns: dict[str, float], benchmark_returns: dict[str, float],
        common_dates: list[str]
    ) -> tuple[Any, Any, list[str]]:
        del app  # 保留 mixin 调用形状；计算仅依赖显式收益序列。
        from quant.backtest.multi_factor_engine import (
            MultiFactorAttributionPipeline,
        )

        start_date = common_dates[0]
        end_date = common_dates[-1]
        factor_names = (
            list(factor_returns.keys())
            if factor_returns
            else ["market", "size", "value"]
        )
        injected = self._injected_factor_returns(factor_returns, start_date, end_date)
        pipeline = MultiFactorAttributionPipeline(
            factor_names=factor_names,
            start=start_date,
            end=end_date,
            use_carino=True,
            synthetic_fallback=True,
        )
        result = pipeline.compute(
            portfolio_returns=portfolio_returns,
            benchmark_returns=benchmark_returns,
            factor_returns=injected,
        )
        return pipeline, result, factor_names

    def _render_mfa_outputs(
        self, app: Any, pipeline: Any, result: Any, record: dict[str, Any],
        attribution_dir: str | None, logger: logging.Logger
    ) -> tuple[Path, dict[str, str], str | None, Path]:
        run_id = record["id"]
        output_dir = (
            Path(attribution_dir)
            if attribution_dir
            else Path(app.DEPLOY_DIR) / "attribution" / run_id
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        dashboard_paths = {}
        report_path = None
        try:
            from quant.backtest.mfa_visualizer import render_mfa_dashboard

            dashboard_paths = render_mfa_dashboard(
                result, output_dir, factor_data_source=pipeline.factor_data_source
            )
        except Exception as exc:
            logger.warning("[MFA] dashboard 生成失败: %s", exc)
        try:
            from quant.backtest.mfa_report import render_mfa_html

            report_path = render_mfa_html(
                result,
                output_dir / "mfa_report",
                title=f"归因报告 {run_id}",
                factor_data_source=pipeline.factor_data_source,
            )
        except Exception as exc:
            logger.warning("[MFA] HTML 报告生成失败: %s", exc)

        json_path = output_dir / "mfa_summary.json"
        try:
            summary = {
                "module": "multi_factor_attribution",
                "run_id": run_id,
                **pipeline.summary(),
            }
            with json_path.open("w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
        except Exception as exc:
            logger.warning("[MFA] JSON 写入失败: %s", exc)
        return output_dir, dashboard_paths, report_path, json_path

    def _apply_mfa_summary(
        self,
        app: Any,
        record: dict[str, Any],
        pipeline: Any,
        factor_names: list[str],
        common_dates: list[str],
        output_dir: Path,
        dashboard_paths: dict[str, str],
        report_path: str | None,
        json_path: Path,
        attach_to_run: bool,
    ) -> dict[str, Any]:
        summary = pipeline.summary()
        attribution_summary = {
            "summary": summary,
            "start_date": common_dates[0],
            "end_date": common_dates[-1],
            "n_days": len(common_dates),
            "factor_names": factor_names,
        }
        dashboard_path = (
            str(dashboard_paths.get("summary_path", "")) if dashboard_paths else ""
        )
        report = str(report_path) if report_path else ""
        record["attribution"] = {
            **attribution_summary,
            "dashboard_path": dashboard_path,
            "report_path": report,
        }
        record["attribution_paths"] = {
            "dashboard": str(
                dashboard_paths.get("summary_path", output_dir / "mfa_summary.json")
            ),
            "report": report,
            "json": str(json_path),
        }
        # Always write the main backtest JSON to RUNS_D
        app._js(Path(app.RUNS_D) / f"{record['id']}.json", record)
        if not attach_to_run:
            return record
        attach_path = Path(app.RUNS_D) / f"{record['id']}.json.attribution.json"
        attach_path.parent.mkdir(parents=True, exist_ok=True)
        with attach_path.open("w", encoding="utf-8") as f:
            json.dump(attribution_summary, f, ensure_ascii=False, indent=2)
        record["_attribution_attached"] = str(attach_path)
        return record

    def run_with_attribution(
        self,
        config: dict[str, Any],
        *,
        factor_returns: dict[str, dict[str, float]] | None = None,
        attribution_dir: str | None = None,
        attach_to_run: bool = True,
    ) -> dict[str, Any]:
        """Run a backtest, then attach best-effort multi-factor attribution."""
        app = self._runtime()
        record = self.run(config)
        prepared = self._prepare_attribution_returns(record, log)
        if prepared[3] is not None:
            record["attribution"] = prepared[3]
            return record
        portfolio_returns, benchmark_returns, common_dates, _ = prepared
        try:
            pipeline, result, factor_names = self._compute_mfa(
                app, factor_returns, portfolio_returns, benchmark_returns, common_dates
            )
            output_dir, dashboard_paths, report_path, json_path = (
                self._render_mfa_outputs(
                    app, pipeline, result, record, attribution_dir, log
                )
            )
            return self._apply_mfa_summary(
                app,
                record,
                pipeline,
                factor_names,
                common_dates,
                output_dir,
                dashboard_paths,
                report_path,
                json_path,
                attach_to_run,
            )
        except Exception as exc:
            log.warning("[MFA] 归因计算失败（主回测已成功）：%s", exc)
            record["attribution"] = {"error": str(exc)}
            record["attribution_paths"] = {}
            return record
