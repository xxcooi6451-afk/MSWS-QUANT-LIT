"""Execution mixins for BacktestService."""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from quant.common.errors import ConfigurationError, QuantError
from quant.services.backtest_service_execution_steps import (
    compute_dual_diff,
    finalize_portfolio_run,
    run_assembled,
    run_dual_track,
)

class _BacktestHost(Protocol):
    """Protocol defining the host interface expected by execution mixins."""

    runtime: Any
    store: Any
    _submit_to_store: Any
    _runtime: Any
    _core: Any

    def log_event(self, level: str, module: str, event: str, **kwargs: Any) -> None: ...


class BacktestExecutionMixin:
    # Abstract methods from _BacktestHost protocol
    @property
    def runtime(self) -> Any:
        return self.runtime

    @property
    def store(self) -> Any:
        return self.store

    @property
    def _runtime(self) -> Any:
        return self._runtime

    @property
    def _core(self) -> Any:
        return self._core

    def _submit_to_store(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def log_event(self, level: str, module: str, event: str, **kwargs: Any) -> None:
        pass

    def _enforce_production_profile(self, app: Any, config: dict[str, Any]) -> None:
        del app  # 生产门只依赖配置和环境，不依赖运行时宿主。
        if os.environ.get("VIBE_PROFILE", "").lower() != "production":
            return
        if config.get("engine_version") == "legacy":
            raise QuantError(
                "PIT 可见性门（VIBE_PROFILE=production）："
                "禁止 engine_version=legacy，仅供 Golden 基线参照"
            )
        if config.get("_dual_track"):
            raise QuantError(
                "PIT 可见性门（VIBE_PROFILE=production）："
                "禁止 _dual_track（验证通道，生产环境未授权）"
            )
        if config.get("evaluate_integrity") is False:
            raise QuantError(
                "PIT 可见性门（VIBE_PROFILE=production）："
                "禁止 evaluate_integrity=False（完整性评估不可旁路）"
            )

    @staticmethod
    def _bar_matches_code(bar: dict[str, Any], code: str) -> bool:
        """Match snapshot row to the requested symbol (digits or sh/sz/bj prefix)."""
        raw = str(bar.get("code") or bar.get("symbol") or "").strip().lower()
        want = str(code or "").strip().lower()
        if not raw or not want:
            # 单标的快照可无 code 列；多标的必须带 code，否则视为不匹配
            return "code" not in bar and "symbol" not in bar
        if raw == want:
            return True
        digits = "".join(ch for ch in raw if ch.isdigit())[-6:]
        want_digits = "".join(ch for ch in want if ch.isdigit())[-6:]
        return bool(digits) and digits == want_digits

    def _load_bars(
        self,
        app: Any,
        config: dict[str, Any],
        fetch_fn: Any,
        data_source: str,
        code: str,
        start: str,
        end: str,
    ) -> tuple[list[dict[str, Any]], str]:
        snapshot_id = config.get("snapshot_id")
        auto_bound = not snapshot_id
        config["_resolved_snapshot_id"] = snapshot_id
        # tdx/tencent 等实盘源：勿自动绑行业截面快照，否则会把 BK* 一日截面
        # 误当成个股日K，触发 LookAheadViolation / 收益全乱。
        live_sources = {
            "tdx", "tencent", "feed", "akshare", "tushare", "stockdb",
        }
        if auto_bound and str(data_source or "").lower() in live_sources:
            return fetch_fn(code, start, end), data_source
        if not snapshot_id:
            # 自动绑定最近的快照（PIT 可见性：不指定则用最新快照）
            try:
                from quant.data.snapshot import SnapshotManager

                mgr = SnapshotManager()
                snap_root = mgr.root
                if snap_root.exists():
                    snaps = sorted(
                        [
                            d.name
                            for d in snap_root.iterdir()
                            if d.is_dir() and d.name.startswith("SNAP-")
                        ],
                        reverse=True,
                    )
                    if snaps:
                        snapshot_id = snaps[0]
                        config["snapshot_id"] = snapshot_id
                        config["_resolved_snapshot_id"] = snapshot_id
                        app.log_event(
                            level="info",
                            module="backtest_service",
                            event="snapshot_auto_bound",
                            snapshot_id=snapshot_id,
                            code=code,
                        )
            except Exception:
                # 兜底：静默失败，回退到实时拉取
                pass
            if not snapshot_id:
                return fetch_fn(code, start, end), data_source
        try:
            from quant.data.snapshot import (
                SnapshotError,
                SnapshotLoader,
                SnapshotManager,
            )

            SnapshotManager().verify(snapshot_id)
            bars = SnapshotLoader().load_market_data(snapshot_id)
            bars = [
                bar
                for bar in bars
                if start <= bar["date"] <= end and self._bar_matches_code(bar, code)
            ]
            bars = sorted(bars, key=lambda b: b["date"])
            if auto_bound and len(bars) < 40:
                # 自动绑定的快照未覆盖该标的/区间时，回退实时拉取
                bound_id = snapshot_id
                config.pop("snapshot_id", None)
                config["_resolved_snapshot_id"] = None
                app.log_event(
                    level="warning",
                    module="backtest_service",
                    event="snapshot_auto_bind_miss",
                    snapshot_id=bound_id,
                    code=code,
                )
                return fetch_fn(code, start, end), data_source
        except SnapshotError as exc:
            raise QuantError(
                f"显式 snapshot_id={snapshot_id} 完整性校验失败：{exc}"
            ) from exc
        app.log_event(
            level="info",
            module="backtest_service",
            event="snapshot_explicit_bound",
            snapshot_id=snapshot_id,
            code=code,
        )
        return bars, f"snapshot:{snapshot_id}"

    def _build_benchmark(
        self, app: Any, fetch_fn: Any, bars: list[dict[str, Any]], cash0: float
    ) -> list[dict[str, Any]]:
        del app  # 基准固定为 sh000001，保留旧 mixin 签名。
        bench = fetch_fn("sh000001", bars[0]["date"], bars[-1]["date"])
        if not bench:
            return []
        first_close = bench[0]["close"]
        return [
            {"date": b["date"], "value": cash0 * b["close"] / first_close}
            for b in bench
        ]

    def _build_single_record(
        self,
        app: Any,
        config: dict[str, Any],
        run_id_prefix: str,
        code: str,
        start: str,
        end: str,
        cash0: float,
        fee: float,
        slip: float,
        engine_version: str,
        execution_timing: str,
        data_source: str,
        strategy_type: str,
        params: dict[str, Any],
        nav: list[dict[str, Any]],
        bench_nav: list[dict[str, Any]],
        trades: list[dict[str, Any]],
        metrics: Any,
    ) -> dict[str, Any]:
        record = {
            "id": run_id_prefix,
            "symbol": code,
            "start": start,
            "end": end,
            "strategy": config.get("strategy_name", "双均线"),
            "strategy_type": strategy_type,
            "params": params,
            "cash": cash0,
            "fee": fee,
            "slippage": slip,
            "engine_version": engine_version,
            "execution_timing": execution_timing,
            "data_source": data_source,
            "metrics": app._perf_to_dict(metrics),
            "nav": nav,
            "bench": bench_nav,
            "trades": trades,
            "known_biases": app.build_known_biases(slippage_rate=slip),
            "created": int(time.time()),
        }
        if engine_version != "legacy":
            return record
        record["validation_status"] = "REFERENCE_ONLY"
        record["warning"] = (
            "same_bar_close 为 legacy 参考语义（M2 起默认引擎为 next_open）；"
            "该结果仅用于与历史基线对比，不作为正确性依据"
        )
        app.log_event(
            level="info",
            module="backtest_service",
            event="legacy_engine_explicit_call",
            run_id=run_id_prefix,
        )
        return record

    def run(self, config: dict[str, Any]) -> dict[str, Any]:
        app = self._runtime()
        self._enforce_production_profile(app, config)
        config = app.map_frontend_params(app._normalize_config(config))
        code = app._core.norm_code((config.get("code") or "").strip())
        profile = os.environ.get("VIBE_PROFILE", "development")
        config["enforce_t1"] = app.resolve_enforce_t1(config, profile)
        config["price_limit_policy"] = app.resolve_price_limit_policy(config, profile)
        start = config.get("start") or "2023-01-01"
        end = config.get("end") or time.strftime("%Y-%m-%d")
        cash0 = float(config.get("cash") or 100000)
        fee = float(config["fee_rate"])
        slip = float(config["slippage_rate"])
        engine_version = config.get("engine_version", "next_open")
        strategy_type = config.get("type", "ma_cross")
        params = config.get("params", {})
        run_id_prefix = time.strftime("%Y%m%d%H%M%S") + "_" + uuid.uuid4().hex[:6]
        if engine_version == "assembled" or config.get("assembled"):
            return self._run_assembled(config, run_id_prefix)
        if engine_version == "portfolio":
            return self._run_portfolio(config, run_id_prefix)
        if not code:
            raise ValueError("请填写标的代码")

        fetch_fn, data_source = app._resolve_data_source(config)
        bars, data_source = self._load_bars(
            app, config, fetch_fn, data_source, code, start, end
        )
        if len(bars) < 40:
            hint = ""
            src = str(data_source or "").lower()
            if src == "tencent":
                hint = "；当前源为 tencent，可改选 stockdb（本地库）或 tdx 重试"
            elif src == "stockdb":
                hint = (
                    "；当前源为 stockdb，请确认 stockdb.exe 在线且已同步该股日K"
                    "（STOCKDB_HOME / D:\\数据库\\stockdb）"
                )
            elif src == "tdx":
                hint = (
                    "；当前源为 tdx，请确认 vipdoc 有该股 .day"
                    "（TDX_VIPDOC / D:\\tdx\\vipdoc）且日期落在本地行情覆盖内"
                )
            raise ValueError(
                f"历史数据不足（{len(bars)} 根K线，源={data_source or '?'}），"
                f"请扩大日期范围或检查代码{hint}"
            )
        bench_nav = self._build_benchmark(app, fetch_fn, bars, cash0)
        if config.get("_dual_track"):
            return self._run_dual_track(
                bars,
                bench_nav,
                cash0,
                fee,
                slip,
                strategy_type,
                params,
                run_id_prefix,
                config,
            )
        if engine_version == "legacy":
            nav, trades, execution_timing = self._run_legacy(
                bars, strategy_type, params, cash0, fee, slip
            )
        else:
            nav, trades, execution_timing = self._run_v2(
                bars, strategy_type, params, cash0, fee, slip, config, run_id_prefix
            )
        metrics = app.PerformanceEngine.compute(nav, bench_nav)
        record = self._build_single_record(
            app,
            config,
            run_id_prefix,
            code,
            start,
            end,
            cash0,
            fee,
            slip,
            engine_version,
            execution_timing,
            data_source,
            strategy_type,
            params,
            nav,
            bench_nav,
            trades,
            metrics,
        )
        if not trades and bars:
            try:
                px = float(bars[0].get("close") or 0.0)
            except (TypeError, ValueError):
                px = 0.0
            lot_notional = px * 100.0
            if px > 0 and cash0 + 1e-9 < lot_notional:
                record["warning"] = (
                    f"初始资金 {cash0:.0f} 买不起 1 手（约需 {lot_notional:.0f}，"
                    f"首日收盘 {px:.2f}×100）；引擎按 A 股整手下单，"
                    "故 0 笔成交、总收益等为 0。请加大本金或换低价股。"
                )
        app._js(Path(app.RUNS_D) / f"{run_id_prefix}.json", record)
        return record

    def _run_legacy(
        self,
        bars: list[dict[str, Any]],
        strategy_type: str,
        params: dict[str, Any],
        cash0: float,
        fee: float,
        slip: float,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        from quant.backtest.legacy_engine import run_legacy

        app = self._runtime()
        signals = app.generate_signals(bars, strategy_type, params)
        nav, trades = run_legacy(bars, signals, cash0, fee, slip)
        return nav, trades, "same_bar_close"

    def _run_v2(
        self,
        bars: list[dict[str, Any]],
        strategy_type: str,
        params: dict[str, Any],
        cash0: float,
        fee: float,
        slip: float,
        config: dict[str, Any],
        run_id_prefix: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
        app = self._runtime()
        engine_version = str(config.get("engine_version") or "next_open")
        if engine_version != "next_open":
            raise ConfigurationError(
                f"单标的引擎暂不支持 engine_version={engine_version!r}；"
                "请使用 next_open，或显式走 legacy 兼容通道"
            )
        signals = app.generate_signals(bars, strategy_type, params)
        cost = app.CostPolicy(
            fee_rate=fee,
            slippage_rate=slip,
            enforce_t1=config.get("enforce_t1", False),
            max_order_value_pct=float(config.get("max_order_value_pct", 1.0)),
            enforce_max_order_value="max_order_value_pct" in config,
        )
        execution = app.ExecutionPolicy(
            timing="next_open",
            delay_bars=params.get("delay_bars", 1),
            max_wait_bars=params.get("max_wait_bars", 10),
        )
        nav, trades = app.run_next_open(
            bars,
            signals,
            cost,
            execution,
            cash0,
            code=config.get("code") or "",
            price_limit_policy=config.get("price_limit_policy"),
        )
        if self.store and config.get("submit_to_store", True):
            self._submit_to_store(
                run_id_prefix, bars, signals, nav, trades, config, params, execution
            )
        return nav, trades, "next_open"

    def _prepare_portfolio_run(
        self, app: Any, config: dict[str, Any], run_id_prefix: str
    ) -> dict[str, Any]:
        from quant.policies import CostPolicy
        from quant.portfolio.engine import DEFAULT_MAX_POSITION_PCT

        port = config.get("portfolio") or {}
        default_position_pct = (
            1.0 if port.get("mode") == "ml_selection" else DEFAULT_MAX_POSITION_PCT
        )
        codes = [app._core.norm_code(code) for code in (port.get("codes") or [])]
        if not codes:
            from quant.exceptions import ConfigurationError

            raise ConfigurationError(
                "engine_version='portfolio' 需提供 portfolio.codes（非空标的列表）"
            )
        fetch_fn, data_source = app._resolve_data_source(config)
        start = config.get("start") or "2023-01-01"
        end = config.get("end") or time.strftime("%Y-%m-%d")
        return {
            "run_id": run_id_prefix,
            "port": port,
            "codes": codes,
            "start": start,
            "end": end,
            "cash0": float(config.get("cash") or 100000),
            "fee": float(config["fee_rate"]),
            "slip": float(config["slippage_rate"]),
            "max_order_value_pct": float(
                config.get("max_order_value_pct", CostPolicy().max_order_value_pct)
            ),
            "max_position_pct": float(
                config.get("max_position_pct", default_position_pct)
            ),
            "fetch_fn": fetch_fn,
            "data_source": data_source,
            "bars_map": {code: fetch_fn(code, start, end) for code in codes},
        }

    def _build_portfolio_targets(
        self, app: Any, prepared: dict[str, Any]
    ) -> dict[str, Any]:
        from quant.portfolio.allocators import build_targets

        port = prepared["port"]
        mode = port.get("mode", "equal_weight")
        if mode != "alpha_screen":
            return build_targets(  # type: ignore[no-any-return]
                prepared["bars_map"],
                prepared["cash0"],
                mode=mode,
                weights=port.get("weights"),
                lot_size=int(port.get("lot_size", 100)),
                fee_rate=prepared["fee"],
            )
        from quant.exceptions import ConfigurationError
        from quant.factors.zoo_screener import segmented_targets

        alpha_ids = port.get("alpha_ids") or []
        if not alpha_ids:
            raise ConfigurationError(
                "portfolio.mode='alpha_screen' 需提供 portfolio.alpha_ids"
            )
        generated = segmented_targets(
            alpha_ids,
            app._bars_to_panel(prepared["bars_map"]),
            prepared["cash0"],
            top_n=int(port.get("top_n", 5)),
            lot_size=int(port.get("lot_size", 100)),
            weights=port.get("weights"),
            rebalance_every=port.get("rebalance_every"),
            rebalance_dates=port.get("rebalance_dates"),
            prices=port.get("prices"),
            segment_cfgs=port.get("segment_cfgs"),
            position_cap=port.get("position_cap"),
            prep=port.get("prep"),
            exposures=port.get("exposures"),
            groups=port.get("groups"),
        )
        return generated["target_vectors"]  # type: ignore[no-any-return]

    def _build_portfolio_context(
        self,
        app: Any,
        config: dict[str, Any],
        run_id_prefix: str,
        prepared: dict[str, Any],
    ) -> Any:
        from quant.context import BacktestContext
        from quant.lineage import RunLineage
        from quant.policies import CostPolicy, ExecutionPolicy

        port = prepared["port"]
        reference = next(iter(prepared["bars_map"].values()))
        return BacktestContext(
            run_id=run_id_prefix,
            strategy_id=config.get("strategy_id", "portfolio"),
            strategy_version=config.get("strategy_version", "1.0.0"),
            snapshot_id=config.get("snapshot_id") or "UNKNOWN",
            universe_id=config.get("universe_id", "portfolio"),
            universe_version=config.get("universe_version", "UNKNOWN"),
            calendar_id="CN_A",
            timezone="Asia/Shanghai",
            start_date=reference[0]["date"],
            end_date=reference[-1]["date"],
            execution_policy=ExecutionPolicy(
                timing=port.get("timing", "next_open"),
                delay_bars=port.get("delay_bars", 1),
                max_wait_bars=port.get("max_wait_bars", 10),
            ),
            cost_policy=CostPolicy(
                fee_rate=prepared["fee"],
                slippage_rate=prepared["slip"],
                enforce_t1=config.get("enforce_t1", False),
                max_order_value_pct=prepared["max_order_value_pct"],
            ),
            random_seed=(
                config.get("random_seed")
                if config.get("random_seed") is not None
                else app._derive_seed(config)
            ),
            simulation_time=time.strftime("%Y-%m-%dT%H:%M:%S"),
            data={"bars": prepared["bars_map"]},
            lineage=RunLineage(
                run_id=run_id_prefix, created_at=time.strftime("%Y-%m-%dT%H:%M:%S")
            ),
            price_limit_policy=config.get("price_limit_policy"),
        )

    def _finalize_portfolio_run(
        self,
        app: Any,
        config: dict[str, Any],
        run_id_prefix: str,
        prepared: dict[str, Any],
        context: Any,
        result: Any,
        *,
        ump_baseline: Any = None,
    ) -> dict[str, Any]:
        return finalize_portfolio_run(
            app,
            config,
            run_id_prefix,
            prepared,
            context,
            result,
            ump_baseline=ump_baseline,
            ump_impact_fn=self._ump_impact,
            ump_model_fn=self._record_ump_model,
        )

    def _run_assembled(
        self, config: dict[str, Any], run_id_prefix: str
    ) -> dict[str, Any]:
        """装配策略主路径：解析 StrategySpec / 多策略权重后走组合引擎。"""
        result = run_assembled(self, config, run_id_prefix)
        assert isinstance(result, dict)
        return result

    def _run_portfolio(
        self, config: dict[str, Any], run_id_prefix: str
    ) -> dict[str, Any]:
        app = self._runtime()
        prepared = self._prepare_portfolio_run(app, config, run_id_prefix)
        strategy_config = self._build_portfolio_strategy_config(app, prepared)
        context = self._build_portfolio_context(app, config, run_id_prefix, prepared)
        from quant.portfolio.engine import PortfolioEngine

        result = PortfolioEngine().run(context=context, strategy_config=strategy_config)
        # 启用裁判时再跑一遍「不挂裁判」的对照，结果页据此展示拦截影响
        baseline = None
        plain_config = self._without_ump(strategy_config)
        if plain_config is not None:
            baseline = PortfolioEngine().run(
                context=context, strategy_config=plain_config
            )
        return self._finalize_portfolio_run(
            app, config, run_id_prefix, prepared, context, result, ump_baseline=baseline
        )

    @staticmethod
    def _without_ump(strategy_config: dict[str, Any]) -> dict[str, Any] | None:
        """复制一份引擎入参并摘掉 UMP 插件；没有裁判时返回 ``None``。"""
        from quant.ump.plugin import UmpRiskPlugin

        chain = list(strategy_config.get("risk_chain") or ())
        kept = [p for p in chain if not isinstance(p, UmpRiskPlugin)]
        if len(kept) == len(chain):
            return None
        plain = dict(strategy_config)
        if kept:
            plain["risk_chain"] = kept
        else:
            # 引擎把「空列表」视为非法（RiskPluginChain 拒绝空链），
            # 因此裁判是唯一插件时要整键摘掉，而不是留一个 []。
            plain.pop("risk_chain", None)
        plain.pop("ump", None)
        return plain

    @staticmethod
    def _record_ump_model(prepared: dict[str, Any]) -> dict[str, Any] | None:
        """本次用的裁判模型身份（登记名 / 认证状态 / 样本外指标）。

        写进回测记录后，导出的单份报告就能自证「用的是哪个模型、有没有上线凭据」。
        """
        ump_cfg = (prepared.get("port") or {}).get("ump") or {}
        model_path = ump_cfg.get("model_path")
        if not model_path:
            return None
        from quant.ump.registry import describe_model

        return describe_model(model_path)  # type: ignore[no-any-return]

    @staticmethod
    def _ump_impact(
        app: Any,
        ump_baseline: Any,
        metrics: Any,
        bench_nav: list[dict[str, Any]],
        blocked: Any,
    ) -> dict[str, Any] | None:
        """拦前 / 拦后两套指标 + 拦前净值曲线；无对照回测时返回 ``None``。"""
        if ump_baseline is None:
            return None
        plain_nav = [dict(row) for row in ump_baseline.nav]
        return {
            "without": app._perf_to_dict(
                app.PerformanceEngine.compute(plain_nav, bench_nav)
            ),
            "with": app._perf_to_dict(metrics),
            # 拦前净值曲线：结果页把它和「挂裁判」画在同一张图上做对照
            "without_nav": plain_nav,
            "blocked": blocked,
        }

    def _build_portfolio_strategy_config(
        self, app: Any, prepared: dict[str, Any]
    ) -> dict[str, Any]:
        """构造引擎入参：装配模型（spec / strategies）在 service 层换算。

        PortfolioEngine 保持纯执行层（F26 门禁：不得依赖策略装配模块），
        因此 spec → targets/factor_map 的换算放在这里。
        """
        port = prepared["port"]
        spec = port.get("spec")
        strategies = port.get("strategies")
        # 已装配策略：按名称从验证注册表重建（与直接传 spec 等价）
        assembled_name = port.get("strategy_name")
        if spec is None and assembled_name:
            from quant.backtest.strategies.validated_registry import (
                build_assembled_strategy,
            )

            spec = build_assembled_strategy(assembled_name)
        common = {
            "cash": prepared["cash0"],
            "max_position_pct": prepared["max_position_pct"],
        }
        if spec is not None:
            from quant.backtest.strategies.adapters import spec_to_strategy_config

            config = spec_to_strategy_config(spec, prepared["bars_map"], **common)
        elif strategies is not None:
            from quant.backtest.strategies.adapters import (
                combine_strategy_config,
            )

            config = combine_strategy_config(strategies, prepared["bars_map"], **common)
        elif port.get("mode") == "ml_selection":
            from quant.ml import create_ml_strategy

            ml_config = dict(port.get("ml") or {})
            ml_config["run_id"] = prepared["run_id"]
            ml_config.setdefault(
                "run_manifest_path",
                str(Path(app.RUNS_D) / f"{prepared['run_id']}.ml_manifest.json"),
            )
            factor_ids = ml_config.pop("factor_ids", [])
            strategy = create_ml_strategy(
                factor_ids,
                **ml_config,
                cash=prepared["cash0"],
            )
            panel = app._bars_to_panel(prepared["bars_map"])
            config = strategy.build_strategy_config(
                prepared["codes"], panel, panel["close"], **common
            )
            prepared["ml_diagnostics"] = strategy.diagnostics_report()
            if "risk_chain" in port:
                from quant.portfolio.risk import build_risk_plugins

                config["risk_chain"] = build_risk_plugins(port["risk_chain"])
        else:
            config = {
                "targets": self._build_portfolio_targets(app, prepared),
                **common,
            }

        # UMP 裁判（可选）：配置里给了模型路径就挂进风控链
        ump_cfg = port.get("ump") or {}
        model_path = ump_cfg.get("model_path")
        if model_path:
            from quant.ump.integration import attach_ump_risk_chain

            attach_ump_risk_chain(
                config, model_path=model_path, bars_map=prepared["bars_map"]
            )
        return config  # type: ignore[no-any-return]

    def _run_dual_track(
        self,
        bars: list[dict[str, Any]],
        bench_nav: list[dict[str, Any]],
        cash0: float,
        fee: float,
        slip: float,
        strategy_type: str,
        params: dict[str, Any],
        run_id_prefix: str,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        return run_dual_track(
            self._runtime(),
            bars,
            bench_nav,
            cash0,
            fee,
            slip,
            strategy_type,
            params,
            run_id_prefix,
            config,
        )

    @staticmethod
    def _compute_dual_diff(
        t_legacy: list[dict[str, Any]],
        t_v2: list[dict[str, Any]],
        n_legacy: list[dict[str, Any]],
        n_v2: list[dict[str, Any]],
        m_legacy: list[dict[str, Any]],
        m_v2: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return compute_dual_diff(
            t_legacy, t_v2, n_legacy, n_v2, m_legacy, m_v2
        )
