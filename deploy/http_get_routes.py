"""GET route handlers for the Vibe server."""
from __future__ import annotations

import contextlib
import logging
import os
import re
from urllib.parse import parse_qs

from deploy.http_factor_routes import FactorRouteMixin
from deploy.http_health_routes import HealthRouteMixin
from deploy.http_sector_route_helpers import handle_factor_research_get
from deploy.http_theme_route_helpers import handle_theme_get

logger = logging.getLogger(__name__)


def _valuation_runs(handler, store, query) -> bool:
    try:
        limit = int(query.get("limit", ["30"])[0])
    except (TypeError, ValueError):
        limit = 30
    handler._json({"ok": True, "items": store.list_runs(limit=limit)})
    return True


def _valuation_run(handler, store, query) -> bool:
    rid = (query.get("run_id", [""])[0] or "").strip()
    if not rid:
        handler._json(
            {"error": "run_id 必填；新建估值请使用 POST /api/valuation/run"},
            400,
        )
        return True
    data = store.load_run(rid)
    if not data:
        handler._json({"error": "run not found"}, 404)
    else:
        handler._json(data)
    return True


def _valuation_compare(handler, store, query) -> bool:
    before_id = (
        query.get("before", [""])[0]
        or query.get("before_run_id", [""])[0]
        or ""
    ).strip()
    after_id = (
        query.get("after", [""])[0]
        or query.get("after_run_id", [""])[0]
        or ""
    ).strip()
    if not before_id or not after_id:
        handler._json({"error": "before 与 after（run_id）均必填"}, 400)
        return True
    before = store.load_run(before_id)
    after = store.load_run(after_id)
    if not before or not after:
        handler._json({"error": "run not found"}, 404)
        return True
    try:
        from quant.valuation.drift import build_invalidation_monitor

        monitor = build_invalidation_monitor(before, after)
    except Exception:
        logger.exception("valuation compare failed")
        handler._json({"error": "compare_failed"}, 500)
        return True
    handler._json({"ok": True, "invalidation_monitor": monitor})
    return True


def _param_audit_module(handler):
    try:
        from quant.valuation import param_audit
    except Exception:
        logger.exception("param_audit import failed")
        handler._json({"error": "param_audit_unavailable"}, 500)
        return None
    return param_audit


def _valuation_param_changes(handler, query) -> bool:
    param_audit = _param_audit_module(handler)
    if param_audit is None:
        return True
    try:
        limit = int(query.get("limit", ["30"])[0])
    except (TypeError, ValueError):
        limit = 30
    handler._json({"ok": True, "items": param_audit.list_changes(limit=limit)})
    return True


def _valuation_param_change(handler, query) -> bool:
    param_audit = _param_audit_module(handler)
    if param_audit is None:
        return True
    change_id = (query.get("change_id", [""])[0] or "").strip()
    if not change_id:
        handler._json({"error": "change_id 必填"}, 400)
        return True
    data = param_audit.load_change(change_id)
    if not data:
        handler._json({"error": "change not found"}, 404)
    else:
        handler._json(data)
    return True


class GetRouteMixin(HealthRouteMixin, FactorRouteMixin):
    def _handle_static_get(self, p, u):
        app = self._runtime()
        if p in ("/", "/index.html", "/views", "/views/"):
            self._file(os.path.join(app.FRONTEND, "views", "app.html"))
            return True
        if p.startswith(("/views/", "/js/", "/images/")) or p in ("/common.css", "/favicon.ico"):
            rel = p.lstrip("/")
            if ".." in rel or os.path.isabs(rel):
                self._err(403, "forbidden")
                return True
            fp = os.path.join(app.FRONTEND, *rel.split("/"))
            if os.path.isfile(fp):
                self._file(fp)
            else:
                self._err(404)
            return True
        return False


    def _handle_catalog_get(self, p, u):
        app = self._runtime()
        if p == "/api/health":
            self._handle_health()
            return True
        if p == "/api/stockdb/health":
            self._handle_stockdb_health()
            return True
        if p == "/api/stockdb/smoke":
            self._handle_stockdb_smoke()
            return True
        if p == "/api/metrics":
            self._json(app._METRICS.snapshot())
            return True
        if p == '/metrics':
            from quant.data.registry import get_registry
            body = get_registry().export_prometheus()
            try:
                from quant.common.monitoring import PROMETHEUS_AVAILABLE, get_metrics
                if PROMETHEUS_AVAILABLE:
                    body += get_metrics().decode("utf-8")
            except Exception:
                logging.debug("business metrics unavailable", exc_info=True)
            body = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            with contextlib.suppress(BrokenPipeError, ConnectionResetError): self.wfile.write(body)
            return True
        if p == "/api/endpoints":
            self._json({"items": app.API_REGISTRY, "count": len(app.API_REGISTRY)})
            return True
        if p == "/api/auth/status":
            if app._AUTH_GUARD.disabled:
                self._json({"auth_required": False})
            elif not app._AUTH_GUARD.is_ip_allowed(self.client_address[0]):
                self._json({"error": "unauthorized"}, 401)
            else:
                self._json({"auth_required": True,
                            "token_set": bool(app._AUTH_GUARD.token)})
            return True
        if p == "/api/settings":
            self._json(app.get_settings())
            return True
        if p == "/api/strategies":
            self._json(app.load_strategies())
            return True
        if p == "/api/data/sources":
            self._json(app.data_sources_status())
            return True
        if p == "/api/data/range":
            return self._handle_data_range_get(u)
        if p == "/api/strategies/metadata":
            from quant.backtest.strategy import get_strategy_metadata
            self._json(get_strategy_metadata())
            return True
        if p == "/api/strategies/assembled":
            from quant.backtest.strategies.assembled_presets import (
                list_preset_summaries,
            )
            from quant.backtest.strategies.validated_registry import (
                list_assembled_strategies,
            )

            presets = list_preset_summaries()
            validated = list_assembled_strategies()
            # 预置模板优先；validated 同名不覆盖 presets
            names = {row["name"] for row in presets}
            merged = list(presets) + [
                row for row in validated if row.get("name") not in names
            ]
            self._json({"ok": True, "strategies": merged})
            return True
        if p == "/api/strategies/conversion_pool":
            from quant.backtest.strategies.conversion_pool import (
                list_items,
                load_pool,
                summarize,
            )

            pool = load_pool()
            self._json(
                {
                    "ok": True,
                    **summarize(),
                    "items": list_items(),
                    "updated_at": pool.get("updated_at"),
                }
            )
            return True
        return False

    def _handle_data_range_get(self, u):
        """探测标的在指定数据源上的可用日期区间。"""
        from urllib.parse import parse_qs

        qs = parse_qs(u.query)
        code = (qs.get("code") or [""])[0].strip()
        source = (qs.get("source") or ["stockdb"])[0].strip().lower()
        if not code:
            self._err(400, "缺少 code")
            return True
        if source in ("stockdb", "stockdb_local"):
            try:
                from quant.data.providers.stockdb_local import coverage_range

                out = coverage_range(code)
                status = 200 if out.get("ok") else 404
                self._json(out, status)
            except Exception as exc:
                self._json({"ok": False, "code": code, "source": "stockdb",
                            "error": str(exc)}, 500)
            return True
        if source in ("tdx", "tdx_local"):
            try:
                from quant.data.providers.tdx_local import coverage_range

                self._json(coverage_range(code))
            except FileNotFoundError as exc:
                self._json({"ok": False, "code": code, "source": "tdx",
                            "error": str(exc)}, 404)
            except Exception as exc:
                self._json({"ok": False, "code": code, "source": "tdx",
                            "error": str(exc)}, 500)
            return True
        self._err(400, f"暂不支持 source={source!r}（允许 stockdb / tdx）")
        return True


    def _handle_pool_get(self, p, u):
        app = self._runtime()
        if p == "/api/pools":
            qs = parse_qs(u.query)
            svc = app.pool_service()
            kind = (qs.get("kind") or [None])[0]
            if (qs.get("flat") or [""])[0] == "1":
                self._json({"items": svc.store.list_pools(kind)})
            elif kind:
                self._json({"items": svc.store.tree(kind)})
            else:
                self._json({"backtest": svc.store.tree("backtest"),
                            "predict": svc.store.tree("predict"),
                            "theme": svc.store.tree("theme")})
            return True
        if p == "/api/pools/detail":
            qs = parse_qs(u.query)
            pid = (qs.get("id") or [""])[0]
            if not pid:
                self._err(400, "缺少 id")
                return True
            svc = app.pool_service()
            pool = svc.store.get(pid)
            if not pool:
                self._err(404, "池不存在")
            else:
                self._json({"pool": pool, "resolve": svc.validate(pid)})
            return True
        if p == "/api/pools/ladder_dates":
            # 题材日选 / 连板日池共用：有天梯落盘的交易日
            qs = parse_qs(u.query)
            try:
                limit = int((qs.get("limit") or ["40"])[0] or 40)
            except ValueError:
                limit = 40
            try:
                from deploy.theme_radar import list_ladder_dates, _ymd

                dates8 = list_ladder_dates(limit=max(1, min(limit, 120)))
                dates = [_ymd(d) for d in dates8]
            except Exception:
                dates = []
            self._json({"ok": True, "dates": dates, "latest": dates[-1] if dates else None})
            return True
        if p == "/api/snapshot/health":
            from home.snapshot_worker.health import health_status
            self._json(health_status())
            return True
        return False


    def _handle_backtest_get(self, p, u):
        self._runtime()
        return any(handler(p, u) for handler in (
            self._handle_backtest_history_get,
            self._handle_backtest_result_get,
            self._handle_backtest_report_get,
            self._handle_backtest_version_get,
            self._handle_backtest_attribution_get,
            self._handle_backtest_ump_models_get,
        ))


    def _handle_backtest_ump_models_get(self, p, u):
        """列出可用于回测的 UMP 裁判模型（综合裁决目录 or 单主裁 JSON）。"""
        if p != "/api/backtest/ump-models":
            return False
        try:
            from quant.ump.integration import list_ump_models

            self._json({"ok": True, "models": list_ump_models()})
        except Exception:
            logging.exception("ump model listing failed")
            self._err(500, "internal_error")
        return True


    def _handle_backtest_history_get(self, p, u):
        app = self._runtime()
        if p != "/api/backtest/history":
            return False
        runs = []
        if os.path.isdir(app.RUNS_D):
            for filename in sorted(os.listdir(app.RUNS_D), reverse=True):
                if not filename.endswith(".json"):
                    continue
                run = app._jd(os.path.join(app.RUNS_D, filename), {})
                if not run:
                    continue
                runs.append({
                    "id": run.get("id"), "symbol": run.get("symbol"),
                    "strategy": run.get("strategy"), "created": run.get("created"),
                    "total_return": run.get("metrics", {}).get("total_return"),
                })
        self._json({"items": runs})
        return True


    def _handle_backtest_result_get(self, p, u):
        app = self._runtime()
        if p != "/api/backtest/result":
            return False
        rid = parse_qs(u.query).get("id", [""])[0]
        if not re.fullmatch(r"[0-9A-Za-z_-]+", rid or ""):
            self._err(404, "未找到该回测记录")
            return True
        fp = os.path.join(app.RUNS_D, rid + ".json")
        if os.path.isfile(fp):
            self._json(app._jd(fp, {}))
        else:
            self._err(404, "未找到该回测记录")
        return True


    def _handle_backtest_report_get(self, p, u):
        app = self._runtime()
        if p != "/api/backtest/report":
            return False
        qs = parse_qs(u.query)
        rid = qs.get("id", [""])[0]
        fmt = qs.get("fmt", ["md"])[0]
        if not re.fullmatch(r"[0-9A-Za-z_-]+", rid or ""):
            self._err(404, "未找到该回测记录")
            return True
        if fmt not in ("md", "html"):
            self._err(400, "不支持的格式")
            return True
        fp = os.path.join(app.RUNS_D, rid + ".json")
        if not os.path.isfile(fp):
            self._err(404, "未找到该回测记录")
            return True
        run = app._jd(fp, {})
        if fmt == "html":
            from quant.backtest.report import generate_backtest_html
            body = generate_backtest_html(run).encode("utf-8")
            ctype = "text/html; charset=utf-8"
        else:
            from quant.backtest.report import generate_backtest_markdown
            body = generate_backtest_markdown(run).encode("utf-8")
            ctype = "text/markdown; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Disposition",
                         f"attachment; filename=\"report_{rid}.{fmt}\"")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(body)
        return True


    def _handle_backtest_version_get(self, p, u):
        app = self._runtime()
        if p == "/api/backtest/diff":
            qs = parse_qs(u.query)
            left = (qs.get("a") or [""])[0]
            right = (qs.get("b") or [""])[0]
            if not left or not right:
                self._err(400, "缺少 a/b 参数")
                return True
            from quant.services.version_queries import diff_runs_by_id
            try:
                self._json(diff_runs_by_id(app.RUNS_D, left, right))
            except FileNotFoundError:
                self._err(404, "未找到指定 run")
                return True
            return True
        return False


    def _handle_backtest_attribution_get(self, p, u):
        app = self._runtime()
        if p != "/api/backtest/attribution":
            return False
        qs = parse_qs(u.query)
        rid = qs.get("id", [""])[0]
        if not re.fullmatch(r"[0-9A-Za-z_-]+", rid or ""):
            self._err(404, "未找到该回测记录")
            return True
        try:
            from quant.backtest.attribution import attribution
            self._json(attribution(app.RUNS_D, rid))
        except FileNotFoundError:
            self._err(404, "未找到指定 run")
        except Exception:
            logging.exception("backtest attribution failed")
            self._err(500, "internal_error")
        return True


    def _handle_audit_get(self, p, u):
        app = self._runtime()
        if p == "/api/audit/failures":
            from deploy.audit_log import read_recent
            try:
                limit = max(1, min(200, int((parse_qs(u.query).get("limit") or [10])[0])))
            except (TypeError, ValueError):
                return self._err(400, 'limit 参数非法')
            audit = getattr(app, "_AUDIT", None)
            base_dir = getattr(audit, "base_dir", None)
            if not base_dir:
                self._json({"items": []})
                return True
            self._json({"items": read_recent(base_dir, limit=limit)})
            return True
        return False


    def _handle_sector_get(self, p, u):
        app = self._runtime()
        try:
            if p == "/api/sector/stats":
                q = parse_qs(u.query)
                self._json(app.sector_radar.get_sector_stats(
                    tab=q.get("type", ["industry"])[0]))
                return True
            if p == "/api/sector/radar":
                q = parse_qs(u.query)
                self._json(app.sector_radar.get_sector_radar(
                    board_code=q.get("board_code", [None])[0],
                    board_name=q.get("board_name", [None])[0],
                    tab=q.get("tab", ["all"])[0]))
                return True
            if p == "/api/sector/radar/discover":
                q = parse_qs(u.query)
                try:
                    top_n = int(q.get("top_n", ["20"])[0])
                except (TypeError, ValueError):
                    top_n = 20
                self._json(app.sector_radar.get_sector_discovery(
                    tab=q.get("tab", ["concept"])[0],
                    top_n=top_n,
                    sort_by=q.get("sort_by", ["mrs"])[0]))
                return True
            if p == "/api/sector/radar/history":
                q = parse_qs(u.query)
                self._json(app.sector_radar.get_sector_radar_history(
                    limit=int(q.get("limit", ["30"])[0])))
                return True
            if p == "/api/sector/radar/cumulative":
                q = parse_qs(u.query)
                self._json(app.sector_radar.get_sector_radar_cumulative(
                    start_date=q.get("start_date", [None])[0],
                    end_date=q.get("end_date", [None])[0],
                    tab=q.get("tab", ["all"])[0],
                    sort_by=q.get("sort_by", ["cum_main_flow"])[0],
                    order=q.get("order", ["desc"])[0],
                    top_n=int(q.get("top_n", ["20"])[0]),
                    search=q.get("search", [None])[0],
                    board_codes=q.get("board_codes", [None])[0],
                    limit=int(q.get("limit", ["60"])[0])))
                return True
        except ValueError as exc:
            self._json({"error": str(exc)}, 400)
            return True
        if p == "/api/sector/board":
            q = parse_qs(u.query)
            query = q.get("query", [""])[0]
            if not query:
                self._json({"error": "query 参数必填"}, 400)
            else:
                self._json(app.sector_radar.board_lookup(query))
            return True
        if handle_factor_research_get(self, p, u):
            return True
        if p == "/api/risk/dashboard":
            self._handle_risk_dashboard(u)
            return True
        if p == "/api/risk/stream":
            self._handle_risk_stream_get(u)
            return True
        return False


    def _handle_backtest_stats(self, u):
        """Compute comprehensive trade statistics for a backtest run."""
        q = parse_qs(u.query)
        run_id = q.get("run_id", [""])[0].strip()
        if not run_id:
            self._json({"error": "run_id required"}, 400)
            return

        try:
            from pathlib import Path

            from quant.backtest.trade_stats import compute_trade_stats
            from quant.store.run_store import RunStore

            db_path = Path(__file__).resolve().parent / "data" / "backtest.db"
            store = RunStore(db_path)
            run = store.get_run(run_id)
            if not run:
                self._json({"error": "run not found"}, 404)
                return

            trades = run.get("trades", [])
            stats = compute_trade_stats(trades)

            self._json({
                "ok": True,
                "run_id": run_id,
                "total_trades": stats.total_trades,
                "win_rate": stats.win_rate,
                "profit_factor": stats.profit_factor,
                "avg_profit": stats.avg_profit,
                "avg_loss": stats.avg_loss,
                "profit_loss_ratio": stats.profit_loss_ratio,
                "max_consecutive_wins": stats.max_consecutive_wins,
                "max_consecutive_losses": stats.max_consecutive_losses,
                "avg_holding_days": stats.avg_holding_days,
                "best_trade_pnl": stats.best_trade_pnl,
                "worst_trade_pnl": stats.worst_trade_pnl,
                "expectancy": stats.expectancy,
                "total_pnl": stats.total_pnl,
            })
        except Exception:
            logging.exception("backtest stats failed")
            self._json({"error": "internal_error"}, 500)


    @staticmethod
    def _research_llm_enabled(query):
        """Parse the explicit ``llm`` opt-in flag from the query string."""
        values = query.get("llm") or []
        raw = str(values[0] if values else "").strip().lower()
        if raw in ("", "0", "false", "no", "off"):
            return False
        if raw in ("1", "true", "yes", "on"):
            return True
        raise ValueError(f"invalid llm flag: {raw!r}")


    @staticmethod
    def _load_bars_tdx_first(code, start, end):
        """研究日线：StockDB 优先（与回测同口径），TDX → 腾讯软回退。

        开关 ``SIRE_BARS_STOCKDB_FIRST``（默认开）。StockDB 未就绪/空结果时
        自动降级，研究不得因此 500。
        """
        start_s, end_s = str(start)[:10], str(end)[:10]
        try:
            from quant.services.stock_research.flags import sire_flag

            stockdb_first = sire_flag("SIRE_BARS_STOCKDB_FIRST", default=True)
        except Exception:
            stockdb_first = True

        if stockdb_first:
            try:
                from quant.data.providers.stockdb_local import (
                    preflight,
                    read_stockdb_bars,
                )

                ready = preflight()
                if ready.get("ok"):
                    raw = read_stockdb_bars(
                        code,
                        frequency="1d",
                        start=start_s,
                        end=end_s,
                        fq="qfq",
                    ) or []
                    bars = [
                        {
                            "date": b["date"],
                            "open": b["open"],
                            "high": b["high"],
                            "low": b["low"],
                            "close": b["close"],
                            "volume": b["volume"],
                            "amount": b.get("amount", 0.0),
                        }
                        for b in raw
                        if b.get("date")
                    ]
                    if bars:
                        return bars
            except Exception:
                logging.exception("research StockDB bars failed for %s", code)

        try:
            from quant.data.providers.tdx_local import read_day_bars

            local = read_day_bars(code, start_s, end_s) or []
            if local:
                return list(local)
        except Exception:
            logging.exception("research TDX bars failed for %s", code)
        try:
            from deploy import core as _core

            remote = _core.tencent_klines(
                code, start, end, strict=False,
            ) or []
            return list(remote)
        except Exception:
            logging.exception("research tencent bars failed for %s", code)
            return []

    @staticmethod
    def _fetch_research_bars(symbol, fetch_klines=None, today=None):
        """Fetch ~1 year of daily bars for research (fail-soft, no side effects)."""
        from datetime import date, timedelta

        end = today or date.today()
        start = end - timedelta(days=365)
        try:
            if fetch_klines is None:
                bars = GetRouteMixin._load_bars_tdx_first(
                    symbol, start.isoformat(), end.isoformat(),
                )
            else:
                bars = fetch_klines(symbol, start.isoformat(), end.isoformat())
        except Exception:
            logging.exception("research bar fetch failed for %s", symbol)
            return []
        return list(bars or [])


    @staticmethod
    def _build_research_router(app):
        """Build an LLM router that reuses chat settings + in-memory API key."""
        from quant.agent.llm_router import (
            BUILTIN_PROVIDERS,
            LLMRouter,
            ProviderConfig,
        )
        from quant.services import llm_client

        settings = app.get_settings() or {}
        base = BUILTIN_PROVIDERS["settings"]
        # 研究链路：优先深模型；超时收紧，失败即回退规则分析，避免前端干等
        model = (
            str(settings.get("deep_model") or "").strip()
            or str(settings.get("model") or base.model)
        )
        settings_provider = ProviderConfig(
            name="settings",
            base_url=str(settings.get("base_url") or base.base_url),
            model=model,
            api_key_env="OPENAI_API_KEY",
            temperature=float(settings.get("temperature", base.temperature)),
            timeout=20,
        )
        providers = {**BUILTIN_PROVIDERS, "settings": settings_provider}
        role_map = dict.fromkeys(("market", "fundamentals", "news", "macro", "risk", "manager"), "settings")

        def api_key_getter(provider):
            # 仅 settings 吃 UI 密钥；其它 provider 走各自环境变量
            if provider.name == "settings":
                return app._get_sensitive_setting("api_key", "OPENAI_API_KEY")
            return app._get_sensitive_setting(
                provider.api_key_env, provider.api_key_env,
            ) if provider.api_key_env else ""

        def chat_fn(base_url, api_key, model, messages,
                    temperature=0.3, timeout=20):
            return llm_client.chat_completion(
                base_url=base_url, api_key=api_key, model=model,
                messages=messages, temperature=temperature, timeout=timeout)

        router = LLMRouter(
            role_map=role_map,
            providers=providers,
            chat_fn=chat_fn,
            api_key_getter=api_key_getter,
        )
        # 不串 openai/deepseek 空钥回退（公网超时会把整页拖死）
        router._fallback_chain = ["settings"]
        return router


    def _research_theme_ctx_from_query(self, q) -> dict:
        def _q(name: str, default: str = "") -> str:
            return (q.get(name) or [default])[0].strip()

        def _q_list(name: str) -> list:
            raw = _q(name)
            if not raw:
                return []
            return [x.strip() for x in raw.replace(";", ",").split(",") if x.strip()]

        return {
            "theme_name": _q("theme_name") or _q("theme"),
            "theme_id": _q("theme_id"),
            "role_zh": _q("role_zh") or _q("structure_role"),
            "structure_role": _q("structure_role"),
            "lifecycle": _q("lifecycle"),
            "source": _q("source") or "api",
            "leader_code": _q("leader_code"),
            "core": _q_list("core") or _q_list("core_codes"),
            "universe_tradeable": (
                _q_list("universe_tradeable") or _q_list("universe")
            ),
            "fund_pos_streak": _q("fund_pos_streak"),
            "fund_score": _q("fund_score"),
            "continuation_verdict": _q("continuation_verdict"),
            "one_day_tour": _q("one_day_tour") or _q("one_day_chase"),
            "asof": _q("asof"),
            "rank": _q("rank"),
            "streak": _q("streak") or _q("present_streak"),
            "present_streak": _q("present_streak"),
            "persist_score": _q("persist_score"),
            "net_inflow": _q("net_inflow"),
            "leader_only": _q("leader_only"),
        }

    def _run_research_core(
        self, symbol, theme_ctx=None, *, llm_enabled=False, mode="standard",
    ):
        """单票研究核心（供 /api/research 与日更批跑共用）。"""
        from quant.analysis.research_daily import merge_theme_ctx
        from quant.services.multi_role_research import (
            normalize_theme_ctx,
            run_research_once,
        )

        ctx = normalize_theme_ctx(theme_ctx)
        asof = str(ctx.get("asof") or "") or None
        ctx = normalize_theme_ctx(merge_theme_ctx(symbol, ctx, asof=asof))
        app = self._runtime()
        router = self._build_research_router(app) if llm_enabled else None
        return run_research_once(
            symbol,
            bars_fn=self._load_bars_tdx_first,
            theme_ctx=ctx,
            llm_router=router,
            mode=mode,
        )

    def _handle_research(self, u):
        """Run multi-agent research analysis and return report + backtest config."""
        q = parse_qs(u.query)
        symbol = q.get("symbol", [""])[0].strip()
        if not re.fullmatch(r'[A-Za-z0-9._-]{1,20}', symbol):
            self._json({"error": "symbol 必须为 1-20 位合法代码"}, 400)
            return
        try:
            llm_enabled = self._research_llm_enabled(q)
        except ValueError:
            self._json({"error": "llm 参数取值非法"}, 400)
            return
        mode_raw = (q.get("mode") or ["standard"])[0]
        try:
            from quant.services.stock_research.modes import normalize_mode

            mode = normalize_mode(mode_raw)
        except ValueError:
            self._json({"error": "mode 须为 quick|standard|deep"}, 400)
            return
        # deep 默认同步仍可用；async=1 走任务队列
        async_flag = str((q.get("async") or [""])[0]).strip().lower() in (
            "1", "true", "yes", "on",
        )
        try:
            theme_ctx = self._research_theme_ctx_from_query(q)
            if async_flag and mode == "deep":
                from quant.services.stock_research.deep_run import (
                    get_stock_deep_research_service,
                )

                app = self._runtime()
                router = self._build_research_router(app) if llm_enabled else None
                svc = get_stock_deep_research_service()
                task_id = svc.submit(
                    symbol,
                    theme_ctx=theme_ctx,
                    mode=mode,
                    llm_enabled=llm_enabled,
                    bars_fn=self._load_bars_tdx_first,
                    llm_router=router,
                )
                self._json({
                    "ok": True,
                    "async": True,
                    "task_id": task_id,
                    "mode": mode,
                    "symbol": symbol,
                })
                return
            payload = self._run_research_core(
                symbol, theme_ctx, llm_enabled=llm_enabled, mode=mode,
            )
            self._json(payload)
        except Exception:
            logging.exception("research failed")
            self._json({"error": "internal_error"}, 500)

    def _handle_research_task(self, u):
        """查询异步个股深研任务状态（复用 MiningTaskManager）。"""
        q = parse_qs(u.query)
        task_id = (q.get("task_id") or [""])[0].strip()
        if not task_id:
            self._json({"error": "task_id 必填"}, 400)
            return
        try:
            from quant.services.stock_research.deep_run import (
                get_stock_deep_research_service,
            )

            task = get_stock_deep_research_service().get(task_id)
            if not task:
                self._json({"ok": False, "error": "task_not_found"}, 404)
                return
            self._json({"ok": True, "task": task})
        except Exception:
            logging.exception("research task lookup failed")
            self._json({"error": "internal_error"}, 500)

    def _handle_research_export(self, u):
        """导出研究摘要：Markdown（默认）或 JSON（?format=json）；quick 重跑。"""
        q = parse_qs(u.query)
        symbol = q.get("symbol", [""])[0].strip()
        if not re.fullmatch(r'[A-Za-z0-9._-]{1,20}', symbol):
            self._json({"error": "symbol 必须为 1-20 位合法代码"}, 400)
            return
        fmt = str((q.get("format") or ["markdown"])[0] or "markdown").strip().lower()
        if fmt not in ("markdown", "md", "json"):
            self._json({"error": "format 仅支持 markdown|json"}, 400)
            return
        try:
            theme_ctx = self._research_theme_ctx_from_query(q)
            payload = self._run_research_core(
                symbol, theme_ctx, llm_enabled=False, mode="quick",
            )
            from quant.services.stock_research.quality import (
                export_research_json,
                export_research_markdown,
            )

            if fmt == "json":
                self._json({
                    "ok": True,
                    "symbol": symbol,
                    "format": "json",
                    "export": export_research_json(payload),
                    "quality": payload.get("research_quality") or {},
                })
                return
            self._json({
                "ok": True,
                "symbol": symbol,
                "format": "markdown",
                "markdown": export_research_markdown(payload),
                "quality": payload.get("research_quality") or {},
            })
        except Exception:
            logging.exception("research export failed")
            self._json({"error": "internal_error"}, 500)

    def _handle_research_hypotheses(self, u):
        """列出个股假说历史（追加版本，禁止覆盖语义）。"""
        q = parse_qs(u.query)
        symbol = q.get("symbol", [""])[0].strip()
        if not re.fullmatch(r'[A-Za-z0-9._-]{1,20}', symbol):
            self._json({"error": "symbol 必须为 1-20 位合法代码"}, 400)
            return
        try:
            limit_raw = (q.get("limit") or ["20"])[0]
            limit = max(1, min(100, int(limit_raw)))
        except (TypeError, ValueError):
            self._json({"error": "limit 须为整数"}, 400)
            return
        try:
            from quant.services.stock_research.stock_hypothesis import list_hypotheses

            items = list_hypotheses(symbol, limit=limit)
            self._json({
                "ok": True,
                "symbol": "".join(ch for ch in symbol if ch.isdigit())[-6:],
                "count": len(items),
                "hypotheses": items,
            })
        except Exception:
            logging.exception("research hypotheses list failed")
            self._json({"error": "internal_error"}, 500)

    def _handle_research_ui_labels(self, u):
        """研究页中文映射（deploy/data/research/ui_labels.json）。"""
        try:
            from quant.agent.research_data import load_ui_labels

            self._json({"ok": True, "labels": load_ui_labels()})
        except Exception:
            logging.exception("research ui_labels failed")
            self._json({"ok": False, "error": "ui_labels_unavailable"}, 500)

    def _handle_research_dailyboard(self, u):
        """读取当日主线批研评分板缓存。"""
        q = parse_qs(u.query)
        asof = (q.get("asof") or [""])[0].strip() or None
        try:
            from quant.analysis.research_daily import (
                annotate_board_freshness,
                ladder_asof_ymd,
                load_daily_board,
                resolve_board_asof,
            )

            target = resolve_board_asof(asof)
            ladder = ladder_asof_ymd() or target
            board = load_daily_board(asof)
            if not board:
                self._json({
                    "ok": False,
                    "missing": True,
                    "asof": asof or "",
                    "ladder_asof": ladder,
                    "stale": True,
                    "message": "当日评分板尚未生成",
                })
                return
            board = dict(board)
            board["cached"] = True
            board = annotate_board_freshness(board, ladder=ladder)
            # 未指定 asof 且落后天梯时，提示前端按 ladder_asof 强制重跑
            if asof is None and board.get("stale"):
                board["target_asof"] = target
            self._json(board)
        except Exception:
            logging.exception("research dailyboard get failed")
            self._json({"error": "internal_error"}, 500)

    def _handle_research_dailyboard_universe(self, u):
        """预览日更候选池（不跑研究）。"""
        q = parse_qs(u.query)
        asof = (q.get("asof") or [""])[0].strip() or None
        try:
            limit = int((q.get("limit") or ["80"])[0])
        except ValueError:
            limit = 80
        try:
            from quant.analysis.research_daily import build_daily_universe

            self._json(build_daily_universe(date=asof, limit=limit))
        except Exception:
            logging.exception("research dailyboard universe failed")
            self._json({"error": "internal_error"}, 500)


    def _handle_hotspot_get(self, p, u):
        app = self._runtime()
        if p not in ("/api/hotspot/summary", "/api/hotspot/full"):
            return False
        top_n = parse_qs(u.query).get("top_n", ["20"])[0]
        try:
            top_n = int(top_n)
        except ValueError:
            top_n = 20
        if p == "/api/hotspot/full":
            try:
                evidence = app.hotspot_analyzer.get_full_hotspot_evidence_api(
                    top_n=top_n
                )
                self._json(evidence)
            except Exception:
                logging.getLogger(__name__).exception("hotspot full evidence failed")
                self._json({"error": "internal_error"}, 500)
            return True
        if p == "/api/hotspot/summary":
            try:
                summary = app.hotspot_analyzer.get_hotspot_summary_api(top_n=top_n)
                self._json(summary)
            except Exception:
                logging.exception("hotspot summary failed")
                self._json({"error": "internal_error"}, 500)
            return True
        return False


    def _handle_theme_get(self, p, u):
        return handle_theme_get(self, self._runtime(), p, u)

    def _handle_stocks_get(self, p, u):
        """统一个股研究档案：/api/stocks/{code}/profile|research|factors|risk。"""
        from deploy.http_stock_routes import handle_stocks_get

        return handle_stocks_get(self, p, u)

    def _handle_valuation_get(self, p, u):
        """企业估值引擎只读接口。"""
        if not p.startswith("/api/valuation"):
            return False
        q = parse_qs(u.query)
        try:
            from quant.valuation import store as val_store
        except Exception:
            logging.exception("valuation import failed")
            self._json({"error": "valuation_module_unavailable"}, 500)
            return True
        if p == "/api/valuation/runs":
            return _valuation_runs(self, val_store, q)
        if p == "/api/valuation/run":
            # GET 只读：必须带 run_id；新建/计算仅允许 POST
            return _valuation_run(self, val_store, q)
        if p == "/api/valuation/compare":
            # C12-3：两次 run 失效监控（只读）
            return _valuation_compare(self, val_store, q)
        if p == "/api/valuation/param-changes":
            return _valuation_param_changes(self, q)
        if p == "/api/valuation/param-change":
            return _valuation_param_change(self, q)
        return False

    def _handle_capital_flow_get(self, p, u):
        """ETF 净申赎 + 北上/南下资金流向。"""
        if not p.startswith("/api/capital_flow"):
            return False
        from quant.analysis.capital_flow import (
            DEFAULT_WINDOW,
            get_etf,
            get_hsgt,
            get_stockdb_audit,
            get_summary,
        )

        q = parse_qs(u.query)
        window = (q.get("window", [DEFAULT_WINDOW])[0] or DEFAULT_WINDOW).strip().lower()
        try:
            if p == "/api/capital_flow/summary" or p == "/api/capital_flow":
                self._json(get_summary(window=window))
                return True
            if p == "/api/capital_flow/etf":
                code = (q.get("code", [None])[0] or None)
                self._json(get_etf(window=window, code=code))
                return True
            if p.startswith("/api/capital_flow/etf/"):
                code = p.rsplit("/", 1)[-1]
                self._json(get_etf(window=window, code=code))
                return True
            if p == "/api/capital_flow/hsgt":
                self._json(get_hsgt(window=window))
                return True
            if p == "/api/capital_flow/stockdb_audit":
                code = (q.get("code", [None])[0] or None)
                self._json(get_stockdb_audit(code=code, include_series=True))
                return True
        except Exception:
            logging.exception("capital_flow get failed: %s", p)
            self._json({"ok": False, "error": "capital_flow_failed"}, 500)
            return True
        self._json({"error": "unknown_capital_flow_path"}, 404)
        return True

    def _handle_misc_get(self, p, u):
        app = self._runtime()
        if p == "/api/portfolio":
            self._json(app.portfolio_view())
            return True
        if p == "/api/chat_archive":
            self.chat_archive({"action": "list"})
            return True
        if p.startswith("/api/dashboard/"):
            name = p[len("/api/dashboard/"):]
            if not re.fullmatch(r"[0-9A-Za-z_.-]+", name or ""):
                self._err(404)
                return True
            fp = os.path.join(app.DATA, "dashboard", name)
            if os.path.isfile(fp):
                self._file(fp)
            else:
                self._err(404)
            return True
        return False
