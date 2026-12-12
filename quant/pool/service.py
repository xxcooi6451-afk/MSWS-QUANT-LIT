import time
from typing import Any, Final

from .filters import apply_filters, validate_filter
from .store import PoolStore

METRICS: Final[tuple[str, ...]] = (
    "total_return", "sharpe", "annual_return", "max_drawdown", "win_rate")


class PoolError(ValueError):
    pass


def _metric_of(result: Any, metric: str) -> float:
    metrics = (result or {}).get("metrics") or {}
    value = metrics.get(metric)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("-inf")


class PoolService:
    def __init__(self, store: PoolStore, backtest_run: Any = None, ctx: Any = None):
        self.store = store
        self._backtest_run = backtest_run
        self.ctx = dict(ctx or {})

    def resolve(self, pool_id: str, save: bool = True) -> dict[str, Any]:
        chain = self.store.chain(pool_id)
        if not chain:
            raise PoolError(f"池不存在: {pool_id}")
        root = chain[0]
        members = list(root.get("members") or [])
        timeline = [{"pool_id": root["id"], "name": root["name"], "in": len(members)}]
        members = apply_filters(members, root.get("filters"), self.ctx)
        timeline[-1]["out"] = len(members)
        for node in chain[1:]:
            before = len(members)
            members = apply_filters(members, node.get("filters"), self.ctx)
            timeline.append({"pool_id": node["id"], "name": node["name"],
                             "in": before, "out": len(members)})
        result = {"members": members, "timeline": timeline, "ts": int(time.time())}
        if save:
            self.store.set_runtime(pool_id, resolved=result)
        return result

    def _members_for(self, pool_id: str, refresh: bool = False) -> tuple[dict[str, Any], list[str]]:
        pool = self.store.get(pool_id)
        if pool is None:
            raise PoolError(f"池不存在: {pool_id}")
        cached = pool.get("resolved")
        if cached and not refresh:
            members = list(cached.get("members") or [])
        else:
            members = list(self.resolve(pool_id, save=True)["members"])
        return pool, members

    def backtest(self, pool_id: str, overrides: dict[str, Any] | None = None,
                 refresh_members: bool = False) -> dict[str, Any]:
        if self._backtest_run is None:
            raise PoolError("未注入回测服务 backtest_run")
        pool, members = self._members_for(pool_id, refresh=refresh_members)
        if not members:
            raise PoolError("池成员为空，无法回测（请先解析池子或补充根池种子）")
        cfg = dict(pool.get("backtest_cfg") or {})
        cfg.update(overrides or {})
        port = {"codes": members,
                "mode": cfg.get("mode", "equal_weight"),
                "lot_size": int(cfg.get("lot_size", 100))}
        if port["mode"] == "alpha_screen":
            port["alpha_ids"] = cfg.get("alpha_ids") or []
            if not port["alpha_ids"]:
                raise PoolError("alpha_screen 模式需要 backtest_cfg.alpha_ids")
            port["top_n"] = int(cfg.get("top_n", 5))
            port["rebalance_every"] = int(cfg.get("rebalance_every", 20))
            if cfg.get("weights"):
                port["weights"] = cfg["weights"]
        elif port["mode"] == "fixed_weight":
            port["weights"] = cfg.get("weights") or {}
        config = {
            "engine_version": "portfolio",
            "portfolio": port,
            "start": cfg.get("start") or "2023-01-01",
            "end": cfg.get("end") or time.strftime("%Y-%m-%d"),
            "cash": float(cfg.get("cash") or 100000),
            "fee_rate": float(cfg.get("fee_rate", 0.0003)),
            "slippage_rate": float(cfg.get("slippage_rate", 0.001)),
            "strategy_name": f"池[{pool['name']}]",
            "strategy_id": f"pool:{pool_id}",
            "universe_id": f"pool:{pool_id}",
            "universe_version": str(pool.get("updated", 0)),
            "data_source": cfg.get("data_source") or None,
        }
        config = {k: v for k, v in config.items() if v is not None}
        result = self._backtest_run(config)
        record = {"run_id": (result or {}).get("id"),
                  "metrics": (result or {}).get("metrics"),
                  "config": {"start": config["start"], "end": config["end"],
                             "mode": port["mode"], "codes": len(members),
                             "alpha_ids": port.get("alpha_ids"),
                             "top_n": port.get("top_n")},
                  "ts": int(time.time())}
        self.store.set_runtime(pool_id, last_backtest=record)
        return {"pool_id": pool_id, "members": len(members),
                "record": record, "result": result}

    def _strategy_candidates(self, grid: dict[str, Any]) -> list[dict[str, Any]]:
        types = grid.get("types") or ["ma_cross"]
        params_grid = grid.get("params_grid") or {}
        keys = sorted(params_grid.keys())

        def expand(index: int, current: dict[str, Any]) -> Any:
            if index == len(keys):
                yield dict(current)
                return
            key = keys[index]
            values = params_grid[key]
            for value in values if isinstance(values, list) else [values]:
                current[key] = value
                yield from expand(index + 1, current)

        combinations = list(expand(0, {})) or [{}]
        return [{"type": strategy_type, "params": params}
                for strategy_type in types for params in combinations]

    def _validate_optimize_grid(self, grid: Any) -> tuple[str, str]:
        if self._backtest_run is None:
            raise PoolError("未注入回测服务 backtest_run")
        if not isinstance(grid, dict) or not grid:
            raise PoolError("grid 不能为空，例如 "
                            "{'kind':'strategy','types':['ma_cross'],"
                            "'params_grid':{'short':[3,5],'long':[10,20]}}")
        kind = grid.get("kind", "strategy")
        if kind not in ("strategy", "alpha"):
            raise PoolError("grid.kind 必须是 'strategy' 或 'alpha'")
        metric = grid.get("metric") or "total_return"
        if metric not in METRICS:
            raise PoolError(f"metric 必须是 {METRICS} 之一")
        return kind, metric

    def _prepare_optimization_context(self, pool_id: str, grid: dict[str, Any],
                                      kind: str, metric: str) -> dict[str, Any]:
        pool, members = self._members_for(pool_id, refresh=bool(grid.get("refresh")))
        if not members:
            raise PoolError("池成员为空，无法优化")
        cfg = dict(pool.get("backtest_cfg") or {})
        return {
            "pool": pool,
            "members": members,
            "kind": kind,
            "metric": metric,
            "start": grid.get("start") or cfg.get("start") or "2023-01-01",
            "end": grid.get("end") or cfg.get("end") or time.strftime("%Y-%m-%d"),
            "cfg": cfg,
        }

    def _score_strategy_candidate(self, candidate: dict[str, Any], codes: list[str],
                                  context: dict[str, Any]) -> tuple[list[float], int]:
        scores: list[float] = []
        successful = 0
        for code in codes:
            try:
                result = self._backtest_run({
                    "code": code, "type": candidate["type"],
                    "params": candidate["params"], "start": context["start"],
                    "end": context["end"], "cash": float(context["cfg"].get("cash") or 100000),
                    "fee_rate": float(context["cfg"].get("fee_rate", 0.0003)),
                    "slippage_rate": float(context["cfg"].get("slippage_rate", 0.001)),
                })
            except Exception:
                continue
            successful += 1
            scores.append(_metric_of(result, context["metric"]))
        return scores, successful

    def _optimize_strategies(self, grid: dict[str, Any],
                             context: dict[str, Any]) -> list[dict[str, Any]]:
        sample = context["members"][:int(grid.get("sample_n", 20))]
        results: list[dict[str, Any]] = []
        for candidate in self._strategy_candidates(grid):
            scores, successful = self._score_strategy_candidate(candidate, sample, context)
            if successful:
                average = sum(score for score in scores if score == score) / successful
                results.append({"candidate": candidate, "metric": average,
                                "n": successful, "metric_name": context["metric"]})
        return results

    def _optimize_alpha_sets(self, grid: dict[str, Any],
                            context: dict[str, Any]) -> list[dict[str, Any]]:
        alpha_sets = grid.get("alpha_sets")
        if not alpha_sets and grid.get("alpha_ids"):
            alpha_sets = [grid["alpha_ids"]]
        if not alpha_sets:
            raise PoolError("alpha 优化需要 alpha_sets（α 组合列表）")
        top_ns = grid.get("top_n") or [int(context["cfg"].get("top_n", 5))]
        if not isinstance(top_ns, list):
            top_ns = [top_ns]

        results: list[dict[str, Any]] = []
        for alpha_set in alpha_sets:
            for top_n in top_ns:
                candidate = {"alpha_ids": list(alpha_set), "top_n": int(top_n)}
                try:
                    result = self.backtest(context["pool"]["id"], overrides={
                        "mode": "alpha_screen", "alpha_ids": list(alpha_set),
                        "top_n": int(top_n), "start": context["start"],
                        "end": context["end"]})
                except Exception as exc:
                    results.append({"candidate": candidate, "error": str(exc)})
                    continue
                results.append({"candidate": candidate, "metric_name": context["metric"],
                                "metric": _metric_of(result["result"], context["metric"]),
                                "run_id": result["record"]["run_id"]})
        return results

    def _select_best_result(self, results: list[dict[str, Any]],
                            metric: str) -> dict[str, Any] | None:
        valid = [result for result in results
                 if result.get("metric") is not None
                 and result["metric"] == result["metric"]
                 and result["metric"] > float("-inf")]
        valid.sort(key=lambda result: result["metric"] if metric != "max_drawdown"
                   else -abs(result["metric"]), reverse=True)
        return valid[0] if valid else None

    def _optimize_meta(self, kind: str, metric: str, best: dict[str, Any] | None,
                       result_count: int) -> dict[str, Any]:
        return {"kind": kind, "metric": metric, "best": best,
                "n_results": result_count, "ts": int(time.time())}

    def _apply_best_candidate(self, pool_id: str, context: dict[str, Any],
                              best: dict[str, Any] | None,
                              apply_best: bool) -> None:
        if not apply_best or not best:
            return
        candidate = best["candidate"]
        if context["kind"] == "strategy":
            self.store.update(pool_id, {"strategy": dict(candidate)})
            return
        new_cfg = dict(context["pool"].get("backtest_cfg") or {})
        new_cfg.update({"mode": "alpha_screen", "alpha_ids": candidate["alpha_ids"],
                        "top_n": candidate["top_n"]})
        self.store.update(pool_id, {"backtest_cfg": new_cfg})

    def optimize(self, pool_id: str, grid: dict[str, Any],
                 apply_best: bool = False) -> dict[str, Any]:
        kind, metric = self._validate_optimize_grid(grid)
        context = self._prepare_optimization_context(pool_id, grid, kind, metric)
        if kind == "strategy":
            results = self._optimize_strategies(grid, context)
        else:
            results = self._optimize_alpha_sets(grid, context)

        best = self._select_best_result(results, metric)
        meta = self._optimize_meta(kind, metric, best, len(results))
        self._apply_best_candidate(pool_id, context, best, apply_best)
        self.store.set_runtime(pool_id, optimize_meta=meta)
        return {"pool_id": pool_id, "members": len(context["members"]),
                "results": results, "best": best,
                "applied": bool(apply_best and best)}

    def sync_from_backtest(self, predict_pool_id: str, backtest_pool_id: str | None = None,
                           include_members: bool = False) -> dict[str, Any]:
        pred = self.store.get(predict_pool_id)
        if pred is None:
            raise PoolError(f"预测池不存在: {predict_pool_id}")
        if pred.get("kind") != "predict":
            raise PoolError("目标池必须是 predict 类型")
        bid = backtest_pool_id or pred.get("linked_pool_id")
        if not bid:
            raise PoolError("未指定回测池（传 backtest_pool_id 或先设置 linked_pool_id）")
        src = self.store.get(bid)
        if src is None or src.get("kind") != "backtest":
            raise PoolError(f"回测池不存在或类型不对: {bid}")
        patch = {"linked_pool_id": bid}
        changed = []
        if src.get("strategy"):
            patch["strategy"] = dict(src["strategy"])
            changed.append("strategy")
        if src.get("filters"):
            patch["filters"] = [dict(item) for item in src["filters"]]
            changed.append("filters")
        if src.get("backtest_cfg"):
            cfg = dict(src["backtest_cfg"])
            for key in ("alpha_ids", "top_n", "mode"):
                if key in cfg:
                    dst = dict(pred.get("backtest_cfg") or {})
                    dst[key] = cfg[key]
                    patch["backtest_cfg"] = dst
            changed.append("backtest_cfg")
        if include_members and src.get("members") and not src.get("parent_id"):
            patch["members"] = list(src["members"])
            changed.append("members")
        updated = self.store.update(predict_pool_id, patch)
        self.store.set_runtime(predict_pool_id, resolved=None)
        optimize_meta = src.get("optimize_meta")
        return {"predict_pool_id": predict_pool_id, "backtest_pool_id": bid,
                "changed": changed, "pool": updated,
                "source_best": (optimize_meta or {}).get("best")}

    def validate(self, pool_id: str) -> dict[str, Any]:
        problems = []
        chain = self.store.chain(pool_id)
        if not chain:
            return {"ok": False, "problems": ["池不存在"]}
        root = chain[0]
        if not root.get("members"):
            problems.append(f"根池[{root['name']}]没有种子成员")
        for node in chain:
            for filter_item in node.get("filters") or []:
                try:
                    validate_filter(filter_item)
                except Exception as exc:
                    problems.append(f"池[{node['name']}]过滤器非法: {exc}")
        return {"ok": not problems, "problems": problems,
                "chain": [node["name"] for node in chain]}
