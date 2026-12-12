"""Pool actions separated from the POST route compatibility mixin."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def _create(handler, svc, d):
    pool = svc.store.create(
        kind=d.get("kind") or "backtest",
        name=d.get("name"),
        parent_id=d.get("parent_id"),
        members=d.get("members"),
        filters=d.get("filters"),
        strategy=d.get("strategy"),
        backtest_cfg=d.get("backtest_cfg"),
        linked_pool_id=d.get("linked_pool_id"),
        desc=d.get("desc"),
        pool_id=d.get("pool_id") or d.get("id"),
        tags=d.get("tags"),
    )
    return handler._json({"ok": True, "pool": pool})


def _sync_theme_lanes(handler, svc, d):
    """日更题材作战树：连板分板 + 角色 + 生命周期 + 题材周期。"""
    from quant.pool.theme_lanes import sync_theme_lanes

    asof = d.get("asof") or d.get("date") or None
    chain_monitor = bool(d.get("chain_monitor"))
    try:
        state = sync_theme_lanes(
            svc.store, asof=asof, chain_monitor=chain_monitor,
        )
    except Exception:
        logger.exception("sync_theme_lanes failed")
        return handler._err(500, "sync_theme_lanes_failed")
    payload = {
        "asof": state.get("asof"),
        "counts": state.get("counts"),
        "themes": state.get("themes"),
        "path": state.get("path"),
        "intent_flag": state.get("intent_flag"),
        "disclaimer": state.get("disclaimer"),
        "n_stocks": len(state.get("stocks") or {}),
    }
    if state.get("monitor") is not None:
        payload["monitor"] = state.get("monitor")
    return handler._json({"ok": True, "state": payload})


def _import_lianban_backtest(handler, svc, d):
    """近 N 日连板天梯 → 回测根池 + 按日子池。"""
    from quant.pool.lianban_backtest import import_lianban_backtest_pools

    days = int(d.get("days") or 14)
    asof = d.get("asof") or d.get("date") or None
    try:
        result = import_lianban_backtest_pools(
            svc.store, days=days, asof=asof, replace_days=True,
        )
    except ValueError as exc:
        return handler._err(400, str(exc))
    except Exception:
        logger.exception("import_lianban_backtest failed")
        return handler._err(500, "import_lianban_backtest_failed")
    return handler._json({
        "ok": True,
        "root_id": result.get("root_id"),
        "start": result.get("start"),
        "end": result.get("end"),
        "n_days": result.get("n_days"),
        "n_union": result.get("n_union"),
        "day_counts": result.get("day_counts"),
        "created": result.get("created"),
        "updated": result.get("updated"),
    })


def _sync_obs_backtest(handler, svc, d):
    """回测区持续观测：二板/三板累加；N突破从二板观测池筛选。"""
    from quant.pool.obs_backtest import sync_obs_backtest_pools

    days = int(d.get("days") or 14)
    asof = d.get("asof") or d.get("date") or None
    refresh_stats = d.get("refresh_stats")
    if refresh_stats is None:
        refresh_stats = True
    try:
        result = sync_obs_backtest_pools(
            svc.store,
            days=days,
            asof=asof,
            refresh_stats=bool(refresh_stats),
        )
    except ValueError as exc:
        return handler._err(400, str(exc))
    except Exception:
        logger.exception("sync_obs_backtest failed")
        return handler._err(500, "sync_obs_backtest_failed")
    return handler._json(result)


def _load_theme_day(handler, svc, d):
    """选日加载题材推荐 + 板块天梯（有快照则秒切，否则补标签并日更）。"""
    from quant.pool.theme_day import load_or_sync_theme_day

    asof = d.get("asof") or d.get("date")
    if not asof:
        return handler._err(400, "缺少 asof")
    force = bool(d.get("force"))
    try:
        result = load_or_sync_theme_day(svc.store, asof=str(asof), force=force)
    except Exception:
        logger.exception("load_theme_day failed asof=%s", asof)
        return handler._err(500, "load_theme_day_failed")
    return handler._json(result)


def _backfill_theme_days(handler, svc, d):
    """批量补齐近 N 日题材/板块快照。"""
    from quant.pool.theme_day import backfill_theme_days

    days = int(d.get("days") or 14)
    force = bool(d.get("force"))
    try:
        result = backfill_theme_days(svc.store, days=days, force=force)
    except Exception:
        logger.exception("backfill_theme_days failed")
        return handler._err(500, "backfill_theme_days_failed")
    return handler._json(result)


def _theme_trail(handler, svc, d):
    """单题材近 N 日天梯+资金轨迹（变化轴点题材）。"""
    from quant.pool.theme_dynamics import build_theme_trail

    name = d.get("theme_name") or d.get("theme") or d.get("name")
    if not name:
        return handler._err(400, "缺少 theme_name")
    asof = d.get("asof") or d.get("date")
    days = int(d.get("days") or 10)
    try:
        result = build_theme_trail(str(name), asof=asof, days=days)
    except Exception:
        logger.exception("theme_trail failed theme=%s", name)
        return handler._err(500, "theme_trail_failed")
    return handler._json(result)


def _theme_lianban_score(handler, svc, d):
    """题材×连板个股交叉评分（二级分析模块）。"""
    from quant.pool.theme_lianban_score import build_theme_lianban_scores

    asof = d.get("asof") or d.get("date")
    if not asof:
        return handler._err(400, "缺少 asof")
    ensure_theme = d.get("ensure_theme")
    if ensure_theme is None:
        ensure_theme = True
    try:
        result = build_theme_lianban_scores(
            svc.store,
            asof=str(asof),
            ensure_theme=bool(ensure_theme),
        )
    except Exception:
        logger.exception("theme_lianban_score failed asof=%s", asof)
        return handler._err(500, "theme_lianban_score_failed")
    return handler._json(result)


def _refresh_member_stats(handler, svc, d):
    """日更：进入日 + 至今涨跌幅（强制刷新）。"""
    from quant.pool.member_stats import refresh_all_member_stats, refresh_pool_member_stats

    asof = d.get("asof") or d.get("date")
    force = d.get("force")
    if force is None:
        force = True
    pool_id = d.get("id") or d.get("pool_id")
    try:
        if pool_id:
            result = refresh_pool_member_stats(
                svc.store,
                str(pool_id),
                asof=asof,
                force=bool(force),
            )
        else:
            kinds = d.get("kinds")
            if isinstance(kinds, str):
                kinds = [k.strip() for k in kinds.split(",") if k.strip()]
            result = refresh_all_member_stats(
                svc.store,
                asof=asof,
                force=bool(force),
                kinds=tuple(kinds) if kinds else None,
            )
    except Exception:
        logger.exception("refresh_member_stats failed id=%s", pool_id)
        return handler._err(500, "refresh_member_stats_failed")
    return handler._json(result)


def _sync_theme_monitor(handler, svc, d):
    """题材宇宙 → N型/老鸭头监控池（证据驱动，研究投影）。"""
    from quant.pool.theme_monitor import sync_theme_monitor

    asof = d.get("asof") or d.get("date")
    cfg = dict(d.get("cfg") or {})
    if "use_chan" in d:
        cfg["use_chan"] = bool(d.get("use_chan"))
    if d.get("max_scan") is not None:
        cfg["max_scan"] = int(d.get("max_scan"))
    try:
        result = sync_theme_monitor(
            svc.store,
            asof=asof,
            cfg=cfg or None,
            refresh_entry=bool(d.get("refresh_entry", True)),
        )
    except Exception:
        logger.exception("sync_theme_monitor failed asof=%s", asof)
        return handler._err(500, "sync_theme_monitor_failed")
    return handler._json(result)


def _calibrate_theme_monitor(handler, svc, d):
    """监控参数网格校准（只读推荐，不写池）。"""
    from quant.pool.theme_monitor import calibrate_theme_monitor

    asof = d.get("asof") or d.get("date")
    max_scan = int(d.get("max_scan") or 40)
    try:
        result = calibrate_theme_monitor(
            svc.store, asof=asof, max_scan=max_scan,
        )
    except Exception:
        logger.exception("calibrate_theme_monitor failed")
        return handler._err(500, "calibrate_theme_monitor_failed")
    return handler._json(result)


def _refresh_monitor_paper(handler, svc, d):
    """触发池 T+1 纸面观察（研究字段）。"""
    from quant.pool.theme_monitor import refresh_monitor_paper_outcomes

    asof = d.get("asof") or d.get("date")
    stop_pct = float(d.get("stop_pct") if d.get("stop_pct") is not None else -3.0)
    try:
        result = refresh_monitor_paper_outcomes(
            svc.store, asof=asof, stop_pct=stop_pct,
        )
    except Exception:
        logger.exception("refresh_monitor_paper failed")
        return handler._err(500, "refresh_monitor_paper_failed")
    return handler._json(result)


def _update(handler, svc, d):
    pool_id = d.get("id")
    if not pool_id:
        return handler._err(400, "缺少 id")
    fields = (
        "name",
        "parent_id",
        "members",
        "filters",
        "strategy",
        "backtest_cfg",
        "linked_pool_id",
        "desc",
    )
    patch = {field: d[field] for field in fields if field in d}
    pool = svc.store.update(pool_id, patch)
    return handler._json({"ok": True, "pool": pool})


def _delete(handler, svc, d):
    pool_id = d.get("id")
    if not pool_id:
        return handler._err(400, "缺少 id")
    deleted = svc.store.delete(pool_id, cascade=bool(d.get("cascade", True)))
    return handler._json({"ok": True, "deleted": deleted})


def _update_members(handler, svc, d):
    pool_id = d.get("id")
    codes = d.get("codes") or []
    if not pool_id or not codes:
        return handler._err(400, "缺少 id 或 codes")
    pool = svc.store.get(pool_id)
    if not pool:
        return handler._err(404, "池不存在")

    from quant.pool.member_stats import refresh_pool_member_stats
    from quant.pool.store import normalize_codes

    codes = normalize_codes(codes)
    members = list(pool.get("members") or [])
    if d.get("action") == "add_members":
        members = normalize_codes(members + codes)
    else:
        removed = set(codes)
        members = [member for member in members if member not in removed]

    updated = svc.store.update(pool_id, {"members": members})
    # 清空旧解析后立刻日更进入日/至今涨跌
    svc.store.set_runtime(pool_id, resolved=None)
    stats = None
    try:
        stats = refresh_pool_member_stats(
            svc.store,
            pool_id,
            asof=d.get("asof") or d.get("date"),
            force=True,
        )
    except Exception:
        logger.exception("refresh after member update failed id=%s", pool_id)
    return handler._json({
        "ok": True,
        "members": updated["members"],
        "member_stats": stats,
    })


def _run(handler, svc, d):
    pool_id = d.get("id")
    if not pool_id:
        return handler._err(400, "缺少 id")
    return handler._json({"ok": True, **svc.resolve(pool_id)})


def _validate(handler, svc, d):
    pool_id = d.get("id")
    if not pool_id:
        return handler._err(400, "缺少 id")
    return handler._json(svc.validate(pool_id))


def _validate_filter(handler, d):
    from quant.pool import FILTER_TYPES, validate_filter

    for spec in d.get("filters") or []:
        validate_filter(spec)
    return handler._json({"ok": True, "filter_types": FILTER_TYPES})


def _backtest(handler, svc, d):
    pool_id = d.get("id")
    if not pool_id:
        return handler._err(400, "缺少 id")
    result = svc.backtest(
        pool_id,
        overrides=d.get("overrides"),
        refresh_members=bool(d.get("refresh")),
    )
    return handler._json({"ok": True, **result})


def _optimize(handler, svc, d):
    pool_id = d.get("id")
    if not pool_id:
        return handler._err(400, "缺少 id")
    result = svc.optimize(pool_id, d.get("grid") or {}, apply_best=bool(d.get("apply")))
    return handler._json({"ok": True, **result})


def _sync(handler, svc, d):
    pool_id = d.get("id")
    if not pool_id:
        return handler._err(400, "缺少 id（预测池）")
    result = svc.sync_from_backtest(
        pool_id,
        backtest_pool_id=d.get("backtest_pool_id"),
        include_members=bool(d.get("include_members")),
    )
    return handler._json({"ok": True, **result})


def pools_api(handler, app, d):
    svc = app.pool_service()
    action = (d.get("action") or "").strip()
    handlers = {
        "create": _create,
        "update": _update,
        "delete": _delete,
        "add_members": _update_members,
        "remove_members": _update_members,
        "run": _run,
        "validate": _validate,
        "backtest": _backtest,
        "optimize": _optimize,
        "sync": _sync,
        "sync_theme_lanes": _sync_theme_lanes,
        "import_lianban_backtest": _import_lianban_backtest,
        "sync_obs_backtest": _sync_obs_backtest,
        "load_theme_day": _load_theme_day,
        "backfill_theme_days": _backfill_theme_days,
        "theme_trail": _theme_trail,
        "theme_lianban_score": _theme_lianban_score,
        "refresh_member_stats": _refresh_member_stats,
        "sync_theme_monitor": _sync_theme_monitor,
        "calibrate_theme_monitor": _calibrate_theme_monitor,
        "refresh_monitor_paper": _refresh_monitor_paper,
    }
    try:
        from quant.pool import FilterError, PoolError

        if action == "validate_filter":
            return _validate_filter(handler, d)
        action_handler = handlers.get(action)
        if action_handler is None:
            return handler._err(
                400,
                "未知 action，可用: create/update/delete/"
                "add_members/remove_members/run/validate/"
                "backtest/optimize/sync/sync_theme_lanes/"
                "import_lianban_backtest/sync_obs_backtest/load_theme_day/"
                "backfill_theme_days/theme_trail/theme_lianban_score/"
                "refresh_member_stats/sync_theme_monitor/"
                "calibrate_theme_monitor/refresh_monitor_paper",
            )
        return action_handler(handler, svc, d)
    except (PoolError, FilterError, ValueError, KeyError) as exc:
        return handler._err(400, str(exc))
    except Exception:
        logger.exception("pools_api action=%s", action)
        return handler._json({"error": "internal_error"}, 500)
