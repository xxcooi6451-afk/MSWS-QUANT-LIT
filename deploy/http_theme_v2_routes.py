"""题材雷达 V2 只读 API（P0 主数据 + P1 市场/评分/主线 + P2 结构/候选）。"""
from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import Any
from urllib.parse import parse_qs

from quant.theme.adapters.legacy_adapter import v2_envelope
from quant.theme.master.theme_master import ThemeMasterStore
from quant.theme.master.theme_relation import ThemeRelationStore
from quant.theme.runs.theme_run import ThemeRunStore
from quant.theme.services.p1_analyze import run_p1_and_record
from quant.theme.services.p2_analyze import run_p2_and_record

logger = logging.getLogger(__name__)

# 持续度计算很重；默认首屏跳过，后台可 persist=1 补齐
_PERSIST_SOFT_SEC = float(os.environ.get("VIBE_THEME_PERSIST_SOFT_SEC", "3") or 3)
_P1_CACHE_TTL = float(os.environ.get("VIBE_THEME_P1_CACHE_TTL", "45") or 45)
_P2_CACHE_TTL = float(os.environ.get("VIBE_THEME_P2_CACHE_TTL", "45") or 45)
_PERSIST_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="theme_persist")
_ENV_LOCK = threading.Lock()
_P1_CACHE: dict[str, Any] = {"key": "", "ts": 0.0, "env": None}
_P2_CACHE: dict[str, Any] = {"key": "", "ts": 0.0, "env": None}
_PERSIST_FUTS: dict[str, Future] = {}


def _int_param(query: dict, name: str, default: int) -> int:
    try:
        return int(query.get(name, [default])[0])
    except (TypeError, ValueError):
        return default


def _truthy_param(query: dict, name: str, default: bool = False) -> bool:
    raw = query.get(name, [None])[0]
    if raw is None or raw == "":
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "y", "on")


def _store() -> ThemeMasterStore:
    return ThemeMasterStore()


def _persist_rows_soft(app, *, date: str | None, top_n: int) -> list:
    """带软超时取持续度行；同 key 复用 in-flight Future，超时返回空列表。"""
    key = f"{date or 'latest'}|{min(30, top_n)}"

    def _job() -> list:
        pers = app.theme_radar.get_theme_persistence(
            date=date, n=30, top_n=min(30, top_n)
        )
        return list(pers.get("themes") or pers.get("rows") or [])

    try:
        with _ENV_LOCK:
            fut = _PERSIST_FUTS.get(key)
            if fut is None or fut.done():
                fut = _PERSIST_POOL.submit(_job)
                _PERSIST_FUTS[key] = fut
        return list(fut.result(timeout=max(0.5, _PERSIST_SOFT_SEC)) or [])
    except FuturesTimeout:
        logger.warning(
            "theme persistence soft-timeout after %.1fs (date=%s top_n=%s)",
            _PERSIST_SOFT_SEC,
            date,
            top_n,
        )
        return []
    except Exception:
        logger.exception("persistence attach skipped")
        return []


def _cache_get(slot: dict[str, Any], key: str, ttl: float) -> dict[str, Any] | None:
    with _ENV_LOCK:
        if (
            slot.get("key") == key
            and slot.get("env") is not None
            and time.time() - float(slot.get("ts") or 0) < ttl
        ):
            env = dict(slot["env"])
            env["cached"] = True
            return env
    return None


def _cache_put(slot: dict[str, Any], key: str, env: dict[str, Any]) -> None:
    with _ENV_LOCK:
        slot["key"] = key
        slot["ts"] = time.time()
        slot["env"] = dict(env)


def _master_routes(handler, app, path: str, query: dict) -> bool:
    del app
    if path == "/api/theme/v2/master":
        return _master_list(handler, query)
    if path == "/api/theme/v2/master/coverage":
        return _master_coverage(handler)
    if path.startswith("/api/theme/v2/master/"):
        theme_id = path[len("/api/theme/v2/master/") :].strip("/")
        return _master_one(handler, theme_id)
    if path == "/api/theme/v2/relations":
        return _relations(handler, query)
    if path == "/api/theme/v2/runs":
        return _runs_list(handler, query)
    if path.startswith("/api/theme/v2/runs/"):
        run_id = path[len("/api/theme/v2/runs/") :].strip("/")
        return _run_one(handler, run_id)
    return False


def _p1_routes(handler, app, path: str, query: dict) -> bool:
    if path == "/api/theme/v2/market":
        return _p1_slice(handler, app, query, slice_name="market")
    if path == "/api/theme/v2/heat":
        return _p1_slice(handler, app, query, slice_name="heat")
    if path.startswith("/api/theme/v2/heat/"):
        theme_id = path[len("/api/theme/v2/heat/") :].strip("/")
        return _p1_theme_one(handler, app, query, theme_id, slice_name="heat")
    if path == "/api/theme/v2/mainlines":
        return _p1_slice(handler, app, query, slice_name="mainlines")
    if path.startswith("/api/theme/v2/mainlines/"):
        theme_id = path[len("/api/theme/v2/mainlines/") :].strip("/")
        return _p1_theme_one(handler, app, query, theme_id, slice_name="mainline")
    if path == "/api/theme/v2/lifecycle":
        return _p1_slice(handler, app, query, slice_name="lifecycle")
    if path.startswith("/api/theme/v2/lifecycle/"):
        theme_id = path[len("/api/theme/v2/lifecycle/") :].strip("/")
        return _p1_theme_one(handler, app, query, theme_id, slice_name="lifecycle")
    return False


def _p2_routes(handler, app, path: str, query: dict) -> bool:
    if path.startswith("/api/theme/v2/structure/"):
        theme_id = path[len("/api/theme/v2/structure/") :].strip("/")
        return _p2_structure_one(handler, app, query, theme_id)
    if path == "/api/theme/v2/candidates":
        return _p2_candidates(handler, app, query)
    if path.startswith("/api/theme/v2/candidates/"):
        code = path[len("/api/theme/v2/candidates/") :].strip("/")
        return _p2_candidate_one(handler, app, query, code)
    if path == "/api/theme/v2/risks":
        return _p2_risks(handler, app, query)
    return False


def _p3_routes(handler, app, path: str, query: dict) -> bool:
    if path == "/api/theme/v2/verification":
        return _p3_verification_list(handler, query)
    if path == "/api/theme/v2/verification/sample-report":
        return _p3_sample_report(handler, query)
    if path.startswith("/api/theme/v2/verification/"):
        run_id = path[len("/api/theme/v2/verification/") :].strip("/")
        if run_id and run_id != "run":
            return _p3_verification_one(handler, run_id)
    if path == "/api/theme/v2/dual_track":
        return _p3_dual_track(handler, app, query)
    if path == "/api/theme/v2/report/daily":
        return _p3_daily_report(handler, app, query)
    if path == "/api/theme/v2/events":
        return _p3_events(handler, app, query)
    if path == "/api/theme/v2/events/verify":
        return _p3_events_verify(handler, app, query)
    if path == "/api/theme/v2/reviews":
        return _p3_reviews_list(handler, query)
    if path.startswith("/api/theme/v2/reviews/"):
        run_id = path[len("/api/theme/v2/reviews/") :].strip("/")
        return _p3_review_one(handler, run_id)
    if path == "/api/theme/v2/monitor":
        return _p3_monitor(handler, query)
    if path == "/api/theme/v2/monitor/alert/config":
        return _p3_monitor_alert_config(handler)
    if path == "/api/theme/v2/monitor/alerts":
        return _p3_monitor_alerts_list(handler, query)
    if path == "/api/theme/v2/seed":
        out = _store().seed_from_alias_json()
        handler._json(v2_envelope(out, asof=None, run_id=None, ok=True))
        return True
    return False


def handle_theme_v2_get(handler, app, path: str, url) -> bool:
    """处理 /api/theme/v2/* ；未匹配返回 False。"""
    if not path.startswith("/api/theme/v2"):
        return False
    query = parse_qs(url.query)

    try:
        for route_group in (_master_routes, _p1_routes, _p2_routes, _p3_routes):
            if route_group(handler, app, path, query):
                return True
    except Exception:
        logger.exception("theme v2 GET failed: %s", path)
        handler._json(
            v2_envelope(
                {},
                ok=False,
                errors=["internal_error"],
                quality={"status": "FAIL", "missing_fields": []},
            ),
            500,
        )
        return True

    handler._json(
        v2_envelope({}, ok=False, errors=[f"unknown_path:{path}"]),
        404,
    )
    return True


def _load_p1(app, query: dict) -> dict[str, Any]:
    date = query.get("date", [None])[0]
    top_n = _int_param(query, "top_n", 30)
    # 默认跳过持续度（persist=0）；需要补齐时显式 persist=1
    want_persist = _truthy_param(query, "persist", default=False)
    cache_key = f"p1|{date or 'latest'}|{top_n}|persist={int(want_persist)}"
    hit = _cache_get(_P1_CACHE, cache_key, _P1_CACHE_TTL)
    if hit is not None:
        return hit
    radar = app.theme_radar.get_theme_radar(top_n=top_n, date=date)
    persist_rows = (
        _persist_rows_soft(app, date=date, top_n=top_n) if want_persist else []
    )
    env = run_p1_and_record(radar, persist_rows=persist_rows)
    _cache_put(_P1_CACHE, cache_key, env)
    # 无持续度结果也可复用给同参请求
    if not want_persist:
        _cache_put(_P1_CACHE, f"p1|{date or 'latest'}|{top_n}|persist=0", env)
    return env


def _load_p2(app, query: dict) -> dict[str, Any]:
    date = query.get("date", [None])[0]
    top_n = _int_param(query, "top_n", 30)
    want_persist = _truthy_param(query, "persist", default=False)
    cache_key = f"p2|{date or 'latest'}|{top_n}|persist={int(want_persist)}"
    hit = _cache_get(_P2_CACHE, cache_key, _P2_CACHE_TTL)
    if hit is not None:
        return hit
    radar = app.theme_radar.get_theme_radar(top_n=top_n, date=date)
    persist_rows = (
        _persist_rows_soft(app, date=date, top_n=top_n) if want_persist else []
    )
    pipeline = None
    try:
        if hasattr(app, "get_pipeline_v2"):
            pipeline = app.get_pipeline_v2(date=date)
        elif hasattr(app, "theme_radar") and hasattr(
            app.theme_radar, "get_pipeline_v2"
        ):
            pipeline = app.theme_radar.get_pipeline_v2(date=date)
        elif hasattr(app, "get_theme_pipeline_v2"):
            pipeline = app.get_theme_pipeline_v2(date=date)
    except Exception:
        logger.exception("pipeline_v2 attach skipped")
    env = run_p2_and_record(
        radar, persist_rows=persist_rows, pipeline=pipeline
    )
    _cache_put(_P2_CACHE, cache_key, env)
    return env



def _p2_structure_one(handler, app, query: dict, theme_key: str) -> bool:
    env = _load_p2(app, query)
    structures = (env.get("data") or {}).get("structures") or []
    hit = None
    for s in structures:
        if s.get("theme_id") == theme_key or s.get("theme_name") == theme_key:
            hit = s
            break
    if not hit:
        resolved = _store().resolve(theme_key)
        if resolved:
            tid = resolved.get("theme_id")
            for s in structures:
                if s.get("theme_id") == tid:
                    hit = s
                    break
    if not hit:
        handler._json(
            v2_envelope({}, ok=False, errors=["theme_not_found"]),
            404,
        )
        return True
    handler._json({**env, "data": hit})
    return True


def _p2_candidates(handler, app, query: dict) -> bool:
    env = _load_p2(app, query)
    data = env.get("data") or {}
    rows = list(data.get("candidates") or [])
    channel = (query.get("channel", [None])[0] or "").strip().upper()
    if channel:
        rows = [r for r in rows if r.get("candidate_channel") == channel]
    theme_id = (query.get("theme_id", [None])[0] or "").strip()
    if theme_id:
        rows = [r for r in rows if r.get("theme_id") == theme_id]
    handler._json(
        {
            **env,
            "data": {
                "candidates": rows,
                "n": len(rows),
                "by_channel": (data.get("candidate_pool") or {}).get("by_channel"),
                "risk": data.get("risk"),
            },
        }
    )
    return True


def _p2_candidate_one(handler, app, query: dict, stock_code: str) -> bool:
    env = _load_p2(app, query)
    code = "".join(c for c in stock_code if c.isdigit())[-6:]
    rows = [
        r
        for r in ((env.get("data") or {}).get("candidates") or [])
        if r.get("stock_code") == code
    ]
    if not rows:
        handler._json(
            v2_envelope({}, ok=False, errors=["candidate_not_found"]),
            404,
        )
        return True
    handler._json(
        {
            **env,
            "data": {"stock_code": code, "candidates": rows, "n": len(rows)},
        }
    )
    return True


def _p2_risks(handler, app, query: dict) -> bool:
    env = _load_p2(app, query)
    data = env.get("data") or {}
    handler._json(
        {
            **env,
            "data": {
                "risk": data.get("risk"),
                "market": data.get("market"),
            },
        }
    )
    return True


def _p3_dual_track(handler, app, query: dict) -> bool:
    from quant.theme.services.dual_track import dual_track_envelope

    date = query.get("date", [None])[0]
    top_n = _int_param(query, "top_n", 30)
    radar = app.theme_radar.get_theme_radar(top_n=top_n, date=date)
    persist_rows = _persist_rows_soft(app, date=date, top_n=top_n)
    handler._json(dual_track_envelope(radar, persist_rows=persist_rows))
    return True


def _p3_daily_report(handler, app, query: dict) -> bool:
    from quant.theme.services.daily_report import daily_report_envelope

    date = query.get("date", [None])[0]
    top_n = _int_param(query, "top_n", 30)
    radar = app.theme_radar.get_theme_radar(top_n=top_n, date=date)
    persist_rows = _persist_rows_soft(app, date=date, top_n=top_n)
    pipeline = None
    try:
        if hasattr(app.theme_radar, "get_pipeline_v2"):
            pipeline = app.theme_radar.get_pipeline_v2(date=date)
    except Exception:
        logger.exception("pipeline attach skipped")
    handler._json(
        daily_report_envelope(
            radar, persist_rows=persist_rows, pipeline=pipeline
        )
    )
    return True


def _p3_events(handler, app, query: dict) -> bool:
    from quant.theme.events.theme_event import enrich_event_tree_v2

    date = query.get("date", [None])[0]
    stocks: list = []
    asof = date
    try:
        lb = app.theme_radar.get_lianban_view(date=date)
        stocks = list(lb.get("stocks") or lb.get("stock_ladder") or [])
        asof = lb.get("asof") or lb.get("date") or date
    except Exception:
        logger.exception("lianban for events skipped")
    try:
        tree = app.theme_radar.get_event_tree(date=date)
        # 若已有节点成分，可退化为从 nodes 抽 stocks
        if not stocks:
            for n in tree.get("nodes") or []:
                for s in n.get("stocks") or []:
                    stocks.append(s)
        asof = asof or tree.get("asof") or tree.get("date")
    except Exception:
        logger.exception("legacy event_tree optional")
    out = enrich_event_tree_v2(stocks, asof=str(asof)[:10] if asof else None)
    handler._json(
        v2_envelope(
            out,
            asof=out.get("asof"),
            quality=out.get("quality"),
        )
    )
    return True


def _p3_reviews_list(handler, query: dict) -> bool:
    from quant.theme.master.theme_membership import ThemeMembershipStore
    from quant.theme.review.ai_theme_review import list_pending_reviews

    limit = _int_param(query, "limit", 100)
    tid = (query.get("theme_id", [None])[0] or "").strip() or None
    store = ThemeMembershipStore()
    rows = list_pending_reviews(store, theme_id=tid, limit=limit)
    if not tid:
        rows = store.list_pending(limit=limit)
        rows = [
            r
            for r in rows
            if str(r.get("relation_type") or "").upper() == "AI_CANDIDATE"
            or str(r.get("review_status") or "") in ("DRAFT", "PENDING_REVIEW")
        ]
    handler._json(
        v2_envelope(
            {"reviews": rows, "n": len(rows)},
            quality={"status": "PASS", "missing_fields": [], "stale_sources": []},
        )
    )
    return True


def _p3_review_one(handler, relation_id: str) -> bool:
    from quant.theme.master.theme_membership import ThemeMembershipStore
    from quant.theme.review.ai_theme_review import review_checklist

    row = ThemeMembershipStore().get(relation_id)
    if not row:
        handler._json(
            v2_envelope({}, ok=False, errors=["relation_not_found"]),
            404,
        )
        return True
    handler._json(
        v2_envelope(
            {"relation": row, "checklist": review_checklist(row)},
            quality={"status": "PASS", "missing_fields": [], "stale_sources": []},
        )
    )
    return True


def _p3_monitor(handler, query: dict) -> bool:
    from quant.theme.services.monitor import monitor_envelope

    limit = _int_param(query, "limit", 50)
    handler._json(monitor_envelope(limit=limit))
    return True


def _p3_monitor_alerts_list(handler, query: dict) -> bool:
    from quant.theme.services.ops_alerts import list_alert_history

    limit = _int_param(query, "limit", 20)
    rows = list_alert_history(limit=limit)
    handler._json(
        v2_envelope(
            {"alerts": rows, "n": len(rows)},
            quality={"status": "PASS", "missing_fields": [], "stale_sources": []},
        )
    )
    return True


def _p3_monitor_alert_config(handler) -> bool:
    from quant.theme.services.ops_alerts import validate_alert_config

    cal = validate_alert_config()
    q_status = "PASS" if cal.get("ok") else "WARN"
    handler._json(
        v2_envelope(
            cal,
            quality={
                "status": q_status,
                "missing_fields": list(cal.get("issues") or [])[:10],
                "stale_sources": [],
            },
            warnings=list(cal.get("issues") or []),
            ok=True,
        )
    )
    return True


def _p3_monitor_alert_push(handler, body: dict) -> bool:
    from quant.theme.services.ops_alerts import push_theme_ops_alerts

    out = push_theme_ops_alerts(
        dry_run=bool(body.get("dry_run")),
        force=bool(body.get("force")),
        confirm=body.get("confirm"),
    )
    q_status = "PASS" if out.get("ok") else "WARN"
    handler._json(
        v2_envelope(
            out,
            quality={"status": q_status, "missing_fields": [], "stale_sources": []},
            warnings=(
                []
                if out.get("ok")
                else [str(out.get("reason") or "push_blocked")]
            ),
            ok=bool(out.get("ok")),
        )
    )
    return True


def _p3_events_verify(handler, app, query: dict) -> bool:
    """事件树次日验证（行情侧走 market_bars 重写）。"""
    from quant.theme.events.event_verification import summarize_event_verify
    from quant.theme.events.theme_event import enrich_event_tree_v2

    date = query.get("date", [None])[0]
    source = (query.get("source", ["auto"])[0] or "auto").strip().lower()
    top_n = _int_param(query, "top_n", 12)
    try:
        legacy = app.theme_radar.verify_event_tree_next_session(
            date=date, top_n=top_n, source=source
        )
    except Exception:
        logger.exception("events verify failed")
        handler._json(
            v2_envelope({}, ok=False, errors=["events_verify_failed"]),
            500,
        )
        return True
    # 附 V2 节点 theme_id / evidence
    stocks = []
    stocks.extend(
        {
            "code": s.get("code"),
            "name": s.get("name"),
            "lbts": s.get("lbts"),
            "theme": n.get("label"),
        }
        for n in (legacy.get("nodes") or [])
        for s in ((n.get("verify") or {}).get("stocks") or [])
    )
    tree_v2 = enrich_event_tree_v2(
        stocks, asof=str(legacy.get("asof") or "")[:10] or None
    )
    summary = summarize_event_verify(
        legacy, asof=legacy.get("asof"), event_tree_v2=tree_v2
    )
    handler._json(
        v2_envelope(
            {
                "verify": legacy,
                "summary": summary,
                "data_source": legacy.get("data_source"),
            },
            asof=legacy.get("asof"),
            quality={
                "status": "WARN"
                if legacy.get("status") == "incomplete"
                else "PASS",
                "missing_fields": [],
                "stale_sources": [],
            },
        )
    )
    return True


def _p3_review_submit(handler, body: dict) -> bool:
    from quant.theme.master.theme_membership import ThemeMembershipStore
    from quant.theme.review.ai_theme_review import submit_ai_candidate

    theme_id = str(body.get("theme_id") or "").strip()
    code = str(body.get("stock_code") or body.get("code") or "").strip()
    if not theme_id or not code:
        handler._json(
            v2_envelope({}, ok=False, errors=["theme_id_and_stock_code_required"]),
            400,
        )
        return True
    row = submit_ai_candidate(
        ThemeMembershipStore(),
        theme_id=theme_id,
        stock_code=code,
        confidence=float(body.get("confidence") or 0.5),
        evidence_source=str(body.get("evidence_source") or "ai_mine"),
        evidence_text=str(body.get("evidence_text") or ""),
        asof=body.get("asof"),
    )
    handler._json(
        v2_envelope(
            {"relation": row},
            quality={"status": "PASS", "missing_fields": [], "stale_sources": []},
        )
    )
    return True


def _p3_review_promote(handler, body: dict) -> bool:
    from quant.theme.master.theme_membership import ThemeMembershipStore
    from quant.theme.review.ai_theme_review import promote_ai_relation, review_checklist

    rid = str(body.get("relation_id") or "").strip()
    new_type = str(body.get("relation_type") or body.get("new_relation_type") or "").strip()
    if not rid or not new_type:
        handler._json(
            v2_envelope({}, ok=False, errors=["relation_id_and_relation_type_required"]),
            400,
        )
        return True
    store = ThemeMembershipStore()
    before = store.get(rid)
    cl = review_checklist(before)
    if before and not cl.get("ok"):
        # 证据缺失仍允许人工强制？否：阻塞
        blocked = [b.get("id") for b in cl.get("blocked") or []]
        if "has_evidence" in blocked or "valid_code" in blocked:
            handler._json(
                v2_envelope(
                    {"checklist": cl},
                    ok=False,
                    errors=["checklist_blocked"],
                ),
                400,
            )
            return True
    row = promote_ai_relation(
        store,
        rid,
        new_relation_type=new_type,
        reviewer=str(body.get("reviewer") or ""),
        note=str(body.get("note") or ""),
    )
    handler._json(
        v2_envelope(
            {"relation": row, "checklist": review_checklist(row)},
            quality={"status": "PASS", "missing_fields": [], "stale_sources": []},
        )
    )
    return True


def _p3_review_reject(handler, body: dict) -> bool:
    from quant.theme.master.theme_membership import ThemeMembershipStore
    from quant.theme.review.ai_theme_review import reject_ai_relation

    rid = str(body.get("relation_id") or "").strip()
    if not rid:
        handler._json(
            v2_envelope({}, ok=False, errors=["relation_id_required"]),
            400,
        )
        return True
    row = reject_ai_relation(
        ThemeMembershipStore(),
        rid,
        reviewer=str(body.get("reviewer") or ""),
        note=str(body.get("note") or ""),
    )
    handler._json(
        v2_envelope(
            {"relation": row},
            quality={"status": "PASS", "missing_fields": [], "stale_sources": []},
        )
    )
    return True


def _p3_verification_list(handler, query: dict) -> bool:
    from quant.theme.services.p3_verify import list_verification_runs

    limit = _int_param(query, "limit", 30)
    out = list_verification_runs(limit=limit)
    handler._json(
        v2_envelope(
            out,
            quality={"status": "PASS", "missing_fields": [], "stale_sources": []},
        )
    )
    return True


def _p3_sample_report(handler, query: dict) -> bool:
    from quant.theme.services.p3_verify import long_sample_reconciliation

    limit = _int_param(query, "limit", 200)
    min_samples = _int_param(query, "min_samples", 5)
    out = long_sample_reconciliation(limit=limit, min_samples=min_samples)
    q_status = "PASS" if out.get("ready") else "WARN"
    handler._json(
        v2_envelope(
            out,
            quality={
                "status": q_status,
                "missing_fields": [],
                "stale_sources": [],
            },
            warnings=([] if out.get("ready") else ["sample_n_below_min"]),
            ok=True,
        )
    )
    return True


def _p3_verification_one(handler, run_id: str) -> bool:
    from quant.theme.services.p3_verify import get_run_history

    row = get_run_history(run_id)
    if not row:
        handler._json(
            v2_envelope({}, ok=False, errors=["run_not_found"]),
            404,
        )
        return True
    handler._json(
        v2_envelope(
            {"run": row},
            asof=row.get("asof"),
            run_id=row.get("run_id"),
            quality=row.get("quality")
            or {"status": "PASS", "missing_fields": [], "stale_sources": []},
        )
    )
    return True


def handle_theme_v2_post(handler, app, path: str, body: dict | None = None) -> bool:
    """处理 V2 POST：verification/run、reviews 审核动作。"""
    del app
    if not path.startswith("/api/theme/v2"):
        return False
    try:
        if path == "/api/theme/v2/verification/run":
            return _p3_verification_run(handler, body or {})
        if path == "/api/theme/v2/reviews/submit":
            return _p3_review_submit(handler, body or {})
        if path == "/api/theme/v2/reviews/promote":
            return _p3_review_promote(handler, body or {})
        if path == "/api/theme/v2/reviews/reject":
            return _p3_review_reject(handler, body or {})
        if path == "/api/theme/v2/monitor/alert":
            return _p3_monitor_alert_push(handler, body or {})
        if path == "/api/theme/v2/master/aliases":
            return _master_register_aliases(handler, body or {})
    except PermissionError as e:
        handler._json(
            v2_envelope({}, ok=False, errors=[str(e)]),
            403,
        )
        return True
    except (ValueError, FileNotFoundError) as e:
        handler._json(
            v2_envelope({}, ok=False, errors=[str(e)]),
            400,
        )
        return True
    except Exception:
        logger.exception("theme v2 POST failed: %s", path)
        handler._json(
            v2_envelope(
                {},
                ok=False,
                errors=["internal_error"],
                quality={"status": "FAIL", "missing_fields": []},
            ),
            500,
        )
        return True
    handler._json(
        v2_envelope({}, ok=False, errors=[f"unknown_path:{path}"]),
        404,
    )
    return True


def _p3_verification_run(handler, body: dict) -> bool:
    from quant.theme.services.p3_verify import run_verification_bundle

    asof = str(body.get("asof") or "").strip()
    theme = body.get("theme") or body.get("asof_theme") or {}
    if not asof or not theme:
        handler._json(
            v2_envelope(
                {},
                ok=False,
                errors=["asof_and_theme_required"],
            ),
            400,
        )
        return True
    # future_stocks_by_horizon keys may arrive as str
    raw_fsh = body.get("future_stocks_by_horizon") or {}
    fsh: dict[int, dict] = {}
    if isinstance(raw_fsh, dict):
        for k, v in raw_fsh.items():
            try:
                fsh[int(k)] = v
            except (TypeError, ValueError):
                continue
    env = run_verification_bundle(
        asof=asof,
        run_id=body.get("run_id"),
        asof_theme=theme,
        future_themes=body.get("future_themes"),
        candidates=body.get("candidates"),
        future_stocks_by_horizon=fsh or None,
        asof_risk=body.get("asof_risk") or body.get("risk"),
        future_markets=body.get("future_markets"),
        asof_quality=body.get("quality"),
        market_asof=body.get("market_asof") or body.get("market"),
        record=bool(body.get("record", True)),
    )
    handler._json(env)
    return True


def _mainlines_payload(data: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for theme in data.get("themes") or []:
        mainline = theme.get("mainline") or {}
        rows.append(
            {
                "theme_id": theme.get("theme_id"),
                "theme_name": theme.get("theme_name"),
                "mainline_level": mainline.get("mainline_level"),
                "mainline_level_zh": mainline.get("mainline_level_zh"),
                "lifecycle": mainline.get("lifecycle"),
                "lifecycle_zh": mainline.get("lifecycle_zh"),
                "daily_heat": theme.get("daily_heat_score"),
                "persistence": theme.get("persistence_score"),
                "structure_quality": theme.get("structure_quality_score"),
                "activity_rank": theme.get("activity_rank"),
                "supporting_evidence": mainline.get("supporting_evidence"),
                "contradicting_evidence": mainline.get("contradicting_evidence"),
                "risk_flags": mainline.get("risk_flags"),
                "confidence": mainline.get("confidence"),
            }
        )
    order = {
        "STRENGTHENING": 0,
        "CONFIRMED": 1,
        "DIVERGING": 2,
        "CANDIDATE": 3,
        "DECLINING": 4,
        "POTENTIAL": 5,
        "ENDED": 6,
    }
    rows.sort(
        key=lambda row: (
            order.get(str(row.get("mainline_level")), 9),
            -(row.get("persistence") or 0),
            -(row.get("structure_quality") or 0),
        )
    )
    return {"mainlines": rows}


def _p1_slice(handler, app, query: dict, *, slice_name: str) -> bool:
    env = _load_p1(app, query)
    data = env.get("data") or {}
    if slice_name == "market":
        payload = {"market": data.get("market")}
    elif slice_name == "heat":
        payload = {
            "themes": [
                {
                    "theme_id": t.get("theme_id"),
                    "theme_name": t.get("theme_name"),
                    "daily_heat_score": t.get("daily_heat_score"),
                    "persistence_score": t.get("persistence_score"),
                    "structure_quality_score": t.get("structure_quality_score"),
                    "heat": t.get("heat"),
                    "confidence": t.get("confidence"),
                }
                for t in (data.get("themes") or [])
            ]
        }
    elif slice_name == "mainlines":
        payload = _mainlines_payload(data)
    else:  # lifecycle
        payload = {
            "themes": [
                {
                    "theme_id": t.get("theme_id"),
                    "theme_name": t.get("theme_name"),
                    "lifecycle": (t.get("mainline") or {}).get("lifecycle"),
                    "lifecycle_zh": (t.get("mainline") or {}).get("lifecycle_zh"),
                    "activity_rank": t.get("activity_rank"),
                    "mainline_level": (t.get("mainline") or {}).get("mainline_level"),
                }
                for t in (data.get("themes") or [])
            ]
        }
    handler._json(
        {
            **env,
            "data": payload,
        }
    )
    return True


def _p1_theme_one(
    handler, app, query: dict, theme_key: str, *, slice_name: str
) -> bool:
    env = _load_p1(app, query)
    themes = (env.get("data") or {}).get("themes") or []
    hit = None
    for t in themes:
        if t.get("theme_id") == theme_key or t.get("theme_name") == theme_key:
            hit = t
            break
    if not hit:
        # 尝试主数据名称解析
        resolved = _store().resolve(theme_key)
        if resolved:
            for t in themes:
                if t.get("theme_id") == resolved.get("theme_id"):
                    hit = t
                    break
    if not hit:
        handler._json(
            v2_envelope({}, ok=False, errors=["theme_not_found"]),
            404,
        )
        return True
    if slice_name == "heat":
        payload = {
            "theme_id": hit.get("theme_id"),
            "theme_name": hit.get("theme_name"),
            "daily_heat_score": hit.get("daily_heat_score"),
            "persistence_score": hit.get("persistence_score"),
            "structure_quality_score": hit.get("structure_quality_score"),
            "heat": hit.get("heat"),
            "persistence": hit.get("persistence"),
            "structure_quality": hit.get("structure_quality"),
        }
    elif slice_name == "mainline":
        payload = hit.get("mainline") or {}
    else:
        payload = {
            "theme_id": hit.get("theme_id"),
            "theme_name": hit.get("theme_name"),
            "lifecycle": (hit.get("mainline") or {}).get("lifecycle"),
            "lifecycle_zh": (hit.get("mainline") or {}).get("lifecycle_zh"),
            "activity_rank": hit.get("activity_rank"),
            "mainline": hit.get("mainline"),
        }
    handler._json({**env, "data": payload})
    return True


def _master_list(handler, query: dict) -> bool:
    limit = _int_param(query, "limit", 200)
    st = _store()
    # 首次空库自动种子
    rows = st.list_themes(limit=limit)
    if not rows:
        st.seed_from_alias_json()
        rows = st.list_themes(limit=limit)
    handler._json(
        v2_envelope(
            {"themes": rows, "n": len(rows)},
            quality={"status": "PASS", "missing_fields": [], "stale_sources": []},
        )
    )
    return True


def _master_coverage(handler) -> bool:
    """别名 JSON → theme_id 覆盖率；空库先种子再统计。"""
    st = _store()
    if not st.list_themes(limit=1):
        st.seed_from_alias_json()
    cov = st.alias_coverage_report()
    q_status = "PASS" if cov.get("ok") else "WARN"
    handler._json(
        v2_envelope(
            cov,
            quality={
                "status": q_status,
                "missing_fields": list(cov.get("canonical_missing") or [])[:10],
                "stale_sources": [],
            },
            warnings=(
                []
                if cov.get("ok")
                else [f"unresolved_aliases={cov.get('unresolved_n')}"]
            ),
            ok=True,
        )
    )
    return True


def _master_register_aliases(handler, body: dict) -> bool:
    """运营扩容：登记别名；persist 落盘须 confirm=ALIAS。"""
    st = _store()
    mappings = body.get("aliases") or body.get("mappings") or body.get("items")
    if mappings is None and body.get("alias") and body.get("canonical"):
        mappings = {str(body["alias"]): str(body["canonical"])}
    if not mappings:
        handler._json(
            v2_envelope({}, ok=False, errors=["aliases_required"]),
            400,
        )
        return True
    out = st.register_aliases(
        mappings,
        persist=bool(body.get("persist")),
        confirm=body.get("confirm"),
        reseed=body.get("reseed", True),
    )
    status = 200 if out.get("ok") else 400
    handler._json(
        v2_envelope(
            out,
            quality={
                "status": "PASS" if out.get("ok") else "WARN",
                "missing_fields": [],
                "stale_sources": [],
            },
            warnings=([] if out.get("ok") else [str(out.get("error") or "alias_ops_failed")]),
            errors=([] if out.get("ok") else [str(out.get("error") or "alias_ops_failed")]),
            ok=bool(out.get("ok")),
        ),
        status,
    )
    return True


def _master_one(handler, theme_id: str) -> bool:
    st = _store()
    row = st.get(theme_id)
    if not row:
        # 尝试当名称解析
        row = st.resolve(theme_id)
    if not row:
        handler._json(
            v2_envelope({}, ok=False, errors=["theme_not_found"]),
            404,
        )
        return True
    rel = ThemeRelationStore().list_for(row["theme_id"])
    handler._json(
        v2_envelope(
            {"theme": row, "relations": rel},
            quality={"status": "PASS", "missing_fields": [], "stale_sources": []},
        )
    )
    return True


def _relations(handler, query: dict) -> bool:
    tid = (query.get("theme_id", [None])[0] or "").strip()
    limit = _int_param(query, "limit", 500)
    store = ThemeRelationStore()
    rows = store.list_for(tid, limit=limit) if tid else store.list_all(limit=limit)
    handler._json(
        v2_envelope(
            {"relations": rows, "n": len(rows)},
            quality={"status": "PASS", "missing_fields": [], "stale_sources": []},
        )
    )
    return True


def _runs_list(handler, query: dict) -> bool:
    limit = _int_param(query, "limit", 30)
    rows = ThemeRunStore().list_runs(limit=limit)
    handler._json(
        v2_envelope(
            {"runs": rows, "n": len(rows)},
            quality={"status": "PASS", "missing_fields": [], "stale_sources": []},
        )
    )
    return True


def _run_one(handler, run_id: str) -> bool:
    row = ThemeRunStore().get(run_id)
    if not row:
        handler._json(
            v2_envelope({}, ok=False, errors=["run_not_found"]),
            404,
        )
        return True
    handler._json(
        v2_envelope(
            {"run": row},
            asof=row.get("asof"),
            run_id=row.get("run_id"),
            quality=row.get("quality")
            or {"status": "PASS", "missing_fields": [], "stale_sources": []},
        )
    )
    return True

