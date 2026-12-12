"""统一个股研究档案（方案 P1-04 / 第七章）。

只聚合既有可追溯数据源，不自造评分或买入结论。
研究状态为研究队列分类，≠买入指令。
"""
from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, cast

logger = logging.getLogger(__name__)

_CODE_RE = re.compile(r"^\d{6}$")

# 方案 7.4 结论分类（不允许仅凭综合分自动认定为买入）
RESEARCH_STATUSES = (
    "重点研究",
    "候选观察",
    "等待确认",
    "风险观察",
    "排除",
    "未分类",
)

BarsFn = Callable[[str], list[dict[str, Any]]]


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _norm_code(code: str) -> str:
    digits = "".join(c for c in str(code or "") if c.isdigit())
    return digits[-6:] if len(digits) >= 6 else digits


def _safe_float(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _classify_research_status(
    *,
    candidate: dict[str, Any] | None,
    risk_level: str | None,
    on_ladder: bool,
    zt_n: int,
) -> tuple[str, str]:
    """由既有字段推导研究队列状态；不产生交易指令。"""
    st = str((candidate or {}).get("candidate_status") or "").upper()
    ch = str((candidate or {}).get("candidate_channel") or "").upper()
    risk = str(risk_level or "").upper()

    if "EXCLUDE" in st or "VETO" in st or risk in ("HIGH", "CRITICAL", "FAIL"):
        return "排除", "候选状态/风险否决"
    if "RISK" in st or risk in ("ELEVATED", "WARN"):
        return "风险观察", "风险标记"
    if st in ("CONFIRMED", "APPROVED") or (on_ladder and zt_n >= 2):
        return "重点研究", "候选确认或连板证据"
    if st in ("WATCH", "OBSERVE", "PENDING") or ch:
        return "候选观察", "统一候选池/通道命中"
    if on_ladder or zt_n > 0:
        return "等待确认", "天梯或涨停史，待进一步证据"
    return "未分类", "暂无候选/连板证据"


def _load_theme_base(code: str) -> dict[str, Any]:
    try:
        from deploy.theme_radar import get_stock_themes

        return get_stock_themes(code) or {}
    except Exception:
        logger.exception("stock_dossier theme base failed")
        return {"ok": False, "error": "theme_base_unavailable"}


def _board_rank_pct_from_hy(
    code: str,
    concepts: list[dict[str, Any]],
    *,
    max_members: int = 40,
    budget_sec: float = 1.2,
) -> tuple[float | None, dict[str, Any]]:
    """同行业（HY）近端涨跌分位：0=最弱，1=最强；缺数返回 (None, meta)。"""
    import time

    meta: dict[str, Any] = {"source": None, "peer_n": 0, "hy_name": None, "gap": None}
    code6 = _norm_code(code)
    hy_rows = [
        c for c in concepts
        if isinstance(c, dict) and str(c.get("kind") or "").upper() == "HY"
    ]
    if not hy_rows:
        meta["gap"] = "no_hy_concept"
        return None, meta

    # 优先成员数适中的行业（过小无统计意义，过大拖慢）
    hy_rows.sort(key=lambda c: abs(int(c.get("member_count") or 9999) - 30))
    hy = hy_rows[0]
    concept_id = str(hy.get("concept_id") or "")
    meta["hy_name"] = str(hy.get("name") or concept_id or "") or None
    if not concept_id:
        meta["gap"] = "hy_missing_concept_id"
        return None, meta

    try:
        from deploy.theme_radar import _open_store

        store = _open_store()
        if store is None:
            meta["gap"] = "concept_db_unavailable"
            return None, meta
        try:
            members = list(store.members_of(concept_id) or [])
        finally:
            store.close()
    except Exception as exc:
        meta["gap"] = f"members_of_failed:{exc}"
        logger.debug("board_rank members_of failed code=%s", code6, exc_info=True)
        return None, meta

    peer_codes: list[str] = []
    for m in members:
        if isinstance(m, dict):
            c = _norm_code(str(m.get("code") or ""))
        else:
            c = _norm_code(str(m))
        if len(c) == 6 and c not in peer_codes:
            peer_codes.append(c)
    if code6 not in peer_codes:
        peer_codes.append(code6)
    if len(peer_codes) > max_members:
        # 保留目标股 + 截断其余
        others = [c for c in peer_codes if c != code6][: max_members - 1]
        peer_codes = [code6] + others
    if len(peer_codes) < 3:
        meta["gap"] = "hy_peers_too_few"
        meta["peer_n"] = len(peer_codes)
        return None, meta

    try:
        from quant.data.providers.stockdb_local import (
            connect_rd,
            preflight,
            read_day_bars_native,
        )
    except Exception as exc:
        meta["gap"] = f"stockdb_import:{exc}"
        return None, meta

    ready = preflight()
    if not ready.get("ok"):
        meta["gap"] = "stockdb_not_ready"
        return None, meta

    t0 = time.monotonic()
    pcts: dict[str, float] = {}
    try:
        rd = connect_rd(socket_timeout=2)
    except Exception as exc:
        meta["gap"] = f"stockdb_connect:{exc}"
        return None, meta

    for peer in peer_codes:
        if (time.monotonic() - t0) >= budget_sec:
            meta["gap"] = "board_rank_budget"
            break
        try:
            bars = read_day_bars_native(peer, end="N", limit=3, rd=rd)
        except Exception:
            continue
        if not bars:
            continue
        last = bars[-1]
        pct = _safe_float(last.get("pct_chg"))
        if pct is None and last.get("close") is not None and last.get("pre_close"):
            pre = _safe_float(last.get("pre_close"))
            close = _safe_float(last.get("close"))
            if pre and pre > 0 and close is not None:
                pct = (close / pre - 1.0) * 100.0
        if pct is not None:
            pcts[peer] = pct

    meta["peer_n"] = len(pcts)
    if code6 not in pcts or len(pcts) < 3:
        meta["gap"] = meta.get("gap") or "peer_pct_insufficient"
        return None, meta

    ranked = sorted(pcts.items(), key=lambda kv: kv[1])  # 弱→强
    idx = next(i for i, (c, _) in enumerate(ranked) if c == code6)
    n = len(ranked)
    pct_rank = idx / (n - 1) if n > 1 else 0.5
    meta["source"] = "hy_peers_pct_chg"
    meta["gap"] = None
    return round(max(0.0, min(1.0, pct_rank)), 4), meta


def _theme_context_for_code(
    code: str,
    *,
    concepts: list[dict[str, Any]],
    candidate: dict[str, Any] | None,
) -> dict[str, Any]:
    """只读题材摘要：热度/概念资金/板块分位，缺数降级为空。"""
    gn_names = [
        str(c.get("name") or "").strip()
        for c in concepts
        if str(c.get("kind") or "").upper() == "GN" and str(c.get("name") or "").strip()
    ]
    theme_summary = " / ".join(gn_names[:3]) if gn_names else None
    theme_heat: float | None = None
    theme_fund_flow: float | None = None
    matched_theme: str | None = None

    # 候选附着字段优先（轻量，不触发雷达重算）
    if candidate:
        for key in ("theme_heat", "daily_heat", "daily_heat_score", "heat"):
            if candidate.get(key) is not None:
                theme_heat = _safe_float(candidate.get(key))
                break
        for key in ("theme_fund_flow", "theme_net_inflow", "concept_net_inflow"):
            if candidate.get(key) is not None:
                theme_fund_flow = _safe_float(candidate.get(key))
                break
        if candidate.get("theme_name"):
            matched_theme = str(candidate.get("theme_name"))

    # 缓存雷达榜匹配概念名（失败则跳过）
    if theme_heat is None and gn_names:
        try:
            from deploy.theme_radar import get_theme_radar

            radar = get_theme_radar(top_n=40) or {}
            themes = list(radar.get("themes") or [])
            name_set = {n.lower() for n in gn_names}
            best: dict[str, Any] | None = None
            best_score = -1.0
            for row in themes:
                if not isinstance(row, dict):
                    continue
                nm = str(row.get("name") or row.get("theme_name") or "").strip()
                # 允许子串弱匹配（白酒概念 ⊂ 白酒）
                if (not nm or nm.lower() not in name_set) and not any(
                    nm in g or g in nm for g in gn_names
                ):
                    continue
                sc = _safe_float(
                    row.get("daily_heat_score")
                    if row.get("daily_heat_score") is not None
                    else row.get("score")
                )
                if sc is None:
                    continue
                if sc > best_score:
                    best_score = sc
                    best = row
            if best is not None:
                theme_heat = best_score
                matched_theme = str(
                    best.get("name") or best.get("theme_name") or matched_theme or ""
                ) or matched_theme
                fund = _safe_float(
                    best.get("net_inflow")
                    if best.get("net_inflow") is not None
                    else best.get("main_net")
                )
                if fund is not None and theme_fund_flow is None:
                    theme_fund_flow = fund
        except Exception:
            logger.debug("theme radar heat lookup failed code=%s", code, exc_info=True)

    board_rank_pct = None
    board_rank_meta: dict[str, Any] = {}
    if candidate:
        for key in ("board_rank_pct", "hy_rank_pct", "industry_rank_pct"):
            if candidate.get(key) is not None:
                board_rank_pct = _safe_float(candidate.get(key))
                if board_rank_pct is not None:
                    board_rank_meta = {"source": f"candidate.{key}"}
                break

    if board_rank_pct is None:
        board_rank_pct, board_rank_meta = _board_rank_pct_from_hy(code, concepts)

    if matched_theme and theme_summary and matched_theme not in theme_summary:
        theme_summary = matched_theme + " · " + theme_summary
    elif matched_theme and not theme_summary:
        theme_summary = matched_theme

    out = {
        "theme_heat": theme_heat,
        "theme_fund_flow": theme_fund_flow,
        "board_rank_pct": board_rank_pct,
        "theme_summary": theme_summary,
    }
    if board_rank_meta:
        out["board_rank_meta"] = board_rank_meta
    return out


def load_main_force_theme_context(code: str, *, app: Any = None) -> dict[str, Any]:
    """个股分析 / SIRE 共用：题材+涨停史+板块分位语境（缺数降级）。"""
    code6 = _norm_code(code)
    theme = _load_theme_base(code6)
    concepts = list(theme.get("tdx_concepts") or [])
    candidate = _load_v2_candidate_via_app(app, code6)
    theme_ctx = _theme_context_for_code(code6, concepts=concepts, candidate=candidate)
    theme_ctx.update({
        "code": code6,
        "zt_history": list(theme.get("zt_history") or []),
        "on_ladder": theme.get("on_ladder"),
    })
    return theme_ctx


def _pipeline_from_app(app: Any) -> Any:
    if app is not None and hasattr(app, "theme_radar"):
        radar = app.theme_radar
        if hasattr(radar, "get_theme_pipeline_v2"):
            return radar.get_theme_pipeline_v2()
        if hasattr(radar, "get_pipeline_v2"):
            return radar.get_pipeline_v2()
    from deploy.theme_radar import get_pipeline_v2

    return get_pipeline_v2()


def _candidate_pools(pipe: dict[str, Any]) -> list[Any]:
    pools = []
    for key in ("yj_top", "ej_top", "one_to_two", "two_to_three", "picks"):
        value = pipe.get(key)
        if isinstance(value, list):
            pools.extend(value)
        elif isinstance(value, dict):
            for sub in value.values():
                if isinstance(sub, list):
                    pools.extend(sub)
    return pools


def _pipeline_hit_for_code(pools: list[Any], code: str) -> dict[str, Any] | None:
    for row in pools:
        if not isinstance(row, dict):
            continue
        digits = "".join(
            ch for ch in str(row.get("code") or row.get("stock_code") or "") if ch.isdigit()
        )[-6:]
        if digits == code:
            return {
                "stock_code": code,
                "stock_name": row.get("name") or row.get("stock_name"),
                "candidate_channel": "LIMITUP",
                "candidate_status": "WATCH",
                "stock_role": row.get("role") or row.get("stock_role"),
                "lbts": row.get("lbts") or row.get("max_lbts"),
                "source": "pipeline_v2",
            }
    return None


def _load_pipeline_hit(code: str, app: Any = None) -> dict[str, Any] | None:
    """从连板流水线 V2 命中个股（轻量对照，不作买入依据）。"""
    try:
        pipe = _pipeline_from_app(app)
        if not isinstance(pipe, dict):
            return None
        return _pipeline_hit_for_code(_candidate_pools(pipe), code)
    except Exception:
        logger.debug("pipeline hit lookup failed", exc_info=True)
    return None


def _load_v2_candidate_via_app(app: Any, code: str) -> dict[str, Any] | None:
    """优先 runtime 钩子；否则用流水线命中作轻量候选附着。"""
    if app is not None:
        try:
            if hasattr(app, "theme_v2_candidate"):
                result = app.theme_v2_candidate(code)
                if result:
                    return cast("dict[str, Any] | None", result)
        except Exception:
            logger.debug("theme_v2_candidate failed", exc_info=True)
    return _load_pipeline_hit(code, app=app)


def _load_valuation_latest(code: str) -> dict[str, Any] | None:
    try:
        from quant.valuation import store as val_store

        for row in val_store.list_runs(limit=80):
            sym = str(row.get("symbol") or "").replace(".", "")
            digits = "".join(c for c in sym if c.isdigit())[-6:]
            if digits == code:
                rid = row.get("run_id")
                detail = val_store.load_run(rid) if rid else None
                return {
                    "run_id": rid,
                    "asof": row.get("asof") or row.get("created_at"),
                    "status": row.get("status") or row.get("review_status"),
                    "summary": {
                        "symbol": row.get("symbol"),
                        "model": row.get("model") or row.get("model_code"),
                        "pe": row.get("pe"),
                        "pb": row.get("pb"),
                    },
                    "has_detail": bool(detail),
                    "version": "valuation_store",
                }
    except Exception:
        logger.debug("valuation lookup failed", exc_info=True)
    return None


def _technical_from_bars(bars: list[dict[str, Any]], symbol: str) -> dict[str, Any]:
    if not bars:
        return {
            "status": "empty",
            "observed_at": "",
            "last_close": None,
            "factors": {},
            "structure_hints": {},
            "version": "bars_v1",
        }
    closes = [
        float(b["close"]) for b in bars if b.get("close") is not None
    ]
    last = bars[-1]
    last_close = _safe_float(last.get("close"))
    factors: dict[str, float] = {}
    try:
        from quant.ump.factor_features import compute_factor_series

        series = compute_factor_series(
            bars, ("mom_20", "rsi_14", "vol_20"), symbol=symbol,
        )
        for name, items in series.items():
            if items:
                v = float(items[-1])
                if math.isfinite(v):
                    factors[name] = round(v, 4)
    except Exception:
        logger.debug("factor_series failed", exc_info=True)

    hints: dict[str, Any] = {}
    if len(closes) >= 5:
        high, low, current = max(closes), min(closes), closes[-1]
        pos = (current - low) / (high - low) if high > low else 0.5
        recent = sum(closes[-5:]) / 5
        longer = sum(closes[-20:]) / 20 if len(closes) >= 20 else recent
        hints = {
            "near_high": pos > 0.8,
            "near_low": pos < 0.2,
            "uptrend": recent > longer,
            "range_pos": round(pos, 3),
        }
    return {
        "status": "ok",
        "observed_at": str(last.get("date") or ""),
        "last_close": last_close,
        "bar_n": len(bars),
        "factors": factors,
        "structure_hints": hints,
        "version": "bars_v1",
        "note": "技术结构为价格事实与常用因子截面，非交易信号",
    }


def _fundamentals_snapshot(code: str) -> dict[str, Any]:
    try:
        from quant.data.research import fetch_fundamentals_detailed

        res = fetch_fundamentals_detailed(code)
        if hasattr(res, "to_dict"):
            payload = res.to_dict()
        elif isinstance(res, dict):
            payload = res
        else:
            payload = {
                "status": getattr(res, "status", "unknown"),
                "data": getattr(res, "data", None),
                "observed_at": getattr(res, "observed_at", ""),
                "error": getattr(res, "error", None),
            }
        return {
            "status": payload.get("status") or "ok",
            "observed_at": payload.get("observed_at") or "",
            "data": payload.get("data"),
            "error": payload.get("error"),
            "version": "fundamentals_provider",
        }
    except Exception as exc:
        return {
            "status": "source_unavailable",
            "observed_at": "",
            "data": None,
            "error": str(exc),
            "version": "fundamentals_provider",
        }


def build_stock_dossier(
    code: str,
    *,
    bars_fn: BarsFn | None = None,
    app: Any = None,
    deep_research: bool = False,
) -> dict[str, Any]:
    """构建单股研究档案。

    Parameters
    ----------
    deep_research:
        True 时附加多角色研究报告（可能较慢）；默认 False 只做档案聚合。
    """
    code = _norm_code(code)
    if not _CODE_RE.match(code):
        return {"ok": False, "error": "code 须为 6 位数字"}

    analyzed_at = _now_iso()
    theme = _load_theme_base(code)
    if theme.get("ok") is False and theme.get("error"):
        # 概念库缺失时仍尽量返回壳
        pass

    name = str(theme.get("name") or "")
    market = str(theme.get("market") or "")
    concepts = list(theme.get("tdx_concepts") or [])
    zt_history = list(theme.get("zt_history") or [])
    on_ladder = theme.get("on_ladder")

    gn = [c for c in concepts if str(c.get("kind") or "").upper() == "GN"]
    hy = [c for c in concepts if str(c.get("kind") or "").upper() == "HY"]

    candidate = _load_v2_candidate_via_app(app, code)

    bars: list[dict[str, Any]] = []
    if bars_fn:
        try:
            bars = list(bars_fn(code) or [])
        except Exception:
            logger.debug("bars_fn failed", exc_info=True)

    technical = _technical_from_bars(bars, code)
    financials = _fundamentals_snapshot(code)
    valuation = _load_valuation_latest(code)

    risk_level = None
    if candidate:
        risk_level = candidate.get("risk_level") or candidate.get("risk")
    research_status, status_reason = _classify_research_status(
        candidate=candidate,
        risk_level=str(risk_level) if risk_level is not None else None,
        on_ladder=bool(on_ladder),
        zt_n=len(zt_history),
    )

    theme_ctx = _theme_context_for_code(code, concepts=concepts, candidate=candidate)

    main_force: dict[str, Any] = {}
    try:
        from quant.analysis.main_force_behavior import analyze_main_force_behavior

        main_force = analyze_main_force_behavior(
            code,
            context={
                "code": code,
                "zt_history": zt_history,
                "on_ladder": on_ladder,
                **theme_ctx,
            },
        )
    except Exception as exc:
        logger.debug("main_force_behavior failed", exc_info=True)
        main_force = {
            "ok": False,
            "status": "empty",
            "error": str(exc),
            "primary_behavior": "观望",
            "intent_flag": "NOT_REAL_INTENT",
        }

    mf_status = str(main_force.get("status") or "empty")
    has_candidate_flow = bool(
        candidate
        and (
            (candidate.get("net_inflow") is not None)
            or (candidate.get("fund_score") is not None)
        )
    )
    if mf_status == "ok" or has_candidate_flow:
        capital_status = "ok" if mf_status == "ok" else "partial"
    elif mf_status == "partial":
        capital_status = "partial"
    else:
        capital_status = "empty"

    capital = {
        "status": capital_status,
        "observed_at": analyzed_at,
        "from_candidate": {
            "net_inflow": (candidate or {}).get("net_inflow"),
            "fund_score": (candidate or {}).get("fund_score"),
            "fund_pos_streak": (candidate or {}).get("fund_pos_streak"),
        } if candidate else {},
        "theme_context": theme_ctx,
        "main_force_behavior": main_force,
        "version": "main_force_behavior_v1.7",
        "note": (
            "多维证据：价量+资金(U1)+换手(U2)+题材(U3)+微观懒加载(U4)+轨迹(U5)；"
            "推断≠真实主力意图；StockDB 未就绪时预检短路并提示启动步骤"
        ),
        "intent_flag": "NOT_REAL_INTENT",
    }

    risk = {
        "status": "ok" if (candidate or risk_level) else "empty",
        "level": risk_level or ("ladder" if on_ladder else None),
        "flags": list((candidate or {}).get("risk_flags") or []),
        "hard_gate": research_status in ("排除", "风险观察"),
        "version": "risk_attach_v1",
        "note": "硬门禁仅用于研究队列，不构成下单拦截指令展示",
    }

    events = {
        "status": "ok" if zt_history else "empty",
        "zt_history": zt_history[:12],
        "on_ladder": on_ladder,
        "version": "theme_zt_v1",
    }

    deep: dict[str, Any] | None = None
    if deep_research:
        try:
            from quant.services.multi_role_research import run_research_once

            if bars_fn is None:
                deep = {"ok": False, "error": "bars_fn_required"}
            else:
                deep = run_research_once(code, bars_fn=bars_fn, theme_ctx={})
        except Exception as exc:
            logger.exception("deep research failed")
            deep = {"ok": False, "error": str(exc)}

    dossier = {
        "ok": True,
        "asof": technical.get("observed_at") or analyzed_at[:10],
        "analyzed_at": analyzed_at,
        "version": "stock_dossier_v1",
        "disclaimer": "研究档案与候选状态≠买入指令；结论需人工复核。",
        "profile": {
            "code": code,
            "name": name,
            "market": market,
            "last_price": technical.get("last_close"),
            "asof": technical.get("observed_at") or "",
            "research_status": research_status,
            "research_status_reason": status_reason,
            "risk_status": risk.get("level") or "—",
        },
        "dimensions": {
            "company": {
                "status": "ok" if name else "partial",
                "code": code,
                "name": name,
                "market": market,
                "version": "tdx_stock_master",
                "analyzed_at": analyzed_at,
            },
            "industry_chain": {
                "status": "ok" if hy else "empty",
                "industries": hy[:20],
                "version": "tdx_HY",
                "analyzed_at": analyzed_at,
            },
            "theme_relation": {
                "status": "ok" if (gn or candidate) else "empty",
                "concepts": gn[:30],
                "candidate": candidate,
                "version": "tdx_GN+v2_candidate",
                "analyzed_at": analyzed_at,
            },
            "financials": {**financials, "analyzed_at": analyzed_at},
            "valuation": {
                "status": "ok" if valuation else "empty",
                "latest": valuation,
                "version": "valuation_store",
                "analyzed_at": analyzed_at,
                "note": "无历史估值 run 时为空；请到估值工作台生成",
            },
            "technical": {**technical, "analyzed_at": analyzed_at},
            "capital": {**capital, "analyzed_at": analyzed_at},
            "risk": {**risk, "analyzed_at": analyzed_at},
            "events": {**events, "analyzed_at": analyzed_at},
        },
        "sources": {
            "theme_stock": bool(theme.get("ok", True)),
            "bars": bool(bars),
            "valuation_store": bool(valuation),
            "fundamentals": financials.get("status"),
            "deep_research": bool(deep_research),
        },
    }
    if deep is not None:
        dossier["deep_research"] = deep
    return dossier


def build_stock_profile(code: str, *, bars_fn: BarsFn | None = None, app: Any = None) -> dict[str, Any]:
    """轻量档案：仅 profile + 维度状态摘要。"""
    full = build_stock_dossier(code, bars_fn=bars_fn, app=app, deep_research=False)
    if not full.get("ok"):
        return full
    dims = full.get("dimensions") or {}
    summary = {
        k: {
            "status": (v or {}).get("status"),
            "version": (v or {}).get("version"),
            "analyzed_at": (v or {}).get("analyzed_at"),
        }
        for k, v in dims.items()
    }
    return {
        "ok": True,
        "asof": full.get("asof"),
        "analyzed_at": full.get("analyzed_at"),
        "version": full.get("version"),
        "disclaimer": full.get("disclaimer"),
        "profile": full.get("profile"),
        "dimension_status": summary,
        "research_statuses": list(RESEARCH_STATUSES),
    }


__all__ = [
    "RESEARCH_STATUSES",
    "build_stock_dossier",
    "build_stock_profile",
]
