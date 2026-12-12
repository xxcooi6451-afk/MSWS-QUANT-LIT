"""轻量六维画像 + 动态路由（规则优先，浪 2）。"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from quant.services.stock_research.schema import (
    ROLE_DOMAINS,
    RULE_VERSION,
    empty_role_output,
    normalize_skip_reason,
)

PROFILE_VERSION = "sire_profile_v2"
PROFILE_TTL_DAYS = 1

_DIMS = (
    "enterprise",
    "market_role",
    "trading_structure",
    "capital",
    "valuation",
    "driver",
)


def _eid(bundle: dict[str, Any] | None, asset_id: str) -> list[str]:
    if not isinstance(bundle, dict):
        return []
    by = bundle.get("by_asset") or {}
    eid = by.get(asset_id)
    return [str(eid)] if eid else []


def _item(bundle: dict[str, Any] | None, asset_id: str) -> dict[str, Any]:
    if not isinstance(bundle, dict):
        return {}
    for e in bundle.get("items") or []:
        if isinstance(e, dict) and e.get("asset_id") == asset_id:
            return e
    return {}


def _dim(
    label: str,
    *,
    evidence_ids: list[str] | None = None,
    note: str = "",
) -> dict[str, Any]:
    return {
        "label": label,
        "evidence_ids": list(evidence_ids or []),
        "rule_version": PROFILE_VERSION,
        "note": note,
    }


def profile_stock(
    bundle: dict[str, Any] | None,
    theme_ctx: dict[str, Any] | None = None,
    case: dict[str, Any] | None = None,
    *,
    main_force: dict[str, Any] | None = None,
    valuation: dict[str, Any] | None = None,
    as_of: str | None = None,
) -> dict[str, Any]:
    """六维画像：企业属性 · 市场角色 · 交易结构 · 资金属性 · 估值位置 · 核心驱动。"""
    theme = dict(theme_ctx or {})
    case_d = dict(case or {})
    mf = dict(main_force or {})
    val = dict(valuation or {})
    as_of_s = str(as_of or date.today().isoformat())[:10]
    expires = (date.fromisoformat(as_of_s) + timedelta(days=PROFILE_TTL_DAYS)).isoformat()

    # 企业属性：有基本面 → 财务可见，否则未知
    fund_item = _item(bundle, "fundamentals.basic")
    fund_ok = str(fund_item.get("quality_status") or "") == "ok"
    pe = ((fund_item.get("value") or {}) if fund_item else {}).get("pe")
    enterprise = _dim(
        "financials_visible" if fund_ok else "financials_thin",
        evidence_ids=_eid(bundle, "fundamentals.basic"),
        note=f"PE={pe}" if pe is not None else "",
    )

    # 市场角色
    role = str(
        case_d.get("structure_role")
        or theme.get("structure_role")
        or theme.get("role")
        or "standalone"
    )
    has_theme = bool(
        theme.get("theme_name") or theme.get("theme") or case_d.get("theme_label")
        or theme.get("rank") is not None
    )
    market_role = _dim(
        role if has_theme else "standalone",
        evidence_ids=_eid(bundle, "theme.role"),
        note=str(theme.get("theme_name") or case_d.get("theme_label") or ""),
    )

    # 交易结构：看价格快照
    snap = _item(bundle, "snapshot.price")
    snap_v = dict(snap.get("value") or {}) if snap else {}
    dist = snap_v.get("dist_ma20")
    if isinstance(dist, (int, float)):
        trade_label = "above_ma20" if dist >= 0 else "below_ma20"
    else:
        trade_label = "price_unknown"
    trading = _dim(
        trade_label,
        evidence_ids=_eid(bundle, "snapshot.price") or _eid(bundle, "bars.daily"),
        note=f"dist_ma20={dist}" if dist is not None else "",
    )

    # 资金属性
    if mf.get("ok") and mf.get("primary_behavior"):
        capital = _dim(
            str(mf["primary_behavior"]),
            evidence_ids=_eid(bundle, "capital.main_force"),
            note="NOT_REAL_INTENT",
        )
    else:
        capital = _dim(
            "capital_unknown",
            evidence_ids=_eid(bundle, "capital.main_force"),
            note=str(mf.get("gap") or "主力行为缺失"),
        )

    # 估值位置
    if val.get("ok"):
        method = str(val.get("method") or "valued")
        valuation_dim = _dim(
            method,
            evidence_ids=_eid(bundle, "valuation.summary"),
            note=str((val.get("summary") or {}).get("compute_status") or ""),
        )
    else:
        valuation_dim = _dim(
            "valuation_gap",
            evidence_ids=_eid(bundle, "valuation.summary"),
            note=str(val.get("gap") or "估值缺失"),
        )

    # 核心驱动
    case_type = str(case_d.get("case_type") or "trend")
    if has_theme:
        driver_label = "theme_driven"
    elif case_type in ("event", "event_driven"):
        driver_label = "event_driven"
    elif fund_ok:
        driver_label = "fundamentals_driven"
    else:
        driver_label = "price_driven"
    driver = _dim(
        driver_label,
        evidence_ids=(
            _eid(bundle, "theme.role")
            or _eid(bundle, "news.events")
            or _eid(bundle, "fundamentals.basic")
            or _eid(bundle, "bars.daily")
        ),
        note=case_type,
    )

    dims = {
        "enterprise": enterprise,
        "market_role": market_role,
        "trading_structure": trading,
        "capital": capital,
        "valuation": valuation_dim,
        "driver": driver,
    }
    return {
        "schema_version": PROFILE_VERSION,
        "as_of": as_of_s,
        "expires_at": expires,
        "dimensions": dims,
        "summary_labels": {k: dims[k]["label"] for k in _DIMS},
    }


def _asset_status(bundle: dict[str, Any] | None, asset_id: str) -> str:
    item = _item(bundle, asset_id)
    return str(item.get("quality_status") or "empty")


def route_research(
    profile: dict[str, Any],
    *,
    bundle: dict[str, Any] | None = None,
    case: dict[str, Any] | None = None,
    llm_enabled: bool = False,
    llm_budget: int = 3,
) -> dict[str, Any]:
    """profile → research_type / activated_roles / skipped_roles / questions。"""
    case_d = dict(case or {})
    labels = dict(profile.get("summary_labels") or {})
    dims = dict(profile.get("dimensions") or {})

    primary = str(labels.get("driver") or case_d.get("case_type") or "price_driven")
    secondary = str(labels.get("market_role") or "standalone")
    research_type = {"primary": primary, "secondary": secondary}

    questions = [str(q) for q in (case_d.get("questions") or []) if q]
    if not questions:
        questions = [
            f"核心驱动是否仍是 {primary}？",
            f"市场角色 {secondary} 下的失效条件是什么？",
        ]

    # 规则角色默认全开；适配器角色按数据可用性跳过
    activated: list[str] = ["market", "fundamentals", "macro", "news", "risk"]
    skipped: list[dict[str, str]] = []

    # 题材不适用 → 宏观可降优先级但不跳过；主题适配说明放 skip 元信息
    if labels.get("market_role") == "standalone":
        # 不跳过现有五角色；仅标记 theme 相关适配不适用
        skipped.append({
            "role": "theme_structure",
            "skip_reason": normalize_skip_reason("NOT_APPLICABLE"),
        })

    # 主力
    if labels.get("capital") == "capital_unknown" or _asset_status(
        bundle, "capital.main_force"
    ) != "ok":
        skipped.append({
            "role": "main_force",
            "skip_reason": normalize_skip_reason("DATA_UNAVAILABLE"),
        })
    else:
        activated.append("main_force")

    # 估值
    if labels.get("valuation") == "valuation_gap" or _asset_status(
        bundle, "valuation.summary"
    ) != "ok":
        skipped.append({
            "role": "valuation",
            "skip_reason": normalize_skip_reason("DATA_UNAVAILABLE"),
        })
    else:
        activated.append("valuation")

    # 量化/ML：有 factors.snapshot 才激活（只读投影）
    if _asset_status(bundle, "factors.snapshot") == "ok":
        activated.append("quant_ml")
    else:
        skipped.append({
            "role": "quant_ml",
            "skip_reason": normalize_skip_reason("DATA_UNAVAILABLE"),
        })

    # LLM 预算
    llm_calls_allowed = min(int(llm_budget), 3) if llm_enabled else 0
    llm_mode = "rule_only"
    if llm_enabled:
        llm_mode = "standard" if llm_calls_allowed > 0 else "rule_only_budget_exceeded"
        if llm_calls_allowed <= 0:
            skipped.append({
                "role": "llm_enhancement",
                "skip_reason": normalize_skip_reason("BUDGET_LIMIT"),
            })

    # per-role evidence slice（asset 级别）
    role_evidence: dict[str, list[str]] = {
        "market": ["bars.daily", "snapshot.price"],
        "fundamentals": ["fundamentals.basic"],
        "macro": ["macro.context"],
        "news": ["news.events"],
        "risk": ["quality.coverage", "bars.daily"],
        "main_force": ["capital.main_force"],
        "valuation": ["valuation.summary", "fundamentals.basic"],
        "quant_ml": ["factors.snapshot"],
    }

    role_cards = []
    for role in activated:
        card = empty_role_output(role, status="ACTIVATED")
        card["assigned_questions"] = questions[:2]
        card["evidence_assets"] = role_evidence.get(role, [])
        # 挂证据 id
        eids: list[str] = []
        for aid in card["evidence_assets"]:
            eids.extend(_eid(bundle, aid))
        card["supporting_evidence_ids"] = eids
        if role == "risk":
            # 反方：强制至少声明 opposing 槽位（可空但字段必有）
            card["opposing_evidence_ids"] = eids[:1]
            if not card["opposing_evidence_ids"]:
                card["uncertainty"].append("反向证据缺失")
                card["data_gaps"].append("opposing_evidence_missing")
        role_cards.append(card)

    for sk in skipped:
        card = empty_role_output(sk["role"], status="SKIPPED")
        card["skip_reason"] = sk["skip_reason"]
        card["domain"] = ROLE_DOMAINS.get(sk["role"], sk["role"])
        role_cards.append(card)

    # 校验 skip_reason 枚举
    for sk in skipped:
        sk["skip_reason"] = normalize_skip_reason(sk.get("skip_reason"))

    return {
        "schema_version": RULE_VERSION,
        "research_type": research_type,
        "activated_roles": activated,
        "skipped_roles": skipped,
        "questions": questions,
        "role_evidence": role_evidence,
        "role_cards": role_cards,
        "llm_mode": llm_mode,
        "llm_calls_allowed": llm_calls_allowed,
        "profile_labels": labels,
        "dimension_notes": {
            k: (dims.get(k) or {}).get("note") or "" for k in _DIMS
        },
    }


def fill_adapter_role_cards(
    routing: dict[str, Any] | None,
    *,
    main_force: dict[str, Any] | None = None,
    valuation: dict[str, Any] | None = None,
    quant_ml: dict[str, Any] | None = None,
    snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """用适配器投影填充 ACTIVATED 角色卡的结论/反向/失效（规则，不重算）。"""
    out = dict(routing or {})
    cards = []
    mf = dict(main_force or {})
    val = dict(valuation or {})
    qml = dict(quant_ml or {})
    snap = dict(snapshot or {})
    for card in list(out.get("role_cards") or []):
        if not isinstance(card, dict):
            continue
        c = dict(card)
        role = str(c.get("role") or "")
        status = str(c.get("execution_status") or "")
        if status not in ("ACTIVATED", "COMPLETED", "PARTIAL"):
            cards.append(c)
            continue
        if role == "main_force" and mf.get("ok"):
            behavior = str(mf.get("primary_behavior") or "")
            c["core_conclusion"] = (
                f"主力行为标签 {behavior}（置信{mf.get('confidence') or '—'}）"
                " · 非真实意图"
            )
            c["stance"] = "neutral"
            c["invalidation_conditions"] = [
                "行为标签失效或证据源不可用",
                "不得把资金流当作真实机构持仓",
            ]
            unc = list(c.get("uncertainty") or []) + ["NOT_REAL_INTENT"]
            if mf.get("conflict_note"):
                unc.append(str(mf["conflict_note"])[:120])
            c["uncertainty"] = unc
            answered = []
            if mf.get("summary"):
                answered.append(str(mf["summary"])[:200])
            tfs = mf.get("timeframes") or {}
            if isinstance(tfs, dict) and tfs:
                answered.append(
                    "分周期 "
                    + " / ".join(f"{k}:{v}" for k, v in list(tfs.items())[:5])
                )
            digest = mf.get("layer_digest") if isinstance(mf.get("layer_digest"), dict) else {}
            if digest.get("capital"):
                answered.append("资金 " + str(digest["capital"])[:60])
            if digest.get("turnover"):
                answered.append("换手 " + str(digest["turnover"])[:40])
            if mf.get("trajectory_path"):
                answered.append("轨迹 " + str(mf["trajectory_path"])[:80])
            if answered:
                c["answered_questions"] = answered
        elif role == "valuation" and val.get("ok"):
            bits = [f"方法 {val.get('method') or 'valuation'}"]
            if val.get("pe") is not None:
                bits.append(f"PE {val['pe']}")
            if val.get("pb") is not None:
                bits.append(f"PB {val['pb']}")
            upside = val.get("upside_vs_close")
            if isinstance(upside, (int, float)):
                bits.append(f"相对中枢 {upside * 100:.1f}%")
            c["core_conclusion"] = " · ".join(str(b) for b in bits)
            c["stance"] = "neutral"
            c["invalidation_conditions"] = [
                "估值输入过期或口径变更",
                "价格相对中枢大幅偏离后需重估",
            ]
        elif role == "quant_ml" and qml.get("ok"):
            c["core_conclusion"] = str(qml.get("summary") or "因子截面可用") + " · 非指令"
            c["stance"] = "neutral"
            c["invalidation_conditions"] = [
                "因子截面过期或源 status!=ok",
                "禁止把因子值标成交易概率",
            ]
            c["uncertainty"] = list(c.get("uncertainty") or []) + [
                str(qml.get("disclaimer") or "因子截面只读投影，非交易指令")
            ]
        elif role == "market" and not c.get("core_conclusion"):
            # 轻量：用快照补一句，避免空卡；不重算指标
            cur, ma20 = snap.get("current"), snap.get("ma20")
            if cur is not None and ma20 is not None:
                try:
                    side = "站上" if float(cur) >= float(ma20) else "跌破"
                    c["core_conclusion"] = f"现价 {float(cur):.2f} {side} MA20 {float(ma20):.2f}"
                    c["stance"] = "positive" if side == "站上" else "negative"
                    c["invalidation_conditions"] = [
                        f"收盘跌破 MA20={float(ma20):.2f}"
                        if side == "站上"
                        else f"收盘重新站上 MA20={float(ma20):.2f}"
                    ]
                except (TypeError, ValueError):
                    pass
        cards.append(c)
    out["role_cards"] = cards
    return out


__all__ = [
    "PROFILE_VERSION",
    "fill_adapter_role_cards",
    "profile_stock",
    "route_research",
]
