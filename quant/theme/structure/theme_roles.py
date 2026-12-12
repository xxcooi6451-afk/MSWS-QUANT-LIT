"""个股角色识别（P2）：连板龙头 / 趋势龙头 / 容量中军 / 低位启动 / 补涨 / 产业链核心 / 跟风。

输入为题材成分股特征字典；不依赖实盘行情库，便于单测与 Legacy 适配。
"""
from __future__ import annotations

from typing import Any

ROLE_LIMITUP_LEADER = "LIMITUP_LEADER"
ROLE_TREND_LEADER = "TREND_LEADER"
ROLE_CAPACITY_CORE = "CAPACITY_CORE"
ROLE_LOW_START = "LOW_POSITION_START"
ROLE_CATCHUP = "CATCHUP"
ROLE_CHAIN_CORE = "CHAIN_CORE"
ROLE_FOLLOWER = "FOLLOWER"
ROLE_WEAK_FOLLOWER = "WEAK_FOLLOWER"

ROLE_ZH = {
    ROLE_LIMITUP_LEADER: "连板龙头",
    ROLE_TREND_LEADER: "趋势龙头",
    ROLE_CAPACITY_CORE: "容量中军",
    ROLE_LOW_START: "低位启动股",
    ROLE_CATCHUP: "补涨股",
    ROLE_CHAIN_CORE: "产业链核心股",
    ROLE_FOLLOWER: "普通跟风股",
    ROLE_WEAK_FOLLOWER: "弱势跟风股",
}

# 优先级：越靠前越「核心」
_ROLE_PRIORITY = (
    ROLE_LIMITUP_LEADER,
    ROLE_TREND_LEADER,
    ROLE_CAPACITY_CORE,
    ROLE_CHAIN_CORE,
    ROLE_LOW_START,
    ROLE_CATCHUP,
    ROLE_FOLLOWER,
    ROLE_WEAK_FOLLOWER,
)


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _i(v: Any, default: int = 0) -> int:
    try:
        if v is None or v == "":
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _code(s: dict[str, Any]) -> str:
    digits = "".join(ch for ch in str(s.get("code") or s.get("stock_code") or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else ""


def _amount(s: dict[str, Any]) -> float:
    if s.get("amount_wan") not in (None, ""):
        return _f(s.get("amount_wan"))
    if s.get("amount") not in (None, ""):
        return _f(s.get("amount"))
    if s.get("amount_yi") not in (None, ""):
        return _f(s.get("amount_yi")) * 10000.0
    return 0.0


def _stock_identity(stock: dict[str, Any]) -> dict[str, Any]:
    return {
        "code": _code(stock),
        "name": str(stock.get("name") or stock.get("stock_name") or ""),
        "lbts": _i(stock.get("lbts") or stock.get("lianban") or stock.get("board")),
        "amount": _amount(stock),
        "seal": _f(stock.get("seal_amount") or stock.get("fdje") or stock.get("seal")),
        "turnover": _f(stock.get("turnover_pct") or stock.get("turnover") or stock.get("hsl")),
        "pct_chg": _f(stock.get("pct_chg") or stock.get("change_pct") or stock.get("zf")),
    }


def _stock_features(stock: dict[str, Any]) -> dict[str, Any]:
    return {
        "rs": _f(stock.get("relative_strength") or stock.get("rs") or stock.get("strength")),
        "first_limit_rank": _i(stock.get("first_limit_rank") or stock.get("theme_first_rank"), default=99),
        "days_from_low": _i(stock.get("days_from_low") or stock.get("low_days"), default=99),
        "lag_days": _i(stock.get("lag_days") or stock.get("catchup_lag"), default=0),
        "broke": bool(stock.get("broke") or stock.get("break") or ("炸" in str(stock.get("board_type") or ""))),
        "relation_type": str(stock.get("relation_type") or "").upper(),
        "is_chain_core": bool(stock.get("is_chain_core") or stock.get("chain_core")),
        "ma_align": bool(stock.get("ma_align") or stock.get("trend_ok")),
        "drawdown": _f(stock.get("drawdown") or stock.get("max_dd"), default=1.0),
    }


def _norm_stock(s: dict[str, Any]) -> dict[str, Any]:
    return {**_stock_identity(s), **_stock_features(s)}


def _limitup_role(s, theme_max_lbts, candidates, evidence) -> None:
    if s["lbts"] >= 2 and (
        theme_max_lbts <= 0 or s["lbts"] >= theme_max_lbts
    ) and s["first_limit_rank"] <= 2:
        candidates.append(ROLE_LIMITUP_LEADER)
        evidence.append(f"连板高度 {s['lbts']} 且题材内辨识靠前")
    elif s["lbts"] >= theme_max_lbts >= 2 and s["lbts"] == theme_max_lbts:
        candidates.append(ROLE_LIMITUP_LEADER)
        evidence.append(f"题材最高板 {s['lbts']}")


def _trend_role(s, candidates, evidence) -> None:
    if s["ma_align"] and s["rs"] >= 60 and s["drawdown"] <= 0.18 and s["lbts"] <= 1:
        candidates.append(ROLE_TREND_LEADER)
        evidence.append("均线对齐+相对强度高+回撤可控 → 趋势龙头")
    elif s["rs"] >= 75 and s["pct_chg"] > 0 and s["drawdown"] <= 0.12:
        candidates.append(ROLE_TREND_LEADER)
        evidence.append("强相对强度趋势特征")


def _capacity_role(s, theme_max_lbts, amount_p80, candidates, evidence) -> None:
    if amount_p80 > 0 and s["amount"] >= amount_p80 and s["lbts"] < max(theme_max_lbts, 2):
        candidates.append(ROLE_CAPACITY_CORE)
        evidence.append(f"成交额靠前({s['amount']:.0f}) → 容量中军")
    elif s["amount"] > 0 and s["lbts"] <= 1 and s["turnover"] >= 5 and s["pct_chg"] > 0:
        if s["amount"] >= 5e4:
            candidates.append(ROLE_CAPACITY_CORE)
            evidence.append("大成交承载 → 容量中军")


def _other_roles(s, theme_max_lbts, theme_leader_lag, candidates, evidence) -> None:
    if s["is_chain_core"] or s["relation_type"] in ("MAIN_BUSINESS", "SUPPLY_CHAIN", "BUSINESS"):
        candidates.append(ROLE_CHAIN_CORE)
        evidence.append(f"业务/供应链关系 {s['relation_type'] or 'flag'}")
    if s["days_from_low"] <= 5 and s["pct_chg"] >= 5 and s["lbts"] <= 1 and s["turnover"] >= 3:
        candidates.append(ROLE_LOW_START)
        evidence.append(f"距低点 {s['days_from_low']} 日启动")
    if (
        theme_leader_lag >= 1
        and s["lag_days"] >= 1
        and s["pct_chg"] > 0
        and s["lbts"] < theme_max_lbts
        and ROLE_LIMITUP_LEADER not in candidates
    ):
        candidates.append(ROLE_CATCHUP)
        evidence.append(f"相对龙头滞后 {s['lag_days']} 日响应")
    if s["broke"] or (s["pct_chg"] < 0 and s["turnover"] >= 15) or (s["lbts"] <= 0 and s["pct_chg"] < 3 and s["rs"] < 40):
        candidates.append(ROLE_WEAK_FOLLOWER)
        evidence.append("炸板/高换手弱势或弱响应")


def classify_stock_role(
    stock: dict[str, Any],
    *,
    theme_max_lbts: int = 0,
    theme_leader_lag: int = 0,
    amount_p80: float = 0.0,
) -> dict[str, Any]:
    """单股角色（可叠加证据，主角色取最高优先级）。"""
    s = _norm_stock(stock)
    evidence: list[str] = []
    candidates: list[str] = []

    if not s["code"]:
        return {
            "stock_code": "",
            "stock_role": ROLE_WEAK_FOLLOWER,
            "stock_role_zh": ROLE_ZH[ROLE_WEAK_FOLLOWER],
            "evidence": ["缺少代码"],
            "confidence": 0.2,
        }

    _limitup_role(s, theme_max_lbts, candidates, evidence)
    _trend_role(s, candidates, evidence)
    _capacity_role(s, theme_max_lbts, amount_p80, candidates, evidence)
    _other_roles(s, theme_max_lbts, theme_leader_lag, candidates, evidence)

    if not candidates:
        candidates.append(ROLE_FOLLOWER)
        evidence.append("默认普通跟风")

    # 主角色：优先级最高
    role = min(candidates, key=lambda r: _ROLE_PRIORITY.index(r) if r in _ROLE_PRIORITY else 99)
    conf = 0.55 + 0.1 * min(3, len(evidence))
    if len(candidates) == 1:
        conf += 0.1
    return {
        "stock_code": s["code"],
        "stock_name": s["name"],
        "stock_role": role,
        "stock_role_zh": ROLE_ZH.get(role, role),
        "alt_roles": [r for r in candidates if r != role],
        "evidence": evidence,
        "confidence": round(min(0.95, conf), 3),
        "features": {
            "lbts": s["lbts"],
            "amount": s["amount"],
            "turnover": s["turnover"],
            "pct_chg": s["pct_chg"],
            "rs": s["rs"],
        },
    }


def classify_theme_roles(
    stocks: list[dict[str, Any]] | None,
    *,
    theme_id: str = "",
    theme_name: str = "",
) -> dict[str, Any]:
    """题材内批量角色分配；确保连板龙头唯一（最高板优先）。"""
    rows = [_norm_stock(s) for s in (stocks or [])]
    rows = [r for r in rows if r["code"]]
    max_lb = max((r["lbts"] for r in rows), default=0)
    amounts = sorted((r["amount"] for r in rows if r["amount"] > 0), reverse=True)
    p80 = amounts[max(0, int(len(amounts) * 0.2) - 1)] if amounts else 0.0
    # 龙头启动滞后基准：最高板股视为 0
    leader_lag = 0

    classified: list[dict[str, Any]] = []
    for raw, norm in zip(stocks or [], rows, strict=False):
        if not norm["code"]:
            continue
        merged = dict(raw)
        merged.update({k: norm[k] for k in ("code", "lbts", "amount", "turnover", "pct_chg")})
        classified.append(
            classify_stock_role(
                merged,
                theme_max_lbts=max_lb,
                theme_leader_lag=leader_lag,
                amount_p80=p80,
            )
        )

    _enforce_unique_limitup(classified)

    by_role = _roles_by_role(classified)

    return {
        "theme_id": theme_id,
        "theme_name": theme_name,
        "roles": classified,
        "by_role": by_role,
        "n": len(classified),
        "rule_version": "theme-roles-p2-2026.12",
    }


def _enforce_unique_limitup(classified: list[dict[str, Any]]) -> None:
    limitup = [c for c in classified if c["stock_role"] == ROLE_LIMITUP_LEADER]
    if len(limitup) > 1:
        limitup.sort(
            key=lambda c: (
                -(c.get("features") or {}).get("lbts", 0),
                -(c.get("confidence") or 0),
            )
        )
        keep = limitup[0]["stock_code"]
        for c in classified:
            if c["stock_role"] == ROLE_LIMITUP_LEADER and c["stock_code"] != keep:
                c["stock_role"] = ROLE_FOLLOWER
                c["stock_role_zh"] = ROLE_ZH[ROLE_FOLLOWER]
                c["evidence"] = list(c.get("evidence") or []) + ["降级：连板龙头唯一性"]
                c["alt_roles"] = list(set((c.get("alt_roles") or []) + [ROLE_LIMITUP_LEADER]))



def _roles_by_role(classified: list[dict[str, Any]]) -> dict[str, Any]:
    by_role: dict[str, list[dict[str, Any]]] = {r: [] for r in _ROLE_PRIORITY}
    for c in classified:
        by_role.setdefault(c["stock_role"], []).append(c)
    return {
        k: [{"stock_code": x["stock_code"], "stock_name": x.get("stock_name"), "confidence": x.get("confidence")} for x in v]
        for k, v in by_role.items()
        if v
    }
