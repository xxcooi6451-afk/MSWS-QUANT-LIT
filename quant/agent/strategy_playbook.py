"""策略剧本：持续性资格赛 × 结构选股 × T+1 执行 × 研究仅缩放仓位。

分层契约（产品字段）：
- eligibility：L1～L3 资格（资金连续 / 生命周期 asof / 结构角色）
- execution：T+1 竞价高开带 / 半日转弱 / kill（角色差异化阈值）
- research_scale：软立场只调 size_mult，不再硬否决持续题材主链
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass, field
from typing import Any

from quant.agent.research_data import fmt, label, load_playbook, load_t1_ops


def _pb() -> dict[str, Any]:
    data = load_playbook()
    return data if isinstance(data, dict) else {}


def _lifecycle_ok() -> set[str]:
    return {str(x) for x in (_pb().get("lifecycle_ok") or [])}


def _lifecycle_bad() -> set[str]:
    return {str(x) for x in (_pb().get("lifecycle_bad") or [])}


def _role_size() -> dict[str, float]:
    raw = _pb().get("role_size") or {}
    return {str(k): float(v) for k, v in raw.items()}


def _open_gap_table() -> dict[str, dict[str, float]]:
    raw = _pb().get("open_gap") or {}
    out: dict[str, dict[str, float]] = {}
    for role, thr in raw.items():
        if isinstance(thr, dict):
            out[str(role)] = {
                "soft": float(thr.get("soft", 0.05)),
                "hard": float(thr.get("hard", 0.07)),
            }
    return out


def _auction_band() -> dict[str, float]:
    raw = _pb().get("auction_band") or {}
    return {
        "sweet_lo": float(raw.get("sweet_lo", -0.01)),
        "sweet_hi": float(raw.get("sweet_hi", 0.04)),
        "strong_hi": float(raw.get("strong_hi", 0.07)),
    }


def _fund_outflow_hard() -> float:
    return float(_pb().get("fund_outflow_hard", -3.0e8))


def _tier_size() -> dict[str, float]:
    raw = _pb().get("tier_size") or {}
    return {str(k): float(v) for k, v in raw.items()}


_TIER_SIZE: dict[str, float] = _tier_size()


def _take_profit() -> float:
    return float(_pb().get("take_profit", 0.05))


def _stop_mae() -> float:
    return float(_pb().get("stop_mae", -0.06))


def _envelope_min_tradeable() -> float:
    return float(_pb().get("envelope_min_tradeable_pct", 0.02))


def _conflict_binds_to() -> str:
    return str(_pb().get("conflict_binds_to") or "watch")


# 兼容旧模块级名（测试/外部可能仍引用）；启动时从数据文件装入
_LIFECYCLE_OK = _lifecycle_ok()
_LIFECYCLE_BAD = _lifecycle_bad()
_ROLE_SIZE = _role_size()
_OPEN_GAP = _open_gap_table()
_AUCTION_BAND = _auction_band()
_FUND_OUTFLOW_HARD = _fund_outflow_hard()
_TIER_SIZE = _tier_size()


@dataclass
class StrategyGate:
    name: str
    ok: bool
    detail: str
    severity: str = "hard"  # hard | soft
    layer: str = "eligibility"  # eligibility | research_scale | execution

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StrategyPlaybook:
    """可执行策略信封（资格 / 执行 / 研究缩放分离）。"""

    tradeable: bool
    action: str  # enter | reduce | veto | watch
    gates: list[StrategyGate] = field(default_factory=list)
    universe: list[str] = field(default_factory=list)
    universe_roles: dict[str, str] = field(default_factory=dict)
    universe_names: dict[str, str] = field(default_factory=dict)
    primary_code: str = ""
    max_position_pct: float = 0.0
    holding_horizon_days: int = 1
    kill_criteria: str = ""
    entry_rules: list[str] = field(default_factory=list)
    exit_rules: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    soft_stance: str = ""
    mode: str = "theme_structure_t1"
    # 分层产物
    eligibility: dict[str, Any] = field(default_factory=dict)
    execution: dict[str, Any] = field(default_factory=dict)
    research_scale: dict[str, Any] = field(default_factory=dict)
    size_mult: float = 1.0
    one_day_tour: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm_codes(raw: list[Any] | None) -> list[str]:
    out: list[str] = []
    for c in raw or []:
        digits = "".join(ch for ch in str(c) if ch.isdigit())
        code = digits[-6:] if len(digits) >= 6 else ""
        if len(code) == 6 and code not in out:
            out.append(code)
    return out


def trailing_pos_streak(hist: list[Any] | None, i: int | None = None) -> int:
    """截至日 i（含，默认末格）的资金正流入连续日。"""
    hist = list(hist or [])
    if not hist:
        return 0
    end = len(hist) - 1 if i is None else int(i)
    end = min(end, len(hist) - 1)
    s = 0
    for j in range(end, -1, -1):
        v = hist[j]
        if v is None or float(v) <= 0:
            break
        s += 1
    return s


def trailing_true_streak(hist: list[Any] | None, i: int | None = None) -> int:
    hist = list(hist or [])
    if not hist:
        return 0
    end = len(hist) - 1 if i is None else int(i)
    end = min(end, len(hist) - 1)
    s = 0
    for j in range(end, -1, -1):
        if not hist[j]:
            break
        s += 1
    return s


def detect_one_day_tour(
    net_inflow_hist: list[Any] | None,
    *,
    asof_index: int | None = None,
) -> bool:
    """一日游：当日净流入>0 且连续正流入仅 1 日（昨日≤0 或缺失）。"""
    hist = list(net_inflow_hist or [])
    if not hist:
        return False
    i = len(hist) - 1 if asof_index is None else int(asof_index)
    if i < 0 or i >= len(hist):
        return False
    today = hist[i]
    if today is None or float(today) <= 0:
        return False
    return trailing_pos_streak(hist, i) == 1


def open_gap_thresholds(role: str) -> dict[str, float]:
    return dict(_OPEN_GAP.get(role, _OPEN_GAP["standalone"]))


def apply_open_gap_filter(
    open_premium: float | None,
    *,
    role: str = "leader",
) -> tuple[bool, str]:
    """T+1 竞价硬切（旧规则，对照用）。返回 (通过, 原因)。"""
    if open_premium is None:
        return True, "no_open"
    thr = open_gap_thresholds(role)
    op = float(open_premium)
    if op > thr["hard"]:
        return False, f"open>{thr['hard'] * 100:.0f}%_pool"
    if role == "leader" and op > thr["soft"]:
        return False, f"open>{thr['soft'] * 100:.0f}%_leader"
    if role == "core" and op > thr["soft"]:
        return False, f"open>{thr['soft'] * 100:.0f}%_core"
    return True, "pass"


def trailing_neg_fund_streak(hist: list[Any] | None, i: int | None = None) -> int:
    """截至日 i 资金净流出连续日。"""
    hist = list(hist or [])
    if not hist:
        return 0
    end = len(hist) - 1 if i is None else int(i)
    end = min(end, len(hist) - 1)
    s = 0
    for j in range(end, -1, -1):
        v = hist[j]
        if v is None or float(v) >= 0:
            break
        s += 1
    return s


def _fund_proxy_align(
    neg_streak: int,
    fund_pos_streak: int | None,
    fund_score: float | None,
) -> dict[str, Any]:
    if fund_pos_streak is not None:
        try:
            streak = int(fund_pos_streak)
        except (TypeError, ValueError):
            streak = 0
        if streak <= 0:
            return {
                "ok": False,
                "skip": True,
                "size_mult": 0.0,
                "reason": "fund_pos_streak=0",
                "neg_streak": neg_streak,
                "fund_pos_streak": streak,
            }
        if streak == 1:
            return {
                "ok": True,
                "skip": False,
                "size_mult": 0.5,
                "reason": "fund_pos_streak=1",
                "neg_streak": neg_streak,
                "fund_pos_streak": streak,
            }
        return {
            "ok": True,
            "skip": False,
            "size_mult": 1.0,
            "reason": f"fund_pos_streak={streak}",
            "neg_streak": neg_streak,
            "fund_pos_streak": streak,
        }
    if fund_score is not None:
        try:
            fs = float(fund_score)
        except (TypeError, ValueError):
            fs = 50.0
        if fs < 40:
            return {
                "ok": False,
                "skip": True,
                "size_mult": 0.0,
                "reason": f"fund_score={fs:.0f}",
                "neg_streak": neg_streak,
                "fund_score": fs,
            }
        return {
            "ok": True,
            "skip": False,
            "size_mult": 1.0,
            "reason": f"fund_score={fs:.0f}",
            "neg_streak": neg_streak,
            "fund_score": fs,
        }
    return {
        "ok": True,
        "skip": False,
        "size_mult": 1.0,
        "reason": "fund_unknown",
        "neg_streak": neg_streak,
    }


def fund_soft_align(
    net_inflow: float | None,
    *,
    net_inflow_hist: list[Any] | None = None,
    asof_index: int | None = None,
    outflow_hard: float = _FUND_OUTFLOW_HARD,
    fund_pos_streak: int | None = None,
    fund_score: float | None = None,
) -> dict[str, Any]:
    """资金软确认：不改连续度排序，背离时跳过或降仓。

    - 连续流出 ≥2 日 → skip（假连续/退潮）
    - 单日净流入 < outflow_hard（默认 −3 亿）→ skip
    - 单日净流入 < 0 → size_mult×0.5
    - 无净流入时回退 fund_pos_streak / fund_score
    """
    neg_streak = 0
    if net_inflow_hist is not None:
        neg_streak = trailing_neg_fund_streak(net_inflow_hist, asof_index)
    if neg_streak >= 2:
        return {
            "ok": False,
            "skip": True,
            "size_mult": 0.0,
            "reason": f"fund_outflow_streak≥{neg_streak}",
            "neg_streak": neg_streak,
        }
    if net_inflow is None:
        return _fund_proxy_align(neg_streak, fund_pos_streak, fund_score)
    net = float(net_inflow)
    if net < outflow_hard:
        return {
            "ok": False,
            "skip": True,
            "size_mult": 0.0,
            "reason": f"fund_outflow<{outflow_hard / 1e8:.0f}yi",
            "neg_streak": neg_streak,
        }
    if net < 0:
        return {
            "ok": True,
            "skip": False,
            "size_mult": 0.5,
            "reason": "fund_soft_outflow",
            "neg_streak": neg_streak,
        }
    return {
        "ok": True,
        "skip": False,
        "size_mult": 1.0,
        "reason": "fund_aligned",
        "neg_streak": neg_streak,
    }


def continuity_tier(
    *,
    rank: int | None,
    streak: int | None,
    persist_score: float | None,
) -> dict[str, Any]:
    """连续度 A/B/C 档。"""
    r = int(rank) if rank is not None else 99
    s = int(streak or 0)
    p = float(persist_score or 0.0)
    if r <= 5 and s >= 3 and p >= 55:
        tier, mult = "A", _TIER_SIZE["A"]
    elif r <= 10 and s >= 2 and p >= 45:
        tier, mult = "B", _TIER_SIZE["B"]
    elif s >= 2:
        tier, mult = "C", _TIER_SIZE["C"]
    else:
        tier, mult = "C", 0.0
    return {
        "tier": tier,
        "size_mult": mult,
        "rank": r,
        "streak": s,
        "persist_score": p,
    }


def apply_auction_band(
    open_premium: float | None,
    *,
    tier: str = "B",
) -> dict[str, Any]:
    """竞价路径带。返回 ok/mode/reason/size_mult/allow_core_substitute。

    mode: sweet | strong | extreme | weak | no_open
    """
    if open_premium is None:
        return {
            "ok": True,
            "mode": "no_open",
            "reason": "no_open",
            "size_mult": 1.0,
            "allow_core_substitute": False,
        }
    op = float(open_premium)
    lo, hi, hard = (
        _AUCTION_BAND["sweet_lo"],
        _AUCTION_BAND["sweet_hi"],
        _AUCTION_BAND["strong_hi"],
    )
    if op > hard:
        return {
            "ok": False,
            "mode": "extreme",
            "reason": "open>7%_extreme",
            "size_mult": 0.0,
            "allow_core_substitute": False,
        }
    if op > hi:
        # 强开：不追龙头市价；允许中军替代；限价回踩近似→记半仓若用龙头
        return {
            "ok": False,
            "mode": "strong",
            "reason": "open_strong_wait_pullback",
            "size_mult": 0.0,
            "allow_core_substitute": True,
            "leader_limit_size": 0.5,
        }
    if op < lo:
        # hitrate_lift_v1：弱开一律跳过（含 A 档）；半仓试错在近窗验证中劣于硬剔
        return {
            "ok": False,
            "mode": "weak",
            "reason": "weak_open_skip",
            "size_mult": 0.0,
            "allow_core_substitute": False,
        }
    return {
        "ok": True,
        "mode": "sweet",
        "reason": "auction_sweet",
        "size_mult": 1.0,
        "allow_core_substitute": False,
    }


def compute_path_pnl(
    *,
    open_premium: float | None,
    high_premium: float | None,
    low_premium: float | None,
    close_premium: float | None,
    half_day_weak_flag: bool = False,
    take_profit: float = 0.05,
    stop_mae: float = -0.06,
) -> dict[str, Any]:
    """路径收益：MFE 兑现 / MAE 止损 / 半日转弱 / 否则收盘。

    入场近似按开盘价（溢价=open_premium），出场相对昨收再减开盘溢价得实现。
    """
    if open_premium is None or close_premium is None:
        return {"path_pnl": None, "exit": "missing", "ok": False}
    entry = float(open_premium)
    hi = float(high_premium) if high_premium is not None else float(close_premium)
    lo = float(low_premium) if low_premium is not None else float(close_premium)
    cl = float(close_premium)

    # 相对入场（开盘）的盘中极值
    mfe_from_entry = hi - entry
    mae_from_entry = lo - entry

    if half_day_weak_flag and cl < entry:
        # 半日转弱：按开盘与收盘较差者近似（偏保守用收盘）
        return {
            "path_pnl": round(cl - entry, 6),
            "exit": "half_day_weak",
            "ok": True,
            "mfe_from_entry": round(mfe_from_entry, 6),
            "mae_from_entry": round(mae_from_entry, 6),
        }
    if mfe_from_entry >= take_profit:
        return {
            "path_pnl": round(take_profit, 6),
            "exit": "mfe_take",
            "ok": True,
            "mfe_from_entry": round(mfe_from_entry, 6),
            "mae_from_entry": round(mae_from_entry, 6),
        }
    if mae_from_entry <= stop_mae:
        return {
            "path_pnl": round(stop_mae, 6),
            "exit": "mae_stop",
            "ok": True,
            "mfe_from_entry": round(mfe_from_entry, 6),
            "mae_from_entry": round(mae_from_entry, 6),
        }
    return {
        "path_pnl": round(cl - entry, 6),
        "exit": "close",
        "ok": True,
        "mfe_from_entry": round(mfe_from_entry, 6),
        "mae_from_entry": round(mae_from_entry, 6),
    }


def half_day_weak(
    *,
    open_premium: float | None,
    high_premium: float | None,
    close_premium: float | None,
    mid_proxy: float | None = None,
) -> tuple[bool, str]:
    """半日转弱近似：相对开盘回吐且收盘弱于开盘附近。

    mid_proxy 若给定（如 (high+low)/2 相对昨收），优先用；否则用
    close 相对 open 的回撤：close < open 且 high-open 未充分兑现。
    """
    if open_premium is None or close_premium is None:
        return False, "insufficient"
    op = float(open_premium)
    cp = float(close_premium)
    if mid_proxy is not None and float(mid_proxy) < op and cp < op:
        return True, "mid_and_close_below_open"
    # 开盘正溢价后收盘跌破开盘 → 半日转弱
    if op > 0 and cp < op * 0.3:
        return True, "close_gave_back_open"
    if high_premium is not None and float(high_premium) > op + 0.02 and cp < op:
        return True, "failed_breakout"
    return False, "hold"


def _code6(raw: Any) -> str:
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else ""


def _ingest_name_map(dst: dict[str, str], raw: Any) -> None:
    if not isinstance(raw, dict):
        return
    for k, v in raw.items():
        c = _code6(k)
        n = str(v or "").strip()
        if c and n:
            dst[c] = n


def _ingest_primary_name(
    names: dict[str, str],
    theme_ctx: dict[str, Any],
    primary: str,
) -> None:
    primary = _code6(primary) or primary
    for key in ("stock_name", "name"):
        n = str(theme_ctx.get(key) or "").strip()
        if primary and n:
            names.setdefault(primary, n)


def _ingest_leader_names(names: dict[str, str], theme_ctx: dict[str, Any]) -> None:
    leader = theme_ctx.get("leader")
    if isinstance(leader, dict):
        lc = _code6(leader.get("code") or theme_ctx.get("leader_code"))
        ln = str(leader.get("name") or "").strip()
        if lc and ln:
            names.setdefault(lc, ln)
    ln2 = str(theme_ctx.get("leader_name") or "").strip()
    lc2 = _code6(theme_ctx.get("leader_code"))
    if lc2 and ln2:
        names.setdefault(lc2, ln2)


def _ingest_core_names(names: dict[str, str], theme_ctx: dict[str, Any]) -> None:
    for row in list(theme_ctx.get("core") or []) + list(
        theme_ctx.get("core_members") or []
    ):
        if isinstance(row, dict):
            c = _code6(row.get("code"))
            n = str(row.get("name") or "").strip()
            if c and n:
                names.setdefault(c, n)
        elif isinstance(row, str) and _code6(row):
            continue


def _board_names(theme_ctx: dict[str, Any], missing: list[str]) -> dict[str, str]:
    # 日更评分板：同题材/全板名称兜底
    try:
        from quant.analysis.research_daily import load_daily_board

        board = load_daily_board(
            theme_ctx.get("asof"),
            fallback_latest=True,
            enrich_names=True,
        )
    except Exception:
        return {}
    names: dict[str, str] = {}
    for item in (board or {}).get("items") or []:
        c = _code6(item.get("symbol"))
        if not c or c not in missing:
            continue
        n = str(
            item.get("name") or (item.get("theme_ctx") or {}).get("stock_name") or ""
        ).strip()
        if n:
            names.setdefault(c, n)
    return names


def resolve_universe_names(
    universe: list[str],
    *,
    theme_ctx: dict[str, Any] | None = None,
    primary: str = "",
) -> dict[str, str]:
    """从题材上下文 / 日更板补齐结构池代码→名称。"""
    theme_ctx = dict(theme_ctx or {})
    names: dict[str, str] = {}
    for key in ("stock_names", "universe_names", "name_map", "member_names"):
        _ingest_name_map(names, theme_ctx.get(key))
    _ingest_primary_name(names, theme_ctx, primary)
    _ingest_leader_names(names, theme_ctx)
    _ingest_core_names(names, theme_ctx)

    missing = [c for c in universe if c and not names.get(c)]
    if missing:
        for code, name in _board_names(theme_ctx, missing).items():
            names.setdefault(code, name)
    return {c: names[c] for c in universe if names.get(c)}


def _core_codes(theme_ctx: dict[str, Any]) -> list[str]:
    # core 可能是代码列表，也可能是 {code,name} 行
    raw_core = theme_ctx.get("core") or theme_ctx.get("core_codes") or []
    if any(isinstance(r, dict) for r in raw_core):
        return _norm_codes(
            [r.get("code") if isinstance(r, dict) else r for r in raw_core]
        )
    return _norm_codes(raw_core)


def _append_role_codes(
    universe: list[str],
    roles: dict[str, str],
    codes: list[str],
    role: str,
) -> None:
    for code in codes:
        if code not in universe:
            universe.append(code)
            roles.setdefault(code, role)


def _trim_universe(
    universe: list[str],
    roles: dict[str, str],
    primary: str,
    max_core: int,
) -> list[str]:
    if roles.get(primary) == "follower":
        return [primary]
    head = [universe[0]] if universe else []
    rest = [c for c in universe[1:] if roles.get(c) != "follower"][
        : max(0, int(max_core))
    ]
    return head + rest


def build_structure_universe(
    symbol: str,
    *,
    theme_ctx: dict[str, Any] | None = None,
    case: dict[str, Any] | None = None,
    max_core: int = 2,
) -> tuple[list[str], dict[str, str]]:
    """结构池：龙头+≤max_core 中军；跟风默认不进。"""
    theme_ctx = dict(theme_ctx or {})
    case = dict(case or {})
    roles: dict[str, str] = {}

    leader = str(theme_ctx.get("leader_code") or "").strip()
    if not leader and isinstance(theme_ctx.get("leader"), dict):
        leader = str((theme_ctx.get("leader") or {}).get("code") or "")
    leader = _code6(leader)
    core = _core_codes(theme_ctx)
    tradeable = _norm_codes(
        theme_ctx.get("universe_tradeable") or theme_ctx.get("universe")
    )

    universe: list[str] = []
    if leader and len(leader) == 6:
        universe.append(leader)
        roles[leader] = "leader"
    _append_role_codes(universe, roles, core, "core")
    _append_role_codes(universe, roles, tradeable, "core")

    primary = _code6(symbol) or symbol
    if primary and primary not in universe:
        universe.insert(0, primary)
    roles.setdefault(primary, str(case.get("structure_role") or "standalone"))
    universe = _trim_universe(universe, roles, primary, max_core)
    return universe, roles


def _one_day_tour(theme_ctx: dict[str, Any]) -> bool:
    one_day = bool(
        theme_ctx.get("one_day_tour") is True
        or theme_ctx.get("one_day_chase") is True
        or str(theme_ctx.get("continuation_verdict") or "") == "一日游"
    )
    # hist asof 推断
    if not one_day and theme_ctx.get("net_inflow_hist") is not None:
        asof_i = theme_ctx.get("asof_index")
        one_day = detect_one_day_tour(
            theme_ctx.get("net_inflow_hist"),
            asof_index=int(asof_i) if asof_i is not None else None,
        )
    return one_day


def _fund_continuity_gate(theme_ctx: dict[str, Any]) -> StrategyGate:
    one_day = _one_day_tour(theme_ctx)
    if one_day:
        return StrategyGate(
            "fund_continuity",
            False,
            "资金一日游 → 否决追高（永不进可交易池）",
            "hard",
            "eligibility",
        )

    fund_streak = theme_ctx.get("fund_pos_streak")
    fund_score = theme_ctx.get("fund_score")
    if fund_streak is None and theme_ctx.get("net_inflow_hist") is not None:
        asof_i = theme_ctx.get("asof_index")
        fund_streak = trailing_pos_streak(
            theme_ctx.get("net_inflow_hist"),
            int(asof_i) if asof_i is not None else None,
        )
    if fund_streak is not None:
        try:
            streak = int(fund_streak)
        except (TypeError, ValueError):
            streak = 0
        if streak <= 0:
            return StrategyGate(
                "fund_continuity",
                False,
                f"资金正流入连续日={streak} → 否决",
                "hard",
                "eligibility",
            )
        if streak == 1:
            return StrategyGate(
                "fund_continuity",
                True,
                "资金正流入仅 1 日 → 软警告（防追高）",
                "soft",
                "eligibility",
            )
        return StrategyGate(
            "fund_continuity",
            True,
            f"资金正流入连续 {streak} 日",
            "soft",
            "eligibility",
        )
    if fund_score is not None:
        try:
            fs = float(fund_score)
        except (TypeError, ValueError):
            fs = 50.0
        if fs < 40:
            return StrategyGate(
                "fund_continuity",
                False,
                f"fund_score={fs:.0f}<40 → 资金确认不足",
                "hard",
                "eligibility",
            )
        return StrategyGate(
            "fund_continuity",
            True,
            f"fund_score={fs:.0f}",
            "soft",
            "eligibility",
        )
    return StrategyGate(
        "fund_continuity",
        True,
        "无资金连续性字段 → 跳过",
        "soft",
        "eligibility",
    )


def _lifecycle_gate(case: dict[str, Any], theme_ctx: dict[str, Any]) -> StrategyGate:
    life = str(
        case.get("lifecycle")
        or theme_ctx.get("lifecycle")
        or theme_ctx.get("lifecycle_zh")
        or ""
    )
    if not life:
        return StrategyGate(
            "lifecycle",
            True,
            "无题材生命周期（独立票）→ 跳过门控",
            "soft",
            "eligibility",
        )
    if life in _LIFECYCLE_BAD:
        return StrategyGate(
            "lifecycle",
            False,
            f"生命周期={life}（退潮/分歧）→ 硬否决",
            "hard",
            "eligibility",
        )
    if life in _LIFECYCLE_OK:
        return StrategyGate(
            "lifecycle",
            True,
            f"生命周期={life} 允许开仓",
            "hard",
            "eligibility",
        )
    return StrategyGate(
        "lifecycle",
        True,
        f"生命周期={life} 未识别，降级为软通过",
        "soft",
        "eligibility",
    )


def _structure_role_gate(
    case: dict[str, Any],
    theme_ctx: dict[str, Any],
) -> StrategyGate:
    role = str(
        case.get("structure_role") or theme_ctx.get("structure_role") or "standalone"
    )
    if role == "follower":
        return StrategyGate(
            "structure_role",
            False,
            "跟风股默认否决（仅研究、不进结构池主仓）",
            "hard",
            "eligibility",
        )
    if role in ("leader", "core"):
        return StrategyGate(
            "structure_role",
            True,
            f"结构角色={role} 可进交易池",
            "hard",
            "eligibility",
        )
    return StrategyGate(
        "structure_role",
        True,
        "无题材结构（standalone）→ 单票模式",
        "soft",
        "eligibility",
    )


def evaluate_eligibility_gates(
    *,
    case: dict[str, Any] | None = None,
    theme_ctx: dict[str, Any] | None = None,
) -> list[StrategyGate]:
    """L1～L3 资格硬门控（不含研究软立场）。"""
    case = dict(case or {})
    theme_ctx = dict(theme_ctx or {})
    gates = [_fund_continuity_gate(theme_ctx)]

    gates.append(_lifecycle_gate(case, theme_ctx))

    gates.append(_structure_role_gate(case, theme_ctx))

    return gates


def evaluate_research_scale(
    soft_stance: str,
) -> tuple[list[StrategyGate], float, str]:
    """研究只缩放仓位。返回 (gates, size_mult, scale_action)。

    scale_action: full | reduce | light | watch
    """
    stance = str(soft_stance or "")
    gates: list[StrategyGate] = []
    if stance == "negative":
        gates.append(
            StrategyGate(
                "research_scale",
                True,
                "研究软立场=偏空 → 仓位×0.4（仅缩放，不再硬否决）",
                "soft",
                "research_scale",
            )
        )
        return gates, 0.4, "light"
    if stance == "not_ready":
        gates.append(
            StrategyGate(
                "research_scale",
                True,
                "证据不足/未就绪 → 观望不进执行",
                "soft",
                "research_scale",
            )
        )
        return gates, 0.0, "watch"
    if stance == "conflict":
        bind = _conflict_binds_to()
        if bind == "watch":
            gates.append(
                StrategyGate(
                    "research_conflict",
                    True,
                    "分轨冲突未收口 → 强制观望（禁止 executable，冲突须先落到动作）",
                    "soft",
                    "research_scale",
                )
            )
            return gates, 0.0, "watch"
        gates.append(
            StrategyGate(
                "research_conflict",
                True,
                "分轨冲突 → 仓位×0.5（≤5% 试错）",
                "soft",
                "research_scale",
            )
        )
        return gates, 0.5, "reduce"
    if stance == "positive":
        gates.append(
            StrategyGate(
                "research_stance",
                True,
                "研究软立场偏多 → 满策略仓位",
                "soft",
                "research_scale",
            )
        )
        return gates, 1.0, "full"
    gates.append(
        StrategyGate(
            "research_stance",
            True,
            f"研究软立场={stance or 'neutral'} → 轻仓观望",
            "soft",
            "research_scale",
        )
    )
    return gates, 0.3, "watch"


def evaluate_gates(
    *,
    soft_stance: str,
    case: dict[str, Any] | None = None,
    theme_ctx: dict[str, Any] | None = None,
) -> list[StrategyGate]:
    """兼容旧接口：资格门控 + 研究缩放门控。"""
    gates = evaluate_eligibility_gates(case=case, theme_ctx=theme_ctx)
    research_gates, _, _ = evaluate_research_scale(soft_stance)
    gates.extend(research_gates)
    return gates


def _t1_context(
    *,
    role: str,
    tier: str,
    action: str,
    horizon: int,
    kill: str,
    max_position_pct: float,
    size_mult: float,
    band: dict[str, float],
    take_profit: float,
    stop_mae: float,
) -> dict[str, Any]:
    return {
        "role_zh": label("role", role, default=role or "独立"),
        "tier": str(tier or "B").upper(),
        "action": str(action or ""),
        "pos_txt": f"{max(0.0, float(max_position_pct or 0.0)) * 100:.0f}%",
        "size_mult": f"{float(size_mult or 0):.2f}",
        "sweet_lo": int(band["sweet_lo"] * 100),
        "sweet_hi": int(band["sweet_hi"] * 100),
        "hard_pct": int(band["strong_hi"] * 100),
        "horizon": int(horizon),
        "kill": str(kill or "主题退潮或跌破题材龙头同日低点"),
        "take_profit_pct": f"{take_profit * 100:.0f}",
        "stop_mae_pct": f"{stop_mae * 100:.0f}",
    }


def _t1_pre_steps(
    pre_tpl: dict[str, Any],
    ctx: dict[str, Any],
    action: str,
    pos_pct: float,
) -> list[str]:
    steps = [fmt(s, **ctx) for s in (pre_tpl.get("steps") or [])]
    if action in ("veto", "watch") or pos_pct <= 0:
        steps.append(fmt(pre_tpl.get("if_not_tradeable") or "", **ctx))
    elif action == "reduce":
        steps.append(fmt(pre_tpl.get("if_reduce") or "", **ctx))
    return [step for step in steps if step]


def _t1_auction_steps(
    auction_tpl: dict[str, Any],
    ctx: dict[str, Any],
    has_pool: bool,
    role: str,
    tier: str,
) -> list[str]:
    strong = (
        auction_tpl.get("strong_open_with_pool")
        if (has_pool or role == "leader")
        else auction_tpl.get("strong_open_solo")
    )
    weak = (
        auction_tpl.get("weak_open_A")
        if tier == "A"
        else auction_tpl.get("weak_open_other")
    )
    auction_ctx = {
        **ctx,
        "strong_open_action": str(strong or ""),
        "weak_open_action": str(weak or ""),
    }
    return [fmt(s, **auction_ctx) for s in (auction_tpl.get("steps") or [])]


def _t1_open_steps(
    open_tpl: dict[str, Any],
    ctx: dict[str, Any],
    role: str,
    tier: str,
    auction_mode: str | None,
    last_open_premium: float | None,
    last_bar_date: str,
) -> list[str]:
    by_mode = open_tpl.get("by_mode") or {}
    steps: list[str] = []
    mode = str(auction_mode or "")
    if last_open_premium is not None:
        sample = (
            f"最近样本 {str(last_bar_date)[:10] or '—'} "
            f"开盘{float(last_open_premium) * 100:+.1f}%"
        )
        mode_key = mode
        if mode == "weak":
            mode_key = "weak_A" if tier == "A" else "weak_other"
        template = by_mode.get(mode_key) or by_mode.get("default_with_sample") or ""
        steps.append(fmt(template, **ctx, sample=sample))
    else:
        steps.append(fmt(by_mode.get("no_sample") or "", **ctx))
    by_role = open_tpl.get("by_role") or {}
    if role in by_role:
        steps.append(fmt(str(by_role[role]), **ctx))
    return [step for step in steps if step]


def _t1_phases(
    phases_tpl: dict[str, Any],
    ctx: dict[str, Any],
    pre: list[str],
    auction_steps: list[str],
    open_decision: list[str],
) -> list[dict[str, Any]]:
    intraday_tpl = phases_tpl.get("intraday") or {}
    intraday = [fmt(s, **ctx) for s in (intraday_tpl.get("steps") or [])]
    exit_tpl = phases_tpl.get("exit") or {}
    exits = [fmt(s, **ctx) for s in (exit_tpl.get("steps") or [])]
    phase_order = (
        ("pre", pre),
        ("auction", auction_steps),
        ("open", open_decision),
        ("intraday", intraday),
        ("exit", exits),
    )
    phases = []
    for pid, steps in phase_order:
        title = str((phases_tpl.get(pid) or {}).get("title") or pid)
        phases.append({"id": pid, "title": title, "steps": steps})
    return phases


def build_t1_ops(
    *,
    role: str,
    tier: str,
    action: str,
    horizon: int,
    kill: str,
    universe: list[str],
    max_position_pct: float = 0.0,
    size_mult: float = 1.0,
    auction_mode: str | None = None,
    last_open_premium: float | None = None,
    last_bar_date: str = "",
) -> dict[str, Any]:
    """分时段 T+1 操作单：文案来自 ``deploy/data/research/t1_ops.json``。"""
    band = _auction_band()
    tpl = load_t1_ops()
    phases_tpl = tpl.get("phases") or {}
    take_profit = _take_profit()
    stop_mae = _stop_mae()
    ctx = _t1_context(
        role=role,
        tier=tier,
        action=action,
        horizon=horizon,
        kill=kill,
        max_position_pct=max_position_pct,
        size_mult=size_mult,
        band=band,
        take_profit=take_profit,
        stop_mae=stop_mae,
    )
    has_pool = len([c for c in (universe or []) if c]) > 1
    tier_u = ctx["tier"]
    pos_pct = max(0.0, float(max_position_pct or 0.0))

    pre_tpl = phases_tpl.get("pre") or {}
    pre = _t1_pre_steps(pre_tpl, ctx, action, pos_pct)
    auction_tpl = phases_tpl.get("auction") or {}
    auction_steps = _t1_auction_steps(
        auction_tpl,
        ctx,
        has_pool,
        role,
        tier_u,
    )
    open_tpl = phases_tpl.get("open") or {}
    open_decision = _t1_open_steps(
        open_tpl,
        ctx,
        role,
        tier_u,
        auction_mode,
        last_open_premium,
        last_bar_date,
    )
    phases = _t1_phases(phases_tpl, ctx, pre, auction_steps, open_decision)
    checklist = [fmt(s, **ctx) for s in (tpl.get("checklist") or [])]

    return {
        "headline": fmt(tpl.get("headline") or "", **ctx),
        "phases": phases,
        "checklist": checklist,
        "take_profit": take_profit,
        "stop_mae": stop_mae,
        "sweet_lo": band["sweet_lo"],
        "sweet_hi": band["sweet_hi"],
        "extreme": band["strong_hi"],
    }


def _execution_context(
    *,
    role: str,
    tier: str,
    horizon: int,
    kill: str,
    band: dict[str, float],
    take_profit: float,
    stop_mae: float,
) -> dict[str, Any]:
    return {
        "role_zh": label("role", role, default=role or "独立"),
        "tier": str(tier or "B"),
        "horizon": int(horizon),
        "kill": str(kill or ""),
        "sweet_lo": f"{band['sweet_lo'] * 100:.0f}",
        "sweet_hi": f"{band['sweet_hi'] * 100:.0f}",
        "hard_pct": f"{band['strong_hi'] * 100:.0f}",
        "take_profit_pct": f"{take_profit * 100:.0f}",
        "stop_mae_pct": f"{stop_mae * 100:.0f}",
    }


def _entry_rules(
    tpl: dict[str, Any],
    ctx: dict[str, Any],
    action: str,
    role: str,
    universe: list[str],
) -> list[str]:
    rules = [fmt(s, **ctx) for s in (tpl.get("entry_rules") or [])]
    extra = tpl.get("entry_rules_extra") or {}
    if action == "reduce" and extra.get("reduce"):
        rules.append(fmt(str(extra["reduce"]), **ctx))
    if action == "light" and extra.get("light"):
        rules.append(fmt(str(extra["light"]), **ctx))
    if role == "leader" and len(universe) <= 1 and extra.get("leader_solo"):
        rules.append(fmt(str(extra["leader_solo"]), **ctx))
    elif role == "leader" and len(universe) > 1 and extra.get("leader_pool"):
        rules.append(fmt(str(extra["leader_pool"]), **ctx))
    return rules


def build_execution_envelope(
    *,
    role: str,
    horizon: int,
    kill: str,
    action: str,
    universe: list[str],
    tier: str = "B",
    max_position_pct: float = 0.0,
    size_mult: float = 1.0,
    auction_mode: str | None = None,
    last_open_premium: float | None = None,
    last_bar_date: str = "",
) -> dict[str, Any]:
    thr = open_gap_thresholds(role)
    band = _auction_band()
    tpl = load_t1_ops()
    take_profit = _take_profit()
    stop_mae = _stop_mae()
    ctx = _execution_context(
        role=role,
        tier=tier,
        horizon=horizon,
        kill=kill,
        band=band,
        take_profit=take_profit,
        stop_mae=stop_mae,
    )
    t1 = build_t1_ops(
        role=role,
        tier=tier,
        action=action,
        horizon=horizon,
        kill=kill,
        universe=universe,
        max_position_pct=max_position_pct,
        size_mult=size_mult,
        auction_mode=auction_mode,
        last_open_premium=last_open_premium,
        last_bar_date=last_bar_date,
    )
    entry_rules = _entry_rules(tpl, ctx, action, role, universe)
    exit_rules = [fmt(s, **ctx) for s in (tpl.get("exit_rules") or [])]
    return {
        "open_gap_soft": thr["soft"],
        "open_gap_hard": thr["hard"],
        "auction_sweet_lo": band["sweet_lo"],
        "auction_sweet_hi": band["sweet_hi"],
        "auction_extreme": band["strong_hi"],
        "take_profit": take_profit,
        "stop_mae": stop_mae,
        "role": role,
        "tier": tier,
        "entry_rules": entry_rules,
        "exit_rules": exit_rules,
        "t1_ops": t1,
        "half_day_rule": "relative_open_weak_vs_sector",
        "metrics": [
            "next_open_premium",
            "intraday_high_premium",
            "intraday_low_premium",
            "next_close_premium",
            "max_adverse_excursion",
            "max_favorable_excursion",
            "path_pnl",
        ],
    }


def _one_day_and_asof(theme_ctx: dict[str, Any]) -> tuple[bool, int | None]:
    one_day = bool(theme_ctx.get("one_day_tour") or theme_ctx.get("one_day_chase"))
    asof_i = theme_ctx.get("asof_index")
    asof_idx = int(asof_i) if asof_i is not None else None
    if not one_day and theme_ctx.get("net_inflow_hist") is not None:
        one_day = detect_one_day_tour(
            theme_ctx.get("net_inflow_hist"),
            asof_index=asof_idx,
        )
    return one_day, asof_idx


def _net_now(theme_ctx: dict[str, Any], asof_idx: int | None) -> Any:
    net_now = theme_ctx.get("net_inflow")
    if net_now is None and theme_ctx.get("net_inflow_hist") is not None:
        hist = list(theme_ctx.get("net_inflow_hist") or [])
        if hist:
            j = asof_idx if asof_idx is not None else len(hist) - 1
            if 0 <= j < len(hist):
                net_now = hist[j]
    return net_now


def _fund_align_context(
    theme_ctx: dict[str, Any],
    asof_idx: int | None,
) -> tuple[dict[str, Any], Any, bool]:
    # U1 资金软确认
    net_now = _net_now(theme_ctx, asof_idx)
    fund_streak_ctx = theme_ctx.get("fund_pos_streak")
    fund_score_ctx = theme_ctx.get("fund_score")
    try:
        fund_streak_n = int(fund_streak_ctx) if fund_streak_ctx is not None else None
    except (TypeError, ValueError):
        fund_streak_n = None
    try:
        fund_score_n = float(fund_score_ctx) if fund_score_ctx is not None else None
    except (TypeError, ValueError):
        fund_score_n = None
    fund_align = fund_soft_align(
        float(net_now) if net_now is not None else None,
        net_inflow_hist=theme_ctx.get("net_inflow_hist"),
        asof_index=asof_idx,
        fund_pos_streak=fund_streak_n,
        fund_score=fund_score_n,
    )
    if fund_streak_ctx is not None and fund_align.get("fund_pos_streak") is None:
        with contextlib.suppress(TypeError, ValueError):
            fund_align["fund_pos_streak"] = int(fund_streak_ctx)
    if fund_score_ctx is not None and fund_align.get("fund_score") is None:
        with contextlib.suppress(TypeError, ValueError):
            fund_align["fund_score"] = float(fund_score_ctx)
    if net_now is not None:
        try:
            net_f = float(net_now)
            fund_align["net_inflow"] = net_f
            fund_align["net_inflow_yi"] = round(net_f / 1e8, 2)
        except (TypeError, ValueError):
            pass

    has_fund_ctx = (
        net_now is not None
        or theme_ctx.get("net_inflow_hist") is not None
        or theme_ctx.get("fund_pos_streak") is not None
        or theme_ctx.get("fund_score") is not None
    )
    return fund_align, net_now, has_fund_ctx


def _continuity_context(
    theme_ctx: dict[str, Any],
    case: dict[str, Any],
) -> tuple[dict[str, Any], str, bool]:
    # U2 连续度档位（仅当 theme_ctx 带连续度字段时启用硬档）
    cont_streak = theme_ctx.get("streak")
    if cont_streak is None:
        cont_streak = theme_ctx.get("present_streak")
    has_cont_ctx = any(
        theme_ctx.get(k) is not None
        for k in ("persist_score", "streak", "present_streak", "rank")
    )
    tier_info: dict[str, Any] = {}
    if not has_cont_ctx:
        tier_info = {
            "tier": "B",
            "size_mult": 1.0,
            "rank": None,
            "streak": None,
            "persist_score": None,
        }
    elif cont_streak is None:
        # 有 rank/persist 但缺 streak：不当作 0 日硬否决，按 B 档缺省
        tier_info = {
            "tier": "B",
            "size_mult": _TIER_SIZE["B"],
            "rank": theme_ctx.get("rank"),
            "streak": None,
            "persist_score": theme_ctx.get("persist_score"),
        }
    else:
        tier_info = continuity_tier(
            rank=theme_ctx.get("rank")
            if theme_ctx.get("rank") is not None
            else case.get("rank"),
            streak=cont_streak,
            persist_score=theme_ctx.get("persist_score"),
        )
    tier = str(tier_info["tier"])
    return tier_info, tier, has_cont_ctx


def _append_fund_gate(
    gates: list[StrategyGate],
    has_fund_ctx: bool,
    fund_align: dict[str, Any],
) -> None:
    # 无资金 hist/净流入时不因 fund_unknown 干扰；有明确背离才门控
    if has_fund_ctx and fund_align.get("skip"):
        gates.append(
            StrategyGate(
                "fund_soft_align",
                False,
                f"资金软确认否决：{fund_align.get('reason')}",
                "hard",
                "eligibility",
            )
        )
    elif has_fund_ctx and fund_align.get("size_mult", 1.0) < 1.0:
        gates.append(
            StrategyGate(
                "fund_soft_align",
                True,
                f"资金软背离 → 仓位×{fund_align.get('size_mult')}（"
                f"{fund_align.get('reason')}）",
                "soft",
                "eligibility",
            )
        )
    elif has_fund_ctx:
        gates.append(
            StrategyGate(
                "fund_soft_align",
                True,
                f"资金对齐：{fund_align.get('reason')}",
                "soft",
                "eligibility",
            )
        )


def _append_tier_gate(
    gates: list[StrategyGate],
    has_cont_ctx: bool,
    tier: str,
    tier_info: dict[str, Any],
) -> None:
    tier_size_val = float(tier_info.get("size_mult", 1.0))
    if has_cont_ctx and tier_size_val <= 0:
        gates.append(
            StrategyGate(
                "continuity_tier",
                False,
                f"连续度档位={tier} 不足开仓",
                "hard",
                "eligibility",
            )
        )
    elif has_cont_ctx:
        gates.append(
            StrategyGate(
                "continuity_tier",
                True,
                f"连续度档位={tier} ×{tier_info['size_mult']}",
                "soft",
                "eligibility",
            )
        )


def _universe_context(
    symbol: str,
    case: dict[str, Any],
    theme_ctx: dict[str, Any],
) -> tuple[bool, list[str], dict[str, str], str, dict[str, str]]:
    # 日更全池含中军：core 默认允许结构池；无题材时仍默认只做龙头
    leader_only = theme_ctx.get("leader_only")
    if leader_only is None:
        role = str(theme_ctx.get("structure_role") or case.get("structure_role") or "")
        leader_only = role not in ("core", "follower")
    max_core = 0 if leader_only else 2
    # 强开替代：theme_ctx 显式要求时带中军候选
    if theme_ctx.get("allow_core_substitute"):
        max_core = max(max_core, 1)
    universe, roles = build_structure_universe(
        symbol,
        theme_ctx=theme_ctx,
        case=case,
        max_core=max_core,
    )
    primary = _code6(symbol) or symbol
    universe_names = resolve_universe_names(
        universe,
        theme_ctx=theme_ctx,
        primary=primary,
    )
    return leader_only, universe, roles, primary, universe_names


def _base_action(
    *,
    eligible: bool,
    scale_action: str,
    soft_fund_warn: list[StrategyGate],
    size_mult: float,
    max_pos: float,
    base_pos: float,
    size_coef: float,
    stance: str,
    has_cont_ctx: bool,
    tier: str,
) -> tuple[str, bool, float, float]:
    if not eligible:
        return "veto", False, 0.0, 0.0
    if scale_action == "watch":
        return "watch", False, 0.0, size_mult
    if scale_action == "reduce" or soft_fund_warn or size_mult < 0.55:
        return (
            "reduce",
            True,
            min(max_pos, 0.05) if size_mult < 0.55 else max_pos,
            size_mult,
        )
    if scale_action == "light":
        capped = min(max_pos, round(base_pos * size_coef * size_mult, 4))
        return "reduce", True, capped, size_mult
    if (
        scale_action == "full"
        or stance == "positive"
        or (has_cont_ctx and tier == "A" and size_mult >= 0.8)
    ):
        return "enter" if size_mult >= 0.8 else "reduce", True, max_pos, size_mult
    tradeable = size_mult > 0
    return (
        "reduce" if tradeable else "watch",
        tradeable,
        max_pos if tradeable else 0.0,
        size_mult,
    )


def _apply_envelope_floor(
    gates: list[StrategyGate],
    research_gates: list[StrategyGate],
    action: str,
    tradeable: bool,
    max_pos: float,
    size_mult: float,
) -> tuple[str, bool, float, float, bool]:
    # 信封过小：α 接近噪声 → 改观察/风控演练，禁止当收益回测下单
    floor = _envelope_min_tradeable()
    if not (tradeable and max_pos > 0 and max_pos < floor):
        return action, tradeable, max_pos, size_mult, False

    notes_floor = (
        f"仓位上限 {max_pos:.2%} < 可交易下限 {floor:.2%} → 观察/风控演练"
        "（回测问题改为缺口/涨停失败率，不测策略收益）"
    )
    gate = StrategyGate(
        "envelope_floor",
        True,
        notes_floor,
        "soft",
        "research_scale",
    )
    gates.append(gate)
    research_gates.append(gate)
    return "watch", False, 0.0, 0.0, True


def _horizon_and_kill(
    envelope: dict[str, Any],
    case: dict[str, Any],
    tier: str,
) -> tuple[int, str]:
    # A 档可持有到 2 日；B/C 默认 1 日
    horizon = int(
        envelope.get("holding_horizon_days")
        or case.get("holding_horizon_days")
        or (2 if tier == "A" else 1)
    )
    if case.get("case_type") in ("theme_beta", "event"):
        horizon = min(horizon, 2 if tier == "A" else 1)

    kill = str(
        envelope.get("kill_criteria")
        or case.get("kill_criteria")
        or "跌破当日低点或题材退潮"
    )
    return horizon, kill


def _execution_environment(
    role: str,
    horizon: int,
    kill: str,
    action: str,
    universe: list[str],
    tier: str,
    max_pos: float,
    size_mult: float,
    case: dict[str, Any],
    theme_ctx: dict[str, Any],
    fund_align: dict[str, Any],
) -> dict[str, Any]:
    last_open = case.get("last_open_premium")
    if last_open is None:
        last_open = theme_ctx.get("last_open_premium")
    try:
        last_open_f = float(last_open) if last_open is not None else None
    except (TypeError, ValueError):
        last_open_f = None
    last_bar_date = str(
        case.get("last_bar_date") or theme_ctx.get("last_bar_date") or ""
    )
    auction = apply_auction_band(last_open_f, tier=tier)
    exec_env = build_execution_envelope(
        role=role,
        horizon=horizon,
        kill=kill,
        action=action,
        universe=universe,
        tier=tier,
        max_position_pct=max_pos,
        size_mult=size_mult,
        auction_mode=str(auction.get("mode") or ""),
        last_open_premium=last_open_f,
        last_bar_date=last_bar_date,
    )
    exec_env["fund_align"] = fund_align
    exec_env["auction_band"] = _AUCTION_BAND
    exec_env["last_open_premium"] = last_open_f
    exec_env["last_bar_date"] = last_bar_date
    exec_env["auction_mode"] = auction.get("mode")
    exec_env["auction_ok"] = bool(auction.get("ok"))
    exec_env["auction_reason"] = auction.get("reason") or ""
    # 竞价样本命中强开/极端时，把建议仓位再压一档写入操作单备注
    if auction.get("mode") == "extreme":
        exec_env["auction_size_mult"] = 0.0
    elif auction.get("mode") == "strong":
        exec_env["auction_size_mult"] = float(auction.get("leader_limit_size") or 0.5)
        exec_env["allow_core_substitute"] = bool(auction.get("allow_core_substitute"))
    else:
        exec_env["auction_size_mult"] = float(auction.get("size_mult") or 1.0)
        exec_env["allow_core_substitute"] = bool(
            auction.get("allow_core_substitute") or False
        )
    return exec_env


def _eligibility_payload(
    eligible: bool,
    one_day: bool,
    tier: str,
    tier_info: dict[str, Any],
    fund_align: dict[str, Any],
    leader_only: bool,
    gates: list[StrategyGate],
    hard_fail: list[StrategyGate],
) -> dict[str, Any]:
    return {
        "ok": eligible,
        "one_day_tour": one_day,
        "tier": tier,
        "tier_size_mult": tier_info["size_mult"],
        "fund_align": fund_align,
        "leader_only": bool(leader_only),
        "gates": [g.to_dict() for g in gates],
        "failed": [g.name for g in hard_fail],
    }


def _research_scale_payload(
    stance: str,
    research_mult: float,
    eligible: bool,
    size_mult: float,
    envelope_floor_hit: bool,
    scale_action: str,
    gates: list[StrategyGate],
) -> dict[str, Any]:
    return {
        "soft_stance": stance,
        "size_mult": float(research_mult) if eligible else 0.0,
        "combined_size_mult": size_mult if eligible else 0.0,
        "scale_action": (
            "veto"
            if not eligible
            else ("watch" if envelope_floor_hit else scale_action)
        ),
        "envelope_floor_hit": envelope_floor_hit,
        "bt_question": (
            "gap_limit_fail_rate" if envelope_floor_hit else "strategy_path_pnl"
        ),
        "gates": [g.to_dict() for g in gates],
    }


def _playbook_notes(
    hard_fail: list[StrategyGate],
    soft_fund_warn: list[StrategyGate],
    tier: str,
    fund_align: dict[str, Any],
    research_gates: list[StrategyGate],
    theme_ctx: dict[str, Any],
    case: dict[str, Any],
) -> list[str]:
    notes = [g.detail for g in hard_fail]
    notes.extend(g.detail for g in soft_fund_warn)
    notes.append(f"连续度档位={tier} · 资金={fund_align.get('reason')}")
    notes.extend(
        g.detail
        for g in research_gates
        if "缩放" in g.detail
        or "冲突" in g.detail
        or "信封" in g.detail
        or "可交易下限" in g.detail
    )
    if not theme_ctx.get("theme_name") and not case.get("theme_label"):
        notes.append("无题材上下文：退化为单票短线信封")
    return notes


def _position_context(
    soft_stance: str,
    envelope: dict[str, Any],
    case: dict[str, Any],
    roles: dict[str, str],
    primary: str,
    fund_align: dict[str, Any],
    has_fund_ctx: bool,
    tier_info: dict[str, Any],
    research_mult: float,
    scale_action: str,
    has_cont_ctx: bool,
    tier: str,
    elig_gates: list[StrategyGate],
    gates: list[StrategyGate],
    research_gates: list[StrategyGate],
) -> tuple[Any, ...]:
    hard_fail = [g for g in elig_gates if g.severity == "hard" and not g.ok]
    soft_fund_warn = [
        g
        for g in elig_gates
        if g.severity == "soft" and g.name == "fund_continuity" and "1 日" in g.detail
    ]

    role = str(case.get("structure_role") or roles.get(primary) or "standalone")
    base_pos = float(envelope.get("max_position_pct") or 0.10)
    size_coef = _ROLE_SIZE.get(role, 0.6)
    fund_mult = float(fund_align.get("size_mult") or 1.0) if has_fund_ctx else 1.0
    # 合成仓位：研究 × 档位 × 资金软确认
    tier_size = float(tier_info.get("size_mult", 1.0))
    size_mult = float(research_mult) * tier_size * fund_mult
    max_pos = round(base_pos * size_coef * size_mult, 4)

    stance = str(soft_stance or "")
    eligible = len(hard_fail) == 0
    action, tradeable, max_pos, size_mult = _base_action(
        eligible=eligible,
        scale_action=scale_action,
        soft_fund_warn=soft_fund_warn,
        size_mult=size_mult,
        max_pos=max_pos,
        base_pos=base_pos,
        size_coef=size_coef,
        stance=stance,
        has_cont_ctx=has_cont_ctx,
        tier=tier,
    )
    action, tradeable, max_pos, size_mult, envelope_floor_hit = _apply_envelope_floor(
        gates,
        research_gates,
        action,
        tradeable,
        max_pos,
        size_mult,
    )
    return (
        hard_fail,
        soft_fund_warn,
        role,
        stance,
        eligible,
        action,
        tradeable,
        max_pos,
        size_mult,
        envelope_floor_hit,
    )


def _playbook_components(symbol, soft_stance, case, theme_ctx, envelope):
    case = dict(case or {})
    theme_ctx = dict(theme_ctx or {})
    envelope = dict(envelope or {})
    one_day, asof_idx = _one_day_and_asof(theme_ctx)
    fund_align, net_now, has_fund_ctx = _fund_align_context(theme_ctx, asof_idx)
    tier_info, tier, has_cont_ctx = _continuity_context(theme_ctx, case)
    elig_gates = evaluate_eligibility_gates(case=case, theme_ctx=theme_ctx)
    _append_fund_gate(elig_gates, has_fund_ctx, fund_align)
    _append_tier_gate(elig_gates, has_cont_ctx, tier, tier_info)
    research_gates, research_mult, scale_action = evaluate_research_scale(soft_stance)
    gates = elig_gates + research_gates
    leader_only, universe, roles, primary, universe_names = _universe_context(
        symbol, case, theme_ctx
    )
    (
        hard_fail,
        soft_fund_warn,
        role,
        stance,
        eligible,
        action,
        tradeable,
        max_pos,
        size_mult,
        envelope_floor_hit,
    ) = _position_context(
        soft_stance,
        envelope,
        case,
        roles,
        primary,
        fund_align,
        has_fund_ctx,
        tier_info,
        research_mult,
        scale_action,
        has_cont_ctx,
        tier,
        elig_gates,
        gates,
        research_gates,
    )
    horizon, kill = _horizon_and_kill(envelope, case, tier)
    exec_env = _execution_environment(
        role,
        horizon,
        kill,
        action,
        universe,
        tier,
        max_pos,
        size_mult,
        case,
        theme_ctx,
        fund_align,
    )
    return locals()


def _playbook_from_components(c):
    eligibility = _eligibility_payload(
        c["eligible"],
        c["one_day"],
        c["tier"],
        c["tier_info"],
        c["fund_align"],
        c["leader_only"],
        c["elig_gates"],
        c["hard_fail"],
    )
    research_scale = _research_scale_payload(
        c["stance"],
        c["research_mult"],
        c["eligible"],
        c["size_mult"],
        c["envelope_floor_hit"],
        c["scale_action"],
        c["research_gates"],
    )
    notes = _playbook_notes(
        c["hard_fail"],
        c["soft_fund_warn"],
        c["tier"],
        c["fund_align"],
        c["research_gates"],
        c["theme_ctx"],
        c["case"],
    )
    return StrategyPlaybook(
        tradeable=c["tradeable"],
        action=c["action"],
        gates=c["gates"],
        universe=c["universe"],
        universe_roles=c["roles"],
        universe_names=c["universe_names"],
        primary_code=c["primary"],
        max_position_pct=c["max_pos"],
        holding_horizon_days=c["horizon"],
        kill_criteria=c["kill"],
        entry_rules=list(c["exec_env"]["entry_rules"]),
        exit_rules=list(c["exec_env"]["exit_rules"]),
        metrics=list(c["exec_env"]["metrics"]),
        notes=notes,
        soft_stance=c["stance"],
        eligibility=eligibility,
        execution=c["exec_env"],
        research_scale=research_scale,
        size_mult=float(c["size_mult"] if c["eligible"] else 0.0),
        one_day_tour=c["one_day"],
    )


def build_strategy_playbook(
    symbol: str,
    *,
    soft_stance: str,
    case: dict[str, Any] | None = None,
    theme_ctx: dict[str, Any] | None = None,
    position_envelope: dict[str, Any] | None = None,
) -> StrategyPlaybook:
    """组装可交易策略剧本（资格 / 执行 / 研究缩放 / 连续度档位）。"""
    return _playbook_from_components(
        _playbook_components(symbol, soft_stance, case, theme_ctx, position_envelope)
    )


__all__ = [
    "StrategyGate",
    "StrategyPlaybook",
    "build_structure_universe",
    "resolve_universe_names",
    "evaluate_gates",
    "evaluate_eligibility_gates",
    "evaluate_research_scale",
    "build_strategy_playbook",
    "detect_one_day_tour",
    "trailing_pos_streak",
    "trailing_true_streak",
    "trailing_neg_fund_streak",
    "open_gap_thresholds",
    "apply_open_gap_filter",
    "apply_auction_band",
    "build_execution_envelope",
    "build_t1_ops",
    "fund_soft_align",
    "continuity_tier",
    "compute_path_pnl",
    "half_day_weak",
]
