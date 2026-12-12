"""题材作战池：三轴投影（高度/角色/情绪）+ 个股/题材双层状态机。

研究推断 ≠ 买卖建议；intent_flag=NOT_REAL_INTENT。
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from quant.pool.store import PoolStore, normalize_codes
from quant.pool.store import _norm_code as market_code

logger = logging.getLogger(__name__)

INTENT_FLAG = "NOT_REAL_INTENT"
VERSION = "theme_lanes_v1"

LANE_WAITING = "waiting"
LANE_CONFIRMED = "confirmed"
LANE_WATCH = "watch"
LANE_DA_MIAN = "da_mian"
LANE_FADE = "fade"

LANE_ZH = {
    LANE_WAITING: "等待池",
    LANE_CONFIRMED: "确认主线龙头池",
    LANE_WATCH: "龙头观察池",
    LANE_DA_MIAN: "分歧大面池",
    LANE_FADE: "退潮池",
}

CYCLE_IGNITE = "IGNITE"
CYCLE_MAIN = "MAIN_RISE"
CYCLE_DIVERGE = "DIVERGE"
CYCLE_FADE = "FADE"
CYCLE_FALSE = "FALSE_RECLAIM"
CYCLE_UNKNOWN = "UNKNOWN"

CYCLE_ZH = {
    CYCLE_IGNITE: "启动",
    CYCLE_MAIN: "主升/未退潮",
    CYCLE_DIVERGE: "分歧回调",
    CYCLE_FADE: "退潮",
    CYCLE_FALSE: "杂毛高潮/假回流风险",
    CYCLE_UNKNOWN: "周期未知",
}

LEADER_ROLES = frozenset({"LIMITUP_LEADER", "TREND_LEADER"})
CORE_ROLES = frozenset({"CAPACITY_CORE", "CHAIN_CORE"})
FOLLOWER_ROLES = frozenset({"FOLLOWER", "WEAK_FOLLOWER", "CATCHUP", "LOW_POSITION_START"})

STOCK_ROLE_ZH = {
    "LIMITUP_LEADER": "连板龙头",
    "TREND_LEADER": "趋势龙头",
    "CAPACITY_CORE": "容量中军",
    "CHAIN_CORE": "产业链核心",
    "FOLLOWER": "跟风",
    "WEAK_FOLLOWER": "弱势跟风",
    "CATCHUP": "补涨",
    "LOW_POSITION_START": "低位启动",
}

# 固定池 ID（可日更投影）
POOL_ROOT = "theme_root"
POOL_HEIGHT = "theme_height"
POOL_ROLE = "theme_role"
POOL_LIFE = "theme_life"
POOL_ROLE_LEADER = "theme_role_leader"
POOL_ROLE_CORE = "theme_role_core"
POOL_ROLE_FOLLOW = "theme_role_follow"
POOL_LIFE_WAITING = "theme_life_waiting"
POOL_LIFE_CONFIRMED = "theme_life_confirmed"
POOL_LIFE_WATCH = "theme_life_watch"
POOL_LIFE_DA_MIAN = "theme_life_da_mian"
POOL_LIFE_FADE = "theme_life_fade"

BOARD_POOL_IDS = {i: f"theme_lb_{i}" for i in range(1, 9)}
BOARD_POOL_IDS[9] = "theme_lb_9p"  # 九板+


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_state_path() -> Path:
    return _repo_root() / "outputs" / "theme_lanes" / "state.json"


def _norm6(code: str) -> str:
    digits = "".join(ch for ch in str(code or "") if ch.isdigit())
    return digits[-6:].zfill(6) if digits else ""


def board_limit_pct(code: str) -> float:
    c = _norm6(code)
    if c.startswith(("30", "68")):
        return 20.0
    if c.startswith(("43", "83", "87", "88", "92")):
        return 30.0
    return 10.0


def stage_band_for(code: str) -> float:
    """阶段性 ±band：主板 30%，双创 45%。"""
    return 0.45 if board_limit_pct(code) >= 20.0 else 0.30


def confirm_lbts_for(code: str) -> int:
    return 2 if board_limit_pct(code) >= 20.0 else 3


def is_limit_up(pct: float | None, code: str, *, lbts: int | None = None) -> bool:
    if lbts is not None and int(lbts) >= 1:
        return True
    if pct is None:
        return False
    lim = board_limit_pct(code)
    return float(pct) >= lim - 0.2


def is_limit_down(pct: float | None, code: str) -> bool:
    if pct is None:
        return False
    lim = board_limit_pct(code)
    return float(pct) <= -(lim - 0.2)


def is_da_mian(pct: float | None, code: str, threshold: float = -7.0) -> bool:
    """大面：明显弱于阈值且未跌停。"""
    if pct is None:
        return False
    p = float(pct)
    if is_limit_down(p, code):
        return False
    return p <= threshold


def load_state(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else default_state_path()
    if not p.is_file():
        return _empty_state()
    try:
        with p.open(encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return _empty_state()
        data.setdefault("stocks", {})
        data.setdefault("themes", {})
        data.setdefault("pool_ids", {})
        data["intent_flag"] = INTENT_FLAG
        data["version"] = VERSION
    except (OSError, json.JSONDecodeError):
        logger.exception("theme_lanes state load failed: %s", p)
        return _empty_state()
    else:
        return data


def _empty_state() -> dict[str, Any]:
    return {
        "version": VERSION,
        "intent_flag": INTENT_FLAG,
        "asof": None,
        "stocks": {},
        "themes": {},
        "pool_ids": {},
    }


def save_state(state: dict[str, Any], path: str | Path | None = None) -> Path:
    p = Path(path) if path else default_state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    out = dict(state)
    out["version"] = VERSION
    out["intent_flag"] = INTENT_FLAG
    out["updated_at"] = int(time.time())
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    tmp.replace(p)
    return p


def ensure_theme_tree(store: PoolStore) -> dict[str, str]:
    """创建固定三轴池树；已存在则复用。返回 lane_key → pool_id。"""
    ids: dict[str, str] = {"root": POOL_ROOT}

    def _ensure(pool_id: str, name: str, parent_id: str | None, *, tags: list[str], desc: str) -> None:
        existing = store.get(pool_id)
        if existing:
            return
        store.create(
            kind="theme",
            name=name,
            parent_id=parent_id,
            pool_id=pool_id,
            tags=tags,
            desc=desc,
            members=[],
            backtest_cfg={"note": "theme_lane_projection", "mode": "equal_weight"},
        )

    _ensure(POOL_ROOT, "题材作战", None, tags=["theme", "root"], desc="三轴题材作战根池；研究≠买卖")
    _ensure(POOL_HEIGHT, "连板天梯", POOL_ROOT, tags=["theme", "height"], desc="高度轴")
    for n in range(1, 9):
        pid = BOARD_POOL_IDS[n]
        ids[f"lb_{n}"] = pid
        _ensure(pid, f"{n}板", POOL_HEIGHT, tags=["theme", "height", f"lbts_{n}"], desc=f"连板 {n} 板")
    ids["lb_9p"] = BOARD_POOL_IDS[9]
    _ensure(BOARD_POOL_IDS[9], "九板+", POOL_HEIGHT, tags=["theme", "height", "lbts_9p"], desc="连板≥9")

    _ensure(POOL_ROLE, "题材定位", POOL_ROOT, tags=["theme", "role"], desc="角色轴")
    _ensure(POOL_ROLE_LEADER, "龙头", POOL_ROLE, tags=["theme", "role", "leader"], desc="连板/趋势龙头")
    _ensure(POOL_ROLE_CORE, "中军", POOL_ROLE, tags=["theme", "role", "core"], desc="容量中军等")
    _ensure(POOL_ROLE_FOLLOW, "跟风", POOL_ROLE, tags=["theme", "role", "follow"], desc="跟风/补涨")
    ids.update({
        "role": POOL_ROLE,
        "role_leader": POOL_ROLE_LEADER,
        "role_core": POOL_ROLE_CORE,
        "role_follow": POOL_ROLE_FOLLOW,
    })

    _ensure(POOL_LIFE, "生命周期", POOL_ROOT, tags=["theme", "life"], desc="情绪轴")
    life_map = [
        (POOL_LIFE_WAITING, "等待池", LANE_WAITING),
        (POOL_LIFE_CONFIRMED, "确认主线龙头池", LANE_CONFIRMED),
        (POOL_LIFE_WATCH, "龙头观察池", LANE_WATCH),
        (POOL_LIFE_DA_MIAN, "分歧大面池", LANE_DA_MIAN),
        (POOL_LIFE_FADE, "退潮池", LANE_FADE),
    ]
    for pid, name, lane in life_map:
        ids[f"life_{lane}"] = pid
        _ensure(pid, name, POOL_LIFE, tags=["theme", "life", lane], desc=LANE_ZH[lane])

    # 变化轴（跨日差分；成员由 theme_dynamics 投影）
    try:
        from quant.pool.theme_dynamics import ensure_dynamics_tree

        ids.update(ensure_dynamics_tree(store))
    except Exception:
        logger.debug("ensure_dynamics_tree skipped", exc_info=True)

    # N型/老鸭头监控树由 sync_theme_monitor 单独维护，禁止混入题材投影日更
    ids["height"] = POOL_HEIGHT
    ids["life"] = POOL_LIFE
    return ids


def _role_bucket(role: str | None) -> str:
    r = str(role or "").upper()
    if r in LEADER_ROLES:
        return "leader"
    if r in CORE_ROLES:
        return "core"
    return "follow"


def map_structure_role_to_stock_role(
    structure_role: str | None,
    *,
    role_zh: str | None = None,
    lbts: int | None = None,
) -> str:
    """批研 structure_role / 中文角色 → theme_lanes stock_role。"""
    sr = str(structure_role or "").strip().lower()
    zh = str(role_zh or "").strip()
    if sr in ("leader", "龙头") or zh in ("龙头", "连板龙头", "趋势龙头"):
        if lbts is not None and int(lbts) >= 2:
            return "LIMITUP_LEADER"
        if "趋势" in zh:
            return "TREND_LEADER"
        return "LIMITUP_LEADER" if (lbts or 0) >= 1 else "TREND_LEADER"
    if sr in ("core", "中军", "pool") or zh in ("中军", "容量中军"):
        return "CAPACITY_CORE"
    if sr in ("follow", "follower", "跟风") or "跟风" in zh or "补涨" in zh:
        return "FOLLOWER"
    if sr in LEADER_ROLES or str(structure_role or "").upper() in LEADER_ROLES:
        return str(structure_role or "").upper()
    return "FOLLOWER"


def collect_positioning(asof: str | None = None) -> list[dict[str, Any]]:
    """定位源优先级：日更评分板 → 日更宇宙 → 空（由天梯回退）。"""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _push(code: str, theme: str, role: str, **extra: Any) -> None:
        c = _norm6(code)
        if not c or c in seen:
            return
        seen.add(c)
        rows.append({
            "code": c,
            "theme_name": theme or "",
            "stock_role": role,
            **extra,
        })

    try:
        from quant.analysis.research_daily import load_daily_board

        board = load_daily_board(asof, fallback_latest=True)
        for item in (board or {}).get("items") or []:
            if not isinstance(item, dict):
                continue
            ctx = item.get("theme_ctx") if isinstance(item.get("theme_ctx"), dict) else {}
            role = map_structure_role_to_stock_role(
                item.get("structure_role") or ctx.get("structure_role"),
                role_zh=item.get("role_zh") or ctx.get("role_zh"),
            )
            _push(
                item.get("symbol") or item.get("code") or "",
                str(item.get("theme_name") or ctx.get("theme_name") or ""),
                role,
                source="dailyboard",
                name=item.get("name") or ctx.get("stock_name"),
            )
    except Exception:
        logger.debug("collect_positioning dailyboard failed", exc_info=True)

    if len(rows) >= 8:
        return rows

    try:
        from quant.analysis.research_daily import build_daily_universe

        uni = build_daily_universe(date=asof)
        for item in (uni or {}).get("items") or []:
            if not isinstance(item, dict):
                continue
            ctx = item.get("theme_ctx") if isinstance(item.get("theme_ctx"), dict) else {}
            role = map_structure_role_to_stock_role(
                item.get("structure_role") or ctx.get("structure_role"),
                role_zh=item.get("role_zh") or ctx.get("role_zh"),
            )
            _push(
                item.get("symbol") or item.get("code") or "",
                str(item.get("theme_name") or ctx.get("theme_name") or ""),
                role,
                source="universe",
                name=item.get("name") or ctx.get("stock_name"),
            )
    except Exception:
        logger.debug("collect_positioning universe failed", exc_info=True)

    return rows


def stock_digest(row: dict[str, Any]) -> dict[str, Any]:
    """前端成员表用精简字段。"""
    code6 = _norm6(row.get("code") or "")
    role = str(row.get("stock_role") or "")
    return {
        "code": code6,
        "symbol": market_code(code6) if code6 else "",
        "name": str(row.get("name") or ""),
        "theme_name": str(row.get("theme_name") or ""),
        "stock_role": role or None,
        "stock_role_zh": STOCK_ROLE_ZH.get(role, role or "—"),
        "lane": row.get("lane"),
        "lane_zh": row.get("lane_zh") or LANE_ZH.get(str(row.get("lane") or ""), "—"),
        "lbts": row.get("lbts"),
        "pct_chg": row.get("pct_chg"),
        "stage_ret": row.get("stage_ret"),
        "soft_watch": bool(row.get("soft_watch")),
        "reason": row.get("reason"),
    }


def advance_stock_lane(
    prev: dict[str, Any] | None,
    *,
    code: str,
    asof: str,
    close: float | None,
    pct_chg: float | None,
    lbts: int | None = None,
    stock_role: str | None = None,
    theme_name: str | None = None,
    name: str | None = None,
    da_mian_threshold: float = -7.0,
) -> dict[str, Any]:
    """纯函数：推进单票泳道（可供单测注入）。"""
    code6 = _norm6(code)
    band = stage_band_for(code6)
    need_lb = confirm_lbts_for(code6)
    role = str(stock_role or (prev or {}).get("stock_role") or "").upper() or None
    theme = theme_name or (prev or {}).get("theme_name") or ""
    stock_name = name or (prev or {}).get("name") or ""
    zt = is_limit_up(pct_chg, code6, lbts=lbts)
    dt = is_limit_down(pct_chg, code6)
    dm = is_da_mian(pct_chg, code6, threshold=da_mian_threshold)
    lb = int(lbts or 0)

    if prev and prev.get("stage_anchor") is not None:
        anchor = float(prev["stage_anchor"])
        anchor_date = prev.get("stage_anchor_date") or asof
        lane = str(prev.get("lane") or LANE_WAITING)
        entry_date = prev.get("entry_date") or asof
        history = list(prev.get("history") or [])
    else:
        anchor = 0.0 if close is None or close <= 0 else float(close)
        anchor_date = asof
        lane = LANE_WAITING
        entry_date = asof
        history = []

    stage_ret = None
    if anchor > 0 and close is not None and close > 0:
        stage_ret = (float(close) - anchor) / anchor

    reason = "hold"
    new_lane = lane

    # 退潮优先
    if dt and lane in (LANE_CONFIRMED, LANE_WATCH, LANE_DA_MIAN, LANE_WAITING):
        if lane != LANE_WAITING or zt is False:
            new_lane = LANE_FADE
            reason = "limit_down"
    elif lane == LANE_FADE:
        new_lane = LANE_FADE
        reason = "stay_fade"
    elif lane == LANE_CONFIRMED:
        soft_ok = False
        if not zt and not dm and role == "TREND_LEADER":
            # 趋势龙：未涨停且非大面，弱回调可暂留确认（软观察标记）
            pct_ok = pct_chg is None or float(pct_chg) > -3.0
            stage_ok = stage_ret is None or stage_ret >= -0.08
            soft_ok = pct_ok and stage_ok
        if dm:
            new_lane = LANE_DA_MIAN
            reason = "da_mian"
        elif soft_ok:
            new_lane = LANE_CONFIRMED
            reason = "soft_watch_trend"
        elif not zt:
            new_lane = LANE_WATCH
            reason = "no_limit_up"
        else:
            new_lane = LANE_CONFIRMED
            reason = "continue_limit_up"
    elif lane in (LANE_WATCH, LANE_DA_MIAN):
        if dm and lane == LANE_WATCH:
            new_lane = LANE_DA_MIAN
            reason = "da_mian"
        elif zt:
            new_lane = LANE_CONFIRMED
            reason = "reclaim_limit_up"
        else:
            new_lane = lane
            reason = "stay_watch" if lane == LANE_WATCH else "stay_da_mian"
    else:
        # waiting
        breakout = stage_ret is not None and stage_ret > band
        board_ok = lb >= need_lb
        leader_ok = (role in LEADER_ROLES) if role else False
        if leader_ok and (board_ok or (breakout and zt)):
            new_lane = LANE_CONFIRMED
            reason = "confirm_breakout" if breakout else "confirm_boards"
            # 突破后重置阶段锚
            if close and close > 0:
                anchor = float(close)
                anchor_date = asof
        elif stage_ret is not None and stage_ret < -band:
            new_lane = LANE_WATCH
            reason = "stage_breakdown"
        else:
            new_lane = LANE_WAITING
            reason = "in_stage_band"

    if new_lane != lane:
        history.append({"asof": asof, "from": lane, "to": new_lane, "reason": reason})
        history = history[-30:]

    return {
        "code": code6,
        "name": stock_name,
        "lane": new_lane,
        "lane_zh": LANE_ZH.get(new_lane, new_lane),
        "stage_anchor": round(anchor, 4) if anchor else None,
        "stage_anchor_date": anchor_date,
        "stage_ret": None if stage_ret is None else round(stage_ret, 4),
        "stage_band": band,
        "entry_date": entry_date,
        "theme_name": theme,
        "stock_role": role,
        "stock_role_zh": STOCK_ROLE_ZH.get(role or "", role or "—"),
        "lbts": lb or None,
        "pct_chg": None if pct_chg is None else round(float(pct_chg), 4),
        "close": close,
        "limit_up": zt,
        "limit_down": dt,
        "da_mian": dm,
        "soft_watch": reason == "soft_watch_trend",
        "reason": reason,
        "history": history,
        "intent_flag": INTENT_FLAG,
    }


def infer_theme_cycles(stocks: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """按题材聚合龙头/中军/跟风泳道 → 周期标签。"""
    by_theme: dict[str, list[dict[str, Any]]] = {}
    for row in stocks.values():
        name = str(row.get("theme_name") or "").strip() or "_未归题材"
        by_theme.setdefault(name, []).append(row)

    out: dict[str, dict[str, Any]] = {}
    for theme, rows in by_theme.items():
        leaders = [r for r in rows if str(r.get("stock_role") or "") in LEADER_ROLES]
        cores = [r for r in rows if str(r.get("stock_role") or "") in CORE_ROLES]
        follows = [r for r in rows if str(r.get("stock_role") or "") in FOLLOWER_ROLES]
        if not leaders and not cores and not follows:
            leaders = rows

        def _any_lane(group: list[dict[str, Any]], *lanes: str) -> bool:
            return any(r.get("lane") in lanes for r in group)

        evidence: list[str] = []
        cycle = CYCLE_UNKNOWN
        if _any_lane(leaders, LANE_CONFIRMED) or any(r.get("limit_up") for r in leaders):
            cycle = CYCLE_MAIN
            evidence.append("龙头在确认池或继续涨停")
        if _any_lane(leaders, LANE_WATCH, LANE_DA_MIAN) and (
            _any_lane(cores, LANE_CONFIRMED, LANE_WAITING) or any((r.get("pct_chg") or 0) > 0 for r in cores)
        ):
            cycle = CYCLE_DIVERGE
            evidence.append("龙头观察/大面且中军仍有承接")
        if _any_lane(follows, LANE_CONFIRMED) and _any_lane(leaders, LANE_WATCH, LANE_DA_MIAN, LANE_FADE):
            cycle = CYCLE_FALSE
            evidence.append("跟风高潮而龙头转弱")
        if _any_lane(leaders, LANE_FADE) and (
            _any_lane(cores, LANE_FADE, LANE_DA_MIAN) or not cores
        ):
            cycle = CYCLE_FADE
            evidence.append("龙头退潮且中军同步走弱/缺位")
        if cycle == CYCLE_UNKNOWN and rows:
            if _any_lane(rows, LANE_WAITING) and not _any_lane(rows, LANE_CONFIRMED):
                cycle = CYCLE_IGNITE
                evidence.append("多票仍在阶段带等待")
            elif _any_lane(rows, LANE_CONFIRMED):
                cycle = CYCLE_MAIN
                evidence.append("有确认池成员")

        out[theme] = {
            "theme_name": theme,
            "cycle": cycle,
            "cycle_zh": CYCLE_ZH.get(cycle, cycle),
            "n": len(rows),
            "n_leader": len(leaders),
            "n_core": len(cores),
            "n_follow": len(follows),
            "evidence": evidence,
            "intent_flag": INTENT_FLAG,
        }
    return out


def _project_members(
    store: PoolStore,
    pool_id: str,
    codes: list[str],
    *,
    digests: dict[str, dict[str, Any]] | None = None,
) -> None:
    members = normalize_codes(codes)
    store.update(pool_id, {"members": members})
    if digests is None:
        return
    rows: list[dict[str, Any]] = []
    theme_n: dict[str, int] = {}
    for m in members:
        dig = digests.get(m) or digests.get(_norm6(m))
        if dig:
            rows.append(dig)
            tn = str(dig.get("theme_name") or "").strip() or "未归题材"
            theme_n[tn] = theme_n.get(tn, 0) + 1
        else:
            rows.append({"symbol": m, "code": _norm6(m), "name": "", "theme_name": ""})
    top_themes = sorted(theme_n.items(), key=lambda x: (-x[1], x[0]))[:8]
    try:
        store.set_runtime(
            pool_id,
            resolved={
                "members": members,
                "member_rows": rows,
                "top_themes": [
                    {"theme_name": t, "n": n} for t, n in top_themes
                ],
                "n": len(members),
                "ts": int(time.time()),
                "intent_flag": INTENT_FLAG,
            },
        )
    except Exception:
        logger.debug("set_runtime %s failed", pool_id, exc_info=True)


def project_pools(
    store: PoolStore,
    *,
    ladder_by_lbts: dict[int, list[str]],
    role_buckets: dict[str, list[str]],
    lane_buckets: dict[str, list[str]],
    digests: dict[str, dict[str, Any]] | None = None,
) -> None:
    ensure_theme_tree(store)
    for n in range(1, 9):
        _project_members(
            store, BOARD_POOL_IDS[n], ladder_by_lbts.get(n) or [], digests=digests,
        )
    nine_plus: list[str] = []
    for k, codes in ladder_by_lbts.items():
        if int(k) >= 9:
            nine_plus.extend(codes)
    _project_members(store, BOARD_POOL_IDS[9], nine_plus, digests=digests)

    _project_members(
        store, POOL_ROLE_LEADER, role_buckets.get("leader") or [], digests=digests,
    )
    _project_members(
        store, POOL_ROLE_CORE, role_buckets.get("core") or [], digests=digests,
    )
    _project_members(
        store, POOL_ROLE_FOLLOW, role_buckets.get("follow") or [], digests=digests,
    )

    _project_members(
        store, POOL_LIFE_WAITING, lane_buckets.get(LANE_WAITING) or [], digests=digests,
    )
    _project_members(
        store, POOL_LIFE_CONFIRMED, lane_buckets.get(LANE_CONFIRMED) or [], digests=digests,
    )
    _project_members(
        store, POOL_LIFE_WATCH, lane_buckets.get(LANE_WATCH) or [], digests=digests,
    )
    _project_members(
        store, POOL_LIFE_DA_MIAN, lane_buckets.get(LANE_DA_MIAN) or [], digests=digests,
    )
    _project_members(
        store, POOL_LIFE_FADE, lane_buckets.get(LANE_FADE) or [], digests=digests,
    )

    # 轴根汇总（便于三轴切换一眼看量）
    all_ladder: list[str] = []
    for codes in ladder_by_lbts.values():
        all_ladder.extend(codes)
    all_roles = (
        list(role_buckets.get("leader") or [])
        + list(role_buckets.get("core") or [])
        + list(role_buckets.get("follow") or [])
    )
    all_lanes: list[str] = []
    for codes in lane_buckets.values():
        all_lanes.extend(codes)
    _project_members(store, POOL_HEIGHT, all_ladder, digests=digests)
    _project_members(store, POOL_ROLE, all_roles, digests=digests)
    _project_members(store, POOL_LIFE, all_lanes, digests=digests)


def _quotes_from_ladder(stocks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for s in stocks or []:
        code = _norm6(s.get("code") or "")
        if not code:
            continue
        out[code] = {
            "close": s.get("close"),
            "pct_chg": s.get("pct_chg"),
            "lbts": s.get("lbts"),
            "theme_name": s.get("theme") or s.get("theme_name"),
            "name": s.get("name"),
        }
    return out


def sync_theme_lanes(
    store: PoolStore,
    *,
    asof: str | None = None,
    state_path: str | Path | None = None,
    ladder_stocks: list[dict[str, Any]] | None = None,
    positioning: list[dict[str, Any]] | None = None,
    quotes: dict[str, dict[str, Any]] | None = None,
    chain_monitor: bool = False,
) -> dict[str, Any]:
    """日更：天梯分板 + 角色定位 + 生命周期推进 + 题材周期 + 池投影。

    chain_monitor=True 时，题材投影完成后**另调** sync_theme_monitor
   （只写监控池，不回写题材池）。默认关闭，避免与题材日更耦合。
    """
    pool_ids = ensure_theme_tree(store)
    state = load_state(state_path)
    prev_stocks = dict(state.get("stocks") or {})

    if ladder_stocks is None:
        try:
            from deploy import theme_radar as tr

            view = tr.get_lianban_view(asof)
            ladder_stocks = list(view.get("stocks") or [])
            if not asof:
                asof = str(view.get("trade_date") or "")[:10]
        except Exception:
            logger.exception("load lianban for theme_lanes failed")
            ladder_stocks = []

    asof_s = str(asof or "")[:10] or time.strftime("%Y-%m-%d")
    ladder_q = _quotes_from_ladder(ladder_stocks)
    qmap = dict(ladder_q)
    if quotes:
        for k, v in quotes.items():
            code = _norm6(k)
            if not code:
                continue
            cur = dict(qmap.get(code) or {})
            cur.update({kk: vv for kk, vv in v.items() if vv is not None})
            qmap[code] = cur

    # 定位源：显式入参 > 日更评分板/宇宙 > 天梯粗分（高度定龙）
    pos_rows = list(positioning or [])
    if not pos_rows:
        pos_rows = collect_positioning(asof_s)
    if not pos_rows:
        for code, q in qmap.items():
            lb_i = int(q.get("lbts") or 0)
            pos_rows.append({
                "code": code,
                "theme_name": q.get("theme_name") or "",
                "stock_role": (
                    "LIMITUP_LEADER" if lb_i >= confirm_lbts_for(code) else "FOLLOWER"
                ),
                "close": q.get("close"),
                "pct_chg": q.get("pct_chg"),
                "lbts": q.get("lbts"),
                "source": "ladder_fallback",
            })
    else:
        # 用天梯 lbts  refinement 龙头类型
        for row in pos_rows:
            code = _norm6(row.get("code") or "")
            q = qmap.get(code) or {}
            if row.get("lbts") is None and q.get("lbts") is not None:
                row["lbts"] = q.get("lbts")
            if row.get("close") is None and q.get("close") is not None:
                row["close"] = q.get("close")
            if row.get("pct_chg") is None and q.get("pct_chg") is not None:
                row["pct_chg"] = q.get("pct_chg")
            if not row.get("theme_name") and q.get("theme_name"):
                row["theme_name"] = q.get("theme_name")
            if str(row.get("stock_role") or "") in ("LIMITUP_LEADER", "TREND_LEADER"):
                row["stock_role"] = map_structure_role_to_stock_role(
                    "leader",
                    role_zh="龙头",
                    lbts=row.get("lbts") or q.get("lbts"),
                )

    # 合并定位键
    pos_by_code: dict[str, dict[str, Any]] = {}
    for row in pos_rows:
        code = _norm6(row.get("code") or row.get("symbol") or "")
        if not code:
            continue
        pos_by_code[code] = row

    # 推进状态：定位 ∪ 已有状态 ∪ 当日天梯
    codes = set(pos_by_code) | set(prev_stocks) | set(qmap)
    new_stocks: dict[str, dict[str, Any]] = {}
    for code in codes:
        pos = pos_by_code.get(code) or {}
        q = qmap.get(code) or {}
        close = q.get("close")
        if close is None:
            close = pos.get("close")
        pct = q.get("pct_chg")
        if pct is None:
            pct = pos.get("pct_chg")
        lbts = q.get("lbts")
        if lbts is None:
            lbts = pos.get("lbts")
        role = pos.get("stock_role") or (prev_stocks.get(code) or {}).get("stock_role")
        theme = (
            pos.get("theme_name")
            or q.get("theme_name")
            or (prev_stocks.get(code) or {}).get("theme_name")
        )
        name = (
            pos.get("name")
            or q.get("name")
            or (prev_stocks.get(code) or {}).get("name")
            or ""
        )
        # 无行情且无历史则跳过
        if code not in prev_stocks and close is None and pct is None and not lbts:
            continue
        new_stocks[code] = advance_stock_lane(
            prev_stocks.get(code),
            code=code,
            asof=asof_s,
            close=None if close is None else float(close),
            pct_chg=None if pct is None else float(pct),
            lbts=None if lbts is None else int(lbts),
            stock_role=role,
            theme_name=theme,
            name=str(name or ""),
        )

    themes = infer_theme_cycles(new_stocks)

    ladder_by_lbts: dict[int, list[str]] = {}
    for s in ladder_stocks or []:
        code = _norm6(s.get("code") or "")
        if not code:
            continue
        lb = max(1, int(s.get("lbts") or 1))
        ladder_by_lbts.setdefault(lb, []).append(market_code(code) or code)
        # 天梯名/题材回填
        row = new_stocks.get(code)
        if row:
            if not row.get("name") and s.get("name"):
                row["name"] = str(s.get("name") or "")
            if not row.get("theme_name") and (s.get("theme") or s.get("theme_name")):
                row["theme_name"] = str(s.get("theme") or s.get("theme_name") or "")

    # 定位源再回填一次名称（防止仅有历史锚点、当日定位后补）
    for code, pos in pos_by_code.items():
        row = new_stocks.get(code)
        if not row:
            continue
        if not row.get("name") and pos.get("name"):
            row["name"] = str(pos.get("name") or "")
        if not row.get("theme_name") and pos.get("theme_name"):
            row["theme_name"] = str(pos.get("theme_name") or "")
        if not row.get("stock_role") and pos.get("stock_role"):
            row["stock_role"] = pos.get("stock_role")
            row["stock_role_zh"] = STOCK_ROLE_ZH.get(
                str(pos.get("stock_role") or ""), pos.get("stock_role") or "—",
            )

    role_buckets: dict[str, list[str]] = {"leader": [], "core": [], "follow": []}
    for code, row in new_stocks.items():
        role_buckets[_role_bucket(row.get("stock_role"))].append(market_code(code) or code)

    lane_buckets: dict[str, list[str]] = {k: [] for k in LANE_ZH}
    for code, row in new_stocks.items():
        lane_buckets.setdefault(str(row.get("lane") or LANE_WAITING), []).append(
            market_code(code) or code,
        )

    digests: dict[str, dict[str, Any]] = {}
    for code, row in new_stocks.items():
        dig = stock_digest(row)
        code6 = _norm6(code) or code
        digests[code6] = dig
        sym = dig.get("symbol") or market_code(code6)
        if sym and sym != code6:
            digests[sym] = dig

    project_pools(
        store,
        ladder_by_lbts=ladder_by_lbts,
        role_buckets=role_buckets,
        lane_buckets=lane_buckets,
        digests=digests,
    )

    state = {
        "version": VERSION,
        "intent_flag": INTENT_FLAG,
        "asof": asof_s,
        "stocks": new_stocks,
        "themes": themes,
        "pool_ids": pool_ids,
        "counts": {
            "stocks": len(new_stocks),
            "ladder": len(ladder_stocks or []),
            "lanes": {k: len(v) for k, v in lane_buckets.items()},
            "roles": {k: len(v) for k, v in role_buckets.items()},
            "themes": len(themes),
        },
        "disclaimer": "题材作战池为研究投影：阶段性波段+连板确认+角色周期；≠买卖建议",
    }
    path = save_state(state, state_path)
    state["path"] = str(path)
    # 根池 runtime 摘要（含 digest 供前端成员表）
    try:
        root_members = normalize_codes(list(new_stocks.keys()))
        store.set_runtime(
            POOL_ROOT,
            resolved={
                "members": root_members,
                "member_rows": [digests[m] for m in root_members if m in digests],
                "stock_digest": digests,
                "ts": int(time.time()),
                "theme_cycle": {
                    k: {
                        "cycle": v.get("cycle"),
                        "cycle_zh": v.get("cycle_zh"),
                        "n": v.get("n"),
                        "evidence": v.get("evidence"),
                    }
                    for k, v in list(themes.items())[:40]
                },
                "counts": state["counts"],
                "asof": asof_s,
                "intent_flag": INTENT_FLAG,
            },
        )
    except Exception:
        logger.debug("set_runtime theme_root failed", exc_info=True)

    # 可选串联：题材宇宙就绪后扫 N/老鸭头；硬隔离由 sync_theme_monitor 自身保证
    if chain_monitor:
        try:
            from quant.pool.theme_monitor import sync_theme_monitor

            mon = sync_theme_monitor(store, asof=asof_s, refresh_entry=True)
            state["monitor"] = {
                "ok": bool(mon.get("ok")),
                "asof": mon.get("asof"),
                "n_universe": mon.get("n_universe"),
                "n_hits": mon.get("n_hits"),
                "counts": mon.get("counts"),
                "kpis": mon.get("kpis"),
                "theme_pools_mutated": mon.get("theme_pools_mutated"),
            }
        except Exception as exc:
            logger.exception("chain sync_theme_monitor failed")
            state["monitor"] = {"ok": False, "error": str(exc)}

    return state


__all__ = [
    "INTENT_FLAG",
    "LANE_ZH",
    "advance_stock_lane",
    "collect_positioning",
    "ensure_theme_tree",
    "infer_theme_cycles",
    "load_state",
    "map_structure_role_to_stock_role",
    "save_state",
    "stage_band_for",
    "stock_digest",
    "sync_theme_lanes",
]
