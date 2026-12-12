"""题材交接 + 持续主线 → 多角色日更评分板。

候选池来自主线卡 + 题材交接（新进·留守）的龙头/中军/可交易池全量；
批跑固定 llm=0，结果落盘 outputs/research_daily/YYYYMMDD.json。
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[2]
DEFAULT_STORE_DIR = _REPO / "outputs" / "research_daily"
# 主线+交接全池；安全上限防失控
DEFAULT_LIMIT = 80
HARD_CAP = 80

# 六维权重：题材 / 策略略高
DIM_WEIGHTS: dict[str, float] = {
    "price": 0.15,
    "fundamentals": 0.15,
    "event": 0.10,
    "macro": 0.10,
    "theme": 0.25,
    "playbook": 0.25,
}

# 候选优先级（越小越优先）
_PRIO_MAIN_LEADER = 0
_PRIO_MAIN_CORE = 1
_PRIO_MAIN_POOL = 2
_PRIO_RUNNER_LEADER = 3
_PRIO_RUNNER_CORE = 4
_PRIO_HANDOFF_LEADER = 5
_PRIO_HANDOFF_CORE = 6
_PRIO_HANDOFF_POOL = 7
_PRIO_PERSIST = 8


def _ymd(raw: str | None = None) -> str:
    if raw:
        s = str(raw).replace("-", "")[:8]
        if len(s) == 8 and s.isdigit():
            return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return date.today().isoformat()


def ladder_asof_ymd() -> str:
    """天梯交易日 YYYY-MM-DD；失败则空串。与 /api/theme/lianban.trade_date 对齐。"""
    try:
        from deploy import theme_radar as tr

        view = tr.get_lianban_view(None)
        td = str((view or {}).get("trade_date") or "")[:10]
        if len(td) >= 10:
            return td
    except Exception:
        logger.debug("ladder_asof_ymd via get_lianban_view failed", exc_info=True)
    try:
        from deploy import theme_radar as tr

        d8 = tr._resolve_ladder_date(None)
        return _ymd(d8) if d8 else ""
    except Exception:
        logger.debug("ladder_asof_ymd via resolve failed", exc_info=True)
        return ""


def resolve_board_asof(asof: str | None = None) -> str:
    """评分板目标日：显式 asof > 天梯 trade_date > 今天。"""
    if asof:
        return _ymd(asof)
    ladder = ladder_asof_ymd()
    return ladder or date.today().isoformat()


def _code6(raw: Any) -> str:
    s = str(raw or "").strip().replace(".", "")
    digits = "".join(c for c in s if c.isdigit())
    return digits[-6:] if len(digits) >= 6 else digits


def store_path(asof: str | None = None, *, store_dir: Path | None = None) -> Path:
    root = Path(store_dir or DEFAULT_STORE_DIR)
    return root / f"{_ymd(asof).replace('-', '')}.json"


def _latest_board_path(store_dir: Path | None = None) -> Path | None:
    root = Path(store_dir or DEFAULT_STORE_DIR)
    if not root.is_dir():
        return None
    files = sorted(
        (p for p in root.glob("????????.json") if p.is_file()),
        key=lambda p: p.stem,
        reverse=True,
    )
    return files[0] if files else None


def _ingest_name(
    name_map: dict[str, str], code: Any, name: Any, *, overwrite: bool,
) -> None:
    code6 = _code6(code)
    text = str(name or "").strip()
    if not code6 or not text:
        return
    if overwrite:
        name_map[code6] = text
    else:
        name_map.setdefault(code6, text)


def _ingest_theme_names(name_map: dict[str, str], theme: dict[str, Any]) -> None:
    struct = (theme or {}).get("structure") or {}
    leader = struct.get("leader") or {}
    if isinstance(leader, dict):
        _ingest_name(name_map, leader.get("code"), leader.get("name"), overwrite=True)
    for row in list(struct.get("core") or []) + list(struct.get("followers") or []):
        if isinstance(row, dict):
            _ingest_name(name_map, row.get("code"), row.get("name"), overwrite=False)


def _persistence_name_map(persist: dict[str, Any]) -> dict[str, str]:
    name_map: dict[str, str] = {}
    main = (persist or {}).get("mainline") or {}
    if isinstance(main.get("leader"), dict):
        leader = main.get("leader") or {}
        _ingest_name(name_map, leader.get("code"), leader.get("name"), overwrite=True)
    for theme in (persist or {}).get("themes") or []:
        _ingest_theme_names(name_map, theme)
    return name_map


def _enrich_items(
    items: list[dict[str, Any]], name_map: dict[str, str],
) -> tuple[list[dict[str, Any]], bool]:
    out_items = []
    changed = False
    for row in items:
        item = dict(row)
        if not str(item.get("name") or "").strip():
            n = name_map.get(_code6(item.get("symbol"))) or ""
            if n:
                item["name"] = n
                ctx = dict(item.get("theme_ctx") or {})
                ctx["stock_name"] = n
                item["theme_ctx"] = ctx
                changed = True
        out_items.append(item)
    return out_items, changed


def enrich_board_names(
    board: dict[str, Any],
    *,
    persist: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """给缺 name 的评分行补证券简称（读持续主线结构，不重跑研究）。"""
    items = list(board.get("items") or [])
    if not items or all(str(x.get("name") or "").strip() for x in items):
        return board
    if persist is None:
        try:
            from deploy import theme_radar as tr

            persist = tr.get_theme_persistence(
                date=board.get("asof"),
                n=30,
                top_n=10,
            )
        except Exception:
            logger.exception("enrich_board_names: persistence unavailable")
            return board
    name_map = _persistence_name_map(persist)
    out_items, changed = _enrich_items(items, name_map)
    if not changed:
        return board
    enriched = dict(board)
    enriched["items"] = out_items
    return enriched


def load_daily_board(
    asof: str | None = None,
    *,
    store_dir: Path | None = None,
    fallback_latest: bool = True,
    enrich_names: bool = True,
) -> dict[str, Any] | None:
    """读取评分板。asof 为空时先找今日文件，周末/休市可回退到最近一份。"""
    path = store_path(asof, store_dir=store_dir)
    if not path.is_file() and asof is None and fallback_latest:
        path = _latest_board_path(store_dir) or path
    if not path or not path.is_file():
        return None
    try:
        board = json.loads(path.read_text(encoding="utf-8"))
        result = enrich_board_names(board) if enrich_names else board
    except Exception:
        logger.exception("research_daily load failed: %s", path)
        return None
    return result


def _theme_ctx_thin(ctx: dict[str, Any] | None) -> bool:
    """查询串只有 source=api 等空壳时视为无题材上下文。"""
    if not ctx:
        return True
    keys = (
        "theme_name",
        "theme_id",
        "lifecycle",
        "structure_role",
        "fund_pos_streak",
        "fund_score",
        "persist_score",
        "streak",
        "present_streak",
        "universe_tradeable",
        "leader_code",
    )
    return not any(ctx.get(k) not in ("", None, []) for k in keys)


def _board_item_index(
    board: dict[str, Any], code: str,
) -> tuple[dict[str, Any] | None, dict[str, str]]:
    hit: dict[str, Any] | None = None
    stock_names: dict[str, str] = {}
    for item in board.get("items") or []:
        c = _code6(item.get("symbol"))
        n = str(
            item.get("name") or (item.get("theme_ctx") or {}).get("stock_name") or ""
        ).strip()
        if c and n:
            stock_names.setdefault(c, n)
        if c == code and hit is None:
            hit = item
    return hit, stock_names


def _item_context(item: dict[str, Any]) -> dict[str, Any]:
    ctx = dict(item.get("theme_ctx") or {})
    for source_key, ctx_key in (
        ("theme_name", "theme_name"),
        ("structure_role", "structure_role"),
        ("role_zh", "role_zh"),
        ("source", "source"),
        ("name", "stock_name"),
    ):
        if item.get(source_key) and not ctx.get(ctx_key):
            ctx[ctx_key] = item.get(source_key)
    return ctx


def _same_theme_names(board: dict[str, Any], theme: str) -> dict[str, str]:
    stock_names: dict[str, str] = {}
    for other in board.get("items") or []:
        if str(other.get("theme_name") or "") != theme:
            continue
        oc = _code6(other.get("symbol"))
        on = str(
            other.get("name")
            or (other.get("theme_ctx") or {}).get("stock_name")
            or ""
        ).strip()
        if oc and on:
            stock_names.setdefault(oc, on)
    return stock_names


def theme_ctx_for_symbol(
    symbol: str,
    *,
    asof: str | None = None,
    store_dir: Path | None = None,
) -> dict[str, Any]:
    """从最近日更评分板取出该票的题材上下文。"""
    code = _code6(symbol)
    if not code:
        return {}
    board = load_daily_board(
        asof,
        store_dir=store_dir,
        fallback_latest=True,
        enrich_names=True,
    )
    if not board:
        return {}
    item, stock_names = _board_item_index(board, code)
    if not item:
        return {}
    ctx = _item_context(item)
    # 同题材成员名一并带上，供结构池展示
    theme = str(ctx.get("theme_name") or item.get("theme_name") or "")
    if theme:
        for code6, name in _same_theme_names(board, theme).items():
            stock_names.setdefault(code6, name)
    if stock_names:
        prev = dict(ctx.get("stock_names") or {})
        prev.update(stock_names)
        ctx["stock_names"] = prev
    role = str(ctx.get("structure_role") or "")
    if ctx.get("leader_only") is None and role == "core":
        ctx["leader_only"] = False
    return {k: v for k, v in ctx.items() if v not in ("", None, [])}


def merge_theme_ctx(
    symbol: str,
    incoming: dict[str, Any] | None,
    *,
    asof: str | None = None,
    store_dir: Path | None = None,
) -> dict[str, Any]:
    """单票研究缺题材字段时，用日更板补齐。"""
    board_ctx = theme_ctx_for_symbol(symbol, asof=asof, store_dir=store_dir)
    incoming = dict(incoming or {})
    if incoming.get("source") in ("api", "", None) and board_ctx.get("source"):
        incoming.pop("source", None)
    if _theme_ctx_thin(incoming) and board_ctx:
        merged = dict(board_ctx)
        merged.update(
            {k: v for k, v in incoming.items() if v not in ("", None, [])}
        )
        return merged
    merged = dict(incoming)
    merged.update(
        {
            k: v
            for k, v in board_ctx.items()
            if merged.get(k) in ("", None, []) and v not in ("", None, [])
        }
    )
    return merged


def save_daily_board(
    board: dict[str, Any],
    *,
    store_dir: Path | None = None,
) -> Path:
    asof = str(board.get("asof") or date.today().isoformat())
    path = store_path(asof, store_dir=store_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(board, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def _structure_codes(struct: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    leader = struct.get("leader") or {}
    core_codes = [
        _code6(row.get("code") if isinstance(row, dict) else row)
        for row in struct.get("core") or []
    ]
    universe = [
        _code6(x) for x in (struct.get("universe_tradeable") or []) if _code6(x)
    ]
    leader_code = _code6(leader.get("code") if isinstance(leader, dict) else "")
    return leader_code, [c for c in core_codes if c], universe


def _theme_meta(theme: dict[str, Any] | None) -> dict[str, Any]:
    t = dict(theme or {})
    struct = dict(t.get("structure") or {})
    leader_code, core_codes, universe = _structure_codes(struct)
    return {
        "theme_name": str(t.get("label") or t.get("theme_name") or ""),
        "theme_id": str(t.get("label") or t.get("theme_id") or ""),
        "lifecycle": t.get("lifecycle") or t.get("lifecycle_zh") or "",
        "streak": t.get("streak") or t.get("present_streak"),
        "present_streak": t.get("present_streak") or t.get("streak"),
        "persist_score": t.get("persist_score") or t.get("score"),
        "fund_score": t.get("fund_score"),
        "fund_pos_streak": t.get("fund_pos_streak"),
        "net_inflow": t.get("net_inflow"),
        "one_day_tour": bool(t.get("one_day_tour")),
        "continuation_verdict": t.get("continuation_verdict") or "",
        "leader_code": leader_code or None,
        "core": core_codes,
        "universe_tradeable": universe,
        "structure": struct,
    }


def _name_from_structure(struct: dict[str, Any] | None, code: str) -> str:
    """从龙头/中军/跟风结构里取证券简称。"""
    c = _code6(code)
    if not c or not isinstance(struct, dict):
        return ""
    leader = struct.get("leader") or {}
    if isinstance(leader, dict) and _code6(leader.get("code")) == c:
        return str(leader.get("name") or "").strip()
    for bucket in ("core", "followers"):
        for row in struct.get(bucket) or []:
            if not isinstance(row, dict):
                continue
            if _code6(row.get("code")) == c:
                return str(row.get("name") or "").strip()
    return ""


def _add_candidate(
    bag: dict[str, dict[str, Any]],
    *,
    code: str,
    theme_ctx: dict[str, Any],
    role_zh: str,
    structure_role: str,
    source: str,
    priority: int,
    name: str = "",
) -> None:
    c = _code6(code)
    if not c or len(c) != 6:
        return
    ctx = dict(theme_ctx)
    # 结构体只用于取名，不灌进持久化 ctx
    struct = ctx.pop("structure", None) if "structure" in ctx else None
    if not isinstance(struct, dict):
        struct = (theme_ctx or {}).get("structure") or {}
    resolved = (name or "").strip() or _name_from_structure(struct, c)
    ctx["role_zh"] = role_zh
    ctx["structure_role"] = structure_role
    ctx["source"] = source
    if resolved:
        ctx["stock_name"] = resolved
    prev = bag.get(c)
    if prev is None or int(prev.get("priority", 99)) > priority:
        bag[c] = {
            "symbol": c,
            "name": resolved,
            "priority": priority,
            "theme_ctx": ctx,
            "theme_name": ctx.get("theme_name") or "",
            "role_zh": role_zh,
            "structure_role": structure_role,
            "source": source,
        }
    elif resolved and not prev.get("name"):
        prev["name"] = resolved
        prev_ctx = dict(prev.get("theme_ctx") or {})
        prev_ctx["stock_name"] = resolved
        prev["theme_ctx"] = prev_ctx


def _leader_details(
    meta: dict[str, Any], prefer_leader: dict[str, Any] | None,
) -> tuple[dict[str, Any], str, str]:
    # 主线卡 leader 覆盖。
    if (
        prefer_leader
        and isinstance(prefer_leader, dict)
        and prefer_leader.get("code")
    ):
        meta = dict(meta)
        meta["leader_code"] = _code6(prefer_leader.get("code"))
    # 显式补齐龙头/中军（即使不在 uni 列表）
    leader_code = _code6(meta.get("leader_code") or "")
    if prefer_leader and isinstance(prefer_leader, dict):
        leader_code = _code6(prefer_leader.get("code")) or leader_code
    leader_name = ""
    if prefer_leader and isinstance(prefer_leader, dict):
        leader_name = str(prefer_leader.get("name") or "").strip()
    if not leader_name:
        struct = meta.get("structure") or {}
        leader_name = _name_from_structure(struct, leader_code)
    return meta, leader_code, leader_name


def _ordered_candidates(
    struct: dict[str, Any],
    uni: list[str],
    leader_code: str,
    leader_name: str,
    prio_leader: int,
    prio_core: int,
    prio_pool: int,
) -> list[tuple[str, str, str, int, str]]:
    core_rows = [
        r
        for r in (struct.get("core") or [])
        if isinstance(r, dict) and _code6(r.get("code"))
    ]
    core_codes = {_code6(r.get("code")) for r in core_rows}

    ordered: list[tuple[str, str, str, int, str]] = []
    # 每项依次记录代码、角色、结构、优先级和名称。
    if leader_code:
        ordered.append(
            (leader_code, "龙头", "leader", prio_leader, leader_name),
        )
    for row in core_rows:
        c = _code6(row.get("code"))
        if not c or c == leader_code:
            continue
        ordered.append(
            (
                c,
                "中军",
                "core",
                prio_core,
                str(row.get("name") or "").strip(),
            ),
        )
    for code in uni:
        if code == leader_code or code in core_codes:
            continue
        # 可交易池其余成员：仍标中军/池
        ordered.append(
            (
                code,
                "中军",
                "core",
                prio_pool,
                _name_from_structure(struct, code),
            ),
        )
    return ordered


def _candidate_universe(
    ordered: list[tuple[str, str, str, int, str]], uni: list[str],
) -> tuple[list[str], dict[str, str]]:
    full_uni = []
    seen_u: set[str] = set()
    for code, *_rest in ordered:
        if code not in seen_u:
            seen_u.add(code)
            full_uni.append(code)
    for code in uni:
        if code not in seen_u:
            seen_u.add(code)
            full_uni.append(code)

    stock_names = {
        code: name
        for code, _rz, _sr, _pr, name in ordered
        if code and str(name or "").strip()
    }
    return full_uni, stock_names


def _candidate_rows(
    struct: dict[str, Any],
    uni: list[str],
    leader_code: str,
    leader_name: str,
    prio_leader: int,
    prio_core: int,
    prio_pool: int,
) -> tuple[list[tuple[str, str, str, int, str]], list[str], dict[str, str]]:
    struct = dict(struct or {})
    leader_name = leader_name or _name_from_structure(struct, leader_code)
    ordered = _ordered_candidates(
        struct, uni, leader_code, leader_name, prio_leader, prio_core, prio_pool,
    )
    full_uni, stock_names = _candidate_universe(ordered, uni)
    return ordered, full_uni, stock_names


def _add_theme_full_pool(
    bag: dict[str, dict[str, Any]],
    *,
    theme: dict[str, Any] | None,
    asof: str,
    source: str,
    prio_leader: int,
    prio_core: int,
    prio_pool: int,
    extra_universe: list[str] | None = None,
    prefer_leader: dict[str, Any] | None = None,
) -> None:
    """纳入题材的龙头 + 中军 + 可交易池（universe_tradeable）全部个股。"""
    meta = _theme_meta(theme)
    meta, leader_code, leader_name = _leader_details(meta, prefer_leader)
    struct = meta.get("structure") or {}
    uni = [
        _code6(x)
        for x in (extra_universe or meta.get("universe_tradeable") or [])
        if _code6(x)
    ]
    ordered, full_uni, stock_names = _candidate_rows(
        struct, uni, leader_code, leader_name, prio_leader, prio_core, prio_pool,
    )
    ctx_base = {
        **meta,
        "asof": asof,
        "universe_tradeable": full_uni,
        "stock_names": stock_names,
    }
    if leader_code and leader_name:
        ctx_base["leader_name"] = leader_name
    for code, role_zh, structure_role, prio, name in ordered:
        _add_candidate(
            bag,
            code=code,
            theme_ctx=ctx_base,
            role_zh=role_zh,
            structure_role=structure_role,
            source=source,
            priority=prio,
            name=name,
        )


def _persistence_context(
    date: str | None,
    persist: dict[str, Any] | None,
    rotation: dict[str, Any] | None,
) -> dict[str, Any]:
    if persist is None:
        from deploy import theme_radar as tr

        persist = tr.get_theme_persistence(date=date, n=30, top_n=10)
    if rotation is None:
        # persistence 已带 rotation_stage；单独 rotation 作补充
        rotation = persist.get("rotation_stage") or {}
        if not rotation.get("ok"):
            try:
                from deploy import theme_radar as tr

                rotation = tr.get_theme_rotation(date=date, n=5, top_n_track=10)
                rotation = rotation.get("rotation_stage") or rotation
            except Exception:
                logger.exception("research_daily rotation fallback failed")
                rotation = {}

    asof = (
        persist.get("trade_date")
        or (rotation.get("handoff") or {}).get("asof_date")
        or _ymd(date)
    )
    themes = list(persist.get("themes") or [])
    by_label = {str(t.get("label") or ""): t for t in themes if t.get("label")}
    main = persist.get("mainline") or {}
    primary = (
        main.get("primary") or persist.get("active_leader") or persist.get("strongest")
    )
    runner = main.get("runner_up")
    return {
        "asof": asof,
        "rotation": rotation,
        "themes": themes,
        "by_label": by_label,
        "main": main,
        "primary": primary,
        "runner": runner,
        "primary_meta": _theme_meta(primary),
    }


def _uniq_labs(raw: list[Any]) -> list[str]:
    out: list[str] = []
    for lab in raw:
        s = str(lab or "").strip()
        if s and s not in out:
            out.append(s)
    return out


def _handoff_labels(rotation: dict[str, Any]) -> dict[str, Any]:
    handoff = rotation.get("handoff") or {}
    days = list(rotation.get("days") or [])
    asof_day = days[-1] if days else {}
    stay_labels = _uniq_labs(list(asof_day.get("stay") or []))
    enter_labels = _uniq_labs(list(asof_day.get("enter") or []))
    exit_labels = _uniq_labs(
        list(asof_day.get("exit") or []) + list(handoff.get("drop") or [])
    )
    if not stay_labels:
        stay_labels = _uniq_labs(list(handoff.get("carry") or []))
    if not enter_labels:
        enter_labels = _uniq_labs(list(handoff.get("intrude") or []))
    handoff_labels: list[str] = []
    for lab in stay_labels + enter_labels:
        if lab not in handoff_labels and lab not in exit_labels:
            handoff_labels.append(lab)
    return {
        "stay": stay_labels,
        "enter": enter_labels,
        "exit": exit_labels,
        "handoff": handoff_labels,
        "exit_set": set(exit_labels),
    }


def _persistent_themes(themes: list[dict[str, Any]], exit_set: set[str]) -> list[dict[str, Any]]:
    # 4) 持续主线 streak>=2：全池补齐（已覆盖题材再扫一遍确保中军不漏）
    #    今日退出题材不再入池（即使 streak 仍≥2）
    persist_themes = [
        t
        for t in themes
        if int(t.get("streak") or t.get("present_streak") or 0) >= 2
        and str(t.get("label") or "") not in exit_set
    ]
    persist_themes.sort(
        key=lambda t: (
            -int(t.get("streak") or 0),
            -float(t.get("persist_score") or t.get("score") or 0),
        ),
    )
    return persist_themes


def _persist_source(
    lab: str, primary: dict[str, Any], runner: dict[str, Any], handoff_set: set[str],
) -> tuple[str, int, int, int]:
    primary_label = str((primary or {}).get("label") or "")
    runner_label = str((runner or {}).get("label") or "")
    if lab == primary_label:
        return "mainline", _PRIO_MAIN_LEADER, _PRIO_MAIN_CORE, _PRIO_MAIN_POOL
    if lab == runner_label:
        return "runner_up", _PRIO_RUNNER_LEADER, _PRIO_RUNNER_CORE, _PRIO_RUNNER_CORE
    if lab in handoff_set:
        return "handoff", _PRIO_HANDOFF_LEADER, _PRIO_HANDOFF_CORE, _PRIO_HANDOFF_POOL
    return "persist", _PRIO_PERSIST, _PRIO_PERSIST, _PRIO_PERSIST


def _universe_response(
    bag: dict[str, dict[str, Any]],
    limit: int,
    primary_meta: dict[str, Any],
    labels: dict[str, Any],
    persist_n: int,
    asof: str,
) -> dict[str, Any]:
    ranked = sorted(
        bag.values(),
        key=lambda x: (int(x["priority"]), x["symbol"]),
    )
    raw_limit = int(limit) if limit is not None else DEFAULT_LIMIT
    if raw_limit <= 0:
        raw_limit = HARD_CAP
    limit_n = max(1, min(HARD_CAP, raw_limit))
    items = ranked[:limit_n]
    return {
        "ok": True,
        "asof": _ymd(asof),
        "limit": limit_n,
        "pool_n": len(ranked),
        "n": len(items),
        "items": items,
        "mainline_label": primary_meta.get("theme_name") or "",
        "handoff_labels": labels["handoff"][:15],
        "stay_labels": labels["stay"][:15],
        "enter_labels": labels["enter"][:15],
        "exit_labels": labels["exit"][:15],
        "persist_n": persist_n,
        "sources": {
            "mainline": sum(1 for x in items if x["source"] == "mainline"),
            "runner_up": sum(1 for x in items if x["source"] == "runner_up"),
            "handoff": sum(1 for x in items if x["source"] == "handoff"),
            "persist": sum(1 for x in items if x["source"] == "persist"),
        },
    }


def build_daily_universe(
    *,
    date: str | None = None,
    limit: int = DEFAULT_LIMIT,
    persist: dict[str, Any] | None = None,
    rotation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """主线 + 题材交接：各题材龙头/中军/可交易池全量入池。"""
    context = _persistence_context(date, persist, rotation)
    asof, themes, by_label = context["asof"], context["themes"], context["by_label"]
    main, primary, runner = context["main"], context["primary"], context["runner"]
    primary_meta = context["primary_meta"]
    bag: dict[str, dict[str, Any]] = {}

    # 1) 今日主线：龙头 + 中军 + 可交易池
    _add_theme_full_pool(
        bag,
        theme=primary,
        asof=asof,
        source="mainline",
        prio_leader=_PRIO_MAIN_LEADER,
        prio_core=_PRIO_MAIN_CORE,
        prio_pool=_PRIO_MAIN_POOL,
        extra_universe=list(main.get("universe_tradeable") or []),
        prefer_leader=main.get("leader")
        if isinstance(main.get("leader"), dict)
        else None,
    )

    # 2) 次主线：同样全池
    if runner:
        _add_theme_full_pool(
            bag,
            theme=runner,
            asof=asof,
            source="runner_up",
            prio_leader=_PRIO_RUNNER_LEADER,
            prio_core=_PRIO_RUNNER_CORE,
            prio_pool=_PRIO_RUNNER_CORE,
        )

    # 3) 题材交接：新进 / 留守题材 → 龙头+中军+可交易池；退出题材明确剔除
    labels = _handoff_labels(context["rotation"])
    handoff_labels = labels["handoff"]
    exit_set = labels["exit_set"]
    for lab in handoff_labels:
        t = by_label.get(lab)
        if not t:
            continue
        _add_theme_full_pool(
            bag,
            theme=t,
            asof=asof,
            source="handoff",
            prio_leader=_PRIO_HANDOFF_LEADER,
            prio_core=_PRIO_HANDOFF_CORE,
            prio_pool=_PRIO_HANDOFF_POOL,
        )

    persist_themes = _persistent_themes(themes, exit_set)
    handoff_set = set(handoff_labels)
    for t in persist_themes:
        lab = str(t.get("label") or "")
        src, pl, pc, pp = _persist_source(
            lab, primary, runner, handoff_set,
        )
        _add_theme_full_pool(
            bag,
            theme=t,
            asof=asof,
            source=src,
            prio_leader=pl,
            prio_core=pc,
            prio_pool=pp,
        )

    return _universe_response(
        bag, limit, primary_meta, labels, len(persist_themes), asof,
    )


def _track_score(track: Any) -> float:
    """stance×confidence → 0–100。"""
    if not isinstance(track, dict):
        # TrackConclusion
        try:
            track = track.to_dict() if hasattr(track, "to_dict") else dict(track)
        except Exception:
            return 40.0
    stance = str(track.get("stance") or "neutral")
    conf = float(track.get("confidence") or 0.0)
    conf = max(0.0, min(1.0, conf))
    if stance == "not_ready":
        return 35.0
    if stance == "positive":
        return round(50.0 + 50.0 * conf, 1)
    if stance == "negative":
        return round(50.0 - 50.0 * conf, 1)
    return round(45.0 + 10.0 * conf, 1)  # neutral


def _theme_score(theme_ctx: dict[str, Any] | None) -> float:
    ctx = dict(theme_ctx or {})
    score = 45.0
    try:
        streak = int(ctx.get("streak") or ctx.get("present_streak") or 0)
    except (TypeError, ValueError):
        streak = 0
    score += min(25.0, max(0, streak) * 4.0)
    try:
        ps = float(ctx.get("persist_score") or 0)
    except (TypeError, ValueError):
        ps = 0.0
    if ps > 0:
        # persist_score 量纲不一，按 0–100 夹紧
        score += min(20.0, ps / 5.0) if ps > 20 else min(20.0, ps * 0.2)
    try:
        fs = float(ctx.get("fund_score") or 0)
    except (TypeError, ValueError):
        fs = 0.0
    if fs > 0:
        score += (
            min(15.0, (fs - 40.0) * 0.25) if fs >= 40 else -min(10.0, (40.0 - fs) * 0.2)
        )
    if ctx.get("one_day_tour"):
        score -= 20.0
    return round(max(0.0, min(100.0, score)), 1)


def _playbook_score(payload: dict[str, Any]) -> float:
    pb = payload.get("strategy_playbook") or {}
    elig = payload.get("eligibility") or pb.get("eligibility") or {}
    scale = payload.get("research_scale") or pb.get("research_scale") or {}
    tradeable = bool(
        payload.get("tradeable") if "tradeable" in payload else pb.get("tradeable")
    )
    try:
        size_mult = float(
            payload.get("size_mult")
            if payload.get("size_mult") is not None
            else (
                scale.get("combined_size_mult")
                or scale.get("size_mult")
                or pb.get("size_mult")
                or 0
            )
        )
    except (TypeError, ValueError):
        size_mult = 0.0
    elig_ok = elig.get("ok") is not False
    score = 25.0
    if elig_ok:
        score += 25.0
    if tradeable:
        score += 25.0
    score += max(0.0, min(25.0, size_mult * 25.0))
    action = str(payload.get("strategy_action") or pb.get("action") or "")
    if action == "enter":
        score += 5.0
    elif action in ("veto", "watch") and not tradeable:
        score -= 5.0
    return round(max(0.0, min(100.0, score)), 1)


def score_report(
    payload: dict[str, Any],
    *,
    theme_ctx: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """从单票 research 产物合成六维分 + 综合分。"""
    tracks = payload.get("tracks") or {}
    if (
        isinstance(tracks, dict)
        and tracks
        and not isinstance(
            next(iter(tracks.values()), None),
            dict,
        )
    ):
        # TrackConclusion objects
        tracks = {
            k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in tracks.items()
        }
    dims = {
        "price": _track_score(tracks.get("price") or {}),
        "fundamentals": _track_score(tracks.get("fundamentals") or {}),
        "event": _track_score(tracks.get("event") or {}),
        "macro": _track_score(tracks.get("macro") or {}),
        "theme": _theme_score(theme_ctx or payload.get("theme_ctx")),
        "playbook": _playbook_score(payload),
    }
    total = 0.0
    wsum = 0.0
    for k, w in DIM_WEIGHTS.items():
        total += float(dims.get(k) or 0) * w
        wsum += w
    composite = round(total / wsum, 1) if wsum else 0.0
    return {
        "dimensions": dims,
        "weights": dict(DIM_WEIGHTS),
        "composite": composite,
    }


def _board_stale_vs_ladder(board: dict[str, Any] | None, target_asof: str) -> bool:
    if not board or not target_asof:
        return False
    asof = str(board.get("asof") or "")[:10]
    return bool(asof and target_asof and asof < target_asof)


def annotate_board_freshness(
    board: dict[str, Any] | None,
    *,
    ladder: str | None = None,
) -> dict[str, Any] | None:
    """给评分板打上 ladder_asof / stale，便于前端自动重跑。"""
    if not board:
        return board
    out = dict(board)
    ladder_asof = (ladder or ladder_asof_ymd() or "")[:10]
    out["ladder_asof"] = ladder_asof
    out["stale"] = _board_stale_vs_ladder(out, ladder_asof)
    return out


def _cached_board(
    date: str | None, force: bool, store_dir: Path | None,
) -> dict[str, Any] | None:
    if force:
        return None
    # date 为空时允许回退到最近交易日板（周末/休市）
    cached = load_daily_board(
        date,
        store_dir=store_dir,
        fallback_latest=(date is None),
    )
    if not (cached and cached.get("ok") and cached.get("items")):
        return None
    target = resolve_board_asof(date)
    if _board_stale_vs_ladder(cached, target):
        # 有昨板但落后天梯 → 视为无缓存，强制重算目标日
        logger.info(
            "research_daily cache stale: board=%s ladder/target=%s",
            cached.get("asof"),
            target,
        )
        return None
    cached = dict(cached)
    cached["cached"] = True
    return annotate_board_freshness(cached, ladder=target)


def _theme_ctx_payload(theme_ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        k: theme_ctx[k]
        for k in (
            "theme_name",
            "theme_id",
            "lifecycle",
            "streak",
            "present_streak",
            "persist_score",
            "fund_score",
            "fund_pos_streak",
            "one_day_tour",
            "leader_code",
            "structure_role",
            "role_zh",
            "source",
            "asof",
            "universe_tradeable",
            "core",
            "continuation_verdict",
            "stock_name",
        )
        if k in theme_ctx and theme_ctx[k] not in ("", None, [])
    }


def _research_row(
    item: dict[str, Any], research_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    symbol = item["symbol"]
    theme_ctx = dict(item.get("theme_ctx") or {})
    theme_ctx.setdefault("source", item.get("source") or "dailyboard")
    try:
        payload = research_fn(symbol, theme_ctx)
    except Exception as exc:
        logger.exception("research_daily failed for %s", symbol)
        return None, {"symbol": symbol, "error": str(exc)[:200]}
    if not isinstance(payload, dict):
        return None, {"symbol": symbol, "error": "invalid_payload"}
    scored = score_report(payload, theme_ctx=theme_ctx)
    pb = payload.get("strategy_playbook") or {}
    stock_name = str(item.get("name") or theme_ctx.get("stock_name") or "").strip()
    row = {
        "symbol": symbol,
        "name": stock_name,
        "theme_name": item.get("theme_name") or theme_ctx.get("theme_name") or "",
        "role_zh": item.get("role_zh") or "",
        "structure_role": item.get("structure_role") or "",
        "source": item.get("source") or "",
        "recommendation": payload.get("recommendation") or "",
        "confidence": payload.get("confidence"),
        "strategy_action": payload.get("strategy_action") or pb.get("action") or "",
        "tradeable": bool(
            payload.get("tradeable")
            if "tradeable" in payload
            else pb.get("tradeable")
        ),
        "size_mult": payload.get("size_mult")
        if payload.get("size_mult") is not None
        else pb.get("size_mult"),
        "dimensions": scored["dimensions"],
        "composite": scored["composite"],
        "theme_ctx": _theme_ctx_payload(theme_ctx),
        "ok": bool(payload.get("ok", True)),
        "status": payload.get("status") or "",
    }
    return row, None


def _board_payload(
    universe: dict[str, Any],
    rows: list[dict[str, Any]],
    errors: list[dict[str, str]],
    t0: float,
    asof: str,
) -> dict[str, Any]:
    from quant.analysis.dailyboard_hitrate_policy import (
        CALIBRATION_REPORT,
        CALIB_WINNER,
        DEFAULT_HOLD_DAYS,
        EXEC_WINNER,
        HOLD_DAYS_MAX,
        HOLD_FALLBACK,
        HOLD_HORIZON_REPORT,
        HOLD_WINNER,
        LAYOUT_WINNER,
        MULTIWINDOW_REPORT,
        POSITIVE_RETURN_WATCH,
        T1_EXIT_DEFAULT,
        T1_EXIT_FOCUS,
        T1_EXIT_MAX,
        T1_HOLD_REPORT,
        VERSION as HITRATE_VERSION,
        WINNER_ID as HITRATE_WINNER,
        board_reliability,
        sort_board_rows,
    )

    # t1_v6：可交易 → 连3优先于≥4 → blend → 题材分；出场遵守 T+1
    sort_board_rows(rows)
    reliability = board_reliability(rows, asof=asof)
    return {
        "ok": True,
        "cached": False,
        "asof": asof,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.time() - t0, 2),
        "llm": 0,
        "universe": {
            "n": universe.get("n"),
            "limit": universe.get("limit"),
            "mainline_label": universe.get("mainline_label"),
            "handoff_labels": universe.get("handoff_labels"),
            "stay_labels": universe.get("stay_labels"),
            "enter_labels": universe.get("enter_labels"),
            "exit_labels": universe.get("exit_labels"),
            "persist_n": universe.get("persist_n"),
            "sources": universe.get("sources"),
        },
        "weights": dict(DIM_WEIGHTS),
        "hitrate_policy": {
            "version": HITRATE_VERSION,
            "winner_id": HITRATE_WINNER,
            "layout_winner": LAYOUT_WINNER,
            "calib_winner": CALIB_WINNER,
            "exec_winner": EXEC_WINNER,
            "hold_winner": HOLD_WINNER,
            "hold_fallback": HOLD_FALLBACK,
            "t1_exit_focus": T1_EXIT_FOCUS,
            "t1_exit_default": T1_EXIT_DEFAULT,
            "t1_exit_max": T1_EXIT_MAX,
            "default_hold_days": DEFAULT_HOLD_DAYS,
            "hold_days_max": HOLD_DAYS_MAX,
            "multiwindow_report": MULTIWINDOW_REPORT,
            "calibration_report": CALIBRATION_REPORT,
            "hold_horizon_report": HOLD_HORIZON_REPORT,
            "t1_hold_report": T1_HOLD_REPORT,
            "positive_return_watch": list(POSITIVE_RETURN_WATCH),
            "note": "连3∩甜区→T+1开盘卖；一般甜区→T+1收盘卖；最多T+2收",
        },
        "reliability": reliability,
        "items": rows,
        "errors": errors,
        "n": len(rows),
    }


def run_daily_board(
    *,
    date: str | None = None,
    limit: int = DEFAULT_LIMIT,
    research_fn: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    force: bool = False,
    store_dir: Path | None = None,
    include_deep_report: bool = True,
    stockdb_home: str | None = None,
) -> dict[str, Any]:
    """组装候选池 → 逐票研究 → 评分 →（可选）200日资金/筹码/题材共振深报 → 落盘。

    research_fn(symbol, theme_ctx) → research API 同构 payload。
    date 为空时对齐天梯 trade_date，避免仍落成昨板。
    include_deep_report：评分板刷新后为每只候选挂深报（研究证据，≠买卖建议）。
    """
    target_asof = resolve_board_asof(date)
    cached = _cached_board(date or target_asof, force, store_dir)
    if cached is not None:
        # 旧缓存无深报时，按需补挂（不改六维分，只补 deep_*）
        if include_deep_report and not cached.get("deep_report_attached"):
            try:
                from quant.analysis.dailyboard_stock_report import attach_deep_reports

                cached = attach_deep_reports(cached, stockdb_home=stockdb_home)
                save_daily_board(cached, store_dir=store_dir)
            except Exception:
                logger.exception("attach deep reports on cache failed")
        return cached

    t0 = time.time()
    # 显式用目标日拉持续主线，避免 persistence 回落昨板
    universe = build_daily_universe(date=target_asof, limit=limit)
    asof = universe.get("asof") or target_asof
    # persistence 若仍返回更旧 asof，强制抬到天梯日（文件名/展示一致）
    if target_asof and str(asof)[:10] < target_asof:
        logger.warning(
            "research_daily universe asof %s < ladder %s; pinning to ladder",
            asof,
            target_asof,
        )
        asof = target_asof
    if research_fn is None:
        raise ValueError("research_fn required")

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for item in universe.get("items") or []:
        row, error = _research_row(item, research_fn)
        if error is not None:
            errors.append(error)
        elif row is not None:
            rows.append(row)

    board = _board_payload(universe, rows, errors, t0, asof)
    if include_deep_report and board.get("items"):
        try:
            from quant.analysis.dailyboard_stock_report import attach_deep_reports

            board = attach_deep_reports(board, stockdb_home=stockdb_home)
            board["elapsed_sec"] = round(time.time() - t0, 2)
        except Exception:
            logger.exception("attach deep reports failed")
            board["deep_report_attached"] = False
    path = save_daily_board(board, store_dir=store_dir)
    board["path"] = str(path)
    return annotate_board_freshness(board, ladder=target_asof)
