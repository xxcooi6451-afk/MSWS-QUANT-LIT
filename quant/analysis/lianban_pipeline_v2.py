"""连板流水线 V2 组装：日标签 + 一进二 Top3 + 二进三身份分档。

供 scripts 与 deploy.theme_radar 共用；输入为已加载的梯子行。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from quant.analysis.daily_elite_labels import build_daily_elite_labels
from quant.analysis.erjinsan_identity import (
    apply_s_small_and_tiers,
    build_true_lb2_events,
    select_tradable_top,
)
from quant.analysis.yijiner_promote import exclude_pass, market_emotion


def _i(v: Any, default: int = 0) -> int:
    try:
        if v is None or v == "":
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _f(v: Any, default: float | None = None) -> float | None:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _theme_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    c: dict[str, int] = defaultdict(int)
    for r in rows:
        t = str(r.get("theme") or r.get("best_concept") or "").strip()
        if t:
            c[t] += 1
    return dict(c)


_PRIORITY_RANK = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}


def _stock_theme_labels(row: Mapping[str, Any]) -> list[str]:
    """个股涉及题材：优先通达信所属概念（细/中），再补天梯 theme/reason。"""
    from quant.analysis.theme_event_tree import split_theme_labels

    out: list[str] = []
    seen: set[str] = set()

    def _add(lab: str) -> None:
        s = str(lab or "").strip()
        if not s:
            return
        key = s.lower()
        if key in seen:
            return
        seen.add(key)
        out.append(s)

    # 1) TDX 所属概念：细/中优先（主题确认），再宽概念/行业
    fine = list(row.get("tdx_fine_names") or [])
    all_tdx = list(row.get("tdx_concept_names") or [])
    for lab in fine:
        _add(lab)
    for lab in all_tdx:
        _add(lab)
    # 兼容直接挂 concepts 对象列表
    for c in row.get("tdx_concepts") or []:
        if isinstance(c, Mapping):
            _add(str(c.get("name") or ""))
        else:
            _add(str(c))

    # 2) 天梯/原因标签兜底
    for raw in (
        row.get("theme"),
        row.get("best_concept"),
        row.get("reason"),
    ):
        for lab in split_theme_labels(str(raw or "")):
            _add(lab)
    return out


def _overlap_stock_sort_key(row: Mapping[str, Any]) -> tuple:
    pri = str(row.get("priority") or "")
    return (
        _PRIORITY_RANK.get(pri, 9),
        -_i(row.get("score") or row.get("identity_score")),
        -_i(row.get("lbts")),
        -(_f(row.get("suggest_cheng")) or 0.0),
        str(row.get("code") or ""),
    )


def _slim_overlap_stock(
    row: Mapping[str, Any], *, pools: Sequence[str]
) -> dict[str, Any]:
    concepts = [
        {
            "name": str(c.get("name")),
            "level": str(c.get("level") or ""),
            "kind": str(c.get("kind") or ""),
            "member_count": _i(c.get("member_count")),
        }
        for c in row.get("tdx_concepts") or []
        if isinstance(c, Mapping) and c.get("name")
    ]
    return {
        "code": str(row.get("code") or ""),
        "name": str(row.get("name") or ""),
        "theme": str(row.get("theme") or row.get("best_concept") or ""),
        "lbts": _i(row.get("lbts")),
        "score": _i(row.get("score") or row.get("identity_score")),
        "priority": str(row.get("priority") or ""),
        "suggest_cheng": _f(row.get("suggest_cheng")),
        "pool": str(row.get("pool") or ""),
        "pools": list(pools),
        "is_mainline": bool(row.get("is_mainline")),
        "is_theme_earliest_lb2": bool(row.get("is_theme_earliest_lb2")),
        "is_max_height": bool(row.get("is_max_height")),
        "tdx_concepts": concepts,
        "tdx_concept_names": list(row.get("tdx_concept_names") or [c["name"] for c in concepts]),
        "tdx_fine_names": list(row.get("tdx_fine_names") or []),
    }


def _dedupe_overlap_stocks(
    stocks: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    by_code: dict[str, dict[str, Any]] = {}
    for raw in stocks or []:
        code = str(raw.get("code") or "").strip()
        if not code:
            continue
        pool_tag = str(raw.get("_overlap_pool") or raw.get("pool") or "").strip()
        if code not in by_code:
            by_code[code] = {"row": dict(raw), "pools": []}
        else:
            prev = by_code[code]["row"]
            if _overlap_stock_sort_key(raw) < _overlap_stock_sort_key(prev):
                by_code[code]["row"] = dict(raw)
        if pool_tag and pool_tag not in by_code[code]["pools"]:
            by_code[code]["pools"].append(pool_tag)
    return by_code


def _theme_meta_by_name(by_code):
    meta_by_name: dict[str, dict[str, Any]] = {}
    for pack in by_code.values():
        for concept in pack["row"].get("tdx_concepts") or []:
            if not isinstance(concept, Mapping):
                continue
            name = str(concept.get("name") or "").strip()
            if not name or name in meta_by_name:
                continue
            meta_by_name[name] = {
                "level": str(concept.get("level") or ""),
                "kind": str(concept.get("kind") or ""),
                "member_count": _i(concept.get("member_count")),
                "concept_id": str(concept.get("concept_id") or ""),
            }
    return meta_by_name


def _theme_from_codes(label, codes, by_code, meta_by_name):
    rows = [
        _slim_overlap_stock(by_code[code]["row"], pools=by_code[code]["pools"])
        for code in codes
        if code in by_code
    ]
    rows.sort(key=_overlap_stock_sort_key)
    max_lbts = max((_i(row.get("lbts")) for row in rows), default=0)
    if max_lbts <= 0 and rows:
        max_lbts = 1
    meta = meta_by_name.get(label) or {}
    return {
        "theme": label,
        "stock_n": len(rows),
        "max_lbts": max_lbts,
        "score_sum": sum(_i(row.get("score")) for row in rows),
        "stocks": rows,
        "concept_level": meta.get("level") or "",
        "concept_kind": meta.get("kind") or "",
        "member_count": meta.get("member_count") or 0,
        "concept_id": meta.get("concept_id") or "",
    }


def _build_overlap_themes(
    by_code: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    theme_codes: dict[str, list[str]] = defaultdict(list)
    theme_seen: dict[str, set[str]] = defaultdict(set)
    for code, pack in by_code.items():
        labels = _stock_theme_labels(pack["row"])
        pack["row"]["_themes"] = labels
        for label in labels:
            if code in theme_seen[label]:
                continue
            theme_seen[label].add(code)
            theme_codes[label].append(code)

    meta_by_name = _theme_meta_by_name(by_code)

    level_rank = {"细概念": 0, "中概念": 1, "宽概念": 2, "行业": 3}
    themes: list[dict[str, Any]] = []
    for label, codes in theme_codes.items():
        themes.append(_theme_from_codes(label, codes, by_code, meta_by_name))
    themes.sort(
        key=lambda t: (
            -int(t.get("stock_n") or 0),
            level_rank.get(str(t.get("concept_level") or ""), 9),
            _i(t.get("member_count"), 9999),
            -int(t.get("max_lbts") or 0),
            str(t.get("theme") or ""),
        )
    )
    return themes


def _overlap_degree_tier(hit_n: int) -> str:
    """个股命中重合题材数 → 重合度档。"""
    n = int(hit_n or 0)
    if n >= 3:
        return "高重合"
    if n == 2:
        return "中重合"
    if n == 1:
        return "低重合"
    return "孤立"


_ROLE_RANK = {"龙头": 0, "中军": 1, "其他": 2}


def _pool_role_score(row: Mapping[str, Any]) -> tuple:
    """概念内分档键：板高 → 分 → 身份旗 → 代码。"""
    flag = 0
    if row.get("is_max_height") or row.get("is_theme_earliest_lb2"):
        flag = 1
    return (
        -_i(row.get("lbts")),
        -_i(row.get("score") or row.get("identity_score")),
        -flag,
        _PRIORITY_RANK.get(str(row.get("priority") or ""), 9),
        str(row.get("code") or ""),
    )


def _assign_roles_in_pool(
    stocks: Sequence[Mapping[str, Any]],
    *,
    core_n: int = 3,
) -> dict[str, str]:
    """池内个股 → 龙头/中军/其他。"""
    rows = [s for s in stocks or [] if str(s.get("code") or "").strip()]
    rows.sort(key=_pool_role_score)
    out: dict[str, str] = {}
    if not rows:
        return out
    core_end = 1 + max(0, min(int(core_n), max(0, len(rows) - 1)))
    for i, s in enumerate(rows):
        code = str(s.get("code") or "")
        if i == 0:
            out[code] = "龙头"
        elif i < core_end:
            out[code] = "中军"
        else:
            out[code] = "其他"
    return out


def _best_role(*roles: str) -> str:
    best = "其他"
    best_i = 99
    for r in roles:
        lab = str(r or "").strip() or "其他"
        i = _ROLE_RANK.get(lab, 9)
        if i < best_i:
            best_i = i
            best = lab if lab in _ROLE_RANK else "其他"
    return best


def _role_maps(themes_out):
    role_by_theme: dict[str, dict[str, str]] = {}
    theme_meta = {
        str(t.get("theme") or ""): t for t in themes_out if t.get("theme")
    }
    for theme in themes_out:
        label = str(theme.get("theme") or "")
        if not label:
            continue
        role_by_theme[label] = _assign_roles_in_pool(theme.get("stocks") or [])
    return role_by_theme, theme_meta


def _mid_role_info(mid_list, role_by_theme, code):
    roles = []
    names = []
    for meta in mid_list:
        name = str(meta.get("name") or "")
        if not name:
            continue
        names.append(name)
        theme_roles = role_by_theme.get(name) or {}
        roles.append(theme_roles.get(code) or "其他")
    mid_role = _best_role(*roles) if roles else "其他"
    return mid_role, names[0] if names else "", names


def _skip_fine_target(fine, fine_list, theme_meta, stock_n, min_overlap):
    has_overlap_fine = any(
        _i((theme_meta.get(str(x.get("name") or "")) or {}).get("stock_n"))
        >= int(min_overlap)
        for x in fine_list
    )
    return (
        fine_list
        and has_overlap_fine
        and stock_n < int(min_overlap)
        and str(fine.get("level") or "") == "细概念"
    )


def _fine_row(
    fine,
    *,
    code,
    slim,
    meta,
    fine_role,
    stock_n,
    mid_role,
    primary_mid,
    mid_names,
):
    name = str(fine.get("name") or "").strip()
    return {
        "fine_concept": name,
        "code": code,
        "name": slim.get("name") or "",
        "mid_role": mid_role,
        "fine_role": fine_role,
        "mid_concept": primary_mid,
        "mid_concepts": mid_names,
        "lbts": slim.get("lbts") or 0,
        "score": slim.get("score") or 0,
        "priority": slim.get("priority") or "",
        "pools": slim.get("pools") or [],
        "fine_level": str(fine.get("level") or meta.get("concept_level") or ""),
        "fine_stock_n": stock_n,
        "member_count": _i(fine.get("member_count") or meta.get("member_count")),
    }


def _fine_target_rows(
    fine_targets,
    fine_list,
    *,
    code,
    slim,
    theme_meta,
    role_by_theme,
    min_overlap,
    mid_role,
    primary_mid,
    mid_names,
):
    rows = []
    for fine in fine_targets:
        name = str(fine.get("name") or "").strip()
        if not name:
            continue
        meta = theme_meta.get(name) or {}
        stock_n = _i(meta.get("stock_n"))
        fine_role = (role_by_theme.get(name) or {}).get(code) or "其他"
        if _skip_fine_target(fine, fine_list, theme_meta, stock_n, min_overlap):
            continue
        rows.append(
            _fine_row(
                fine,
                code=code,
                slim=slim,
                meta=meta,
                fine_role=fine_role,
                stock_n=stock_n,
                mid_role=mid_role,
                primary_mid=primary_mid,
                mid_names=mid_names,
            )
        )
    return rows


def _fallback_role_row(code, slim, mid_role, primary_mid, mid_names):
    return {
        "fine_concept": "—",
        "code": code,
        "name": slim.get("name") or "",
        "mid_role": mid_role,
        "fine_role": "其他",
        "mid_concept": primary_mid,
        "mid_concepts": mid_names,
        "lbts": slim.get("lbts") or 0,
        "score": slim.get("score") or 0,
        "priority": slim.get("priority") or "",
        "pools": slim.get("pools") or [],
        "fine_level": "",
        "fine_stock_n": 0,
        "member_count": 0,
    }


def _role_row_sort_key(row):
    return (
        _ROLE_RANK.get(str(row.get("fine_role") or ""), 9),
        _ROLE_RANK.get(str(row.get("mid_role") or ""), 9),
        -_i(row.get("lbts")),
        -_i(row.get("score")),
        str(row.get("fine_concept") or ""),
        str(row.get("code") or ""),
    )


def _build_concept_role_rows(
    by_code: dict[str, dict[str, Any]],
    themes_out: Sequence[Mapping[str, Any]],
    *,
    min_overlap: int = 2,
) -> list[dict[str, Any]]:
    """六列表：序号/细分概念/代码/名称/中级角色/细分角色。

    一行 = 一只股 × 一个细分概念（优先有重合的细概念）。
    角色在「该概念当日流水线池内」按板高/分档。
    """
    role_by_theme, theme_meta = _role_maps(themes_out)

    rows_out: list[dict[str, Any]] = []
    for code, pack in by_code.items():
        row = pack["row"]
        slim = _slim_overlap_stock(row, pools=pack["pools"])
        concepts = [
            c for c in (row.get("tdx_concepts") or [])
            if isinstance(c, Mapping) and c.get("name")
        ]
        fine_list = [c for c in concepts if c.get("level") == "细概念"]
        mid_list = [c for c in concepts if c.get("level") == "中概念"]
        # 无细概念时用中概念占细分列，保证有行可看
        fine_targets = fine_list or mid_list or [
            {"name": str(row.get("theme") or row.get("best_concept") or "—"), "level": ""}
        ]

        mid_role, primary_mid, mid_names = _mid_role_info(mid_list, role_by_theme, code)
        emitted_rows = _fine_target_rows(
            fine_targets,
            fine_list,
            code=code,
            slim=slim,
            theme_meta=theme_meta,
            role_by_theme=role_by_theme,
            min_overlap=min_overlap,
            mid_role=mid_role,
            primary_mid=primary_mid,
            mid_names=mid_names,
        )
        if emitted_rows:
            rows_out.extend(emitted_rows)
        else:
            rows_out.append(
                _fallback_role_row(code, slim, mid_role, primary_mid, mid_names)
            )

    rows_out.sort(key=_role_row_sort_key)
    for i, r in enumerate(rows_out):
        r["rank"] = i + 1
        r["seq"] = i + 1
    return rows_out


def _overlap_hits_by_code(overlap_themes):
    theme_weight = {
        str(t.get("theme") or ""): int(t.get("stock_n") or 0)
        for t in overlap_themes
        if t.get("theme")
    }
    code_hits: dict[str, list[str]] = defaultdict(list)
    for theme in overlap_themes:
        label = str(theme.get("theme") or "")
        if not label:
            continue
        for stock in theme.get("stocks") or []:
            code = str(stock.get("code") or "")
            if code:
                code_hits[code].append(label)
    return theme_weight, code_hits


def _stock_rank_key(row):
    return (
        -int(row.get("overlap_hit_n") or 0),
        -int(row.get("overlap_weight") or 0),
        _PRIORITY_RANK.get(str(row.get("priority") or ""), 9),
        -_i(row.get("score")),
        -_i(row.get("lbts")),
        str(row.get("code") or ""),
    )


def _build_stock_overlap_rank(
    by_code: dict[str, dict[str, Any]],
    themes_out: Sequence[Mapping[str, Any]],
    *,
    min_overlap: int = 2,
) -> list[dict[str, Any]]:
    """按「命中多少个重合题材」给个股排序（题材视角的个股重合度）。"""
    # 只计真正重合的题材（家数≥min_overlap）
    overlap_themes = [
        t for t in themes_out
        if int(t.get("stock_n") or 0) >= int(min_overlap)
    ]
    theme_weight, code_hits = _overlap_hits_by_code(overlap_themes)

    ranked: list[dict[str, Any]] = []
    for code, pack in by_code.items():
        hits = list(code_hits.get(code) or [])
        # 按题材池内宽度排序命中列表
        hits.sort(key=lambda lab: (-theme_weight.get(lab, 0), lab))
        hit_n = len(hits)
        weight_sum = sum(theme_weight.get(lab, 0) for lab in hits)
        slim = _slim_overlap_stock(pack["row"], pools=pack["pools"])
        all_themes = list(pack["row"].get("_themes") or _stock_theme_labels(pack["row"]))
        ranked.append({
            **slim,
            "overlap_hit_n": hit_n,
            "overlap_weight": weight_sum,
            "overlap_tier": _overlap_degree_tier(hit_n),
            "overlap_themes": hits,
            "themes": all_themes,
            "theme_n": len(all_themes),
        })
    ranked.sort(key=_stock_rank_key)
    for i, row in enumerate(ranked):
        row["rank"] = i + 1
    return ranked


def _all_theme_sort_key(theme, level_rank):
    return (
        -int(theme.get("stock_n") or 0),
        level_rank.get(str(theme.get("concept_level") or ""), 9),
        _i(theme.get("member_count"), 9999),
        -int(theme.get("max_lbts") or 0),
        -int(theme.get("score_sum") or 0),
        str(theme.get("theme") or ""),
    )


def _mid_theme_sort_key(theme):
    return (
        -int(theme.get("stock_n") or 0),
        _i(theme.get("member_count"), 9999),
        -int(theme.get("max_lbts") or 0),
        str(theme.get("theme") or ""),
    )


def _select_mid_themes(themes_all, tag_top_n, min_overlap):
    level_rank = {"细概念": 0, "中概念": 1, "宽概念": 2, "行业": 3}
    themes_all.sort(key=lambda theme: _all_theme_sort_key(theme, level_rank))
    themes_mid = [
        t for t in themes_all if str(t.get("concept_level") or "") == "中概念"
    ]
    has_tdx_levels = any(str(t.get("concept_level") or "") for t in themes_all)
    if not themes_mid and themes_all and not has_tdx_levels:
        themes_mid = list(themes_all)
    themes_mid.sort(key=_mid_theme_sort_key)
    tags = [
        {
            "theme": t["theme"],
            "stock_n": t["stock_n"],
            "max_lbts": t["max_lbts"],
            "concept_level": "中概念",
            "member_count": t.get("member_count") or 0,
        }
        for t in themes_mid
        if int(t.get("stock_n") or 0) >= int(min_overlap)
    ][: max(1, int(tag_top_n))]
    return themes_mid, tags


def _overlap_counts(stock_rank, concept_role_rows):
    tier_cnt: dict[str, int] = defaultdict(int)
    for row in stock_rank:
        tier_cnt[str(row.get("overlap_tier") or "孤立")] += 1
    role_cnt: dict[str, int] = defaultdict(int)
    for row in concept_role_rows:
        role_cnt[f"细:{row.get('fine_role') or '其他'}"] += 1
        role_cnt[f"中:{row.get('mid_role') or '其他'}"] += 1
    return dict(tier_cnt), dict(role_cnt)


def build_pipeline_theme_overlap(
    stocks: Sequence[Mapping[str, Any]],
    *,
    tag_top_n: int = 12,
    min_overlap: int = 2,
) -> dict[str, Any]:
    """流水线个股题材重合：主表只统计中级概念；细/全量留给角色分档。

    成员口径：传入股票集合不变；一票可挂多题材标签（拆分后）。
    主表 themes/tags：仅 concept_level=中概念 且家数≥min_overlap。
    themes_all：全层级，供细分/中级角色表使用。
    """
    by_code = _dedupe_overlap_stocks(stocks)
    themes_all = _build_overlap_themes(by_code)
    themes_mid, tags = _select_mid_themes(themes_all, tag_top_n, min_overlap)
    stock_rank = _build_stock_overlap_rank(
        by_code, themes_mid, min_overlap=min_overlap,
    )
    concept_role_rows = _build_concept_role_rows(
        by_code, themes_all, min_overlap=min_overlap,
    )
    tier_cnt, role_cnt = _overlap_counts(stock_rank, concept_role_rows)
    return {
        "tags": tags,
        "themes": themes_mid,
        "themes_all": themes_all,
        "stock_rank": stock_rank,
        "concept_role_rows": concept_role_rows,
        "stock_tier_counts": tier_cnt,
        "concept_role_counts": role_cnt,
        "stock_n": len(by_code),
        "theme_n": len(themes_mid),
        "theme_all_n": len(themes_all),
        "overlap_n": len(tags),
        "min_overlap": int(min_overlap),
        "level_filter": "中概念",
    }


def collect_pipeline_overlap_stocks(
    yijiner: Mapping[str, Any] | None,
    erjinsan: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """汇总一进二/二进三可见池 + 二进三分档池，供题材重合。"""
    out: list[dict[str, Any]] = []
    yj = yijiner or {}
    ej = erjinsan or {}
    for r in list(yj.get("top") or []) + list(yj.get("watch") or []):
        row = dict(r)
        row["_overlap_pool"] = "一进二"
        out.append(row)
    # 二进三：可打/观察 + 全部分档（含 P3 观察梯队），题材重合才有宽度
    seen_ej: set[str] = set()
    for r in (
        list(ej.get("top") or [])
        + list(ej.get("watch") or [])
        + list(ej.get("all_tiered") or [])
    ):
        code = str(r.get("code") or "")
        if not code or code in seen_ej:
            continue
        seen_ej.add(code)
        row = dict(r)
        row["_overlap_pool"] = "二进三"
        out.append(row)
    return out


def _yijiner_prod_kwargs(ev: Mapping[str, Any]) -> dict[str, Any]:
    """V1 生产硬门：主线/孤立/尾盘只打分，不硬杀。"""
    mv = _f(ev.get("float_mv_yi"))
    return {
        "drop_yizi": True,
        "drop_isolated": False,
        "require_mainline": False,
        "require_day_climate": False,
        "require_theme_climate": False,
        "max_first_zt_sec": None,
        "max_break_count": None,
        "mv_min": 8.0 if mv and mv > 0 else None,
        "mv_max": 40.0 if mv and mv > 0 else None,
        "emotion_allow": {"主升", "震荡"},
    }


def _score_yijiner(ev: Mapping[str, Any]) -> int:
    ok, _ = exclude_pass(ev, **_yijiner_prod_kwargs(ev))
    if not ok:
        return 0
    score = 40
    ovl = ev.get("open_vs_limit")
    if ovl is not None:
        if float(ovl) >= 0.97:
            score += 15
        elif float(ovl) >= 0.96:
            score += 10
        elif float(ovl) >= 0.95:
            score += 5
    mv = _f(ev.get("float_mv_yi"))
    if mv is not None and mv > 0:
        if 8 <= mv <= 25:
            score += 10
        elif mv <= 40:
            score += 5
    # 缺市值不扣基础分（东财池常态），仅打标由上层降仓
    if ev.get("is_mainline"):
        score += 5
    if ev.get("is_isolated"):
        score -= 10
    amt = _f(ev.get("amount_wan"))
    if amt is not None and amt / 1e4 >= 10:
        score -= 5
    from quant.analysis.yijiner_promote import parse_hhmmss

    sec = parse_hhmmss(ev.get("first_zt_time"))
    if sec is not None and sec >= 14 * 3600:
        score -= 15
    return score


def themes_with_height(
    rows: Sequence[Mapping[str, Any]],
    *,
    min_lbts: int = 2,
) -> set[str]:
    """昨日已有连板高度的题材 = 切换日「旧题材」。"""
    out: set[str] = set()
    for r in rows or []:
        if _i(r.get("lbts")) < int(min_lbts):
            continue
        t = str(r.get("theme") or r.get("best_concept") or "").strip()
        if t:
            out.add(t)
    return out


def apply_switch_theme_score(
    row: dict[str, Any],
    *,
    trade_mode: str,
    old_themes: set[str],
) -> dict[str, Any]:
    """切换日：旧题材降权、新题材加分（Phase C2）。"""
    theme = str(row.get("theme") or row.get("best_concept") or "").strip()
    is_old = bool(theme) and theme in old_themes
    is_new = bool(theme) and theme not in old_themes
    row["is_old_theme"] = is_old
    row["is_new_theme"] = is_new
    if trade_mode != "切换":
        return row
    score = _i(row.get("score"))
    if is_old:
        score -= 15
        row["switch_adjust"] = -15
    elif is_new:
        score += 5
        row["switch_adjust"] = 5
    else:
        row["switch_adjust"] = 0
    row["score"] = max(0, score)
    return row


def _first_board_candidates(
    rows: Sequence[Mapping[str, Any]],
    *,
    asof_ymd: str,
) -> list[dict[str, Any]]:
    emo = market_emotion(list(rows))
    theme_n = _theme_counts(rows)
    out: list[dict[str, Any]] = []
    for r in rows:
        if _i(r.get("lbts")) != 1:
            continue
        code = str(r.get("code") or "")
        if not code:
            continue
        theme = str(r.get("theme") or "").strip()
        n = theme_n.get(theme, 0) if theme else 0
        out.append(
            {
                "date": asof_ymd,
                "code": code,
                "name": str(r.get("name") or ""),
                "board": str(r.get("board") or ""),
                "board_type": str(r.get("board_type") or ""),
                "amount_wan": _f(r.get("amount_wan")),
                "float_mv_yi": _f(r.get("float_mv_yi")),
                "open_vs_limit": _f(r.get("open_vs_limit")),
                "best_concept": theme,
                "theme": theme,
                "concept_zt_n": n,
                "is_mainline": n >= 3,
                "is_isolated": n <= 1,
                "zt_count": emo["zt_count"],
                "max_lbts": emo["max_lbts"],
                "emotion_gate": emo["emotion_gate"],
                "tradeable": str(r.get("board_type") or "") != "一字板",
                "first_zt_time": str(r.get("first_zt_time") or ""),
            }
        )
    return out


def _watch_only_if_blocked(
    top: list[dict[str, Any]],
    watch: list[dict[str, Any]],
    labels: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if labels["trade_mode"] != "空仓":
        return top, watch
    for row in top + watch:
        row["pool"] = "观察"
    return [], top + watch


def _score_first_board_row(
    event: Mapping[str, Any],
    *,
    labels: Mapping[str, Any],
    old_themes: set[str],
    amount_cap_yi: float,
) -> dict[str, Any]:
    row = dict(event)
    mv = _f(row.get("float_mv_yi"))
    ok, reason = exclude_pass(row, **_yijiner_prod_kwargs(row))
    amt = _f(row.get("amount_wan"))
    if ok and amt is not None and amt / 1e4 >= amount_cap_yi:
        ok, reason = False, "额过大"
    row["prod_keep"] = ok
    row["drop_reason"] = reason
    row["score"] = _score_yijiner(row) if ok else 0
    # 缺市值过门：基础分打九折，避免冒充硬生产档
    if ok and (mv is None or mv <= 0):
        row["score"] = max(0, int(_i(row.get("score")) * 0.9))
        row["mv_missing"] = True
    row = apply_switch_theme_score(
        row,
        trade_mode=str(labels.get("trade_mode") or ""),
        old_themes=old_themes,
    )
    # 切换日旧题材跟风：额外降到观察（score 门槛提高）
    if (
        labels.get("trade_mode") == "切换"
        and row.get("is_old_theme")
        and row.get("is_isolated")
    ):
        row["score"] = max(0, _i(row.get("score")) - 10)
    row["suggest_cheng"] = (
        min(float(labels["trial_single_cap_cheng"]), 2.5) if ok else 0.0
    )
    if labels["trade_mode"] == "空仓":
        row["suggest_cheng"] = 0.0
    return row


def _first_board_payload(
    day_first: Sequence[Mapping[str, Any]],
    *,
    labels: Mapping[str, Any],
    old_themes: set[str],
    top_n: int,
) -> dict[str, Any]:
    # 东财天梯常缺市值：额门放宽，避免整池被额/市值双杀清空
    mv_known = sum(1 for e in day_first if (_f(e.get("float_mv_yi")) or 0) > 0)
    amount_cap_yi = 10.0 if mv_known >= max(3, len(day_first) // 4) else 25.0
    scored = [
        _score_first_board_row(
            event,
            labels=labels,
            old_themes=old_themes,
            amount_cap_yi=amount_cap_yi,
        )
        for event in day_first
    ]

    # 主升日门槛 40（硬门分）；缺开盘位置/市值时也能出池，靠排序与仓位控风险
    min_score = 40 if labels.get("emotion_stage") == "主升" else 45
    kept = [r for r in scored if r.get("prod_keep") and _i(r.get("score")) >= min_score]
    kept.sort(
        key=lambda x: (
            -_i(x.get("score")),
            0 if x.get("is_mainline") else 1,
            0 if not x.get("is_isolated") else 1,
            str(x.get("code")),
        )
    )
    ranked1 = [
        {
            **r,
            "priority": (
                "P0"
                if _i(r.get("score")) >= 55
                and labels["emotion_stage"] == "主升"
                and not r.get("mv_missing")
                else "P1"
                if _i(r.get("score")) >= 40
                else "P2"
            ),
            "identity_score": _i(r.get("score")),
        }
        for r in kept
    ]
    top1, watch1 = select_tradable_top(ranked1, n=top_n)
    top1, watch1 = _watch_only_if_blocked(top1, watch1, labels)
    return {
        "top": top1,
        "watch": watch1,
        "universe_n": len(day_first),
        "kept_n": len(kept),
    }


def _second_board_payload(
    ladder_by_date: Mapping[str, Sequence[Mapping[str, Any]]],
    dates: Sequence[str],
    *,
    asof_ymd: str,
    labels: Mapping[str, Any],
    top_n: int,
) -> dict[str, Any]:
    pit_dates = [date for date in dates if date <= asof_ymd]
    ev2 = build_true_lb2_events(
        ladder_by_date,
        pit_dates,
        require_next=False,
    )
    day2 = [e for e in ev2 if str(e.get("date") or "")[:10] == asof_ymd]
    # 题材页东财天梯常缺市值：允许缺市值过门，分档里降权
    tiered2 = apply_s_small_and_tiers(
        day2,
        labels_by_date={asof_ymd: labels},
        allow_missing_mv=True,
    )
    tradable2 = [t for t in tiered2 if t.get("priority") in ("P0", "P1", "P2")]
    top2, watch2 = select_tradable_top(tradable2, n=top_n)
    top2, watch2 = _watch_only_if_blocked(top2, watch2, labels)
    return {
        "top": top2,
        "watch": watch2,
        "universe_n": len(day2),
        "tiered_n": len(tiered2),
        "all_tiered": tiered2,
    }


def build_pipeline_v2_payload(
    ladder_by_date: Mapping[str, Sequence[Mapping[str, Any]]],
    dates: Sequence[str],
    *,
    asof: str | None = None,
    day_climate_gate: str = "",
    top_n: int = 3,
) -> dict[str, Any]:
    """组装页面/API 用 payload。

    ladder_by_date: YYYY-MM-DD → 当日涨停/连板行
    dates: 有序交易日（含 asof 与至少前一日）
    """
    if not dates:
        return {"ok": False, "error": "无交易日"}
    asof_ymd = str(asof or dates[-1])[:10]
    if asof_ymd not in dates:
        # 允许 asof 不在列表时追加排序
        dates = sorted(set(list(dates) + [asof_ymd]))
    rows = list(ladder_by_date.get(asof_ymd) or [])
    labels = build_daily_elite_labels(
        rows,
        date=asof_ymd,
        day_climate_gate=day_climate_gate,
    )

    prev_ymd = ""
    for date in dates:
        if date < asof_ymd:
            prev_ymd = date
    old_themes = themes_with_height(ladder_by_date.get(prev_ymd) or [])
    day_first = _first_board_candidates(rows, asof_ymd=asof_ymd)

    yijiner = _first_board_payload(
        day_first,
        labels=labels,
        old_themes=old_themes,
        top_n=top_n,
    )
    erjinsan = _second_board_payload(
        ladder_by_date,
        dates,
        asof_ymd=asof_ymd,
        labels=labels,
        top_n=top_n,
    )
    theme_overlap = build_pipeline_theme_overlap(
        collect_pipeline_overlap_stocks(yijiner, erjinsan),
    )

    return {
        "ok": True,
        "trade_date": asof_ymd,
        "labels": labels,
        "yijiner": yijiner,
        "erjinsan": erjinsan,
        "theme_overlap": theme_overlap,
        "combat_card": {
            "emotion_stage": labels.get("emotion_stage"),
            "trade_mode": labels.get("trade_mode"),
            "effect": labels.get("effect"),
            "position_cap_cheng": labels.get("position_cap_cheng"),
            "dragon": labels.get("dragon_id"),
        },
    }
