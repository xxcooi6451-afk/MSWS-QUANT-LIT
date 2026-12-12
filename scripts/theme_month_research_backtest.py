#!/usr/bin/env python3
"""近一月题材持续性短线回测：资格赛 → 结构 → T+1 → 研究缩放。

用法:
  python scripts/theme_month_research_backtest.py --pick persistent [--n 22]
  python scripts/theme_month_research_backtest.py --pick max_fund
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.agent.strategy_playbook import (  # noqa: E402
    apply_auction_band,
    apply_open_gap_filter,
    compute_path_pnl,
    continuity_tier,
    detect_one_day_tour,
    fund_soft_align,
    half_day_weak,
)
from quant.analysis.theme_rotation import (  # noqa: E402
    compute_persistence_metrics,
)
from quant.analysis.theme_rotation import (  # noqa: E402
    max_streak as _max_streak_hist,
)

# 本地资金快照（优先 home，再 deploy）
_SECTOR_ROOTS = [
    ROOT / "home" / "data" / "sectors",
    ROOT / "deploy" / "data" / "sectors",
]
_HIST_DAILY = ROOT / "deploy" / "data" / "sectors" / "history" / "daily"
_CONCEPT_DB = ROOT / "data" / "tdx_concept.db"


def _ymd8(d: str) -> str:
    return str(d or "").replace("-", "")[:8]


def _ymd_dash(d8: str) -> str:
    d = _ymd8(d8)
    return f"{d[:4]}-{d[4:6]}-{d[6:8]}"


def _norm_code6(code: Any) -> str:
    digits = "".join(ch for ch in str(code or "") if ch.isdigit())[-6:]
    if len(digits) != 6 or digits == "000000":
        return ""
    return digits


def _load_name_code_map(db_path: Path = _CONCEPT_DB) -> dict[str, str]:
    """通达信概念库：股票名 → 六位代码。"""
    import sqlite3

    out: dict[str, str] = {}
    if not db_path.is_file():
        return out
    con = sqlite3.connect(str(db_path))
    try:
        for code, name in con.execute("SELECT code, name FROM stock"):
            nm = str(name or "").strip()
            digits = _norm_code6(code)
            if nm and digits and nm not in out:
                out[nm] = digits
    finally:
        con.close()
    return out


def _concept_member_codes(theme: str, db_path: Path = _CONCEPT_DB) -> list[str]:
    """题材名 → 通达信概念成分（精确或去「概念」模糊）。"""
    import sqlite3

    lab = str(theme or "").strip()
    if not lab or not db_path.is_file():
        return []
    con = sqlite3.connect(str(db_path))
    try:
        ids = [
            r[0]
            for r in con.execute(
                "SELECT concept_id FROM concept WHERE name=? OR name=?",
                (lab, lab.replace("概念", "")),
            ).fetchall()
        ]
        if not ids:
            ids = [
                r[0]
                for r in con.execute(
                    "SELECT concept_id FROM concept WHERE name LIKE ? LIMIT 3",
                    (f"%{lab}%",),
                ).fetchall()
            ]
        out: list[str] = []
        for cid in ids:
            for (code,) in con.execute(
                "SELECT code FROM stock_concept WHERE concept_id=?", (cid,)
            ):
                c6 = _norm_code6(code)
                if c6 and c6 not in out:
                    out.append(c6)
        return out
    finally:
        con.close()


def _tdx_day_ret(code: str, ymd: str, cache: dict[str, float | None]) -> float | None:
    """本地 TDX 当日涨跌幅（相对昨收）。"""
    key = f"{code}:{ymd}"
    if key in cache:
        return cache[key]
    try:
        from quant.data.providers.tdx_local import read_day_bars

        # 多取几天以便有昨收
        d8 = _ymd8(ymd)
        # 粗回溯 10 自然日
        from datetime import datetime as _dt
        from datetime import timedelta as _td

        end = _dt.strptime(d8, "%Y%m%d")
        start = (end - _td(days=12)).strftime("%Y-%m-%d")
        bars = read_day_bars(code, start, ymd[:10]) or []
        if len(bars) < 2:
            cache[key] = None
            return None
        # 找到当日 bar
        today = None
        prev = None
        for b in bars:
            ds = str(b.get("date") or "")[:10]
            if ds < ymd[:10]:
                prev = b
            elif ds == ymd[:10]:
                today = b
        if not today or not prev:
            cache[key] = None
            return None
        pc = float(prev.get("close") or 0)
        tc = float(today.get("close") or 0)
        if pc <= 0 or tc <= 0:
            cache[key] = None
            return None
        ret = tc / pc - 1.0
    except Exception:
        cache[key] = None
        return None
    cache[key] = ret
    return ret


def _resolve_leader(
    *,
    theme: str,
    lead_name: str,
    lead_code: str,
    ymd: str,
    name_map: dict[str, str],
    ret_cache: dict[str, float | None],
) -> tuple[str, str]:
    """asof 龙头：先 lead_stock 名映射；失败则概念成分里取当日涨幅最大。"""
    code = _norm_code6(lead_code) or _norm_code6(
        name_map.get(str(lead_name or "").strip(), "")
    )
    name = str(lead_name or "").strip()
    if code:
        # 有 TDX 行情才算有效；无行情仍返回代码，由 premium 层记 missing
        return code, name
    members = _concept_member_codes(theme)[:40]
    best = None
    best_ret = None
    for m in members:
        r = _tdx_day_ret(m, ymd, ret_cache)
        if r is None:
            continue
        if best_ret is None or r > best_ret:
            best_ret = r
            best = m
    if best:
        return best, name or theme
    return "", name


def _iter_local_fund_files() -> dict[str, Path]:
    """trade_date(YYYYMMDD) → 最优资金快照路径（概念 > 行业 > 历史日）。"""
    preferred: dict[str, tuple[int, Path]] = {}
    # priority: concept=3, industry=2, hist daily=1
    for root in _SECTOR_ROOTS:
        if not root.is_dir():
            continue
        for kind, prio in (("concept", 3), ("industry", 2)):
            for path in root.glob(f"{kind}_2*.json"):
                if "concept_top" in path.name:
                    continue
                stem = path.stem
                d8 = stem.split("_")[-1]
                if not (d8.isdigit() and len(d8) == 8):
                    continue
                cur = preferred.get(d8)
                if cur is None or prio > cur[0]:
                    preferred[d8] = (prio, path)
    if _HIST_DAILY.is_dir():
        for path in _HIST_DAILY.glob("2*.json"):
            d8 = path.stem
            if not (d8.isdigit() and len(d8) == 8):
                continue
            cur = preferred.get(d8)
            if cur is None or cur[0] < 1:
                preferred[d8] = (1, path)
    return {d8: p for d8, (_, p) in preferred.items()}


def _read_fund_items(path: Path) -> tuple[str, list[dict[str, Any]]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return "", []
    ymd = str(payload.get("trade_date") or "")[:10]
    if len(ymd) < 10:
        d8 = path.stem.split("_")[-1]
        if d8.isdigit() and len(d8) == 8:
            ymd = _ymd_dash(d8)
    items = list(payload.get("items") or [])
    return ymd, items


def build_local_fund_persistence(
    *,
    n: int = 66,
    top_n: int = 30,
    end: str | None = None,
) -> dict[str, Any]:
    """用本地东财概念/行业资金 + 历史日快照构建持续度窗（不依赖天梯，不访问外网）。

    龙头：**按日 asof**（lead_stock→代码；失败则概念成分当日涨幅最大）。
    """
    files = _iter_local_fund_files()
    if not files:
        return {
            "ok": False,
            "error": "no local sector fund files",
            "dates": [],
            "themes": [],
        }
    all_d8 = sorted(files)
    end8 = _ymd8(end) if end else all_d8[-1]
    all_d8 = [d for d in all_d8 if d <= end8]
    if not all_d8:
        return {"ok": False, "error": f"no dates <= {end8}", "dates": [], "themes": []}
    window = all_d8[-max(5, int(n)) :]
    name_map = _load_name_code_map()
    ret_cache: dict[str, float | None] = {}
    dates = [_ymd_dash(d) for d in window]
    # per-day top themes（含 asof 龙头）
    daily_top: list[list[dict[str, Any]]] = []
    for d8, ymd in zip(window, dates, strict=False):
        _, items = _read_fund_items(files[d8])
        ranked: list[tuple[float, dict[str, Any]]] = []
        for it in items:
            name = str(it.get("name") or "").strip()
            if not name:
                continue
            try:
                net = float(it.get("net_inflow") or 0.0)
            except (TypeError, ValueError):
                net = 0.0
            ranked.append((net, it))
        ranked.sort(key=lambda x: -x[0])
        day_rows: list[dict[str, Any]] = []
        for rank, (net, it) in enumerate(ranked[: max(5, int(top_n))], start=1):
            lab = str(it.get("name") or "").strip()
            lead_name = str(it.get("lead_stock") or "").strip()
            lead_code, lead_name2 = _resolve_leader(
                theme=lab,
                lead_name=lead_name,
                lead_code=name_map.get(lead_name, ""),
                ymd=ymd,
                name_map=name_map,
                ret_cache=ret_cache,
            )
            day_rows.append(
                {
                    "label": lab,
                    "rank": rank,
                    "net_inflow": net,
                    "lead_name": lead_name2 or lead_name,
                    "lead_code": lead_code,
                    "pct": it.get("pct"),
                }
            )
        daily_top.append(day_rows)

    # theme matrix（含逐日龙头序列，禁止用末日回填）
    labels = sorted({r["label"] for day in daily_top for r in day})
    themes: list[dict[str, Any]] = []
    for lab in labels:
        present_hist: list[bool] = []
        rank_hist: list[int | None] = []
        net_hist: list[float | None] = []
        leader_code_hist: list[str | None] = []
        leader_name_hist: list[str | None] = []
        for day in daily_top:
            hit = next((r for r in day if r["label"] == lab), None)
            if hit:
                present_hist.append(True)
                rank_hist.append(int(hit["rank"]))
                net_hist.append(float(hit["net_inflow"]))
                leader_code_hist.append(hit.get("lead_code") or None)
                leader_name_hist.append(hit.get("lead_name") or None)
            else:
                present_hist.append(False)
                rank_hist.append(None)
                net_hist.append(None)
                leader_code_hist.append(None)
                leader_name_hist.append(None)
        metrics = compute_persistence_metrics(
            present_hist=present_hist,
            rank_hist=rank_hist,
            net_inflow_hist=net_hist,
            top_n=int(top_n),
            window_n=len(present_hist),
        )
        # structure.leader 仅作展示默认=末日有效龙头；真正回测走 leader_*_hist
        code, lname = "", ""
        for i in range(len(leader_code_hist) - 1, -1, -1):
            if leader_code_hist[i]:
                code = str(leader_code_hist[i])
                lname = str(leader_name_hist[i] or "")
                break
        themes.append(
            {
                "label": lab,
                "present_hist": present_hist,
                "rank_hist": rank_hist,
                "net_inflow_hist": net_hist,
                "leader_code_hist": leader_code_hist,
                "leader_name_hist": leader_name_hist,
                "persist_score": float(metrics.get("persist_score") or 0.0),
                "continuity": float(metrics.get("continuity") or 0.0),
                "max_streak": int(_max_streak_hist(present_hist) or 0),
                "streak": int(
                    _trailing_true_streak(present_hist, len(present_hist) - 1)
                    if present_hist
                    else 0
                ),
                "structure": {
                    "leader": {"code": code, "name": lname} if code else {},
                    "core": [],
                    "universe_tradeable": [code] if code else [],
                },
                "board_source": "local_sector_fund",
            }
        )
    return {
        "ok": True,
        "source": "local_sector_fund",
        "trade_date": dates[-1] if dates else "",
        "dates": dates,
        "themes": themes,
        "theme_count": len(themes),
        "n": len(dates),
        "degraded": False,
        "note": "本地资金TopN；龙头按日 asof（lead_stock/成分涨幅），禁止末日回填",
    }


def _auth_headers() -> dict[str, str]:
    """本地回测调 8899：环境变量优先，否则读 deploy/data/auth_token.txt。"""
    import os

    token = (os.environ.get("VIBE_AUTH_TOKEN") or os.environ.get("AUTH_TOKEN") or "").strip()
    if not token:
        for path in (
            ROOT / "deploy" / "data" / "auth_token.txt",
            ROOT / "deploy" / "auth_token.txt",
        ):
            if path.is_file():
                token = path.read_text(encoding="utf-8").strip()
                if token:
                    break
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _get(url: str, timeout: int = 180) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=_auth_headers())
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _post(url: str, body: dict[str, Any], timeout: int = 60) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    headers = _auth_headers()
    headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _yi(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v / 1e8:+.2f}亿"


def _leader_of(t: dict[str, Any], asof_index: int | None = None) -> tuple[str, str]:
    """优先取 asof 日龙头序列，避免本地资金窗用末日龙头回填历史。"""
    if asof_index is not None:
        codes = t.get("leader_code_hist") or []
        names = t.get("leader_name_hist") or []
        if 0 <= int(asof_index) < len(codes):
            code = _norm_code6(codes[int(asof_index)])
            name = (
                str(names[int(asof_index)] or "")
                if int(asof_index) < len(names)
                else ""
            )
            if code:
                return code, name
    struct = t.get("structure") or {}
    leader = struct.get("leader") or {}
    code = _norm_code6(leader.get("code"))
    name = str(leader.get("name") or "")
    return code, name


def _trailing_pos_streak(hist: list[Any], i: int) -> int:
    """截至日 i（含）的资金正流入连续日。"""
    s = 0
    for j in range(i, -1, -1):
        if j >= len(hist):
            break
        v = hist[j]
        if v is None or float(v) <= 0:
            break
        s += 1
    return s


def _trailing_true_streak(hist: list[Any], i: int) -> int:
    """截至日 i（含）的布尔/上榜连续日。"""
    s = 0
    for j in range(i, -1, -1):
        if j >= len(hist) or not hist[j]:
            break
        s += 1
    return s


def _sum_pos_window(hist: list[Any], i: int, width: int) -> float:
    total = 0.0
    for j in range(max(0, i - width + 1), i + 1):
        if j >= len(hist) or hist[j] is None:
            continue
        v = float(hist[j])
        if v > 0:
            total += v
    return total


def _core_codes(t: dict[str, Any], limit: int = 2) -> list[str]:
    struct = t.get("structure") or {}
    raw = struct.get("core") or struct.get("core_codes") or []
    out: list[str] = []
    for c in raw:
        if isinstance(c, dict):
            code = str(c.get("code") or "").zfill(6)[-6:]
        else:
            code = "".join(ch for ch in str(c) if ch.isdigit())[-6:]
        if len(code) == 6 and code not in out:
            out.append(code)
        if len(out) >= limit:
            break
    uni = struct.get("universe_tradeable") or []
    for c in uni:
        code = "".join(ch for ch in str(c) if ch.isdigit())[-6:]
        if len(code) == 6 and code not in out and code != _leader_of(t)[0]:
            out.append(code)
        if len(out) >= limit:
            break
    return out


def _pick_row(
    t: dict[str, Any],
    *,
    date: str,
    net: float,
    fund_pos_streak: int,
    present_streak: int,
    score: float,
    asof_index: int,
    rank: int | None = None,
    persist_score_asof: float | None = None,
    continuity_asof: float | None = None,
    max_streak_asof: int | None = None,
) -> dict[str, Any]:
    code, name = _leader_of(t, asof_index=asof_index)
    hist = t.get("net_inflow_hist") or []
    one_day = detect_one_day_tour(hist, asof_index=asof_index)
    return {
        "date": date,
        "asof_index": asof_index,
        "theme": t.get("label") or "",
        "net_inflow": float(net) if net is not None else 0.0,
        "leader_code": code,
        "leader_name": name,
        "core_codes": _core_codes(t, 2),
        # 不用「当前」lifecycle 回填历史日，避免 asof 污染
        "lifecycle": "",
        "lifecycle_zh": "",
        "structure_role": "leader",
        "streak": present_streak,
        "max_streak": max_streak_asof
        if max_streak_asof is not None
        else t.get("max_streak"),
        "rank": rank,
        "persist_score": (
            persist_score_asof
            if persist_score_asof is not None
            else t.get("persist_score")
        ),
        "continuity": continuity_asof,
        "fund_score": t.get("fund_score"),
        "fund_pos_streak": fund_pos_streak,
        "one_day_tour": one_day,
        "pick_score": round(score, 4),
    }


def _asof_persist_slice(
    t: dict[str, Any],
    i: int,
    *,
    top_n: int = 30,
) -> dict[str, Any]:
    """截断到日 i（含）的 asof 持续度分量，避免用窗末分数回填历史。"""
    present = list(t.get("present_hist") or [])[: i + 1]
    ranks = list(t.get("rank_hist") or [])[: i + 1]
    zts = list(t.get("zt_count_hist") or [])[: i + 1]
    nets = list(t.get("net_inflow_hist") or [])[: i + 1]
    if not present:
        return {}
    return compute_persistence_metrics(
        present_hist=present,
        rank_hist=ranks,
        zt_count_hist=zts,
        net_inflow_hist=nets,
        top_n=top_n,
        window_n=len(present),
    )


def pick_daily_max_fund(
    themes: list[dict[str, Any]],
    dates: list[str],
) -> list[dict[str, Any]]:
    """每个交易日选净流入最大的题材（需有龙头）。含一日游。"""
    picks: list[dict[str, Any]] = []
    for i, d in enumerate(dates):
        best = None
        best_net = None
        for t in themes:
            hist = t.get("net_inflow_hist") or []
            if i >= len(hist):
                continue
            net = hist[i]
            if net is None:
                continue
            code, _ = _leader_of(t, asof_index=i)
            if not code:
                continue
            if best_net is None or float(net) > best_net:
                best_net = float(net)
                fps = _trailing_pos_streak(hist, i)
                ps = _trailing_true_streak(t.get("present_hist") or [], i)
                best = _pick_row(
                    t,
                    date=d,
                    net=float(net),
                    fund_pos_streak=fps,
                    present_streak=ps,
                    score=float(net),
                    asof_index=i,
                )
                best["lifecycle"] = ""  # max_fund 对照也不用当前 lifecycle
        if best:
            picks.append(best)
    return picks


def pick_daily_persistent(
    themes: list[dict[str, Any]],
    dates: list[str],
    *,
    min_fund_streak: int = 2,
    min_present_streak: int = 2,
) -> list[dict[str, Any]]:
    """过滤一日游：要求截至当日资金正流入连续≥N，且 TopN 上榜连续≥M；
    在合格池中按（资金连续日、近窗正流入累计、当日净流入）选题材龙头。
    """
    picks: list[dict[str, Any]] = []
    min_f = max(2, int(min_fund_streak))
    min_p = max(1, int(min_present_streak))
    for i, d in enumerate(dates):
        best = None
        best_key = None
        for t in themes:
            hist = t.get("net_inflow_hist") or []
            present = t.get("present_hist") or []
            if i >= len(hist):
                continue
            net = hist[i]
            if net is None or float(net) <= 0:
                continue
            code, _ = _leader_of(t, asof_index=i)
            if not code:
                continue
            fps = _trailing_pos_streak(hist, i)
            if fps < min_f:
                continue
            # 有 present_hist 时要求上榜连续；缺失则只靠资金连续滤一日游
            ps = _trailing_true_streak(present, i) if present else fps
            if present and ps < min_p:
                continue
            cum = _sum_pos_window(hist, i, fps)
            # 排序键：连续日优先 → 连续窗累计流入 → 当日净流入
            key = (fps, cum, float(net))
            if best_key is None or key > best_key:
                best_key = key
                best = _pick_row(
                    t,
                    date=d,
                    net=float(net),
                    fund_pos_streak=fps,
                    present_streak=ps,
                    score=float(fps) * 1e12 + cum,
                    asof_index=i,
                )
        if best:
            picks.append(best)
    return picks


def pick_daily_continuity(
    themes: list[dict[str, Any]],
    dates: list[str],
    *,
    min_present_streak: int = 2,
    max_rank: int = 10,
    top_n: int = 30,
) -> list[dict[str, Any]]:
    """主线确认：当日 TopN 排名靠前（rank≤max_rank）的题材，
    用 asof 题材连续度（上榜连续≥min、persist_score）确认，而非资金一日最强。

    排序键：persist_score_asof → 上榜连续 → 名次更好 → 资金仅作并列打散。
    """
    picks: list[dict[str, Any]] = []
    min_p = max(2, int(min_present_streak))
    rank_cap = max(3, int(max_rank))
    for i, d in enumerate(dates):
        best = None
        best_key = None
        for t in themes:
            present = t.get("present_hist") or []
            ranks = t.get("rank_hist") or []
            hist = t.get("net_inflow_hist") or []
            if i >= len(present) or not present[i]:
                continue
            code, _ = _leader_of(t, asof_index=i)
            if not code:
                continue
            rank_i = None
            if i < len(ranks) and ranks[i] is not None:
                try:
                    rank_i = int(ranks[i])
                except (TypeError, ValueError):
                    rank_i = None
            if rank_i is None or rank_i <= 0 or rank_i > rank_cap:
                continue
            ps = _trailing_true_streak(present, i)
            if ps < min_p:
                continue  # 连续度未确认：新晋一日不算主线
            metrics = _asof_persist_slice(t, i, top_n=top_n)
            pscore = float(metrics.get("persist_score") or 0.0)
            cont = float(metrics.get("continuity") or 0.0)
            ms = int(_max_streak_hist(present[: i + 1]) or ps)
            fps = _trailing_pos_streak(hist, i) if i < len(hist) else 0
            net = float(hist[i]) if i < len(hist) and hist[i] is not None else 0.0
            # 主序：连续度分 → 连续日 → 名次（小更好）→ 资金打散
            key = (pscore, ps, -rank_i, fps, net)
            if best_key is None or key > best_key:
                best_key = key
                best = _pick_row(
                    t,
                    date=d,
                    net=net,
                    fund_pos_streak=fps,
                    present_streak=ps,
                    score=pscore,
                    asof_index=i,
                    rank=rank_i,
                    persist_score_asof=pscore,
                    continuity_asof=cont,
                    max_streak_asof=ms,
                )
        if best:
            # U1/U2：资金软确认 + 连续度档位（不改主排序，只标注）
            align = fund_soft_align(
                best.get("net_inflow"),
                net_inflow_hist=(
                    next(
                        (
                            t.get("net_inflow_hist")
                            for t in themes
                            if (t.get("label") or "") == best["theme"]
                        ),
                        None,
                    )
                ),
                asof_index=i,
            )
            tier = continuity_tier(
                rank=best.get("rank"),
                streak=best.get("streak"),
                persist_score=best.get("persist_score"),
            )
            best["fund_align"] = align
            best["tier"] = tier["tier"]
            best["tier_size_mult"] = tier["size_mult"]
            best["fund_skip"] = bool(align.get("skip"))
            picks.append(best)
    return picks


def _load_bars(code: str, start: str, end: str) -> list[dict[str, Any]]:
    """本地通达信优先（稳、快）；缺数再试腾讯日线。"""
    try:
        from quant.data.providers.tdx_local import read_day_bars

        local = read_day_bars(code, start[:10], end[:10]) or []
        if local:
            return list(local)
    except Exception:
        pass
    try:
        from deploy import core

        bars = core.tencent_klines(code, start, end, strict=False) or []
        return list(bars) if bars else []
    except Exception:
        return []


def next_day_premium(
    code: str,
    asof: str,
    nxt: str,
    *,
    nxt2: str | None = None,
) -> dict[str, Any]:
    """次日开/高/低/收溢价 + MAE/MFE + 可选 2 日持有。"""
    end = nxt2 or nxt
    bars = _load_bars(code, asof, end)
    by_date = {}
    for b in bars:
        ds = str(b.get("date") or b.get("datetime") or "")[:10]
        if ds:
            by_date[ds] = b
    a = by_date.get(asof[:10])
    n = by_date.get(nxt[:10])
    if not a or not n:
        return {"code": code, "asof": asof, "next": nxt, "missing": True}
    ac = float(a.get("close") or 0)
    no = float(n.get("open") or 0)
    nh = float(n.get("high") or 0)
    nl = float(n.get("low") or 0)
    nc = float(n.get("close") or 0)
    if ac <= 0 or nc <= 0:
        return {"code": code, "asof": asof, "next": nxt, "missing": True}
    open_prem = (no / ac - 1.0) if no > 0 else None
    high_prem = (nh / ac - 1.0) if nh > 0 else None
    low_prem = (nl / ac - 1.0) if nl > 0 else None
    close_prem = nc / ac - 1.0
    mae = low_prem  # max adverse vs asof close
    mfe = high_prem
    mid_proxy = None
    if nh > 0 and nl > 0:
        mid_proxy = ((nh + nl) / 2.0) / ac - 1.0
    hold2 = None
    if nxt2:
        n2 = by_date.get(nxt2[:10])
        if n2 and float(n2.get("close") or 0) > 0:
            hold2 = float(n2["close"]) / ac - 1.0
    half_weak, half_why = half_day_weak(
        open_premium=open_prem,
        high_premium=high_prem,
        close_premium=close_prem,
        mid_proxy=mid_proxy,
    )
    return {
        "code": code,
        "asof": asof,
        "next": nxt,
        "next2": nxt2,
        "asof_close": ac,
        "next_open": no or None,
        "next_high": nh or None,
        "next_low": nl or None,
        "next_close": nc,
        "open_premium": round(open_prem, 6) if open_prem is not None else None,
        "high_premium": round(high_prem, 6) if high_prem is not None else None,
        "low_premium": round(low_prem, 6) if low_prem is not None else None,
        "close_premium": round(close_prem, 6),
        "mae": round(mae, 6) if mae is not None else None,
        "mfe": round(mfe, 6) if mfe is not None else None,
        "hold2_premium": round(hold2, 6) if hold2 is not None else None,
        "half_day_weak": half_weak,
        "half_day_why": half_why,
        "hit_close_gt0": close_prem > 0,
        "missing": False,
    }


def run_research(
    base: str,
    code: str,
    theme: str,
    lifecycle: str = "",
    *,
    fund_pos_streak: int | None = None,
    fund_score: Any = None,
    one_day_tour: bool = False,
    core_codes: list[str] | None = None,
    asof: str = "",
    rank: int | None = None,
    streak: int | None = None,
    persist_score: float | None = None,
    net_inflow: float | None = None,
    leader_only: bool = True,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "symbol": code,
        "llm": "0",
        "theme_name": theme,
        "role_zh": "龙头",
        "structure_role": "leader",
        "source": "month_continuity_backtest",
        "leader_only": "1" if leader_only else "0",
    }
    if lifecycle:
        params["lifecycle"] = lifecycle
    if fund_pos_streak is not None:
        params["fund_pos_streak"] = int(fund_pos_streak)
    if fund_score is not None and fund_score != "":
        params["fund_score"] = fund_score
    if one_day_tour:
        params["one_day_tour"] = "1"
    if core_codes:
        params["core"] = ",".join(core_codes)
    if asof:
        params["asof"] = asof
    if rank is not None:
        params["rank"] = int(rank)
    if streak is not None:
        params["streak"] = int(streak)
    if persist_score is not None:
        params["persist_score"] = float(persist_score)
    if net_inflow is not None:
        params["net_inflow"] = float(net_inflow)
    q = urllib.parse.urlencode(params)
    return _get(f"{base}/api/research?{q}", timeout=120)


def _continuity_close_stats(
    themes: list[dict[str, Any]],
    dates: list[str],
    next_map: dict[str, str],
    *,
    max_rank: int = 10,
    min_streak: int = 2,
    min_persist: float = 0.0,
) -> dict[str, Any]:
    picks = pick_daily_continuity(
        themes,
        dates,
        min_present_streak=min_streak,
        max_rank=max_rank,
    )
    vals: list[float] = []
    for p in picks:
        if p.get("fund_skip"):
            continue
        if float(p.get("persist_score") or 0.0) < float(min_persist):
            continue
        nxt = next_map.get(p["date"])
        if not nxt:
            continue
        try:
            row = next_day_premium(p["leader_code"], p["date"], nxt)
        except Exception:
            continue
        if not row.get("missing"):
            vals.append(float(row["close_premium"]))
    return _stats(vals)


def _max_fund_close_stats(
    themes: list[dict[str, Any]],
    dates: list[str],
    next_map: dict[str, str],
) -> dict[str, Any]:
    picks = pick_daily_max_fund(themes, dates)
    vals: list[float] = []
    for p in picks:
        nxt = next_map.get(p["date"])
        if not nxt:
            continue
        try:
            row = next_day_premium(p["leader_code"], p["date"], nxt)
        except Exception:
            continue
        if not row.get("missing"):
            vals.append(float(row["close_premium"]))
    return _stats(vals)


def _nonoverlap_windows(dates: list[str], win: int = 20) -> list[tuple[str, list[str]]]:
    """从尾往前切不重叠约 win 日窗，至少返回能切出的窗。"""
    if len(dates) < win:
        return [("全窗", list(dates))]
    chunks: list[tuple[str, list[str]]] = []
    i = len(dates)
    idx = 1
    while i - win >= 0 and idx <= 6:
        chunk = dates[i - win : i]
        chunks.append((f"W{idx} {chunk[0]}→{chunk[-1]}", chunk))
        i -= win
        idx += 1
    chunks.reverse()
    return chunks


def ablation_ladder_vs_local_appendix(
    *,
    local_themes: list[dict[str, Any]],
    local_dates: list[str],
    next_map: dict[str, str],
    base: str,
) -> list[str]:
    """同窗消融：本地资金TopN连续 vs（若可得）天梯 persistence 连续 vs max_fund。"""
    lines = [
        "## 消融：本地资金连续 vs 天梯连续（重叠窗 · 仅收盘溢价）",
        "",
        "| 源 | 模式 | n | 胜率 | 均溢价 |",
        "|---|---|---:|---:|---:|",
    ]

    def _row(
        label: str, mode: str, themes: list[dict[str, Any]], dates: list[str]
    ) -> None:
        if mode == "continuity":
            st = _continuity_close_stats(themes, dates, next_map)
        else:
            st = _max_fund_close_stats(themes, dates, next_map)
        if not st.get("n"):
            lines.append(f"| {label} | {mode} | 0 | — | — |")
        else:
            lines.append(
                f"| {label} | {mode} | {st['n']} | "
                f"{st['hit_rate'] * 100:.1f}% | {st['avg'] * 100:.2f}% |"
            )

    overlap = [d for d in local_dates if d >= "2026-10-19"]
    _row("本地资金TopN", "continuity", local_themes, overlap or local_dates)
    _row("本地资金TopN", "max_fund", local_themes, overlap or local_dates)

    try:
        api = _get(f"{base}/api/theme/persistence?n=30&top_n=30", timeout=180)
        if api.get("ok"):
            adates = [str(d)[:10] for d in (api.get("dates") or [])]
            athemes = api.get("themes") or []
            # 对齐到重叠
            common = [d for d in adates if d in set(local_dates)]
            _row("天梯persistence", "continuity", athemes, common or adates)
            _row("天梯persistence", "max_fund", athemes, common or adates)
        else:
            lines.append("| 天梯persistence | — | 0 | 拉取失败 | — |")
    except Exception as exc:
        lines.append(f"| 天梯persistence | — | 0 | 异常:{exc} | — |")
    lines.append("")
    lines.append(
        "> 说明：若「天梯连续」显著优于「本地资金连续」，则 3m 负结果"
        "主要来自**连续定义换成资金TopN**，"
        "而非执行层本身；近一月正期望仍以天梯/上榜连续为准。"
    )
    lines.append("")
    return lines


def param_grid_appendix(
    themes: list[dict[str, Any]],
    dates: list[str],
    next_map: dict[str, str],
) -> list[str]:
    """U6：参数网格 + 不重叠多窗（连续度选题，仅收盘溢价）。"""
    lines = [
        "## 参数网格（连续度选题 × 收盘溢价 · 资金 skip 后）",
        "",
        "| max_rank | min_streak | min_persist | n | 胜率 | 均溢价 |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for max_rank in (5, 10):
        for min_streak in (2, 3):
            for min_persist in (40, 50, 55):
                st = _continuity_close_stats(
                    themes,
                    dates,
                    next_map,
                    max_rank=max_rank,
                    min_streak=min_streak,
                    min_persist=min_persist,
                )
                if not st["n"]:
                    lines.append(
                        f"| {max_rank} | {min_streak} | {min_persist} | 0 | — | — |"
                    )
                else:
                    lines.append(
                        f"| {max_rank} | {min_streak} | {min_persist} | {st['n']} | "
                        f"{st['hit_rate'] * 100:.1f}% | {st['avg'] * 100:.2f}% |"
                    )
    lines.append("")
    lines.append("## 多窗复现（不重叠约20日 · rank≤10 · streak≥2 · 资金 skip 后）")
    lines.append("")
    lines.append(
        "| 窗口 | 交易日 | cont n | cont胜率 | cont均溢价 | "
        "max_fund n | mf胜率 | mf均溢价 | 双升? |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    windows = _nonoverlap_windows(dates, win=20)
    if len(dates) >= 22:
        mid = max(1, len(dates) // 2)
        windows = [
            ("全窗", list(dates)),
            *windows,
            ("前半", dates[:mid]),
            ("后半", dates[mid:]),
        ]
    else:
        mid = max(1, len(dates) // 2)
        windows = [
            ("全窗", list(dates)),
            ("前半", dates[:mid]),
            ("后半", dates[mid:]),
        ]
    seen: set[str] = set()
    for label, win_dates in windows:
        key = f"{label}:{win_dates[0] if win_dates else ''}:{len(win_dates)}"
        if key in seen:
            continue
        seen.add(key)
        if len(win_dates) < 5:
            lines.append(f"| {label} | {len(win_dates)} | 0 | — | — | 0 | — | — | — |")
            continue
        st = _continuity_close_stats(themes, win_dates, next_map)
        mf = _max_fund_close_stats(themes, win_dates, next_map)
        dual = "—"
        if (
            st.get("n")
            and mf.get("n")
            and st.get("avg") is not None
            and mf.get("avg") is not None
        ):
            dual = (
                "Y"
                if (
                    float(st["avg"]) > float(mf["avg"])
                    and float(st["hit_rate"]) >= float(mf["hit_rate"])
                )
                else "N"
            )

        def _fmt(s: dict[str, Any]) -> tuple[str, str, str]:
            if not s.get("n"):
                return "0", "—", "—"
            return (
                str(s["n"]),
                f"{s['hit_rate'] * 100:.1f}%",
                f"{s['avg'] * 100:.2f}%",
            )

        cn, ch, ca = _fmt(st)
        mn, mh, ma = _fmt(mf)
        lines.append(
            f"| {label} | {len(win_dates)} | {cn} | {ch} | {ca} | "
            f"{mn} | {mh} | {ma} | {dual} |"
        )
    lines.append("")
    return lines


def write_verify(
    base: str, pick: dict[str, Any], research: dict[str, Any]
) -> dict[str, Any]:
    draft = research.get("hypothesis_draft") or {}
    body = (
        draft
        if draft.get("universe")
        else {
            "theme_id": pick["theme"],
            "theme_name": pick["theme"],
            "hypothesis": (
                f"{pick['date']} 资金最强题材 {pick['theme']} "
                f"龙头 {pick['leader_code']} "
                f"研究={research.get('recommendation')} → 次日收盘溢价"
            ),
            "universe": [pick["leader_code"]],
            "metric": "next_close_premium",
            "track": "research_month_fund",
            "prefer_structure": False,
            "meta": {
                "source": "month_fund_backtest",
                "asof_pick": pick["date"],
                "net_inflow": pick["net_inflow"],
                "recommendation": research.get("recommendation"),
                "case": research.get("case"),
            },
        }
    )
    body["asof"] = pick["date"]
    body["track"] = body.get("track") or "research_month_fund"
    body["metric"] = "next_close_premium"
    try:
        return _post(f"{base}/api/theme/verify", body, timeout=30)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _playbook(res: dict[str, Any]) -> dict[str, Any]:
    return dict(res.get("strategy_playbook") or {})


def _gate_pass(
    res: dict[str, Any],
    prem: dict[str, Any],
    *,
    role: str = "leader",
    l1_only: bool = False,
    pick: dict[str, Any] | None = None,
    use_auction_band: bool = True,
) -> tuple[bool, str]:
    """资格 + 竞价路径带（或旧硬切对照）。返回 (可计入门控样本, 原因)。"""
    if prem.get("missing"):
        return False, "missing"
    pick = pick or {}
    if pick.get("fund_skip"):
        return False, f"fund:{((pick.get('fund_align') or {}).get('reason') or 'skip')}"
    pb = _playbook(res)
    elig = pb.get("eligibility") or res.get("eligibility") or {}
    if elig and elig.get("ok") is False:
        failed = elig.get("failed") or ["eligibility"]
        return False, f"elig:{','.join(failed)}"
    if pb.get("one_day_tour") or (res.get("one_day_tour")):
        return False, "one_day_tour"
    action = str(pb.get("action") or res.get("strategy_action") or "")
    tradeable = bool(pb.get("tradeable") if "tradeable" in pb else res.get("tradeable"))
    if not l1_only:
        if action == "veto" or not tradeable:
            return False, f"veto:{action or 'not_tradeable'}"
        if action == "watch":
            return False, "watch"
    else:
        if action == "veto" and elig.get("ok") is False:
            return False, f"veto:{action}"
    tier = str(pick.get("tier") or (elig.get("tier") if elig else None) or "B")
    if use_auction_band:
        band = apply_auction_band(prem.get("open_premium"), tier=tier)
        if not band.get("ok"):
            # 强开：允许中军替代时由上层处理；此处龙头记为未过
            return False, str(band.get("reason") or "auction_fail")
        return True, f"pass:{action or 'enter'}:{band.get('mode')}"
    ok_gap, gap_reason = apply_open_gap_filter(prem.get("open_premium"), role=role)
    if not ok_gap:
        return False, gap_reason
    return True, f"pass:{action or 'enter'}"


def enrich_path_and_exec(
    pick: dict[str, Any],
    prem: dict[str, Any],
    *,
    core_premiums: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """竞价路径带 + path_pnl；强开时尝试中军替代。"""
    out = dict(prem)
    if prem.get("missing"):
        out["path_pnl"] = None
        out["exec_mode"] = "missing"
        return out
    tier = str(pick.get("tier") or "B")
    band = apply_auction_band(prem.get("open_premium"), tier=tier)
    out["auction"] = band
    out["exec_mode"] = band.get("mode")
    traded = dict(prem)
    used_core = False
    if not band.get("ok") and band.get("allow_core_substitute"):
        # U5：龙头强开 → 中军替代（取第一只有行情的 core）
        for c in (pick.get("core_codes") or [])[:1]:
            key = f"{pick['date']}:{c}"
            rows = (core_premiums or {}).get(key) or []
            for row in rows:
                if row.get("missing"):
                    continue
                cb = apply_auction_band(row.get("open_premium"), tier=tier)
                if cb.get("ok"):
                    traded = dict(row)
                    traded["code"] = c
                    out["auction"] = cb
                    out["exec_mode"] = f"core_sub:{cb.get('mode')}"
                    used_core = True
                    band = cb
                    break
            if used_core:
                break
    if not band.get("ok"):
        out["path_pnl"] = None
        out["path_exit"] = band.get("reason")
        out["gate_tradable"] = False
        return out
    path = compute_path_pnl(
        open_premium=traded.get("open_premium"),
        high_premium=traded.get("high_premium"),
        low_premium=traded.get("low_premium"),
        close_premium=traded.get("close_premium"),
        half_day_weak_flag=bool(traded.get("half_day_weak")),
    )
    out["path_pnl"] = path.get("path_pnl")
    out["path_exit"] = path.get("exit")
    out["gate_tradable"] = True
    out["traded_code"] = traded.get("code") or pick.get("leader_code")
    out["used_core_substitute"] = used_core
    # 路径口径下的命中
    if out["path_pnl"] is not None:
        out["hit_path_gt0"] = float(out["path_pnl"]) > 0
    # 档位/资金缩放后的加权 path（报告用）
    tw = float(pick.get("tier_size_mult") or 1.0)
    fw = float((pick.get("fund_align") or {}).get("size_mult") or 1.0)
    if pick.get("fund_skip"):
        out["path_pnl_sized"] = None
        out["gate_tradable"] = False
    elif out["path_pnl"] is not None:
        out["path_pnl_sized"] = round(float(out["path_pnl"]) * tw * fw, 6)
    return out


def _avg(vals: list[float] | None) -> float | None:
    if not vals:
        return None
    return sum(vals) / len(vals)


def structure_curve_stats(
    picks: list[dict[str, Any]],
    premiums: list[dict[str, Any]],
    core_premiums: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """龙头-only / 龙头+中军等权 曲线。"""
    leader_vals: list[float] = []
    blend_vals: list[float] = []
    for p, prem in zip(picks, premiums, strict=False):
        if prem.get("missing"):
            continue
        cp = float(prem["close_premium"])
        leader_vals.append(cp)
        cores = p.get("core_codes") or []
        core_cps: list[float] = []
        for c in cores:
            key = f"{p['date']}:{c}"
            core_cps.extend(
                float(row["close_premium"])
                for row in core_premiums.get(key, [])
                if not row.get("missing")
            )
        if core_cps:
            blend_vals.append((cp + sum(core_cps) / len(core_cps)) / 2.0)
        else:
            blend_vals.append(cp)
    return {
        "leader_only": _stats(leader_vals),
        "leader_core_equal": _stats(blend_vals),
    }


def track_calibration(
    researches: dict[str, dict[str, Any]],
    picks: list[dict[str, Any]],
    premiums: list[dict[str, Any]],
) -> dict[str, Any]:
    """分轨立场 vs 次日收盘：检验 negative 是否 asof 伪影。"""
    by_track: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_rec: dict[str, list[float]] = defaultdict(list)
    for p, prem in zip(picks, premiums, strict=False):
        if prem.get("missing"):
            continue
        cp = float(prem["close_premium"])
        res = researches.get(p["leader_code"]) or {}
        rec = str(res.get("recommendation") or "unknown")
        by_rec[rec].append(cp)
        tracks = res.get("tracks") or {}
        if isinstance(tracks, dict):
            for tname, tval in tracks.items():
                if isinstance(tval, dict):
                    st = str(tval.get("stance") or "unknown")
                else:
                    st = "unknown"
                by_track[str(tname)][st].append(cp)
    return {
        "by_recommendation": {k: _stats(v) for k, v in by_rec.items()},
        "by_track_stance": {
            t: {st: _stats(vs) for st, vs in stmap.items()}
            for t, stmap in by_track.items()
        },
        "negative_artifact_note": (
            "若 negative 分组胜率显著高于 positive，优先视为 asof 伪影，"
            "在严格 point-in-time 复现前不得反转使用。"
        ),
    }


def _stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "hit_rate": None, "avg": None}
    return {
        "n": len(vals),
        "hit_rate": sum(1 for v in vals if v > 0) / len(vals),
        "avg": sum(vals) / len(vals),
    }


def build_report(
    *,
    picks: list[dict[str, Any]],
    premiums: list[dict[str, Any]],
    researches: dict[str, dict[str, Any]],
    dates: list[str],
    out: Path,
    pick_mode: str = "max_fund",
    min_fund_streak: int = 2,
    min_present_streak: int = 2,
    structure_stats: dict[str, Any] | None = None,
    track_calib: dict[str, Any] | None = None,
    max_fund_baseline: dict[str, Any] | None = None,
) -> Path:
    scored = [p for p in premiums if not p.get("missing")]
    hits = [p for p in scored if p.get("hit_close_gt0")]
    hit_rate = (len(hits) / len(scored)) if scored else None
    avg_prem = (
        sum(float(p["close_premium"]) for p in scored) / len(scored) if scored else None
    )
    mae_vals = [float(p["mae"]) for p in scored if p.get("mae") is not None]
    mfe_vals = [float(p["mfe"]) for p in scored if p.get("mfe") is not None]
    hold2_vals = [
        float(p["hold2_premium"]) for p in scored if p.get("hold2_premium") is not None
    ]
    half_weak_n = sum(1 for p in scored if p.get("half_day_weak"))
    theme_counts = Counter(p["theme"] for p in picks)
    top_themes = theme_counts.most_common(8)

    by_rec: dict[str, list[float]] = defaultdict(list)
    by_action: dict[str, list[float]] = defaultdict(list)
    gated_vals: list[float] = []
    l1_l4_vals: list[float] = []
    path_vals: list[float] = []
    path_sized_vals: list[float] = []
    hard_cut_vals: list[float] = []
    gate_reasons: Counter[str] = Counter()
    gate_rows: list[dict[str, Any]] = []

    for p, prem in zip(picks, premiums, strict=False):
        res = researches.get(p["leader_code"]) or {}
        pb = _playbook(res)
        action = str(pb.get("action") or res.get("strategy_action") or "—")
        ok, reason = _gate_pass(
            res,
            prem,
            role="leader",
            pick=p,
            use_auction_band=True,
        )
        ok_l1, _ = _gate_pass(
            res,
            prem,
            role="leader",
            pick=p,
            l1_only=True,
            use_auction_band=True,
        )
        ok_hard, _ = _gate_pass(
            res,
            prem,
            role="leader",
            pick=p,
            use_auction_band=False,
        )
        gate_reasons[reason] += 1
        gate_rows.append(
            {
                "date": p["date"],
                "code": p["leader_code"],
                "tier": p.get("tier"),
                "action": action,
                "gate_ok": ok,
                "gate_reason": reason,
                "open_premium": prem.get("open_premium"),
                "close_premium": prem.get("close_premium"),
                "path_pnl": prem.get("path_pnl"),
                "path_exit": prem.get("path_exit"),
                "mae": prem.get("mae"),
                "mfe": prem.get("mfe"),
                "half_day_weak": prem.get("half_day_weak"),
            }
        )
        if prem.get("missing"):
            continue
        cp = float(prem["close_premium"])
        key = res.get("recommendation") or "unknown"
        by_rec[key].append(cp)
        by_action[action].append(cp)
        if ok:
            gated_vals.append(cp)
        if ok_l1:
            l1_l4_vals.append(cp)
        if ok_hard:
            hard_cut_vals.append(cp)
        if prem.get("path_pnl") is not None and prem.get("gate_tradable"):
            path_vals.append(float(prem["path_pnl"]))
        if prem.get("path_pnl_sized") is not None:
            path_sized_vals.append(float(prem["path_pnl_sized"]))

    gated = _stats(gated_vals)
    l1_l4 = _stats(l1_l4_vals)
    path_st = _stats(path_vals)
    path_sized_st = _stats(path_sized_vals)
    hard_cut_st = _stats(hard_cut_vals)

    # 开盘过滤敏感性
    open5_vals: list[float] = []
    open7_vals: list[float] = []
    stance_proxy_vals: list[float] = []
    left_tail_base: list[float] = []
    left_tail_open5: list[float] = []
    for p, prem in zip(picks, premiums, strict=False):
        if prem.get("missing"):
            continue
        cp = float(prem["close_premium"])
        left_tail_base.append(cp)
        op = prem.get("open_premium")
        if op is None or float(op) <= 0.07:
            open7_vals.append(cp)
        if op is None or float(op) <= 0.05:
            open5_vals.append(cp)
            left_tail_open5.append(cp)
            rec = (researches.get(p["leader_code"]) or {}).get("recommendation")
            if rec in ("positive", "conflict", "neutral"):
                stance_proxy_vals.append(cp)
    open5 = _stats(open5_vals)
    open7 = _stats(open7_vals)
    stance_proxy = _stats(stance_proxy_vals)

    def _p10(vals: list[float]) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        return s[max(0, int(len(s) * 0.1) - (0 if len(s) > 1 else 0))]

    mode_zh = {
        "continuity": "TopN排名 + 题材连续度确认主线",
        "persistent": "持续题材（资金连+上榜连滤一日游）",
        "max_fund": "当日资金最强（含一日游）",
    }.get(pick_mode, pick_mode)
    lines: list[str] = []
    lines.append(f"# 近一月题材主线 · 多角色研究 · 次日回测报告（{mode_zh}）")
    lines.append("")
    lines.append(f"- 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 选题模式：`{pick_mode}` · {mode_zh}")
    if pick_mode == "continuity":
        lines.append(
            f"- 主线确认：当日 rank≤Top 靠前且上榜连续 ≥{min_present_streak} 日，"
            "按 asof persist_score（连续度）排序；资金仅打散"
        )
    elif pick_mode == "persistent":
        lines.append(
            f"- 过滤：资金正流入连续 ≥{min_fund_streak} 日，"
            f"TopN 上榜连续 ≥{min_present_streak} 日"
        )
    lines.append(f"- 窗口：{dates[0]} → {dates[-1]}（{len(dates)} 个交易日）")
    lines.append(f"- 样本日（有龙头+资金）：{len(picks)}")
    lines.append(
        f"- 次日收盘溢价可计：{len(scored)} · 缺失：{len(premiums) - len(scored)}"
    )
    lines.append(
        f"- **基线胜率（次日收盘>0）**：{hit_rate * 100:.1f}%"
        if hit_rate is not None
        else "- 基线胜率：—"
    )
    lines.append(
        f"- **基线平均次日收盘溢价**：{avg_prem * 100:.2f}%"
        if avg_prem is not None
        else "- 基线均溢价：—"
    )
    if gated["n"]:
        lines.append(
            f"- **门控后胜率**：{gated['hit_rate'] * 100:.1f}%（n={gated['n']}）"
        )
        lines.append(f"- **门控后均溢价**：{gated['avg'] * 100:.2f}%")
    else:
        lines.append("- **门控后**：无通过样本（全否决/高开过滤）")
    if open5["n"]:
        lines.append(
            f"- 对照·开盘≤5%：胜率 {open5['hit_rate'] * 100:.1f}% / "
            f"均溢价 {open5['avg'] * 100:.2f}%（n={open5['n']}）"
        )
    if stance_proxy["n"]:
        lines.append(
            f"- 对照·非 negative + 开盘≤5%："
            f"胜率 {stance_proxy['hit_rate'] * 100:.1f}% / "
            f"均溢价 {stance_proxy['avg'] * 100:.2f}%（n={stance_proxy['n']}）"
        )
    if l1_l4["n"]:
        lines.append(
            f"- 对照·仅资格+竞价甜区(L1+L4)：胜率 {l1_l4['hit_rate'] * 100:.1f}% / "
            f"均溢价 {l1_l4['avg'] * 100:.2f}%（n={l1_l4['n']}）"
        )
    if path_st.get("n"):
        lines.append(
            f"- **path_pnl（兑现/止损）**：胜率 {path_st['hit_rate'] * 100:.1f}% / "
            f"均溢价 {path_st['avg'] * 100:.2f}%（n={path_st['n']}）"
        )
    if path_sized_st.get("n"):
        lines.append(
            f"- path_pnl×档位×资金：均 {path_sized_st['avg'] * 100:.2f}%"
            f"（n={path_sized_st['n']}）"
        )
    if hard_cut_st.get("n"):
        lines.append(
            f"- 对照·旧高开硬切收盘：胜率 {hard_cut_st['hit_rate'] * 100:.1f}% / "
            f"均溢价 {hard_cut_st['avg'] * 100:.2f}%（n={hard_cut_st['n']}）"
        )
    if mae_vals:
        lines.append(
            f"- MAE(均/ P10)：{_avg(mae_vals) * 100:.2f}% / "
            f"{(_p10(mae_vals) or 0) * 100:.2f}%"
        )
    if mfe_vals:
        lines.append(f"- MFE(均)：{_avg(mfe_vals) * 100:.2f}%")
    if hold2_vals:
        h2 = _stats(hold2_vals)
        lines.append(
            f"- 持有2日：胜率 {h2['hit_rate'] * 100:.1f}% / "
            f"均溢价 {h2['avg'] * 100:.2f}%（n={h2['n']}）"
        )
    lines.append(f"- 半日转弱近似触发：{half_weak_n}/{len(scored)}")
    if max_fund_baseline and max_fund_baseline.get("hit_rate") is not None:
        lines.append(
            f"- 对照轨 max_fund：胜率 {max_fund_baseline['hit_rate'] * 100:.1f}% / "
            f"均溢价 {(max_fund_baseline.get('avg') or 0) * 100:.2f}%"
        )
    lines.append("")
    lines.append("## 方法")
    lines.append("")
    if pick_mode == "continuity":
        pick_step = (
            f"2. 每个交易日取 **TopN 排名靠前**且上榜连续≥{min_present_streak} 的题材，"
            "用截断到当日的 `persist_score`（连续度 C/Q/M/…）确认主线，"
            "资金不作为主排序；取龙头；\n"
        )
    elif pick_mode == "persistent":
        pick_step = (
            f"2. 每个交易日在合格池中选题材：资金正流入连续≥{min_fund_streak}、"
            f"TopN 上榜连续≥{min_present_streak}（滤一日游），"
            "再按连续日→窗内累计正流入→当日净流入排序取龙头；\n"
        )
    else:
        pick_step = "2. 每个交易日选取**净流入最大**且有结构龙头的题材（含一日游）；\n"
    lines.append(
        "1. 取近一月题材持续度窗（persistence），对齐每日 "
        "`present_hist` / `rank_hist` / `net_inflow_hist`；\n"
        + pick_step
        + "3. 对该龙头跑多角色研究（注入 asof 资金连续；**不**回填当前 lifecycle）；\n"
        "4. 次日开/高/低/收溢价 + MAE/MFE；门控=资格过 + 角色高开阈值；"
        "研究仅缩放仓位；\n"
        "5. 假说轨标记 `research_month_fund`（可选写入 verify）。"
    )
    lines.append("")
    lines.append("## 入选最多的题材（按成为「当日资金最强」次数）")
    lines.append("")
    lines.append("| 题材 | 次数 |")
    lines.append("|---|---:|")
    for name, n in top_themes:
        lines.append(f"| {name} | {n} |")
    lines.append("")
    lines.append("## 按研究软立场分组的次日溢价")
    lines.append("")
    lines.append("| 软立场 | n | 胜率 | 均溢价 |")
    lines.append("|---|---:|---:|---:|")
    for rec, vals in sorted(by_rec.items(), key=lambda x: -len(x[1])):
        st = _stats(vals)
        lines.append(
            f"| {rec} | {st['n']} | "
            f"{st['hit_rate'] * 100:.1f}% | {st['avg'] * 100:.2f}% |"
        )
    lines.append("")
    lines.append("## 按策略剧本 action 分组")
    lines.append("")
    lines.append("| action | n | 胜率 | 均溢价 |")
    lines.append("|---|---:|---:|---:|")
    for act, vals in sorted(by_action.items(), key=lambda x: -len(x[1])):
        st = _stats(vals)
        lines.append(
            f"| {act} | {st['n']} | "
            f"{st['hit_rate'] * 100:.1f}% | {st['avg'] * 100:.2f}% |"
        )
    lines.append("")
    lines.append("## 门控过滤原因")
    lines.append("")
    lines.append("| 原因 | 次数 |")
    lines.append("|---|---:|")
    for reason, n in gate_reasons.most_common():
        if str(reason).startswith("pass:"):
            continue
        lines.append(f"| {reason} | {n} |")
    pass_n = sum(n for r, n in gate_reasons.items() if str(r).startswith("pass:"))
    if pass_n:
        lines.append(f"| PASS | {pass_n} |")
    lines.append("")
    lines.append("## 龙头研究摘要（去重）")
    lines.append("")
    lines.append("| 代码 | 题材次数 | 软立场 | 剧本 | 身份 | 置信度 | 冲突组 |")
    lines.append("|---|---:|---|---|---|---:|---:|")
    leader_themes: dict[str, set[str]] = defaultdict(set)
    for p in picks:
        leader_themes[p["leader_code"]].add(p["theme"])
    for code, res in researches.items():
        case = res.get("case") or {}
        pb = _playbook(res)
        lines.append(
            f"| {code} | {len(leader_themes.get(code, ()))} | "
            f"{res.get('recommendation')} | "
            f"{pb.get('action') or res.get('strategy_action') or '—'} | "
            f"{case.get('case_type')}/{case.get('structure_role')} | "
            f"{float(res.get('confidence') or 0) * 100:.0f}% | "
            f"{len(res.get('conflicts') or [])} |"
        )
    lines.append("")
    lines.append("## 逐日明细")
    lines.append("")
    lines.append(
        "| 日期 | 题材 | 档 | 名次 | 连续度 | 净流入 | 龙头 | "
        "门控 | 开盘 | 收盘 | path | 出场 |"
    )
    lines.append("|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---|")
    for p, prem, gr in zip(picks, premiums, gate_rows, strict=False):
        if prem.get("missing"):
            op = cp = pp = "—"
            exit_s = "缺行情"
        else:
            op = (
                f"{float(prem['open_premium']) * 100:.2f}%"
                if prem.get("open_premium") is not None
                else "—"
            )
            cp = f"{float(prem['close_premium']) * 100:.2f}%"
            pp = (
                f"{float(prem['path_pnl']) * 100:.2f}%"
                if prem.get("path_pnl") is not None
                else "—"
            )
            exit_s = str(
                prem.get("path_exit") or ("Y" if prem.get("hit_close_gt0") else "N")
            )
        gate_cell = "PASS" if gr["gate_ok"] else gr["gate_reason"]
        ps = p.get("persist_score")
        ps_s = f"{float(ps):.0f}" if ps is not None else "—"
        lines.append(
            f"| {p['date']} | {p['theme']} | {p.get('tier') or '—'} | "
            f"{p.get('rank') or '—'} | {ps_s} | {_yi(p['net_inflow'])} | "
            f"{p['leader_code']} | {gate_cell} | {op} | {cp} | {pp} | {exit_s} |"
        )
    lines.append("")
    if structure_stats:
        lines.append("## 结构池曲线")
        lines.append("")
        lines.append("| 曲线 | n | 胜率 | 均溢价 |")
        lines.append("|---|---:|---:|---:|")
        for name, st in structure_stats.items():
            if not st or not st.get("n"):
                continue
            lines.append(
                f"| {name} | {st['n']} | {st['hit_rate'] * 100:.1f}% | "
                f"{st['avg'] * 100:.2f}% |"
            )
        lines.append("")

    if track_calib:
        lines.append("## 分轨校准（研究立场 vs 次日收盘）")
        lines.append("")
        lines.append(f"- {track_calib.get('negative_artifact_note') or ''}")
        lines.append("")
        lines.append("| 软立场 | n | 胜率 | 均溢价 |")
        lines.append("|---|---:|---:|---:|")
        for rec, st in (track_calib.get("by_recommendation") or {}).items():
            if not st or not st.get("n"):
                continue
            lines.append(
                f"| {rec} | {st['n']} | {st['hit_rate'] * 100:.1f}% | "
                f"{st['avg'] * 100:.2f}% |"
            )
        lines.append("")
        by_track = track_calib.get("by_track_stance") or {}
        if by_track:
            lines.append("| 轨 | 立场 | n | 胜率 | 均溢价 |")
            lines.append("|---|---|---:|---:|---:|")
            for tname, stmap in sorted(by_track.items()):
                for stname, st in stmap.items():
                    if not st or not st.get("n"):
                        continue
                    lines.append(
                        f"| {tname} | {stname} | {st['n']} | "
                        f"{st['hit_rate'] * 100:.1f}% | {st['avg'] * 100:.2f}% |"
                    )
            lines.append("")

    lines.append("## 开盘过滤敏感性")
    lines.append("")
    lines.append("| 规则 | n | 胜率 | 均溢价 | P10 |")
    lines.append("|---|---:|---:|---:|---:|")
    for label, st, tail in (
        ("基线收盘", _stats(left_tail_base), _p10(left_tail_base)),
        ("开盘≤7%收盘", open7, _p10(open7_vals)),
        ("开盘≤5%收盘", open5, _p10(left_tail_open5)),
        ("旧硬切收盘", hard_cut_st, None),
        ("甜区门控收盘", gated, None),
        ("path_pnl", path_st, None),
        ("path×档位资金", path_sized_st, None),
    ):
        if not st or not st.get("n"):
            continue
        p10s = f"{tail * 100:.2f}%" if tail is not None else "—"
        lines.append(
            f"| {label} | {st['n']} | {st['hit_rate'] * 100:.1f}% | "
            f"{st['avg'] * 100:.2f}% | {p10s} |"
        )
    lines.append("")

    lines.append("## 结论要点")
    lines.append("")
    if hit_rate is None:
        lines.append("- 有效溢价样本不足，无法给出可交易结论。")
    else:
        tone = "正期望" if (avg_prem or 0) > 0 and hit_rate >= 0.5 else "偏弱/需过滤"
        strat_label = {
            "continuity": "TopN+连续度确认主线龙头",
            "persistent": "持续题材龙头（滤一日游）",
            "max_fund": "当日资金最强题材龙头",
        }.get(pick_mode, pick_mode)
        lines.append(
            f"- 「{strat_label}」次日收盘**基线**近窗表现为 **{tone}**"
            f"（胜率 {hit_rate * 100:.1f}%，均溢价 {(avg_prem or 0) * 100:.2f}%）。"
        )
        if path_st.get("n"):
            p_tone = (
                "正期望"
                if (path_st["avg"] or 0) > 0 and (path_st["hit_rate"] or 0) >= 0.5
                else "仍偏弱"
            )
            lines.append(
                f"- **path_pnl（主验收）** 为 **{p_tone}**"
                f"（n={path_st['n']}，胜率 {path_st['hit_rate'] * 100:.1f}%，"
                f"均溢价 {path_st['avg'] * 100:.2f}%）；"
                f"对比旧硬切收盘均溢价 "
                f"{(hard_cut_st.get('avg') or 0) * 100:.2f}%。"
            )
        if gated["n"]:
            lines.append(
                f"- 甜区门控下收盘：n={gated['n']}，"
                f"胜率 {gated['hit_rate'] * 100:.1f}%，"
                f"均溢价 {gated['avg'] * 100:.2f}%。"
            )
        else:
            lines.append(
                "- 门控后无样本：即时研究多判 negative/conflict，"
                "且 persistence 生命周期"
                "多为当前 fade → 剧本硬否决；"
                "说明「追当日最强资金龙头」与可交易门控互斥。"
            )
            if open5["n"]:
                lines.append(
                    f"- 仅 T+1 高开过滤（≤5%）未能翻正："
                    f"胜率 {open5['hit_rate'] * 100:.1f}%，"
                    f"均溢价 {open5['avg'] * 100:.2f}%。"
                )
            if stance_proxy["n"]:
                lines.append(
                    f"- 软立场代理（非 negative + 开盘≤5%）仍偏弱："
                    f"n={stance_proxy['n']}，"
                    f"胜率 {stance_proxy['hit_rate'] * 100:.1f}%，"
                    f"均溢价 {stance_proxy['avg'] * 100:.2f}%。"
                )
        neg = by_rec.get("negative") or []
        pos = by_rec.get("positive") or []
        if neg and (not pos or (sum(1 for x in neg if x > 0) / len(neg) >= 0.55)):
            lines.append(
                f"- 研究 soft=negative 近窗胜率 "
                f"{sum(1 for x in neg if x > 0) / len(neg) * 100:.1f}%"
                f"（n={len(neg)}）："
                "按方案视为 asof 伪影候选，**不得**反转做成开仓信号；"
                "仅保留仓位缩放。"
            )
        if structure_stats and structure_stats.get("leader_core_equal"):
            sc = structure_stats["leader_core_equal"]
            lo = structure_stats.get("leader_only") or {}
            if sc.get("n") and lo.get("n"):
                lines.append(
                    f"- 结构曲线：龙头-only 均溢价 "
                    f"{(lo.get('avg') or 0) * 100:.2f}% vs "
                    f"龙头+中军等权 {(sc.get('avg') or 0) * 100:.2f}%。"
                )
    lines.append(
        "- 龙头取自题材结构池 asof 快照；"
        "历史日若梯队切换，可能存在身份滞后偏差。"
    )
    lines.append(
        "- 研究为 asof 后即时规则引擎快照，非严格历史复现；"
        "门控对比仍可衡量过滤方向。"
    )
    lines.append("")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    # JSON sidecar
    side = out.with_suffix(".json")
    side.write_text(
        json.dumps(
            {
                "pick_mode": pick_mode,
                "min_fund_streak": min_fund_streak,
                "min_present_streak": min_present_streak,
                "dates": dates,
                "picks": picks,
                "premiums": premiums,
                "gate_rows": gate_rows,
                "researches": {
                    k: {
                        "recommendation": v.get("recommendation"),
                        "confidence": v.get("confidence"),
                        "case": v.get("case"),
                        "conflicts": v.get("conflicts"),
                        "hypothesis": v.get("hypothesis"),
                        "tradeable": v.get("tradeable"),
                        "strategy_action": v.get("strategy_action"),
                        "strategy_playbook": {
                            "action": _playbook(v).get("action"),
                            "tradeable": _playbook(v).get("tradeable"),
                            "max_position_pct": _playbook(v).get("max_position_pct"),
                            "holding_horizon_days": _playbook(v).get(
                                "holding_horizon_days"
                            ),
                            "size_mult": _playbook(v).get("size_mult"),
                            "eligibility": _playbook(v).get("eligibility"),
                            "research_scale": _playbook(v).get("research_scale"),
                            "execution": _playbook(v).get("execution"),
                            "gates": _playbook(v).get("gates"),
                        },
                        "tracks": v.get("tracks"),
                    }
                    for k, v in researches.items()
                },
                "stats": {
                    "n_picks": len(picks),
                    "n_scored": len(scored),
                    "hit_rate": hit_rate,
                    "avg_close_premium": avg_prem,
                    "avg_mae": _avg(mae_vals),
                    "avg_mfe": _avg(mfe_vals),
                    "hold2": _stats(hold2_vals),
                    "half_day_weak_n": half_weak_n,
                    "gated": gated,
                    "l1_l4": l1_l4,
                    "path_pnl": path_st,
                    "path_pnl_sized": path_sized_st,
                    "hard_cut_close": hard_cut_st,
                    "gate_reasons": dict(gate_reasons),
                    "counterfactual": {
                        "open_le_7pct": open7,
                        "open_le_5pct": open5,
                        "stance_proxy_open_le_5pct": stance_proxy,
                        "left_tail_p10_base": _p10(left_tail_base),
                        "left_tail_p10_open5": _p10(left_tail_open5),
                    },
                    "structure": structure_stats or {},
                    "track_calibration": track_calib or {},
                    "max_fund_baseline": max_fund_baseline or {},
                    "by_recommendation": {k: _stats(v) for k, v in by_rec.items()},
                    "by_action": {k: _stats(v) for k, v in by_action.items()},
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=22, help="交易日窗口")
    ap.add_argument(
        "--months",
        type=float,
        default=0,
        help="约几个月交易日（≈22/月）；>0 时覆盖 --n，例：3 → n=66",
    )
    ap.add_argument(
        "--source",
        choices=("local", "api"),
        default="local",
        help="persistence 数据源：local=本机概念/行业资金+TDX库；api=HTTP persistence",
    )
    ap.add_argument("--base", default="http://127.0.0.1:8899")
    ap.add_argument("--write-verify", action="store_true", help="写入 theme_verify")
    ap.add_argument(
        "--pick",
        choices=("continuity", "persistent", "max_fund"),
        default="continuity",
        help="选题：continuity=TopN+连续度主线；persistent=资金连滤一日游；max_fund=当日净流入最大",
    )
    ap.add_argument(
        "--min-fund-streak", type=int, default=2, help="资金正流入最少连续日"
    )
    ap.add_argument(
        "--min-present-streak", type=int, default=2, help="TopN 上榜最少连续日"
    )
    ap.add_argument("--max-rank", type=int, default=10, help="连续度主线：当日名次上限")
    ap.add_argument(
        "--out",
        default="",
        help="报告路径；默认按选题模式写入 outputs/theme_path_vote/",
    )
    args = ap.parse_args()
    if args.months and args.months > 0:
        args.n = max(22, int(round(float(args.months) * 22)))
    if not args.out:
        suffix = {
            "continuity": "continuity",
            "persistent": "persist",
            "max_fund": "maxfund",
        }.get(args.pick, args.pick)
        if args.months and args.months >= 2.5:
            suffix = f"{suffix}_3m"
        args.out = str(
            ROOT
            / "outputs"
            / "theme_path_vote"
            / f"theme_month_research_backtest_{suffix}.md"
        )

    print(f"[1/5] persistence source={args.source} n={args.n} …")
    if args.source == "local":
        persist = build_local_fund_persistence(n=args.n, top_n=30)
    else:
        persist = _get(
            f"{args.base}/api/theme/persistence?n={args.n}&top_n=30",
            timeout=300,
        )
    if not persist.get("ok"):
        print("persistence failed", persist)
        return 1
    dates = [str(d)[:10] for d in (persist.get("dates") or [])]
    themes = persist.get("themes") or []
    print(
        f"  trade_date={persist.get('trade_date')} dates={len(dates)} "
        f"themes={len(themes)} src={persist.get('source') or args.source}"
    )

    print(
        f"[2/5] pick daily themes mode={args.pick} "
        f"present≥{args.min_present_streak} max_rank≤{args.max_rank} …"
    )
    if args.pick == "continuity":
        picks = pick_daily_continuity(
            themes,
            dates,
            min_present_streak=args.min_present_streak,
            max_rank=args.max_rank,
            top_n=30,
        )
    elif args.pick == "persistent":
        picks = pick_daily_persistent(
            themes,
            dates,
            min_fund_streak=args.min_fund_streak,
            min_present_streak=args.min_present_streak,
        )
    else:
        picks = pick_daily_max_fund(themes, dates)
    picks = [
        p
        for p in picks
        if p.get("leader_code") and str(p.get("leader_code")) != "000000"
    ]
    print(f"  picks={len(picks)}")
    if not picks:
        print("no picks")
        return 2
    for p in picks[:5]:
        print(
            f"  eg {p['date']} {p['theme']} rank={p.get('rank')} "
            f"persist={p.get('persist_score')} present×{p.get('streak')} "
            f"net={_yi(p['net_inflow'])}"
        )

    # next dates map (+2 日持有)
    next_map = {dates[i]: dates[i + 1] for i in range(len(dates) - 1)}
    next2_map = {dates[i]: dates[i + 2] for i in range(len(dates) - 2)}

    print(
        "[3/5] multi-role research on unique leaders (asof fund streak, no lifecycle) …"
    )
    researches: dict[str, dict[str, Any]] = {}
    for code in sorted({p["leader_code"] for p in picks}):
        themes_for = [p["theme"] for p in picks if p["leader_code"] == code]
        theme = Counter(themes_for).most_common(1)[0][0]
        subset = [p for p in picks if p["leader_code"] == code]
        # 取最近一次 pick 的 asof 资金连续 / 结构；lifecycle 故意留空防污染
        latest = max(subset, key=lambda x: x["date"])
        fps = int(latest.get("fund_pos_streak") or 0)
        fscore = latest.get("fund_score")
        cores = list(latest.get("core_codes") or [])
        print(
            f"  research {code} theme={theme} tier={latest.get('tier')} "
            f"fund_pos×{fps} asof={latest['date']} …"
        )
        try:
            researches[code] = run_research(
                args.base,
                code,
                theme,
                "",
                fund_pos_streak=fps or None,
                fund_score=fscore,
                one_day_tour=bool(latest.get("one_day_tour")),
                core_codes=cores,
                asof=latest["date"],
                rank=latest.get("rank"),
                streak=latest.get("streak"),
                persist_score=latest.get("persist_score"),
                net_inflow=latest.get("net_inflow"),
                leader_only=True,
            )
            pb = _playbook(researches[code])
            print(
                f"    → {researches[code].get('recommendation')} "
                f"action={pb.get('action') or researches[code].get('strategy_action')} "
                f"elig={((pb.get('eligibility') or {}).get('ok'))} "
                f"size×{pb.get('size_mult')}"
            )
        except Exception as exc:
            print(f"    ERR {exc}")
            researches[code] = {"error": str(exc), "recommendation": "error"}
        time.sleep(0.2)

    print("[4/5] next-day premium + MAE/MFE + structure cores …")
    premiums: list[dict[str, Any]] = []
    core_premiums: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in picks:
        nxt = next_map.get(p["date"])
        nxt2 = next2_map.get(p["date"])
        if not nxt:
            premiums.append(
                {
                    "code": p["leader_code"],
                    "asof": p["date"],
                    "missing": True,
                    "reason": "no_next_day",
                }
            )
            continue
        try:
            prem = next_day_premium(
                p["leader_code"],
                p["date"],
                nxt,
                nxt2=nxt2,
            )
        except Exception as exc:
            prem = {
                "code": p["leader_code"],
                "asof": p["date"],
                "next": nxt,
                "missing": True,
                "error": str(exc),
            }
        # 中军卫星溢价（强开替代 + 结构曲线）
        for c in (p.get("core_codes") or [])[:2]:
            key = f"{p['date']}:{c}"
            try:
                crow = next_day_premium(c, p["date"], nxt, nxt2=nxt2)
            except Exception as exc:
                crow = {
                    "code": c,
                    "asof": p["date"],
                    "missing": True,
                    "error": str(exc),
                }
            core_premiums[key].append(crow)
        prem = enrich_path_and_exec(p, prem, core_premiums=core_premiums)
        premiums.append(prem)
        if not prem.get("missing"):
            pp = prem.get("path_pnl")
            pps = f"{float(pp) * 100:.2f}%" if pp is not None else "—"
            print(
                f"  {p['date']} {p['leader_code']} tier={p.get('tier')} → {nxt} "
                f"close={float(prem['close_premium']) * 100:.2f}% path={pps} "
                f"exit={prem.get('path_exit') or prem.get('exec_mode')}"
            )
        else:
            print(f"  {p['date']} {p['leader_code']} missing bars")

    if args.write_verify:
        print("[4b] write verify hypotheses …")
        for p in picks[-5:]:
            res = researches.get(p["leader_code"]) or {}
            out = write_verify(args.base, p, res)
            print(
                f"  verify {p['date']} {p['leader_code']}: "
                f"{out.get('ok')} {out.get('error', '')}"
            )

    print("[5/5] write report …")
    struct_stats = structure_curve_stats(picks, premiums, core_premiums)
    calib = track_calibration(researches, picks, premiums)
    # 同窗 max_fund 对照（仅选题，不重复研究）
    max_fund_baseline = None
    if args.pick in ("continuity", "persistent"):
        mf_picks = pick_daily_max_fund(themes, dates)
        mf_vals: list[float] = []
        for mp in mf_picks:
            nxt = next_map.get(mp["date"])
            if not nxt:
                continue
            try:
                row = next_day_premium(mp["leader_code"], mp["date"], nxt)
            except Exception:
                continue
            if not row.get("missing"):
                mf_vals.append(float(row["close_premium"]))
        max_fund_baseline = _stats(mf_vals)

    path = build_report(
        picks=picks,
        premiums=premiums,
        researches=researches,
        dates=dates,
        out=Path(args.out),
        pick_mode=args.pick,
        min_fund_streak=args.min_fund_streak,
        min_present_streak=args.min_present_streak,
        structure_stats=struct_stats,
        track_calib=calib,
        max_fund_baseline=max_fund_baseline,
    )
    if args.pick == "continuity":
        print("[5b] param grid appendix …")
        grid_lines = param_grid_appendix(themes, dates, next_map)
        extra = list(grid_lines)
        if args.source == "local":
            print("[5c] ablation ladder vs local …")
            extra.extend(
                ablation_ladder_vs_local_appendix(
                    local_themes=themes,
                    local_dates=dates,
                    next_map=next_map,
                    base=args.base,
                )
            )
        text = path.read_text(encoding="utf-8")
        path.write_text(text.rstrip() + "\n\n" + "\n".join(extra), encoding="utf-8")
    print(f"DONE → {path}")
    print(f"JSON → {path.with_suffix('.json')}")
    if struct_stats:
        print("structure:", json.dumps(struct_stats, ensure_ascii=False))
    if max_fund_baseline:
        print("max_fund_baseline:", max_fund_baseline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
