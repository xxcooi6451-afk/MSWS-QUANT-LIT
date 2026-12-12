"""通达信本地日线 → 资金流向代理（非 L2 eday，非东财口径）。

口径（个股单日）::
  区间位置系数 mf = ((C-L) - (H-C)) / (H-L) ∈ [-1, 1]
  若 H≈L：用涨跌方向 sign(C-O) 或 sign(C-prev_C)
  net_proxy = mf * amount          # 元
  force_proxy = abs(mf) * amount   # 强度代理（非真实超大+大）

题材日：对成分股 net_proxy / force_proxy 求和。
缺 vipdoc / 缺 bar → 该股跳过；成分全缺 → 该题材日 None。

环境：``TDX_VIPDOC`` / ``TDX_PATH``（见 ``tdx_local.resolve_vipdoc_root``）。
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

SOURCE_TDX_PROXY = "tdx_proxy"


def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def bar_money_flow(
    bar: dict[str, Any],
    *,
    prev_close: float | None = None,
) -> dict[str, float | None]:
    """单根日 K → 资金代理。"""
    o = _f(bar.get("open"))
    h = _f(bar.get("high"))
    low = _f(bar.get("low"))
    c = _f(bar.get("close"))
    amt = _f(bar.get("amount"))
    if amt <= 0 or c <= 0:
        return {
            "mf": None,
            "net_proxy": None,
            "force_proxy": None,
            "amount": amt or None,
        }

    span = h - low
    if span > 1e-8:
        mf = ((c - low) - (h - c)) / span
    else:
        # 一字/极窄：用开收或昨收方向
        base = o if o > 0 else (prev_close or 0.0)
        mf = (
            (1.0 if c > base else -1.0 if c < base else 0.0)
            if base > 0
            else 0.0
        )
    mf = max(-1.0, min(1.0, float(mf)))
    net = mf * amt
    force = abs(mf) * amt
    return {
        "mf": round(mf, 6),
        "net_proxy": round(net, 2),
        "force_proxy": round(force, 2),
        "amount": amt,
    }


def stock_flow_by_date(
    code: str,
    start: str,
    end: str,
    *,
    vipdoc: str | None = None,
) -> dict[str, dict[str, float | None]]:
    """code → {ymd → {net_proxy, force_proxy, mf, amount}}。"""
    from quant.data.providers.tdx_local import read_day_bars

    try:
        bars = read_day_bars(code, start, end, vipdoc=vipdoc)
    except Exception:
        return {}
    out: dict[str, dict[str, float | None]] = {}
    prev_c: float | None = None
    for b in bars or []:
        ymd = str(b.get("date") or "")[:10]
        if len(ymd) < 10:
            continue
        flow = bar_money_flow(b, prev_close=prev_c)
        out[ymd] = flow
        prev_c = _f(b.get("close")) or prev_c
    return out


def aggregate_theme_day(
    stock_flows: Iterable[dict[str, float | None] | None],
) -> dict[str, Any]:
    """多成分当日代理加总。"""
    nets: list[float] = []
    forces: list[float] = []
    amts: list[float] = []
    n = 0
    for f in stock_flows:
        if not f:
            continue
        net = f.get("net_proxy")
        force = f.get("force_proxy")
        amt = f.get("amount")
        if net is None and force is None:
            continue
        n += 1
        if net is not None:
            nets.append(float(net))
        if force is not None:
            forces.append(float(force))
        if amt is not None:
            amts.append(float(amt))
    if n <= 0:
        return {
            "net_proxy": None,
            "force_proxy": None,
            "amount": None,
            "n_stocks": 0,
            "source": SOURCE_TDX_PROXY,
        }
    return {
        "net_proxy": round(sum(nets), 2) if nets else None,
        "force_proxy": round(sum(forces), 2) if forces else None,
        "amount": round(sum(amts), 2) if amts else None,
        "n_stocks": n,
        "source": SOURCE_TDX_PROXY,
    }


def _norm_code(code: str) -> str:
    digits = "".join(ch for ch in str(code or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else ""


def collect_theme_codes_by_date(
    daily_boards: list[dict[str, Any]],
    labels: Iterable[str],
) -> dict[str, dict[str, list[str]]]:
    """label → ymd → [codes]（来自日榜 item.stocks）。"""
    from quant.analysis.theme_alias import normalize_theme_label

    want = {normalize_theme_label(x) or str(x) for x in labels if x}
    # also keep raw
    want |= {str(x) for x in labels if x}
    out: dict[str, dict[str, list[str]]] = {lab: {} for lab in want}
    for day in daily_boards or []:
        ymd = str(day.get("date") or "")[:10]
        if len(ymd) < 10 or day.get("missing"):
            continue
        for it in day.get("items") or []:
            raw = str(it.get("label") or "")
            lab = normalize_theme_label(raw) or raw
            if lab not in want and raw not in want:
                continue
            key = lab if lab in out else raw
            codes = []
            for s in it.get("stocks") or []:
                if not isinstance(s, dict):
                    continue
                c = _norm_code(s.get("code") or "")
                if c:
                    codes.append(c)
            if codes:
                out.setdefault(key, {})[ymd] = codes
    return out


def carry_codes_forward(
    codes_by_date: dict[str, list[str]],
    dates: list[str],
) -> dict[str, list[str]]:
    """缺日成分用最近一次上榜成分向前结转（便于未上榜日仍算代理资金）。"""
    out: dict[str, list[str]] = {}
    last: list[str] = []
    for ymd in dates:
        cur = list(codes_by_date.get(ymd) or [])
        if cur:
            last = cur
        if last:
            out[ymd] = list(last)
    return out


def build_stock_flow_cache(
    codes: Iterable[str],
    start: str,
    end: str,
    *,
    vipdoc: str | None = None,
    max_codes: int = 600,
) -> dict[str, dict[str, dict[str, float | None]]]:
    """批量缓存 code → date → flow（调用方应已按题材优先级排好 codes）。"""
    uniq: list[str] = []
    seen: set[str] = set()
    for c in codes:
        cc = _norm_code(c)
        if cc and cc not in seen:
            seen.add(cc)
            uniq.append(cc)
        if len(uniq) >= max_codes:
            break
    cache: dict[str, dict[str, dict[str, float | None]]] = {}
    for code in uniq:
        cache[code] = stock_flow_by_date(code, start, end, vipdoc=vipdoc)
    return cache


def theme_proxy_series(
    dates: list[str],
    *,
    codes_by_date: dict[str, list[str]],
    flow_cache: dict[str, dict[str, dict[str, float | None]]],
) -> tuple[list[float | None], list[float | None], list[str | None]]:
    """返回 (net_hist, force_hist, source_hist)。"""
    nets: list[float | None] = []
    forces: list[float | None] = []
    sources: list[str | None] = []
    for ymd in dates:
        codes = codes_by_date.get(ymd) or []
        flows = []
        for c in codes:
            by_d = flow_cache.get(c) or {}
            flows.append(by_d.get(ymd))
        agg = aggregate_theme_day(flows)
        nets.append(agg.get("net_proxy"))
        forces.append(agg.get("force_proxy"))
        sources.append(SOURCE_TDX_PROXY if agg.get("n_stocks") else None)
    return nets, forces, sources


def _sign_agree(a: float, b: float) -> bool:
    if a == 0 or b == 0:
        return a == 0 and b == 0
    return (a > 0) == (b > 0)


def calibrate_em_vs_tdx(
    em_nets: list[float | None],
    proxy_nets: list[float | None],
    *,
    exact_flags: list[bool] | None = None,
    only_exact: bool = True,
    allow_lag1: bool = True,
) -> dict[str, Any]:
    """东财与 TDX 代理重叠日：符号一致率 + 皮尔逊相关（样本少则跳过相关）。

    only_exact=True（默认）：只比 ``fund_exact_hist`` 为真的日子，
    避免软填跨日值与当日代理假重叠、假背离。

    allow_lag1=True：精确日若当日无 vipdoc K（东财快照常早于本地日线），
    用上一窗日代理对比，并计入 ``n_lag1``（注明非同日）。
    """
    pairs: list[tuple[float, float]] = []
    n_lag1 = 0
    exact_no_proxy = 0
    for i, (a, b) in enumerate(zip(em_nets, proxy_nets, strict=False)):
        if only_exact and exact_flags is not None and not bool(exact_flags[i]):
            continue
        if a is None:
            continue
        pb = b
        used_lag = False
        if pb is None and allow_lag1 and i > 0 and proxy_nets[i - 1] is not None:
            pb = proxy_nets[i - 1]
            used_lag = True
        if pb is None:
            exact_no_proxy += 1
            continue
        pairs.append((float(a), float(pb)))
        if used_lag:
            n_lag1 += 1
    n = len(pairs)
    if n <= 0:
        return {
            "n_overlap": 0,
            "n_lag1": 0,
            "exact_no_proxy": exact_no_proxy,
            "sign_agree_rate": None,
            "pearson": None,
            "only_exact": only_exact,
            "allow_lag1": allow_lag1,
        }
    agree = sum(1 for a, b in pairs if _sign_agree(a, b))
    rate = round(agree / n, 4)
    pearson = None
    if n >= 5:
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        mx = sum(xs) / n
        my = sum(ys) / n
        num = sum((x - mx) * (y - my) for x, y in pairs)
        dx = sum((x - mx) ** 2 for x in xs) ** 0.5
        dy = sum((y - my) ** 2 for y in ys) ** 0.5
        if dx > 1e-12 and dy > 1e-12:
            pearson = round(num / (dx * dy), 4)
    return {
        "n_overlap": n,
        "n_lag1": n_lag1,
        "exact_no_proxy": exact_no_proxy,
        "sign_agree_rate": rate,
        "pearson": pearson,
        "only_exact": only_exact,
        "allow_lag1": allow_lag1,
    }


def fill_theme_fund_hist_with_tdx(
    themes: list[dict[str, Any]],
    *,
    dates: list[str],
    daily_boards: list[dict[str, Any]],
    only_when_missing: bool = True,
    vipdoc: str | None = None,
    max_codes: int = 600,
    carry_codes: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """用 TDX 日线代理填补题材 net/large_force 日序列。

    only_when_missing=True：仅覆盖 net_inflow_hist[i] is None 的格子。
    成分股按 themes 顺序优先入缓存（前排持续度题材优先）。
    """
    dates = [str(d)[:10] for d in (dates or [])]
    if not dates or not themes:
        return themes, {"ok": False, "reason": "empty", "filled_cells": 0}

    from quant.analysis.theme_alias import normalize_theme_label

    labels = [str(t.get("label") or "") for t in themes]
    by_lab = collect_theme_codes_by_date(daily_boards, labels)

    # 前排题材成分优先，避免 max_codes 截断饿死主线
    all_codes: list[str] = []
    for t in themes:
        lab = str(t.get("label") or "")
        canon = normalize_theme_label(lab) or lab
        codes_map = by_lab.get(canon) or by_lab.get(lab) or {}
        for cs in codes_map.values():
            all_codes.extend(cs)
    if not all_codes:
        return themes, {
            "ok": True,
            "filled_cells": 0,
            "proxy_codes": 0,
            "note": "日榜无成分股，跳过 TDX 代理",
            "source": SOURCE_TDX_PROXY,
        }

    start, end = dates[0], dates[-1]
    cache = build_stock_flow_cache(
        all_codes, start, end, vipdoc=vipdoc, max_codes=max_codes
    )
    filled = 0
    theme_filled = 0
    cal_n = 0
    cal_agree = 0
    cal_lag1 = 0
    cal_no_proxy = 0
    cal_pairs: list[tuple[float, float]] = []
    out: list[dict[str, Any]] = []
    for t in themes:
        lab = str(t.get("label") or "")
        canon = normalize_theme_label(lab) or lab
        codes_map = by_lab.get(canon) or by_lab.get(lab) or {}
        if carry_codes:
            codes_map = carry_codes_forward(codes_map, dates)
        row = dict(t)
        net_hist = list(row.get("net_inflow_hist") or [None] * len(dates))
        lf_hist = list(row.get("large_force_hist") or [None] * len(dates))
        exact = list(row.get("fund_exact_hist") or [False] * len(dates))
        present = list(row.get("fund_present_hist") or [False] * len(dates))
        sources = list(row.get("fund_source_hist") or [None] * len(dates))
        while len(net_hist) < len(dates):
            net_hist.append(None)
            lf_hist.append(None)
            exact.append(False)
            present.append(False)
            sources.append(None)

        proxy_nets, _proxy_forces, _proxy_src = theme_proxy_series(
            dates, codes_by_date=codes_map, flow_cache=cache
        )
        # 重叠校准：仅东财精确日 vs 代理（当日无 vipdoc 时允许 lag1）
        cal = calibrate_em_vs_tdx(
            net_hist, proxy_nets, exact_flags=exact, only_exact=True, allow_lag1=True
        )
        if cal.get("n_overlap"):
            cal_n += int(cal["n_overlap"])
            cal_lag1 += int(cal.get("n_lag1") or 0)
            for i, a in enumerate(net_hist):
                if a is None or not exact[i]:
                    continue
                b = proxy_nets[i]
                if b is None and i > 0:
                    b = proxy_nets[i - 1]
                if b is None:
                    continue
                cal_pairs.append((float(a), float(b)))
                if _sign_agree(float(a), float(b)):
                    cal_agree += 1
        cal_no_proxy += int(cal.get("exact_no_proxy") or 0)

        changed = 0
        for i in range(len(dates)):
            if only_when_missing and net_hist[i] is not None:
                if not sources[i]:
                    sources[i] = "em_exact" if exact[i] else "em_soft"
                continue
            if proxy_nets[i] is None:
                continue
            net_hist[i] = proxy_nets[i]
            # 禁止把 |mf|×额 写入 large_force（恒非负 → 假绿「超大+大」）
            present[i] = True
            exact[i] = False
            # 若当日已有东财分单（含新板近邻软填），保留 em_*，只补净流入
            if sources[i] not in ("em_exact", "em_soft"):
                sources[i] = SOURCE_TDX_PROXY
            changed += 1
            filled += 1
        if changed:
            theme_filled += 1

        nets = [float(v) for v in net_hist if v is not None]
        # 超大+大只统计东财格，不把代理净流入混进 sum_large_force
        em_lfs = [
            float(lf_hist[i])
            for i in range(len(dates))
            if lf_hist[i] is not None and sources[i] in ("em_exact", "em_soft")
        ]
        row.update({
            "net_inflow_hist": net_hist,
            "large_force_hist": lf_hist,
            "fund_present_hist": present,
            "fund_exact_hist": exact,
            "fund_source_hist": sources,
            "fund_hit_days": sum(1 for v in present if v),
            "sum_net_inflow": round(sum(nets), 2) if nets else None,
            "mean_net_inflow": round(sum(nets) / len(nets), 2) if nets else None,
            "sum_large_force": round(sum(em_lfs), 2) if em_lfs else None,
            "mean_large_force": (
                round(sum(em_lfs) / len(em_lfs), 2) if em_lfs else None
            ),
            "fund_proxy_days": changed,
            "fund_proxy_calibrate": cal,
        })
        # 若最新仍无东财点值，用代理末日填净流入展示；超大+大不跟代理
        if row.get("net_inflow") is None and nets:
            row["net_inflow"] = net_hist[-1]
            row["fund_hit"] = net_hist[-1] is not None
            row["fund_proxy"] = True
            if sources[-1] == SOURCE_TDX_PROXY:
                row["large_force_inflow"] = None
        out.append(row)

    calib: dict[str, Any] = {
        "n_overlap": cal_n,
        "n_lag1": cal_lag1,
        "exact_no_proxy": cal_no_proxy,
        "sign_agree_rate": None,
        "pearson": None,
        "only_exact": True,
        "allow_lag1": True,
    }
    if cal_n > 0:
        calib["sign_agree_rate"] = round(cal_agree / cal_n, 4)
        if len(cal_pairs) >= 5:
            xs = [p[0] for p in cal_pairs]
            ys = [p[1] for p in cal_pairs]
            n = len(cal_pairs)
            mx = sum(xs) / n
            my = sum(ys) / n
            num = sum((x - mx) * (y - my) for x, y in cal_pairs)
            dx = sum((x - mx) ** 2 for x in xs) ** 0.5
            dy = sum((y - my) ** 2 for y in ys) ** 0.5
            if dx > 1e-12 and dy > 1e-12:
                calib["pearson"] = round(num / (dx * dy), 4)

    note = (
        f"TDX日线代理补洞 {filled} 格 / {theme_filled} 题材"
        f"（成分 {len(cache)} 只；mf×成交额，非L2超大单"
        f"{'；成分缺日结转' if carry_codes else ''}）"
    )
    if calib.get("n_overlap"):
        note += (
            f"；东财↔代理重叠 {calib['n_overlap']} 格"
            f" 同向 {calib.get('sign_agree_rate')}"
        )
        if cal_lag1:
            note += f"（含 lag1={cal_lag1}，vipdoc 晚于东财）"
        if calib.get("pearson") is not None:
            note += f" r={calib['pearson']}"
    elif cal_no_proxy:
        note += f"；精确日无代理可比 {cal_no_proxy}（vipdoc 未落盘）"

    meta = {
        "ok": True,
        "source": SOURCE_TDX_PROXY,
        "filled_cells": filled,
        "theme_filled_n": theme_filled,
        "proxy_codes": len(cache),
        "carry_codes": carry_codes,
        "calibrate": calib,
        "note": note,
    }
    return out, meta
