"""缠论结构几何层（S0，干净室实现）。

研究投影：包含处理 → 分型 → 笔 → 中枢 → 相对位置/失效位。
≠买卖建议；intent_flag=NOT_REAL_INTENT。

算法口径对齐缠论常见工程约定（笔≥5 根无包含 K），
不以任何 GPL Pine 源码为依赖；仅作结构证据供主力行为加权。
"""
from __future__ import annotations

from typing import Any

VERSION = "chan_structure_v1"
RULE_VERSION = "s0_bi_zs_v1"
INTENT_FLAG = "NOT_REAL_INTENT"

# 笔两端分型之间至少跨越的「合并后」K 线数（含两端），禅师常见口径 = 5
DEFAULT_MIN_BI_BARS = 5
# 中枢最少构成笔数
DEFAULT_MIN_ZS_BIS = 3


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
    except (TypeError, ValueError):
        return None
    else:
        return x if x == x else None


def _bar_hl(bar: dict[str, Any]) -> tuple[float, float] | None:
    high = _f(bar.get("high"))
    low = _f(bar.get("low"))
    if high is None or low is None:
        return None
    if high < low:
        high, low = low, high
    return high, low


def merge_containment(bars: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """K 线包含处理：输出合并后序列（保留 orig_index 区间）。"""
    merged: list[dict[str, Any]] = []
    direction = 0  # +1 向上合并，-1 向下合并

    for i, bar in enumerate(bars):
        hl = _bar_hl(bar)
        if hl is None:
            continue
        high, low = hl
        dt = str(bar.get("datetime") or bar.get("date") or "")
        close = _f(bar.get("close"))
        item = {
            "high": high,
            "low": low,
            "close": close if close is not None else (high + low) / 2.0,
            "dt": dt,
            "i0": i,
            "i1": i,
            "n": 1,
        }
        if not merged:
            merged.append(item)
            continue

        prev = merged[-1]
        # 包含：一方高低完全包住另一方
        contains = (item["high"] <= prev["high"] and item["low"] >= prev["low"]) or (
            prev["high"] <= item["high"] and prev["low"] >= item["low"]
        )
        if not contains:
            # 更新方向供下次包含合并
            if item["high"] > prev["high"] and item["low"] > prev["low"]:
                direction = 1
            elif item["high"] < prev["high"] and item["low"] < prev["low"]:
                direction = -1
            merged.append(item)
            continue

        # 无历史方向时用收盘相对位置兜底
        if direction == 0:
            direction = 1 if item["close"] >= prev["close"] else -1

        if direction > 0:
            prev["high"] = max(prev["high"], item["high"])
            prev["low"] = max(prev["low"], item["low"])
        else:
            prev["high"] = min(prev["high"], item["high"])
            prev["low"] = min(prev["low"], item["low"])
        prev["close"] = item["close"]
        prev["dt"] = item["dt"]
        prev["i1"] = i
        prev["n"] = int(prev["n"]) + 1

    return merged


def find_fractals(merged: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """在合并 K 上找顶/底分型（中间根极值）。"""
    out: list[dict[str, Any]] = []
    n = len(merged)
    for i in range(1, n - 1):
        a, b, c = merged[i - 1], merged[i], merged[i + 1]
        if b["high"] > a["high"] and b["high"] > c["high"]:
            out.append({
                "kind": "top",
                "m_idx": i,
                "price": b["high"],
                "dt": b["dt"],
                "orig_i": b["i1"],
            })
        elif b["low"] < a["low"] and b["low"] < c["low"]:
            out.append({
                "kind": "bottom",
                "m_idx": i,
                "price": b["low"],
                "dt": b["dt"],
                "orig_i": b["i1"],
            })
    return out


def build_bis(
    fractals: list[dict[str, Any]],
    *,
    min_bars: int = DEFAULT_MIN_BI_BARS,
) -> list[dict[str, Any]]:
    """由分型构建交替笔；间距按合并 K 索引差（含两端）≥ min_bars。"""
    if len(fractals) < 2:
        return []

    bis: list[dict[str, Any]] = []
    # 取第一根分型为起点
    start = fractals[0]
    for fx in fractals[1:]:
        if fx["kind"] == start["kind"]:
            # 同向：取更极端者作端点
            if ((start["kind"] == "top" and fx["price"] >= start["price"])
                    or (start["kind"] == "bottom" and fx["price"] <= start["price"])):
                start = fx
            continue

        span = abs(int(fx["m_idx"]) - int(start["m_idx"])) + 1
        if span < min_bars:
            continue

        # 反向分型：成笔
        if start["kind"] == "bottom" and fx["kind"] == "top":
            direction = "up"
            high, low = float(fx["price"]), float(start["price"])
        else:
            direction = "down"
            high, low = float(start["price"]), float(fx["price"])
        if high < low:
            continue
        pct = (high / low - 1.0) * 100.0 if low > 0 else 0.0
        bis.append({
            "dir": direction,
            "start_kind": start["kind"],
            "end_kind": fx["kind"],
            "start_price": float(start["price"]),
            "end_price": float(fx["price"]),
            "high": high,
            "low": low,
            "pct": round(pct, 2),
            "m_span": span,
            "start_m": int(start["m_idx"]),
            "end_m": int(fx["m_idx"]),
            "start_dt": start["dt"],
            "end_dt": fx["dt"],
        })
        start = fx

    return bis


def build_zhongshu(
    bis: list[dict[str, Any]],
    *,
    min_bis: int = DEFAULT_MIN_ZS_BIS,
) -> list[dict[str, Any]]:
    """三笔重叠形成中枢；后续笔与区间重叠则延伸。"""
    if len(bis) < min_bis:
        return []

    zss: list[dict[str, Any]] = []
    i = 0
    while i <= len(bis) - min_bis:
        window = bis[i : i + min_bis]
        zg = min(b["high"] for b in window)
        zd = max(b["low"] for b in window)
        if zg <= zd:
            i += 1
            continue

        end = i + min_bis - 1
        # 延伸：后续笔与 [zd,zg] 有重叠
        j = end + 1
        while j < len(bis):
            b = bis[j]
            if b["high"] < zd or b["low"] > zg:
                break
            # 延伸时不收窄 zg/zd（经典延伸口径）；记录实际 GG/DD
            end = j
            j += 1

        seg = bis[i : end + 1]
        gg = max(b["high"] for b in seg)
        dd = min(b["low"] for b in seg)
        zss.append({
            "zg": round(zg, 4),
            "zd": round(zd, 4),
            "gg": round(gg, 4),
            "dd": round(dd, 4),
            "bi_n": len(seg),
            "start_bi": i,
            "end_bi": end,
            "start_dt": seg[0].get("start_dt"),
            "end_dt": seg[-1].get("end_dt"),
        })
        i = end + 1

    return zss


def _pos_vs_zs(price: float, zs: dict[str, Any]) -> str:
    zg = float(zs["zg"])
    zd = float(zs["zd"])
    if price > zg:
        return "above"
    if price < zd:
        return "below"
    return "inside"


def analyze_structure(
    bars: list[dict[str, Any]],
    *,
    tf: str = "1d",
    min_bi_bars: int = DEFAULT_MIN_BI_BARS,
    min_zs_bis: int = DEFAULT_MIN_ZS_BIS,
) -> dict[str, Any]:
    """对单周期 OHLCV 做结构几何分析，输出研究层契约。"""
    raw = [b for b in (bars or []) if isinstance(b, dict) and _bar_hl(b)]
    if len(raw) < 8:
        return {
            "ok": False,
            "status": "insufficient" if raw else "empty",
            "version": VERSION,
            "rule_version": RULE_VERSION,
            "intent_flag": INTENT_FLAG,
            "tf": tf,
            "note": "K 线不足，无法构建笔/中枢",
            "counts": {"bars": len(raw), "merged": 0, "fx": 0, "bi": 0, "zs": 0},
        }

    merged = merge_containment(raw)
    fxs = find_fractals(merged)
    bis = build_bis(fxs, min_bars=min_bi_bars)
    zss = build_zhongshu(bis, min_bis=min_zs_bis)

    last_close = _f(raw[-1].get("close"))
    if last_close is None:
        hl = _bar_hl(raw[-1])
        last_close = (hl[0] + hl[1]) / 2.0 if hl else None

    last_bi = bis[-1] if bis else None
    active_zs = zss[-1] if zss else None
    pos = "unknown"
    invalidation = None
    stance = "unknown"
    if active_zs and last_close is not None:
        pos = _pos_vs_zs(last_close, active_zs)
        if pos == "above":
            invalidation = float(active_zs["zd"])
            stance = "leave_up"
        elif pos == "below":
            invalidation = float(active_zs["zg"])
            stance = "leave_down"
        else:
            invalidation = float(active_zs["zd"])
            stance = "consolidate"
    elif last_bi:
        stance = "bi_" + str(last_bi.get("dir") or "unknown")
        invalidation = float(last_bi["low"] if last_bi.get("dir") == "up" else last_bi["high"])

    summary_bits: list[str] = []
    if last_bi:
        summary_bits.append(
            f"末笔{'上' if last_bi.get('dir') == 'up' else '下'}"
            f"{last_bi.get('pct')}%/{last_bi.get('m_span')}K"
        )
    if active_zs:
        summary_bits.append(
            f"中枢[{active_zs['zd']},{active_zs['zg']}]·{active_zs['bi_n']}笔·{pos}"
        )
    if invalidation is not None:
        summary_bits.append(f"失效参考{invalidation:g}")

    checks = {
        "bi_alternating": all(
            bis[i]["dir"] != bis[i + 1]["dir"] for i in range(len(bis) - 1)
        ) if len(bis) >= 2 else True,
        "zs_zg_gt_zd": all(z["zg"] > z["zd"] for z in zss),
    }

    return {
        "ok": True,
        "status": "ok" if bis else "partial",
        "version": VERSION,
        "rule_version": RULE_VERSION,
        "intent_flag": INTENT_FLAG,
        "tf": tf,
        "asof": str(raw[-1].get("datetime") or raw[-1].get("date") or ""),
        "last_close": last_close,
        "last_bi": last_bi,
        "active_zs": active_zs,
        "pos": pos,
        "stance": stance,
        "invalidation": invalidation,
        "counts": {
            "bars": len(raw),
            "merged": len(merged),
            "fx": len(fxs),
            "bi": len(bis),
            "zs": len(zss),
        },
        "checks": checks,
        "summary": " · ".join(summary_bits) if summary_bits else "结构未成形",
        "note": "结构几何研究投影≠买卖点指令；S0 不含背驰/三类买卖点",
        "disclaimer": "缠论结构层仅供研究复核，intent_flag=NOT_REAL_INTENT",
        # 压缩历史：只回传末几条供调试，避免撑爆 API
        "recent_bis": bis[-6:],
        "recent_zs": zss[-3:],
    }


__all__ = [
    "DEFAULT_MIN_BI_BARS",
    "DEFAULT_MIN_ZS_BIS",
    "INTENT_FLAG",
    "RULE_VERSION",
    "VERSION",
    "analyze_structure",
    "build_bis",
    "build_zhongshu",
    "find_fractals",
    "merge_containment",
]
