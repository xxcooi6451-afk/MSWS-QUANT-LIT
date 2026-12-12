"""题材/个股收益路径与相似度（本地可复现，零 LLM）。

默认：对数收益 → 可选市场中性 → z-score → Pearson/余弦相似。
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

BarsFn = Callable[[str, str, str], list[dict[str, Any]]]
# bars_fn(code, start, end) -> [{date, open, high, low, close, ...}]


def _ymd(d: str) -> str:
    s = str(d or "").replace("-", "")[:8]
    if len(s) == 8:
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return str(d)[:10]


def log_returns(closes: Sequence[float]) -> list[float]:
    """连续收盘价 → 对数收益（长度 n-1）。"""
    out: list[float] = []
    prev = None
    for c in closes:
        try:
            v = float(c)
        except (TypeError, ValueError):
            prev = None
            continue
        if v <= 0 or prev is None or prev <= 0:
            prev = v
            continue
        out.append(math.log(v / prev))
        prev = v
    return out


def is_limit_up_bar(bar: dict[str, Any], *, pct: float = 0.095) -> bool:
    """粗判涨停：收盘相对昨收涨幅≥pct（无昨收则用 open 近似）。"""
    try:
        close = float(bar.get("close") or 0)
        prev = bar.get("prev_close")
        if prev in (None, ""):
            o = float(bar.get("open") or 0)
            if o <= 0 or close <= 0:
                return False
            return (close / o - 1.0) >= pct
        prev_f = float(prev)
        if prev_f <= 0 or close <= 0:
            return False
        return (close / prev_f - 1.0) >= pct
    except (TypeError, ValueError):
        return False


def align_bar_paths(
    paths: dict[str, list[dict[str, Any]]],
) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
    """多路径按日期交集对齐（保留共同交易日）。"""
    if not paths:
        return [], {}
    sets = [
        {str(b.get("date") or "")[:10] for b in bars if b.get("date")}
        for bars in paths.values()
    ]
    common = set.intersection(*sets) if sets else set()
    common.discard("")
    dates = sorted(common)
    aligned: dict[str, list[dict[str, Any]]] = {}
    for key, bars in paths.items():
        by_d = {str(b.get("date") or "")[:10]: b for b in bars}
        aligned[key] = [by_d[d] for d in dates if d in by_d]
    return dates, aligned


def zscore(xs: Sequence[float]) -> list[float]:
    vals = [float(x) for x in xs]
    n = len(vals)
    if n == 0:
        return []
    mu = sum(vals) / n
    var = sum((x - mu) ** 2 for x in vals) / n
    if var <= 1e-18:
        return [0.0] * n
    sd = math.sqrt(var)
    return [(x - mu) / sd for x in vals]


def path_similarity(
    a: Sequence[float],
    b: Sequence[float],
    *,
    method: str = "pearson",
) -> float | None:
    """两等长收益序列相似度；不足或方差为 0 → None。"""
    if len(a) != len(b) or len(a) < 2:
        return None
    method = (method or "pearson").lower()
    if method == "cosine":
        za, zb = zscore(a), zscore(b)  # 中心化后余弦≈相关；亦可用原始
        # 用原始向量余弦
        dot = sum(float(x) * float(y) for x, y in zip(a, b, strict=True))
        na = math.sqrt(sum(float(x) ** 2 for x in a))
        nb = math.sqrt(sum(float(y) ** 2 for y in b))
        if na < 1e-18 or nb < 1e-18:
            return None
        return max(-1.0, min(1.0, dot / (na * nb)))
    # pearson
    za, zb = zscore(a), zscore(b)
    if not za or all(abs(x) < 1e-18 for x in za) or all(abs(x) < 1e-18 for x in zb):
        return None
    corr = sum(x * y for x, y in zip(za, zb, strict=True)) / len(za)
    return max(-1.0, min(1.0, corr))


def bars_to_return_path(
    bars: list[dict[str, Any]],
    *,
    market_bars: list[dict[str, Any]] | None = None,
    exclude_limit_days: bool = False,
    limit_pct: float = 0.095,
) -> dict[str, Any]:
    """bars → 对齐后的收益路径。

    Returns
    -------
    {dates, returns, n, skipped_limit_days}
    """
    if not bars or len(bars) < 2:
        return {"dates": [], "returns": [], "n": 0, "skipped_limit_days": 0}

    use = list(bars)
    skipped = 0
    if exclude_limit_days:
        filtered = []
        for b in use:
            if is_limit_up_bar(b, pct=limit_pct):
                skipped += 1
                continue
            filtered.append(b)
        use = filtered
    if len(use) < 2:
        return {"dates": [], "returns": [], "n": 0, "skipped_limit_days": skipped}

    if market_bars:
        dates, aligned = align_bar_paths({"s": use, "m": market_bars})
        use = aligned.get("s") or []
        m_use = aligned.get("m") or []
        if len(use) < 2:
            return {"dates": [], "returns": [], "n": 0, "skipped_limit_days": skipped}
        s_ret = log_returns([float(b["close"]) for b in use])
        m_ret = log_returns([float(b["close"]) for b in m_use])
        # log_returns 长度 = len-1；日期用后一根
        ret_dates = [str(b.get("date") or "")[:10] for b in use[1:]]
        n = min(len(s_ret), len(m_ret), len(ret_dates))
        returns = [s_ret[i] - m_ret[i] for i in range(n)]
        return {
            "dates": ret_dates[:n],
            "returns": returns,
            "n": n,
            "skipped_limit_days": skipped,
        }

    closes = [float(b["close"]) for b in use]
    rets = log_returns(closes)
    ret_dates = [str(b.get("date") or "")[:10] for b in use[1 : 1 + len(rets)]]
    return {
        "dates": ret_dates,
        "returns": rets,
        "n": len(rets),
        "skipped_limit_days": skipped,
    }


def equal_weight_theme_path(
    member_paths: dict[str, list[float]],
    *,
    dates: list[str] | None = None,
) -> dict[str, Any]:
    """多成分已对齐的收益序列 → 等权题材路径。

    member_paths: code → returns（须等长）。
    """
    if not member_paths:
        return {"dates": dates or [], "returns": [], "n": 0, "n_members": 0}
    series = list(member_paths.values())
    n = min(len(s) for s in series)
    if n <= 0:
        return {"dates": [], "returns": [], "n": 0, "n_members": 0}
    out = []
    for i in range(n):
        vals = [float(s[i]) for s in series]
        out.append(sum(vals) / len(vals))
    d = list(dates or [])[:n]
    if len(d) < n:
        d = d + [""] * (n - len(d))
    return {"dates": d, "returns": out, "n": n, "n_members": len(series)}


def build_theme_path_from_bars(
    member_bars: dict[str, list[dict[str, Any]]],
    *,
    market_bars: list[dict[str, Any]] | None = None,
    exclude_limit_days: bool = False,
) -> dict[str, Any]:
    """成分 bars → 日期对齐 → 各自收益 → 等权题材路径。"""
    if not member_bars:
        return {"dates": [], "returns": [], "n": 0, "n_members": 0, "used_codes": []}
    paths = dict(member_bars)
    if market_bars is not None:
        paths = {**paths, "__m__": market_bars}
    dates, aligned = align_bar_paths(paths)
    m_aligned = aligned.pop("__m__", None) if market_bars is not None else None
    member_rets: dict[str, list[float]] = {}
    for code, bars in aligned.items():
        pr = bars_to_return_path(
            bars,
            market_bars=m_aligned,
            exclude_limit_days=exclude_limit_days,
        )
        if pr["n"] > 0:
            member_rets[code] = pr["returns"]
    if not member_rets:
        return {"dates": [], "returns": [], "n": 0, "n_members": 0, "used_codes": []}
    # 再按收益长度对齐
    n = min(len(v) for v in member_rets.values())
    trimmed = {k: v[:n] for k, v in member_rets.items()}
    # 收益日期：用任意成分 bars 的后 n 日
    sample_code = next(iter(aligned))
    sample_bars = aligned[sample_code]
    ret_dates = [str(b.get("date") or "")[:10] for b in sample_bars[1 : 1 + n]]
    theme = equal_weight_theme_path(trimmed, dates=ret_dates)
    theme["used_codes"] = sorted(trimmed.keys())
    return theme


def default_bars_fn(vipdoc: str | None = None) -> BarsFn:
    from quant.data.providers.tdx_local import read_day_bars

    def _fn(code: str, start: str, end: str) -> list[dict[str, Any]]:
        try:
            return read_day_bars(code, start, end, vipdoc=vipdoc)
        except Exception:
            return []

    return _fn


def window_start_hint(end: str, window: int) -> str:
    """粗略日历回退（交易日不足时由 bars 截断）；window 交易日约 ×1.6 自然日。"""
    from datetime import datetime, timedelta

    end_d = datetime.strptime(_ymd(end), "%Y-%m-%d")
    start = end_d - timedelta(days=max(window * 2, window + 5))
    return start.strftime("%Y-%m-%d")


def stock_return_path(
    code: str,
    end: str,
    window: int,
    *,
    bars_fn: BarsFn | None = None,
    market_code: str | None = None,
    exclude_limit_days: bool = False,
) -> dict[str, Any]:
    """个股近 window 根收益路径（end 当日可见）。"""
    bars_fn = bars_fn or default_bars_fn()
    end_s = _ymd(end)
    start_s = window_start_hint(end_s, window)
    bars = bars_fn(code, start_s, end_s)
    # 只取 end 及之前，并截到 window+1 根 close
    bars = [b for b in bars if str(b.get("date") or "")[:10] <= end_s]
    if len(bars) > window + 1:
        bars = bars[-(window + 1) :]
    market_bars = None
    if market_code:
        mb = bars_fn(market_code, start_s, end_s)
        mb = [b for b in mb if str(b.get("date") or "")[:10] <= end_s]
        if len(mb) > window + 1:
            mb = mb[-(window + 1) :]
        market_bars = mb
    path = bars_to_return_path(
        bars, market_bars=market_bars, exclude_limit_days=exclude_limit_days
    )
    path["code"] = code
    path["end"] = end_s
    return path


def theme_return_path(
    member_codes: Iterable[str],
    end: str,
    window: int,
    *,
    bars_fn: BarsFn | None = None,
    market_code: str | None = None,
    exclude_limit_days: bool = False,
    max_members: int = 80,
) -> dict[str, Any]:
    """题材成分等权路径。"""
    bars_fn = bars_fn or default_bars_fn()
    end_s = _ymd(end)
    start_s = window_start_hint(end_s, window)
    codes = []
    for c in member_codes:
        digits = "".join(ch for ch in str(c) if ch.isdigit())[-6:]
        if len(digits) == 6:
            codes.append(digits)
        if len(codes) >= max_members:
            break
    member_bars: dict[str, list[dict[str, Any]]] = {}
    for code in codes:
        bars = bars_fn(code, start_s, end_s)
        bars = [b for b in bars if str(b.get("date") or "")[:10] <= end_s]
        if len(bars) > window + 1:
            bars = bars[-(window + 1) :]
        if len(bars) >= 2:
            member_bars[code] = bars
    market_bars = None
    if market_code:
        mb = bars_fn(market_code, start_s, end_s)
        mb = [b for b in mb if str(b.get("date") or "")[:10] <= end_s]
        if len(mb) > window + 1:
            mb = mb[-(window + 1) :]
        market_bars = mb
    theme = build_theme_path_from_bars(
        member_bars,
        market_bars=market_bars,
        exclude_limit_days=exclude_limit_days,
    )
    theme["end"] = end_s
    return theme
