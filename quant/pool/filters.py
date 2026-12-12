import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Final

from quant.common.runtime_profile import worker_count

FILTER_TYPES: Final[tuple[str, ...]] = (
    "factor", "strategy", "news", "limit", "tradability", "codes",
)


class FilterError(ValueError):
    pass


_FILTER_EXECUTOR: ThreadPoolExecutor | None = None
_FILTER_EXECUTOR_LOCK = threading.Lock()


def _get_filter_executor() -> ThreadPoolExecutor:
    global _FILTER_EXECUTOR
    if _FILTER_EXECUTOR is None:
        with _FILTER_EXECUTOR_LOCK:
            if _FILTER_EXECUTOR is None:
                # Fetching filter inputs is IO-bound, so threads (not processes)
                # are right here. Size it at 2x the CPU budget but cap at 24:
                # a workstation-class box does not benefit from 32+ concurrent
                # provider fetches, and it makes memory + rate limits worse.
                max_workers = min(24, max(8, worker_count() * 2))
                _FILTER_EXECUTOR = ThreadPoolExecutor(
                    max_workers=max_workers,
                    thread_name_prefix="pool_filter",
                )
    return _FILTER_EXECUTOR


def _require_ctx(ctx, key, ftype):
    fn = ctx.get(key) if ctx else None
    if not callable(fn):
        raise FilterError(f"过滤器 {ftype!r} 需要数据能力 {key!r}，当前环境未注入")
    return fn


def _filter_factor(members, spec, ctx):
    import pandas as pd

    from quant.factors.screener import rank_scores
    from quant.factors.zoo_screener import compute_factors

    alpha_ids, fetch, start, end = _factor_filter_inputs(spec, ctx)
    bars_map = _fetch_factor_bars(members, fetch, start, end)
    if not bars_map:
        return []
    panel = _build_factor_panel(bars_map, pd)
    if panel is None:
        return []
    ranked = _rank_factor_ids(alpha_ids, panel, spec, compute_factors, rank_scores)
    return _select_factor_members(members, ranked, spec.get("top_n"))


def _factor_filter_inputs(spec, ctx):
    alpha_ids = spec.get("alpha_ids") or []
    if not alpha_ids:
        raise FilterError("factor 过滤器缺少 alpha_ids")
    fetch = _require_ctx(ctx, "fetch_bars", "factor")
    return alpha_ids, fetch, spec.get("start") or "2023-01-01", spec.get("end")


def _fetch_factor_bars(members, fetch, start, end):
    def _fetch_one(c):
        try:
            bars = fetch(c, start, end)
        except Exception:
            return c, None
        else:
            return c, bars or None

    return {
        c: bars
        for c, bars in _get_filter_executor().map(_fetch_one, members)
        if bars is not None
    }


def _build_factor_panel(bars_map, pd):
    min_len = min(len(b) for b in bars_map.values())
    if min_len < 2:
        return None

    symbols = list(bars_map)
    dates = None
    panel = {}
    for col in ("open", "close", "high", "low", "volume"):
        cols = {}
        for s in symbols:
            seg = bars_map[s][-min_len:]
            cols[s] = [b.get(col) for b in seg]
            if dates is None and col == "open":
                dates = pd.to_datetime([b["date"] for b in seg])
        panel[col] = pd.DataFrame(cols, index=dates)
    return panel


def _rank_factor_ids(alpha_ids, panel, spec, compute_factors, rank_scores):
    factor_values = compute_factors(alpha_ids, panel)
    ranked = rank_scores(factor_values, spec.get("weights"))
    if spec.get("ascending"):
        ranked = list(reversed(ranked))
    return ranked


def _select_factor_members(members, ranked, top_n):
    keep = [sid for sid, _ in (ranked[:int(top_n)] if top_n else ranked)]
    keep_set = set(keep)
    return [m for m in members if m in keep_set]


def _filter_strategy(members, spec, ctx):
    stype = spec.get("strategy") or spec.get("type") or ""
    if not stype:
        raise FilterError("strategy 过滤器缺少 strategy 字段")
    params = spec.get("params") or {}
    recent = int(spec.get("recent", 3))
    mode = spec.get("mode", "buy")
    fetch = _require_ctx(ctx, "fetch_bars", "strategy")
    gen = _require_ctx(ctx, "gen_signals", "strategy")
    start = spec.get("start") or "2023-01-01"
    end = spec.get("end")

    # Sequential I/O → concurrent fetch + signal generation

    def _eval_one(c):
        try:
            bars = fetch(c, start, end)
        except Exception:
            return None
        if not bars or len(bars) < 2:
            return None
        try:
            sig = gen(bars, stype, params)
        except Exception:
            return None
        tail = sig[-recent:] if recent > 0 else sig
        hit = 1 in tail
        if (mode == "buy" and hit) or (mode == "no_buy" and not hit):
            return c
        return None

    results = list(_get_filter_executor().map(_eval_one, members))

    return [c for c in results if c is not None]


def _filter_news(members, spec, ctx):
    mode = spec.get("mode", "hot")
    min_score = float(spec.get("min_score", 0.0) or 0.0)
    if mode == "negative":
        scores = _require_ctx(ctx, "negative_scores", "news")(members) or {}
        return _news_exclude_negative(members, scores, min_score)
    if mode == "negative_keep":
        scores = _require_ctx(ctx, "negative_scores", "news")(members) or {}
        return _news_keep_at_least(members, scores, min_score)
    if mode == "positive":
        scores = _require_ctx(ctx, "positive_scores", "news")(members) or {}
        return _news_keep_at_least(members, scores, min_score)
    fn = _require_ctx(ctx, "hotspot_scores", "news")
    return _news_hot(members, _news_hot_scores(fn, spec), min_score)


def _news_member_score(scores, member):
    key = str(member).lower()
    score = scores.get(key, scores.get(key[2:], 0))
    try:
        return float(score)
    except (TypeError, ValueError):
        return 0.0


def _news_exclude_negative(members, scores, min_score):
    out = []
    for member in members:
        score = _news_member_score(scores, member)
        if score < min_score or score <= 0:
            out.append(member)
    return out


def _news_keep_at_least(members, scores, min_score):
    return [
        member for member in members
        if _news_member_score(scores, member) >= min_score
    ]


def _news_hot_scores(fn, spec):
    try:
        return fn(
            categories=spec.get("categories"),
            top_n=spec.get("source_top_n"),
        ) or {}
    except TypeError:
        return fn() or {}


def _news_hot(members, scores, min_score):
    keep = set()
    for code, score in scores.items():
        try:
            if float(score) >= min_score:
                keep.add(str(code).lower())
        except (TypeError, ValueError):
            continue
    return [member for member in members if member in keep or member[2:] in keep]


def _filter_limit(members, spec, ctx):
    del ctx  # limit 只依赖 spec.n，保留过滤器统一签名。
    n = int(spec.get("n", 20))
    if n <= 0:
        raise FilterError("limit 过滤器的 n 必须为正整数")
    return members[:n]


def _filter_codes(members, spec, ctx):
    """按显式代码白名单求交（日池 / 连板导入子池用）。"""
    del ctx
    from quant.pool.store import normalize_codes

    allow = set(normalize_codes(spec.get("codes") or []))
    if not allow:
        raise FilterError("codes 过滤器需要非空 codes 列表")
    return [m for m in members if m in allow]


def _filter_tradability(members, spec, ctx):
    """Drop ST / limit / illiquid names via quant.selection.tradability.

    Absorbed from lightgbm reference ``filter_candidates`` idea.
    Requires ``ctx['tradability_snapshots']``: Mapping[code, SymbolSnapshot|dict].
    """
    from quant.selection.tradability import (
        SymbolSnapshot,
        TradabilityRules,
        filter_tradable,
    )

    raw = (ctx or {}).get("tradability_snapshots")
    if not isinstance(raw, dict):
        raise FilterError(
            "tradability 过滤器需要 ctx['tradability_snapshots'] "
            "为 {code: SymbolSnapshot|dict}"
        )

    rules = TradabilityRules(
        exclude_st=bool(spec.get("exclude_st", True)),
        exclude_paused=bool(spec.get("exclude_paused", True)),
        exclude_limit_up=bool(spec.get("exclude_limit_up", True)),
        exclude_limit_down=bool(spec.get("exclude_limit_down", True)),
        min_amount=(
            None if spec.get("min_amount") is None
            else float(spec.get("min_amount", 5e7))
        ),
        min_listing_days=(
            None if spec.get("min_listing_days") is None
            else int(spec.get("min_listing_days", 60))
        ),
        limit_tolerance=float(spec.get("limit_tolerance", 0.005)),
    )

    snapshots = {}
    for code, snap in raw.items():
        if isinstance(snap, SymbolSnapshot):
            snapshots[str(code)] = snap
        elif isinstance(snap, dict):
            snapshots[str(code)] = SymbolSnapshot(**{
                k: snap[k] for k in (
                    "name", "close", "prev_close", "amount",
                    "listing_days", "paused", "st",
                ) if k in snap
            })
        else:
            raise FilterError(
                f"tradability_snapshots[{code!r}] 须为 SymbolSnapshot 或 dict"
            )

    return filter_tradable(members, snapshots, rules).kept


def _filter_negative_news(members, spec, ctx):
    # 兼容：独立的 negative_news 类型已并入 news 过滤器的 negative/negative_keep 模式
    mode = spec.get("mode", "exclude")
    if mode == "keep":
        mode = "negative_keep"
    elif mode == "exclude":
        mode = "negative"
    return _filter_news(members, {**spec, "mode": mode,
                                  "min_score": spec.get("min_score", 1.0)}, ctx)


_HANDLERS = {
    "factor": _filter_factor,
    "strategy": _filter_strategy,
    "news": _filter_news,
    "negative_news": _filter_negative_news,
    "limit": _filter_limit,
    "tradability": _filter_tradability,
    "codes": _filter_codes,
}


def validate_filter(spec):
    if not isinstance(spec, dict):
        raise FilterError("过滤器必须是对象")
    ftype = spec.get("type")
    if ftype not in _HANDLERS:
        raise FilterError(f"不支持的过滤器类型: {ftype!r}（可用 {FILTER_TYPES}）")
    return True


def apply_filters(members, filters, ctx):
    out = list(members)
    for spec in filters or []:
        validate_filter(spec)
        if spec.get("enabled", True) is False:
            continue
        out = _HANDLERS[spec["type"]](out, spec, ctx or {})
        if not out:
            break
    return out
