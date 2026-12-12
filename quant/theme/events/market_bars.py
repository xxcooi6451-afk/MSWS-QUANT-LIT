"""事件树行情提供器（P3 全量重写）。

目标：
- 统一 online / local / auto 链路，字段级溯源
- 批量实时补齐次日开/收（当日 K 常缺）
- 可注入 fetcher，单测零网络
- 多窗口价格抽取（次日 / +N 交易日）

Legacy `deploy.theme_radar._make_event_tree_bars_fn` 应委托本模块。
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)

BarsList = list[dict[str, Any]]
KlineFetcher = Callable[[str, str, str], BarsList]  # code, start_iso, end_iso -> bars
QuotePrefetch = Callable[[list[str]], dict[str, dict[str, Any]]]  # codes -> quote map


def ymd(date_s: str) -> str:
    d = str(date_s or "").replace("-", "")[:8]
    if len(d) == 8:
        return f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    return str(date_s or "")[:10]


def code6(raw: Any) -> str:
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else ""


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
    except (TypeError, ValueError):
        return None
    else:
        return x if x > 0 else None


def window_iso(asof_ymd: str, next_ymd: str) -> tuple[str, str]:
    """放宽拉取窗口，避免边界缺 asof。"""
    try:
        start_d = datetime.strptime(ymd(asof_ymd).replace("-", ""), "%Y%m%d").date() - timedelta(days=5)
        end_d = datetime.strptime(ymd(next_ymd).replace("-", ""), "%Y%m%d").date() + timedelta(days=1)
        return start_d.isoformat(), end_d.isoformat()
    except Exception:
        return ymd(asof_ymd), ymd(next_ymd)


def prices_from_bars_with_provenance(
    bars: BarsList | None,
    *,
    asof_ymd: str,
    next_ymd: str,
    source_tag: str = "kline",
) -> dict[str, Any] | None:
    """抽取价格并标注字段来源。"""
    if not bars:
        return None
    by_date: dict[str, dict[str, Any]] = {}
    for b in bars:
        d = ymd(str(b.get("date") or ""))
        if d:
            by_date[d] = b
    a = by_date.get(ymd(asof_ymd))
    n = by_date.get(ymd(next_ymd))
    if not a and not n:
        return None
    out: dict[str, Any] = {"provenance": {}}
    ac = _f((a or {}).get("close"))
    no = _f((n or {}).get("open"))
    nc = _f((n or {}).get("close"))
    if ac is not None:
        out["asof_close"] = ac
        out["provenance"]["asof_close"] = source_tag
    if no is not None:
        out["next_open"] = no
        out["provenance"]["next_open"] = source_tag
    if nc is not None:
        out["next_close"] = nc
        out["provenance"]["next_close"] = source_tag
    return out if (ac is not None or no is not None or nc is not None) else None


def apply_quote_fill(
    px: dict[str, Any] | None,
    quote: dict[str, Any] | None,
    *,
    next_ymd: str,
) -> tuple[dict[str, Any] | None, bool]:
    """用实时报价补 next_open / next_close（报价日须=次日）。"""
    q = quote or {}
    if not q:
        return px, False
    q_date = ymd(str(q.get("trade_date") or q.get("date") or ""))
    if q_date and q_date != ymd(next_ymd):
        return px, False
    out = dict(px or {})
    prov = dict(out.get("provenance") or {})
    filled = False
    open_f = _f(q.get("open"))
    close_f = _f(q.get("price") or q.get("close"))
    if out.get("next_open") is None and open_f is not None:
        out["next_open"] = open_f
        prov["next_open"] = "realtime_quote"
        filled = True
    if out.get("next_close") is None and close_f is not None:
        out["next_close"] = close_f
        prov["next_close"] = "realtime_quote"
        filled = True
    if filled:
        out["provenance"] = prov
    return (out or None), filled


def _merge_price_candidate(
    current: dict[str, Any] | None,
    candidate: dict[str, Any],
    source_tag: str,
) -> dict[str, Any]:
    merged = dict(current or {})
    provenance = dict(merged.get("provenance") or {})
    for key in ("asof_close", "next_open", "next_close"):
        if merged.get(key) is None and candidate.get(key) is not None:
            merged[key] = candidate[key]
            provenance[key] = (
                (candidate.get("provenance") or {}).get(key) or source_tag
            )
    merged["provenance"] = provenance
    return merged


def is_complete(px: dict[str, Any] | None) -> bool:
    if not px:
        return False
    return (
        px.get("asof_close") is not None
        and px.get("next_open") is not None
        and px.get("next_close") is not None
    )


@dataclass
class MarketBarsStats:
    source_mode: str = "auto"
    kline_hits: int = 0
    quote_fills: int = 0
    misses: int = 0
    providers: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_mode": self.source_mode,
            "kline_hits": self.kline_hits,
            "quote_fills": self.quote_fills,
            "misses": self.misses,
            "providers": list(self.providers),
        }


@dataclass
class MarketBarsProvider:
    """可注入的多源行情提供器。"""

    source: str = "auto"
    local_fetcher: KlineFetcher | None = None
    online_fetcher: KlineFetcher | None = None
    quote_prefetch: QuotePrefetch | None = None
    quotes_by_code: dict[str, dict[str, Any]] = field(default_factory=dict)
    stats: MarketBarsStats = field(default_factory=MarketBarsStats)

    def __post_init__(self) -> None:
        src = (self.source or "auto").strip().lower()
        if src not in ("online", "local", "auto"):
            src = "auto"
        self.source = src
        self.stats = MarketBarsStats(source_mode=src)
        self._cache: dict[str, dict[str, Any] | None] = {}

    def prefetch_quotes(self, codes: Sequence[str], *, next_ymd: str | None) -> None:
        if not self.quote_prefetch or not next_ymd:
            return
        try:
            today = date.today().isoformat()
            if ymd(next_ymd) != today:
                return
            uniq: list[str] = []
            seen: set[str] = set()
            for c in codes:
                c6 = code6(c)
                if c6 and c6 not in seen:
                    seen.add(c6)
                    uniq.append(c6)
            if not uniq:
                return
            raw = self.quote_prefetch(uniq) or {}
            for k, v in raw.items():
                c6 = code6(k)
                if c6 and isinstance(v, dict):
                    self.quotes_by_code[c6] = v
            if self.quotes_by_code and "realtime_quote" not in self.stats.providers:
                self.stats.providers.append("realtime_quote")
        except Exception:
            logger.exception("market_bars quote prefetch failed")

    def _fetch_once(
        self, fetcher: KlineFetcher | None, code: str, start: str, end: str, tag: str
    ) -> tuple[BarsList, str]:
        if not fetcher:
            return [], "none"
        bars = list(fetcher(code, start, end) or [])
        return bars, (tag if bars else "none")

    def _kline_attempts(self) -> list[tuple[KlineFetcher | None, str]]:
        if self.source == "local":
            return [(self.local_fetcher, "tdx")]
        if self.source == "online":
            return [(self.online_fetcher, "online_kline"), (self.local_fetcher, "tdx")]
        return [(self.local_fetcher, "tdx"), (self.online_fetcher, "online_kline")]

    def get_prices(self, code: str, asof_ymd: str, next_ymd: str) -> dict[str, Any] | None:
        c6 = code6(code)
        if not c6:
            self.stats.misses += 1
            return None
        cache_key = f"{c6}|{ymd(asof_ymd)}|{ymd(next_ymd)}"
        if cache_key in self._cache:
            px = self._cache[cache_key]
            if not is_complete(px):
                self.stats.misses += 1
            return px

        start, end = window_iso(asof_ymd, next_ymd)
        px = self._prices_from_klines(c6, start, end, asof_ymd, next_ymd)
        if not is_complete(px):
            px2, filled = apply_quote_fill(
                px, self.quotes_by_code.get(c6), next_ymd=next_ymd
            )
            if filled:
                self.stats.quote_fills += 1
                px = px2
                if "realtime_quote" not in self.stats.providers:
                    self.stats.providers.append("realtime_quote")

        if is_complete(px):
            self.stats.kline_hits += 1
        else:
            self.stats.misses += 1
        self._cache[cache_key] = px
        return px

    def _prices_from_klines(
        self, code: str, start: str, end: str, asof_ymd: str, next_ymd: str
    ) -> dict[str, Any] | None:
        px: dict[str, Any] | None = None
        # auto: local → online（本地不完整则继续）
        for fetcher, tag in self._kline_attempts():
            bars, used = self._fetch_once(fetcher, code, start, end, tag)
            if used == "none":
                continue
            if used not in self.stats.providers:
                self.stats.providers.append(used)
            cand = prices_from_bars_with_provenance(
                bars, asof_ymd=asof_ymd, next_ymd=next_ymd, source_tag=used
            )
            if is_complete(cand):
                px = cand
                break
            # 保留已有字段，继续尝试下一源补齐
            if cand:
                px = _merge_price_candidate(px, cand, used)
                if is_complete(px):
                    break
        return px

    def as_bars_fn(self) -> Callable[[str, str, str], dict[str, float] | None]:
        """兼容 Legacy BarsFn：只返回价格浮点字段。"""

        def bars_fn(code: str, asof_ymd: str, nxt_ymd: str) -> dict[str, float] | None:
            px = self.get_prices(code, asof_ymd, nxt_ymd)
            if not px:
                return None
            out: dict[str, float] = {}
            for k in ("asof_close", "next_open", "next_close"):
                if px.get(k) is not None:
                    out[k] = float(px[k])
            return out or None

        bars_fn._event_tree_stats = self.stats.as_dict()  # type: ignore[attr-defined]
        bars_fn._provider = self  # type: ignore[attr-defined]
        return bars_fn


def default_local_fetcher(code: str, start: str, end: str) -> BarsList:
    try:
        from quant.data.providers.tdx_local import read_day_bars

        return list(read_day_bars(code, start, end) or [])
    except Exception:
        logger.exception("market_bars TDX failed for %s", code)
        return []


def default_online_fetcher(code: str, start: str, end: str) -> BarsList:
    try:
        from deploy import core as _core

        return list(_core.tencent_klines(code, start, end, strict=False) or [])
    except Exception:
        logger.exception("market_bars online kline failed for %s", code)
        return []


def default_quote_prefetch(codes: list[str]) -> dict[str, dict[str, Any]]:
    try:
        from deploy import core as _core

        out: dict[str, dict[str, Any]] = {}
        for i in range(0, len(codes), 40):
            batch = codes[i : i + 40]
            raw = _core.tencent_quotes(batch) or {}
            for k, v in raw.items():
                c6 = code6(k)
                if c6 and isinstance(v, dict):
                    out[c6] = v
    except Exception:
        logger.exception("market_bars quote prefetch failed")
        return {}
    else:
        return out


def build_market_bars_provider(
    *,
    source: str = "auto",
    codes: Sequence[str] | None = None,
    next_ymd: str | None = None,
    local_fetcher: KlineFetcher | None = None,
    online_fetcher: KlineFetcher | None = None,
    quote_prefetch: QuotePrefetch | None = None,
    use_defaults: bool = True,
) -> MarketBarsProvider:
    """工厂：默认挂 TDX + 腾讯；测试可全注入。"""
    provider = MarketBarsProvider(
        source=source,
        local_fetcher=local_fetcher
        or (default_local_fetcher if use_defaults else None),
        online_fetcher=online_fetcher
        or (default_online_fetcher if use_defaults else None),
        quote_prefetch=quote_prefetch
        or (default_quote_prefetch if use_defaults else None),
    )
    if codes:
        provider.prefetch_quotes(codes, next_ymd=next_ymd)
    return provider
