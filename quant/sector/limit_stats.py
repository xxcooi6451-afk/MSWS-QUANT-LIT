"""涨停 / 跌停家数统计（纯函数，零 I/O）。

把"当日涨停家数、连板高度、跌停家数"从日线宽表里算出来，供最热概念评分、
板块资金流分析与市场温度判断复用。所有函数只吃内存里的宽表
（index=日期、columns=symbol），不触碰数据源。

涨跌停宽度按板块从 :func:`quant.policies.limit_pct_for_symbol` 推导，
宽度判定口径与回测撮合、选股可交易性过滤保持一致。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant.policies import limit_pct_for_symbol


def limit_pcts_for_symbols(
    symbols: Iterable[str],
    *,
    st_symbols: Iterable[str] | None = None,
) -> dict[str, float]:
    """按标的代码推导各自涨跌停宽度；ST 名单优先于板块规则。"""
    st = {str(s) for s in (st_symbols or ())}
    return {s: limit_pct_for_symbol(s, is_st=s in st) for s in symbols}


def is_limit_up_by_pct(
    pct: float | None,
    code: str,
    *,
    is_st: bool = False,
    tolerance_pp: float = 0.5,
) -> bool:
    """按**当日涨跌幅**判定涨停封板（百分点口径，板块自适应宽度）。

    用于只有涨跌幅、没有前收盘价的数据源（如 concept_top 概念个股快照）。
    ``tolerance_pp`` 单位为百分点：主板 10% 宽度的阈值即 9.5%。
    """
    if pct is None:
        return False
    limit = limit_pct_for_symbol(code, is_st=is_st) * 100.0
    return float(pct) >= limit - tolerance_pp


def is_limit_down_by_pct(
    pct: float | None,
    code: str,
    *,
    is_st: bool = False,
    tolerance_pp: float = 0.5,
) -> bool:
    """按当日涨跌幅判定跌停封板（与 :func:`is_limit_up_by_pct` 对称）。"""
    if pct is None:
        return False
    limit = limit_pct_for_symbol(code, is_st=is_st) * 100.0
    return float(pct) <= -(limit - tolerance_pp)


def concept_limit_stats_from_items(
    concept_items: Iterable[Mapping[str, Any]],
    *,
    st_symbols: Iterable[str] | None = None,
    tolerance_pp: float = 0.5,
) -> dict[str, dict[str, int]]:
    """把 concept_top 的 ``items`` 聚合成概念级涨停/跌停家数。

    注意：concept_top 只含**概念内 TOP20 个股**快照，因此家数是**下界**，
    不是该概念全成分股的完整涨停家数。
    """
    st = {str(s) for s in (st_symbols or ())}
    out: dict[str, dict[str, int]] = {}
    for item in concept_items:
        if not isinstance(item, Mapping):
            continue
        code = str(item.get("code", ""))
        stocks = item.get("stocks") or []
        up = down = 0
        for stock in stocks:
            if not isinstance(stock, Mapping):
                continue
            sid = str(stock.get("code", ""))
            pct = stock.get("pct")
            if not sid or pct is None:
                continue
            is_st = sid in st
            if is_limit_up_by_pct(pct, sid, is_st=is_st, tolerance_pp=tolerance_pp):
                up += 1
            elif is_limit_down_by_pct(pct, sid, is_st=is_st,
                                      tolerance_pp=tolerance_pp):
                down += 1
        out[code] = {
            "limit_up_count": up,
            "limit_down_count": down,
            "member_count": len(stocks),
        }
    return out


def at_limit_masks(
    close: pd.DataFrame,
    prev_close: pd.DataFrame | None = None,
    *,
    limit_pcts: Mapping[str, float] | None = None,
    st_symbols: Iterable[str] | None = None,
    tolerance: float = 0.005,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回 ``(涨停掩码, 跌停掩码)`` 两张布尔宽表。

    ``prev_close`` 缺省时用 ``close.shift(1)``。``limit_pcts`` 缺省按列名推导
    板块宽度。某标的在某个交易日无前收盘价时，两张掩码均为 ``False``（不下结论）。
    """
    if close is None or close.empty:
        empty = pd.DataFrame(dtype=bool)
        return empty, empty
    prev = prev_close if prev_close is not None else close.shift(1)
    prev = prev.reindex(index=close.index, columns=close.columns)

    pcts = (
        dict(limit_pcts)
        if limit_pcts is not None
        else limit_pcts_for_symbols(close.columns, st_symbols=st_symbols)
    )

    up = pd.DataFrame(False, index=close.index, columns=close.columns)
    down = pd.DataFrame(False, index=close.index, columns=close.columns)
    for col in close.columns:
        pct = float(pcts.get(col, limit_pct_for_symbol(col)))
        c = close[col].astype(float)
        p = prev[col].astype(float)
        band = tolerance * p
        valid = p.notna() & (p > 0) & c.notna()
        up[col] = valid & ((c - p * (1 + pct)).abs() <= band)
        down[col] = valid & ((c - p * (1 - pct)).abs() <= band)
    return up, down


def daily_limit_counts(
    close: pd.DataFrame,
    prev_close: pd.DataFrame | None = None,
    *,
    limit_pcts: Mapping[str, float] | None = None,
    st_symbols: Iterable[str] | None = None,
    tolerance: float = 0.005,
) -> pd.DataFrame:
    """逐日涨停 / 跌停家数。

    返回 ``DataFrame(index=日期, columns=['limit_up', 'limit_down'])``。
    """
    up, down = at_limit_masks(
        close, prev_close, limit_pcts=limit_pcts,
        st_symbols=st_symbols, tolerance=tolerance,
    )
    return pd.DataFrame(
        {"limit_up": up.sum(axis=1).astype(int),
         "limit_down": down.sum(axis=1).astype(int)},
    )


def limit_up_streaks(limit_up_mask: pd.DataFrame) -> pd.Series:
    """每个标的截至最后一行的连续涨停天数（连板高度）。

    只看序列末尾的连续段：最后一根不是涨停即为 0。
    """
    if limit_up_mask is None or limit_up_mask.empty:
        return pd.Series(dtype=int)
    flags = limit_up_mask.fillna(False).to_numpy(dtype=bool)
    rows, cols = flags.shape
    out = np.zeros(cols, dtype=int)
    for j in range(cols):
        i = rows - 1
        while i >= 0 and flags[i, j]:
            out[j] += 1
            i -= 1
    return pd.Series(out, index=limit_up_mask.columns, dtype=int)


@dataclass(frozen=True)
class LimitSnapshot:
    """最近一个交易日的涨停 / 跌停快照。"""

    trading_date: str
    limit_up_symbols: list[str]
    limit_down_symbols: list[str]
    streaks: dict[str, int]

    @property
    def limit_up_count(self) -> int:
        return len(self.limit_up_symbols)

    @property
    def limit_down_count(self) -> int:
        return len(self.limit_down_symbols)

    @property
    def max_streak(self) -> int:
        return max(self.streaks.values()) if self.streaks else 0


def latest_limit_snapshot(
    close: pd.DataFrame,
    prev_close: pd.DataFrame | None = None,
    *,
    limit_pcts: Mapping[str, float] | None = None,
    st_symbols: Iterable[str] | None = None,
    tolerance: float = 0.005,
) -> LimitSnapshot:
    """取最近一日的涨停 / 跌停名单与连板高度。"""
    up, down = at_limit_masks(
        close, prev_close, limit_pcts=limit_pcts,
        st_symbols=st_symbols, tolerance=tolerance,
    )
    if up.empty:
        return LimitSnapshot(trading_date="", limit_up_symbols=[],
                             limit_down_symbols=[], streaks={})
    last = up.index[-1]
    streaks = limit_up_streaks(up)
    up_symbols = [str(c) for c in up.columns if bool(up.loc[last, c])]
    down_symbols = [str(c) for c in down.columns if bool(down.loc[last, c])]
    return LimitSnapshot(
        trading_date=str(getattr(last, "date", lambda: last)()),
        limit_up_symbols=up_symbols,
        limit_down_symbols=down_symbols,
        streaks={str(k): int(v) for k, v in streaks.items()},
    )


def concept_limit_stats(
    concept_members: Mapping[str, Iterable[str]],
    up_mask: pd.DataFrame,
    down_mask: pd.DataFrame,
) -> dict[str, dict[str, int]]:
    """把个股涨停掩码按概念成分聚合成概念级统计。

    返回 ``{concept_code: {"limit_up_count", "limit_down_count", "max_streak"}}``，
    其中家数取最后一个交易日、``max_streak`` 取成分股连板高度的最大值。
    成分股不在掩码列里时跳过（不凭空补 0 到家数以外的语义）。
    """
    if up_mask is None or up_mask.empty:
        return {}
    last = up_mask.index[-1]
    streaks = limit_up_streaks(up_mask)
    out: dict[str, dict[str, int]] = {}
    for concept, members in concept_members.items():
        cols = [m for m in members if m in up_mask.columns]
        up_count = sum(1 for m in cols if bool(up_mask.loc[last, m]))
        down_count = sum(
            1 for m in cols
            if m in down_mask.columns and bool(down_mask.loc[last, m])
        )
        max_streak = max((int(streaks.get(m, 0)) for m in cols), default=0)
        out[str(concept)] = {
            "limit_up_count": up_count,
            "limit_down_count": down_count,
            "max_streak": max_streak,
        }
    return out


__all__ = [
    "LimitSnapshot",
    "at_limit_masks",
    "concept_limit_stats",
    "concept_limit_stats_from_items",
    "daily_limit_counts",
    "is_limit_down_by_pct",
    "is_limit_up_by_pct",
    "latest_limit_snapshot",
    "limit_pcts_for_symbols",
    "limit_up_streaks",
]
