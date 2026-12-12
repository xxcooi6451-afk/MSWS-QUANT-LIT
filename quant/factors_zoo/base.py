"""Alpha Zoo base operators.

Operators all act on **wide** ``pd.DataFrame`` where ``index = trading_date``
(DatetimeIndex) and ``columns = instrument_code`` (str). The factor compute
contract returns a DataFrame of the same shape — raw scores, NaN preserved
in warmup / missing data; +/- inf is forbidden (registry rejects it).

NaN policy: every operator propagates NaN; no silent ``fillna(0)``. A constant
window for ``ts_corr`` / ``ts_cov`` returns NaN, not zero.

Lookahead ban: ``delta(df, d)`` requires ``d >= 1``; the negative-shift
``Ref(df, -n)`` form is intentionally absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from quant.exceptions import ConfigurationError


class Market(StrEnum):
    """Market identifier used by ``vwap`` for market-specific formulas."""

    EQUITY_US = "equity_us"
    EQUITY_CN = "equity_cn"
    EQUITY_HK = "equity_hk"
    CRYPTO = "crypto"
    FUTURES = "futures"


@dataclass(frozen=True, slots=True)
class Alpha:
    """Lightweight handle for a registered alpha (registry-owned)."""

    id: str
    zoo: str
    module_path: str
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AlphaCompute(Protocol):
    """Structural protocol every alpha ``.py`` module satisfies."""

    def __call__(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame: ...


def _as_float(df: pd.DataFrame) -> pd.DataFrame:
    if df.dtypes.eq(np.float64).all():
        return df
    return df.astype(np.float64)


def rank(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank per row (axis=1, ties=average, pct=True).

    NaN inputs stay NaN. An all-NaN row returns an all-NaN row.
    """
    return df.rank(axis=1, method="average", pct=True, na_option="keep")


def scale(df: pd.DataFrame, a: float = 1.0) -> pd.DataFrame:
    """Per-row L1 normalize so sum of absolute values equals ``a``.

    Rows whose abs-sum is 0 (or all-NaN) become NaN — never silent zero.
    """
    df = _as_float(df)
    abs_sum = df.abs().sum(axis=1, skipna=True)
    abs_sum = abs_sum.where(abs_sum > 0)  # zero → NaN
    return df.mul(a).div(abs_sum, axis=0)


def ts_rank(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling rank (last value's rank within the n-window), per column.

    Warmup (first ``n-1`` rows per column) returns NaN. Result is a percentile
    in [0, 1] so it is compositionally compatible with cross-sectional rank.

    NaN 语义（与 rolling.apply 原始实现逐位等价，契约测试
    tests/contracts/test_ts_rank_equivalence.py 锁定）：
      pandas rolling(min_periods=n) 语义——窗口内**任一** NaN → 该窗口输出 NaN
      （原实现中"有效子集 rank"分支因 min_periods=n 实为不可达代码，
        重写按真实行为对齐，不做行为变更）。
      完全有效窗口：average rank（并列取均值），分母 = n。

    实现：sliding_window_view 沿时间轴向量化（审计 R5 实测约 300× 提速），
    按列分块控制内存（全市场面板单块约几十 MB）。
    """
    if n < 1:
        raise ConfigurationError(f"ts_rank window must be >= 1, got {n}")

    from numpy.lib.stride_tricks import sliding_window_view

    df = _as_float(df)
    arr = df.to_numpy(dtype=np.float64)
    rows, cols = arr.shape
    out = np.full((rows, cols), np.nan)

    if rows < n:
        return pd.DataFrame(out, index=df.index, columns=df.columns)

    # 分块大小：块内临时数组 ≈ (rows-n+1) × chunk × n × 8B × 3 张，控制在 ~64MB
    bytes_per_cell = 3 * 8
    chunk = max(1, min(cols, int(64e6 // max(1, (rows - n + 1) * n * bytes_per_cell))))

    for start in range(0, cols, chunk):
        stop = min(start + chunk, cols)
        block = arr[:, start:stop]                          # (rows, c)
        w = sliding_window_view(block, (n, 1))[:, :, :, 0]  # (rows-n+1, c, n)
        last = block[n - 1:, :]                             # (rows-n+1, c)
        isnan_w = np.isnan(w)
        valid_cnt = (~isnan_w).sum(axis=2)                  # (rows-n+1, c)
        # NaN 比较恒为 False，自动从 less/eq 中排除 NaN 元素
        less = (w < last[:, :, None]).sum(axis=2)
        eq = (w == last[:, :, None]).sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            rank = (less + 0.5 * (eq + 1)) / n
        # pandas rolling(min_periods=n) 语义：窗口内任一 NaN → NaN
        rank[valid_cnt < n] = np.nan
        out[n - 1:, start:stop] = rank

    return pd.DataFrame(out, index=df.index, columns=df.columns)


def ts_corr(x: pd.DataFrame, y: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling Pearson correlation per column, min_periods=n.

    Constant series in the window → NaN (no silent zero). Pairs are inner-joined
    on columns; columns missing from either side become NaN.
    """
    if n < 2:
        raise ConfigurationError(f"ts_corr window must be >= 2, got {n}")
    x = _as_float(x)
    y = _as_float(y)
    cols = x.columns.union(y.columns)
    xa = x.reindex(columns=cols)
    ya = y.reindex(columns=cols)
    corr = xa.rolling(window=n, min_periods=n).corr(ya)
    # corr above can produce +/- inf when one series is constant in some
    # pandas versions; force to NaN.
    return corr.replace([np.inf, -np.inf], np.nan)


def ts_cov(x: pd.DataFrame, y: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling sample covariance per column, min_periods=n."""
    if n < 2:
        raise ConfigurationError(f"ts_cov window must be >= 2, got {n}")
    x = _as_float(x)
    y = _as_float(y)
    cols = x.columns.union(y.columns)
    xa = x.reindex(columns=cols)
    ya = y.reindex(columns=cols)
    cov = xa.rolling(window=n, min_periods=n).cov(ya)
    return cov.replace([np.inf, -np.inf], np.nan)


def ts_mean(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling mean per column, warmup → NaN."""
    if n < 1:
        raise ConfigurationError(f"ts_mean window must be >= 1, got {n}")
    return df.rolling(window=n, min_periods=n).mean()


def ts_std(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling sample std (ddof=1) per column, warmup → NaN."""
    if n < 2:
        raise ConfigurationError(f"ts_std window must be >= 2, got {n}")
    return df.rolling(window=n, min_periods=n).std(ddof=1)


def ts_max(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling max per column, warmup → NaN."""
    if n < 1:
        raise ConfigurationError(f"ts_max window must be >= 1, got {n}")
    return df.rolling(window=n, min_periods=n).max()


def ts_min(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling min per column, warmup → NaN."""
    if n < 1:
        raise ConfigurationError(f"ts_min window must be >= 1, got {n}")
    return df.rolling(window=n, min_periods=n).min()


def ts_prod(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling window product per column; warmup and any NaN -> NaN."""
    if n < 1:
        raise ConfigurationError(f"ts_prod window must be >= 1, got {n}")

    from numpy.lib.stride_tricks import sliding_window_view

    df = _as_float(df)
    rows, cols = df.shape
    out = np.full((rows, cols), np.nan)
    if rows < n or cols == 0:
        return pd.DataFrame(out, index=df.index, columns=df.columns)

    windows = sliding_window_view(df.to_numpy(dtype=np.float64), window_shape=n, axis=0)
    products = np.prod(windows, axis=2)
    products[(~np.isnan(windows)).sum(axis=2) < n] = np.nan
    out[n - 1 :] = products
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def ts_argmax(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling argmax (0-based index into the window), warmup → NaN."""
    if n < 1:
        raise ConfigurationError(f"ts_argmax window must be >= 1, got {n}")

    from numpy.lib.stride_tricks import sliding_window_view

    df = _as_float(df)
    rows, cols = df.shape
    out = np.full((rows, cols), np.nan)
    if rows < n or cols == 0:
        return pd.DataFrame(out, index=df.index, columns=df.columns)

    windows = sliding_window_view(df.to_numpy(dtype=np.float64), window_shape=n, axis=0)
    positions = windows.argmax(axis=2).astype(np.float64)
    positions[(~np.isnan(windows)).sum(axis=2) < n] = np.nan
    out[n - 1 :] = positions
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def ts_argmin(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Rolling argmin (0-based index into the window), warmup → NaN."""
    if n < 1:
        raise ConfigurationError(f"ts_argmin window must be >= 1, got {n}")

    from numpy.lib.stride_tricks import sliding_window_view

    df = _as_float(df)
    rows, cols = df.shape
    out = np.full((rows, cols), np.nan)
    if rows < n or cols == 0:
        return pd.DataFrame(out, index=df.index, columns=df.columns)

    windows = sliding_window_view(df.to_numpy(dtype=np.float64), window_shape=n, axis=0)
    positions = windows.argmin(axis=2).astype(np.float64)
    positions[(~np.isnan(windows)).sum(axis=2) < n] = np.nan
    out[n - 1 :] = positions
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def delta(df: pd.DataFrame, d: int) -> pd.DataFrame:
    """First difference at lag ``d``: ``df - df.shift(d)``.

    Lookahead ban: ``d >= 1`` strictly. Negative lag forbidden.
    """
    if d < 1:
        raise ConfigurationError(f"delta lag must be >= 1 (lookahead ban), got {d}")
    return df - df.shift(d)


def decay_linear(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Linear decay-weighted moving average, weights ``n, n-1, ..., 1`` normalized.

    Warmup (first ``n-1`` rows) → NaN.
    """
    if n < 1:
        raise ConfigurationError(f"decay_linear window must be >= 1, got {n}")
    weights = np.arange(n, 0, -1, dtype=np.float64)
    weights /= weights.sum()

    from numpy.lib.stride_tricks import sliding_window_view

    df = _as_float(df)
    rows, cols = df.shape
    out = np.full((rows, cols), np.nan)
    if rows < n or cols == 0:
        return pd.DataFrame(out, index=df.index, columns=df.columns)

    windows = sliding_window_view(df.to_numpy(dtype=np.float64), window_shape=n, axis=0)
    values = np.einsum("ikn,n->ik", windows, weights)
    values[(~np.isnan(windows)).sum(axis=2) < n] = np.nan
    out[n - 1 :] = values
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def signed_power(df: pd.DataFrame, p: float) -> pd.DataFrame:
    """``sign(df) * |df|**p`` — preserves sign; never produces complex output."""
    arr = df.to_numpy(dtype=np.float64, na_value=np.nan)
    out = np.sign(arr) * np.power(np.abs(arr), p)
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def safe_div(a: pd.DataFrame, b: pd.DataFrame, eps: float = 1e-12) -> pd.DataFrame:
    """Safe division: ``a / (b + eps * sign(b))``.

    Where ``b == 0`` exactly (or NaN), result is NaN — never silently inf or 0.
    """
    a = _as_float(a)
    b = _as_float(b)
    sign = np.sign(b.to_numpy(dtype=np.float64, na_value=np.nan))
    # b == 0 → sign == 0 → denom == 0 → NaN below
    denom_arr = b.to_numpy(dtype=np.float64, na_value=np.nan) + eps * sign
    denom = pd.DataFrame(denom_arr, index=b.index, columns=b.columns)
    result = a.div(denom)
    return result.replace([np.inf, -np.inf], np.nan)


def vwap(panel: dict[str, pd.DataFrame], market: Market | str) -> pd.DataFrame:
    """Market-aware VWAP-equivalent reference price.

    - ``equity_cn``: ``(amount * 1000) / (volume * 100 + 1)`` — Tushare's
      ``daily.amount`` is in **千元 (thousand CNY)** and ``daily.vol`` is in
      **手 (100 shares)**. Probe 2026-05-17 against ``000001.SZ`` shows
      ``amount/(vol*100) ≈ 0.0093`` for a close of 9.27 — confirming the 1000x
      scale. We multiply ``amount`` by 1000 (CNY) and divide by
      ``volume * 100`` (shares); ``+1`` keeps the denominator positive on
      suspended bars.
    - ``equity_us`` / ``equity_hk`` / ``futures``: typical price ``(H + L + C + O) / 4``
      when ``panel["vwap"]`` is absent.
    - ``crypto``: prefer ``panel["vwap"]`` if provided, else typical price.

    Any missing required column → NaN propagation; never silent zero.
    """
    if isinstance(market, str):
        market = Market(market)

    if "vwap" in panel:
        return panel["vwap"]

    if market is Market.EQUITY_CN:
        if "amount" not in panel or "volume" not in panel:
            raise KeyError("vwap(equity_cn) requires panel['amount'] and panel['volume']")
        return safe_div(panel["amount"] * 1000.0, panel["volume"] * 100.0 + 1.0)

    required = ("open", "high", "low", "close")
    missing = [k for k in required if k not in panel]
    if missing:
        raise KeyError(f"vwap({market.value}) requires panel keys {required}; missing {missing}")
    return (panel["open"] + panel["high"] + panel["low"] + panel["close"]) / 4.0
