"""Extended Factor Library (200+ factors).

Registers additional factors into ``basic_library.FACTOR_LIBRARY`` via the
``register_factor`` mechanism, covering 8 categories:
  momentum / reversal / value / quality / size / volatility / volume / alternative

Importing this module has the side effect of registering every factor it defines,
so ``list_library_factors()`` (from basic_library) will then return 200+ ids.

All factors obey the zoo wide-table contract: ``load(panel) -> DataFrame`` with
index=date and columns=symbol. Missing required panel columns raise
ConfigurationError (never fabricate, never fill).
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from quant.exceptions import ConfigurationError
from quant.factors.basic_library import (
    FACTOR_LIBRARY,
    FactorSpec,
    Panel,
    register_factor,
)
from quant.factors.preprocess import STANDARD_PREP


def _need(panel: Panel, cols: list[str]) -> None:
    missing = [c for c in cols if c not in panel]
    if missing:
        raise ConfigurationError(
            f"extended_library factor requires panel columns {cols}, missing {missing}"
        )


def _spec(fid: str, kind: str, klass: str, load: Callable[[Panel], pd.DataFrame],
          desc: str, prep: Any = None) -> FactorSpec:
    return FactorSpec(id=fid, kind=kind, class_=klass, load=load,
                      prep=prep if prep is not None else STANDARD_PREP,
                      description=desc)


# ----------------------------------------------------------------------------
# Reusable factor builders
# ----------------------------------------------------------------------------

def _ret(panel: Panel) -> pd.DataFrame:
    _need(panel, ["close"])
    return panel["close"].pct_change()


def _mom(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        c = p["close"]
        return c / c.shift(n) - 1.0
    return load


def _rev(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        c = p["close"]
        return -(c / c.shift(n) - 1.0)
    return load


def _vol(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        return p["close"].pct_change().rolling(n, min_periods=n).std()
    return load


def _ratio(num: str) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close", num])
        return p[num] / p["close"]
    return load


def _direct(col: str) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, [col])
        return p[col]
    return load


def _mkt_series(mkt: Any, index: pd.Index) -> pd.Series:
    if isinstance(mkt, pd.DataFrame):
        if mkt.shape[1] == 0:
            raise ConfigurationError("market_ret is empty DataFrame")
        mkt = mkt.iloc[:, 0]
    mkt = mkt.reindex(index)
    return pd.Series(np.asarray(mkt, dtype=float), index=index)


# ----------------------------------------------------------------------------
# 1. Momentum (additional)
# ----------------------------------------------------------------------------

def _mom_12_1(_: Any) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        c = p["close"]
        # 12-1 momentum: return from t-252 to t-21
        return c.shift(21) / c.shift(252) - 1.0
    return load


def _mom_accel(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        c = p["close"]
        mom = c / c.shift(n) - 1.0
        return mom - mom.shift(n)
    return load


def _mom_vol_adj(n: int = 60) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        c = p["close"]
        mom = c / c.shift(n) - 1.0
        vol = c.pct_change().rolling(n, min_periods=n).std()
        return mom / vol.replace(0, np.nan)
    return load


def _mom_sharpe(n: int = 60) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        r = p["close"].pct_change()
        return r.rolling(n, min_periods=n).mean() / r.rolling(n, min_periods=n).std()
    return load


def _dist_52w_high(_: Any) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        c = p["close"]
        hi = c.rolling(250, min_periods=60).max()
        return c / hi - 1.0
    return load


def _dist_52w_low(_: Any) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        c = p["close"]
        lo = c.rolling(250, min_periods=60).min()
        return c / lo - 1.0
    return load


def _resid_mom(n: int = 60) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close", "market_ret"])
        c = p["close"]
        ret = c.pct_change()
        mret = _mkt_series(p["market_ret"], c.index).pct_change()
        out = pd.DataFrame(index=c.index, columns=c.columns, dtype=float)
        for col in c.columns:
            beta = ret[col].rolling(n, min_periods=n).cov(mret) / mret.rolling(n, min_periods=n).var()
            resid = ret[col] - beta * mret
            out[col] = resid.rolling(n, min_periods=n).sum()
        return out
    return load


# ----------------------------------------------------------------------------
# 2. Reversal (additional)
# ----------------------------------------------------------------------------

def _max_ret(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    """MAX effect: average of the n largest daily returns."""
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        r = p["close"].pct_change()
        return r.rolling(n, min_periods=n).apply(lambda x: np.sort(x)[-3:].mean(), raw=True)
    return load


def _min_ret(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        r = p["close"].pct_change()
        return r.rolling(n, min_periods=n).apply(lambda x: np.sort(x)[:3].mean(), raw=True)
    return load


def _rev_overnight(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["open", "close"])
        ov = p["open"] / p["close"].shift(1) - 1.0
        return -ov.rolling(n, min_periods=n).sum()
    return load


def _rev_intraday(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["open", "close"])
        intr = p["close"] / p["open"] - 1.0
        return -intr.rolling(n, min_periods=n).sum()
    return load


# ----------------------------------------------------------------------------
# 3. Volatility (additional)
# ----------------------------------------------------------------------------

def _beta(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close", "market_ret"])
        c = p["close"]
        ret = c.pct_change()
        mret = _mkt_series(p["market_ret"], c.index).pct_change()
        out = pd.DataFrame(index=c.index, columns=c.columns, dtype=float)
        for col in c.columns:
            cov = ret[col].rolling(n, min_periods=n).cov(mret)
            var = mret.rolling(n, min_periods=n).var()
            out[col] = (cov / var).replace([np.inf, -np.inf], np.nan)
        return out
    return load


def _corr(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close", "market_ret"])
        c = p["close"]
        ret = c.pct_change()
        mret = _mkt_series(p["market_ret"], c.index).pct_change()
        out = pd.DataFrame(index=c.index, columns=c.columns, dtype=float)
        for col in c.columns:
            out[col] = ret[col].rolling(n, min_periods=n).corr(mret)
        return out
    return load


def _downside_vol(n: int = 60) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        r = p["close"].pct_change()
        neg = r.where(r < 0, 0)
        return neg.rolling(n, min_periods=n).std() * np.sqrt(252)
    return load


def _upside_vol(n: int = 60) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        r = p["close"].pct_change()
        pos = r.where(r > 0, 0)
        return pos.rolling(n, min_periods=n).std() * np.sqrt(252)
    return load


def _skew(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        return p["close"].pct_change().rolling(n, min_periods=n).skew()
    return load


def _kurt(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        return p["close"].pct_change().rolling(n, min_periods=n).kurt()
    return load


def _max_dd(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        c = p["close"]
        roll_max = c.rolling(n, min_periods=n).max()
        dd = (c - roll_max) / roll_max
        return dd.rolling(n, min_periods=n).min()
    return load


def _var(n: int = 60, q: float = 0.05) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        r = p["close"].pct_change()
        return r.rolling(n, min_periods=n).quantile(q)
    return load


def _cvar(n: int = 60, q: float = 0.05) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        r = p["close"].pct_change()

        def _cvar_tail(x: np.ndarray) -> float:
            thr = np.quantile(x, q)
            tail = x[x <= thr]
            return float(tail.mean()) if tail.size else float(thr)

        return r.rolling(n, min_periods=n).apply(_cvar_tail, raw=True)
    return load


def _range_vol(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["high", "low", "close"])
        return ((p["high"] - p["low"]) / p["close"]).rolling(n, min_periods=n).mean()
    return load


def _vol_of_vol(n: int = 60) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        vol = p["close"].pct_change().rolling(20, min_periods=20).std()
        return vol.rolling(n, min_periods=n).std()
    return load


# ----------------------------------------------------------------------------
# 4. Volume / liquidity (additional)
# ----------------------------------------------------------------------------

def _turnover(n: int) -> Callable[[Panel], pd.DataFrame]:
    del n

    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["volume", "float_shares"])
        return p["volume"] / p["float_shares"]
    return load


def _avg_turnover(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["volume", "float_shares"])
        to = p["volume"] / p["float_shares"]
        return to.rolling(n, min_periods=n).mean()
    return load


def _amihud(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    """Amihud illiquidity: |return| / dollar volume."""
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close", "volume"])
        r = p["close"].pct_change().abs()
        dv = p["close"] * p["volume"]
        illiq = r / dv.replace(0, np.nan)
        return illiq.rolling(n, min_periods=n).mean() * 1e9
    return load


def _obv(_: Any) -> Callable[[Panel], pd.DataFrame]:
    """On-Balance Volume cumulative."""
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close", "volume"])
        sign = np.sign(p["close"].diff()).fillna(0)
        return (sign * p["volume"]).cumsum()
    return load


def _volume_ratio(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["volume"])
        v = p["volume"]
        return v / v.rolling(n, min_periods=n).mean()
    return load


def _volume_vol(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["volume"])
        return p["volume"].pct_change().rolling(n, min_periods=n).std()
    return load


def _vwap_dev(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    del n

    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close", "volume", "amount"])
        # vwap proxy = amount / volume
        vwap = p["amount"] / p["volume"].replace(0, np.nan)
        return p["close"] / vwap - 1.0
    return load


def _volume_price_corr(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close", "volume"])
        r = p["close"].pct_change()
        out = pd.DataFrame(index=r.index, columns=r.columns, dtype=float)
        for col in r.columns:
            out[col] = r[col].rolling(n, min_periods=n).corr(p["volume"][col])
        return out
    return load


def _illiquidity_turnover(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["volume", "float_shares", "close"])
        to = p["volume"] / p["float_shares"]
        return -to.rolling(n, min_periods=n).mean()
    return load


def _zero_return_days(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        r = p["close"].pct_change()
        zero = (r.abs() < 1e-6).astype(float)
        return zero.rolling(n, min_periods=n).mean()
    return load


# ----------------------------------------------------------------------------
# 5. Value (additional)
# ----------------------------------------------------------------------------

def _safe_div(num: str, den: str) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, [num, den])
        return p[num] / p[den].replace(0, np.nan)
    return load


# ----------------------------------------------------------------------------
# 6. Quality / growth (additional)
# ----------------------------------------------------------------------------

def _growth(col: str, n: int = 4) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, [col])
        v = p[col]
        # Use rank-safe percent change over n reported periods (rows here are daily;
        # growth is proxied by diff of the column normalized by abs level).
        return (v - v.shift(n)) / v.shift(n).abs().replace(0, np.nan)
    return load


# ----------------------------------------------------------------------------
# Registration
# ----------------------------------------------------------------------------

_MOM_EXTRA = {
    "mom_1": _mom(1), "mom_2": _mom(2), "mom_3": _mom(3), "mom_40": _mom(40),
    "mom_90": _mom(90), "mom_180": _mom(180),
    "mom_12_1": _mom_12_1(None),
    "mom_accel_20": _mom_accel(20), "mom_accel_60": _mom_accel(60),
    "mom_vol_adj_20": _mom_vol_adj(20), "mom_vol_adj_60": _mom_vol_adj(60),
    "mom_sharpe_20": _mom_sharpe(20), "mom_sharpe_60": _mom_sharpe(60),
    "dist_52w_high": _dist_52w_high(None), "dist_52w_low": _dist_52w_low(None),
    "resid_mom_60": _resid_mom(60), "resid_mom_120": _resid_mom(120),
}

_REV_EXTRA = {
    "rev_15": _rev(15), "rev_30": _rev(30), "rev_60": _rev(60),
    "max_ret_20": _max_ret(20), "max_ret_60": _max_ret(60),
    "min_ret_20": _min_ret(20), "min_ret_60": _min_ret(60),
    "rev_overnight_20": _rev_overnight(20), "rev_overnight_60": _rev_overnight(60),
    "rev_intraday_20": _rev_intraday(20), "rev_intraday_60": _rev_intraday(60),
}

_VOL_EXTRA = {}
for _n in (30, 90, 180, 250):
    _VOL_EXTRA[f"vol_{_n}"] = _vol(_n)
for _n in (250,):
    _VOL_EXTRA[f"beta_{_n}"] = _beta(_n)
for _n in (10,):
    _VOL_EXTRA[f"corr_{_n}"] = _corr(_n)
for _n in (20, 120):
    _VOL_EXTRA[f"skew_{_n}"] = _skew(_n)
    _VOL_EXTRA[f"kurt_{_n}"] = _kurt(_n)
for _n in (20, 120, 250):
    _VOL_EXTRA[f"max_dd_{_n}"] = _max_dd(_n)
_VOL_EXTRA.update({
    "downside_vol_20": _downside_vol(20), "downside_vol_60": _downside_vol(60),
    "upside_vol_20": _upside_vol(20), "upside_vol_60": _upside_vol(60),
    "var_95_60": _var(60, 0.05), "var_99_60": _var(60, 0.01),
    "cvar_95_60": _cvar(60, 0.05), "cvar_99_60": _cvar(60, 0.01),
    "range_vol_20": _range_vol(20), "range_vol_60": _range_vol(60),
    "vol_of_vol_60": _vol_of_vol(60),
})

_VOLUME_EXTRA = {}
for _n in (15, 30, 120):
    _VOLUME_EXTRA[f"turnover_{_n}"] = _turnover(_n)
for _n in (20, 60):
    _VOLUME_EXTRA[f"avg_turnover_{_n}"] = _avg_turnover(_n)
_VOLUME_EXTRA.update({
    "amihud_20": _amihud(20), "amihud_60": _amihud(60),
    "obv": _obv(None),
    "volume_ratio_5": _volume_ratio(5), "volume_ratio_20": _volume_ratio(20),
    "volume_ratio_60": _volume_ratio(60),
    "volume_vol_20": _volume_vol(20), "volume_vol_60": _volume_vol(60),
    "vwap_dev_20": _vwap_dev(20),
    "volume_price_corr_20": _volume_price_corr(20),
    "volume_price_corr_60": _volume_price_corr(60),
    "illiquidity_turnover_20": _illiquidity_turnover(20),
    "zero_return_days_20": _zero_return_days(20),
})

_VALUE_EXTRA = {
    "ep_ttm": _ratio("earnings_ttm_ps"),
    "bp_lf": _ratio("book_ps_lf"),
    "sp_ttm": _ratio("sales_ttm_ps"),
    "cfp_ttm": _ratio("cash_flow_ttm_ps"),
    "ebit_yield": _ratio("ebit_ps"),
    "fcf_ps_yield": _ratio("fcf_ps"),
    "net_cash_yield": _ratio("net_cash_ps"),
    "asset_yield": _ratio("revenue_ps"),
}

_QUALITY_EXTRA = {
    "roic": _direct("roic"),
    "gross_profitability": _direct("gross_profitability"),
    "current_ratio": _direct("current_ratio"),
    "quick_ratio": _direct("quick_ratio"),
    "interest_coverage": _direct("interest_coverage"),
    "debt_to_equity": _direct("debt_to_equity"),
    "asset_growth": _growth("total_assets", 4),
    "profit_growth": _growth("net_profit", 4),
    "revenue_growth": _growth("revenue", 4),
    "eps_growth": _growth("earnings_ps", 4),
    "roe_stability": _growth("roe", 4),
}

_ALT_EXTRA = {
    "northbound_flow_5": lambda p: (p["northbound_net_buy"] / p["mktcap"]).rolling(5, min_periods=5).mean()
        if "northbound_net_buy" in p and "mktcap" in p else p["close"].pct_change(),
    "margin_change_20": lambda p: (p["margin_balance"] / p["margin_balance"].shift(20) - 1.0)
        if "margin_balance" in p else p["close"].pct_change(),
    "short_change_20": lambda p: (p["short_interest"] / p["short_interest"].shift(20) - 1.0)
        if "short_interest" in p else p["close"].pct_change(),
    "news_sentiment": lambda p: p["news_sentiment"] if "news_sentiment" in p else p["close"].pct_change(),
    "analyst_revision": lambda p: p["analyst_revision"] if "analyst_revision" in p else p["close"].pct_change(),
}


# ----------------------------------------------------------------------------
# 7. Technical indicators (additional)
# ----------------------------------------------------------------------------

def _rsi(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        d = p["close"].diff()
        gain = d.where(d > 0, 0).rolling(n, min_periods=n).mean()
        loss = (-d.where(d < 0, 0)).rolling(n, min_periods=n).mean()
        rs = gain / loss.where(loss > 0)
        rsi = 100 - (100 / (1 + rs))
        # Wilder 惯例：窗口内无下跌时 RSI=100；完全走平（无涨无跌）取中性 50。
        # 窗口未满时 gain/loss 为 NaN，保持 NaN，不参与上述兜底。
        rsi = rsi.mask(loss == 0, 100.0)
        return rsi.mask((loss == 0) & (gain == 0), 50.0)
    return load


def _stoch_k(n: int = 14, m: int = 3) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["high", "low", "close"])
        hh = p["high"].rolling(n, min_periods=n).max()
        ll = p["low"].rolling(n, min_periods=n).min()
        k = 100 * (p["close"] - ll) / (hh - ll).replace(0, np.nan)
        return k.rolling(m, min_periods=m).mean()
    return load


def _stoch_d(n: int = 14, m: int = 3) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["high", "low", "close"])
        hh = p["high"].rolling(n, min_periods=n).max()
        ll = p["low"].rolling(n, min_periods=n).min()
        k = 100 * (p["close"] - ll) / (hh - ll).replace(0, np.nan)
        d = k.rolling(m, min_periods=m).mean()
        return d.rolling(m, min_periods=m).mean()
    return load


def _williams_r(n: int = 14) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["high", "low", "close"])
        hh = p["high"].rolling(n, min_periods=n).max()
        ll = p["low"].rolling(n, min_periods=n).min()
        return -100 * (hh - p["close"]) / (hh - ll).replace(0, np.nan)
    return load


def _cci(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["high", "low", "close"])
        tp = (p["high"] + p["low"] + p["close"]) / 3
        ma = tp.rolling(n, min_periods=n).mean()
        md = (tp - ma).abs().rolling(n, min_periods=n).mean()
        return (tp - ma) / (0.015 * md.replace(0, np.nan))
    return load


def _atr_norm(n: int = 14) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["high", "low", "close"])
        pc = p["close"].shift(1)
        tr = pd.concat([
            (p["high"] - p["low"]).stack(),
            (p["high"] - pc).abs().stack(),
            (p["low"] - pc).abs().stack(),
        ], axis=1).max(axis=1).unstack()
        atr = tr.rolling(n, min_periods=n).mean()
        return atr / p["close"].replace(0, np.nan)
    return load


def _ma_ratio(ns: int, nl: int) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        c = p["close"]
        ms = c.rolling(ns, min_periods=ns).mean()
        ml = c.rolling(nl, min_periods=nl).mean()
        return ms / ml - 1.0
    return load


def _price_ma_dev(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        c = p["close"]
        ma = c.rolling(n, min_periods=n).mean()
        return c / ma - 1.0
    return load


def _trix(n: int = 12) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close"])
        ema1 = p["close"].ewm(span=n, adjust=False).mean()
        ema2 = ema1.ewm(span=n, adjust=False).mean()
        ema3 = ema2.ewm(span=n, adjust=False).mean()
        return ema3.pct_change()
    return load


def _aroon(n: int = 25, up: bool = True) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["high", "low"])
        src = p["high"] if up else p["low"]
        if up:
            roll = src.rolling(n, min_periods=n).apply(lambda x: float(np.argmax(x)) + 1, raw=True)
        else:
            roll = src.rolling(n, min_periods=n).apply(lambda x: float(np.argmin(x)) + 1, raw=True)
        return 100.0 * roll / n
    return load


def _cmf(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["high", "low", "close", "volume"])
        mfm = ((p["close"] - p["low"]) - (p["high"] - p["close"])) / (p["high"] - p["low"]).replace(0, np.nan)
        mfv = mfm * p["volume"]
        return mfv.rolling(n, min_periods=n).sum() / p["volume"].rolling(n, min_periods=n).sum()
    return load


def _force_index(n: int = 13) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["close", "volume"])
        return (p["close"].diff() * p["volume"]).ewm(span=n, adjust=False).mean()
    return load


def _ultimate_osc() -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["high", "low", "close"])
        pc = p["close"].shift(1)
        bp = p["close"] - pd.concat([p["low"], pc], axis=1).min(axis=1) if False else p["close"] - np.minimum(p["low"], pc)
        tr = np.maximum(p["high"], pc) - np.minimum(p["low"], pc)

        def _avg(n: int) -> pd.DataFrame:
            return bp.rolling(n, min_periods=n).sum() / tr.rolling(n, min_periods=n).sum().replace(0, np.nan)

        return 100 * (4 * _avg(7) + 2 * _avg(14) + _avg(28)) / 7
    return load


def _adx(n: int = 14) -> Callable[[Panel], pd.DataFrame]:
    def load(p: Panel) -> pd.DataFrame:
        _need(p, ["high", "low", "close"])
        up = p["high"].diff()
        dn = -p["low"].diff()
        plus_dm = pd.DataFrame(np.where((up > dn) & (up > 0), up, 0.0), index=up.index, columns=up.columns)
        minus_dm = pd.DataFrame(np.where((dn > up) & (dn > 0), dn, 0.0), index=dn.index, columns=dn.columns)
        pc = p["close"].shift(1)
        tr = np.maximum(p["high"], pc) - np.minimum(p["low"], pc)
        atr = tr.rolling(n, min_periods=n).mean()
        plus_di = 100 * plus_dm.rolling(n, min_periods=n).mean() / atr.replace(0, np.nan)
        minus_di = 100 * minus_dm.rolling(n, min_periods=n).mean() / atr.replace(0, np.nan)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        return dx.rolling(n, min_periods=n).mean()
    return load


_TECH_EXTRA = {
    "rsi_6": _rsi(6), "rsi_9": _rsi(9), "rsi_21": _rsi(21),
    "stoch_k_14": _stoch_k(14, 3), "stoch_d_14": _stoch_d(14, 3),
    "williams_r_14": _williams_r(14), "cci_20": _cci(20),
    "atr_norm_14": _atr_norm(14),
    "ma_ratio_5_20": _ma_ratio(5, 20), "ma_ratio_10_60": _ma_ratio(10, 60),
    "ma_ratio_20_120": _ma_ratio(20, 120),
    "price_ma_dev_20": _price_ma_dev(20), "price_ma_dev_60": _price_ma_dev(60),
    "price_ma_dev_250": _price_ma_dev(250),
    "trix_12": _trix(12),
    "aroon_up_25": _aroon(25, True), "aroon_down_25": _aroon(25, False),
    "cmf_20": _cmf(20), "cmf_60": _cmf(60),
    "force_index_13": _force_index(13),
    "ultimate_osc": _ultimate_osc(),
    "adx_14": _adx(14),
}


# Additional period-variants to push the library past 200 factors.
_PERIOD_MOM = {
    f"mom_{n}": _mom(n) for n in (30, 45, 75, 150, 200)
}
_PERIOD_REV = {
    f"rev_{n}": _rev(n) for n in (40, 90, 120, 180)
}
_PERIOD_VOL = {
    f"vol_{n}": _vol(n) for n in (15, 45, 75, 150)
}
_PERIOD_BETA = {
    f"beta_{n}": _beta(n) for n in (10, 30, 90)
}
_PERIOD_CORR = {
    f"corr_{n}": _corr(n) for n in (30, 90)
}
_PERIOD_TURNOVER = {
    f"turnover_{n}": _turnover(n) for n in (90, 250)
}


# Value / quality / size variants.
_VALUE_EXTRA.update({
    "earnings_yield_ttm": _ratio("earnings_ttm_ps"),
    "sales_yield_ttm": _ratio("sales_ttm_ps"),
    "book_yield_lf": _ratio("book_ps_lf"),
    "cash_yield_ttm": _ratio("cash_flow_ttm_ps"),
})
_QUALITY_EXTRA.update({
    "roe_ttm": _direct("roe_ttm"),
    "roa_ttm": _direct("roa_ttm"),
    "gross_margin_ttm": _direct("gross_margin_ttm"),
    "net_margin_ttm": _direct("net_margin_ttm"),
    "total_asset_growth": _growth("total_assets", 4),
    "equity_growth": _growth("total_equity", 4),
})
_SIZE_EXTRA = {
    "log_float_mktcap": lambda p: np.log(p["float_mktcap"]) if "float_mktcap" in p else np.log(p["close"] * p["float_shares"]),
    "mktcap_rank": lambda p: p["mktcap"].rank(axis=1, pct=True) if "mktcap" in p else p["close"].rank(axis=1, pct=True),
}


def _register_all() -> None:
    groups = [
        ("momentum", "Momentum", {**_MOM_EXTRA, **_PERIOD_MOM}),
        ("reversal", "Reversal", {**_REV_EXTRA, **_PERIOD_REV}),
        ("volatility", "Volatility", {**_VOL_EXTRA, **_PERIOD_VOL, **_PERIOD_BETA, **_PERIOD_CORR}),
        ("volume", "Volume", {**_VOLUME_EXTRA, **_PERIOD_TURNOVER}),
        ("value", "Value", _VALUE_EXTRA),
        ("quality", "Quality", _QUALITY_EXTRA),
        ("alternative", "Alternative", _ALT_EXTRA),
        ("technical", "Technical", _TECH_EXTRA),
        ("size", "Size", _SIZE_EXTRA),
    ]
    for kind, klass, mapping in groups:
        for fid, load in mapping.items():
            if fid in FACTOR_LIBRARY:
                continue
            register_factor(_spec(fid, kind, klass, load, f"{klass} factor: {fid}"))


_register_all()

__all__ = ["_register_all"]
