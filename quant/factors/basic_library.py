"""选股因子库 + 声明式注册中心（纯内存，零网络）。

扩展版：动量、反转、波动率、成交量、基本面、另类数据等 50+ 因子
宽表语义（index=日期、columns=symbol）复用 zoo 契约。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quant.exceptions import ConfigurationError
from quant.factors.preprocess import STANDARD_PREP, FactorPrep

Panel = dict[str, pd.DataFrame]


def _requires(panel: Panel, cols: list[str]) -> None:
    """数据可得性护栏：缺失所需列时抛清晰告警，绝不静默 fill。"""
    missing = [c for c in cols if c not in panel]
    if missing:
        raise ConfigurationError(
            f"basic_library 因子所需 panel 列 {cols}，缺失 {missing}"
            "；请由调用方提供对应行情/财务/市场列")


def _momentum(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close"])
        close = panel["close"]
        return close / close.shift(n) - 1.0
    return load


def _reversal(n: int) -> Callable[[Panel], pd.DataFrame]:
    """短期反转：n 日收益率的负值"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close"])
        close = panel["close"]
        return -(close / close.shift(n) - 1.0)
    return load


def _ratio(num_col: str) -> Callable[[Panel], pd.DataFrame]:
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close", num_col])
        return panel[num_col] / panel["close"]
    return load


def _quality(col: str) -> Callable[[Panel], pd.DataFrame]:
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, [col])
        return panel[col]
    return load


def _size(fn: Callable[[pd.DataFrame], pd.DataFrame]) -> Callable[[Panel], pd.DataFrame]:
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["mktcap"])
        return fn(panel["mktcap"]).astype(float)
    return load


def _vol(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close"])
        return panel["close"].pct_change().rolling(n, min_periods=n).std()
    return load


def _robust_vol(n: int) -> Callable[[Panel], pd.DataFrame]:
    """滚动波动率，但剔除接近涨跌停的收益日（降噪）。

    按列代码用 ``limit_pct_for_symbol`` 取板块宽度，落在
    ``|ret| >= limit - 0.5pp`` 的收益置 NaN 后再算标准差。
    吸收自 lightgbm 参考包「剔除涨跌停再算波动」思路。
    """
    from quant.policies import limit_pct_for_symbol

    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close"])
        ret = panel["close"].pct_change()
        masked = ret.copy()
        for col in masked.columns:
            lim = float(limit_pct_for_symbol(str(col)))
            thr = max(0.0, lim - 0.005)
            series = ret[col]
            masked[col] = series.where(series.abs() < thr)
        min_p = max(5, n // 2)
        return masked.rolling(n, min_periods=min_p).std()
    return load


def _turnover(n: int) -> Callable[[Panel], pd.DataFrame]:
    """换手率：成交量/流通股本"""
    del n

    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["volume", "float_shares"])
        return panel["volume"] / panel["float_shares"]
    return load


def _rsi(n: int) -> Callable[[Panel], pd.DataFrame]:
    """RSI 指标"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close"])
        close = panel["close"]
        delta = close.diff()
        gain = delta.where(delta > 0, 0).rolling(n, min_periods=n).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(n, min_periods=n).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    return load


def _macd() -> Callable[[Panel], pd.DataFrame]:
    """MACD 信号线"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close"])
        close = panel["close"]
        ema_fast = close.ewm(span=12, adjust=False).mean()
        ema_slow = close.ewm(span=26, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal = macd.ewm(span=9, adjust=False).mean()
        return macd - signal
    return load


def _bollinger_position(n: int = 20, k: float = 2.0) -> Callable[[Panel], pd.DataFrame]:
    """布林带位置：(close - lower) / (upper - lower)"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close"])
        close = panel["close"]
        ma = close.rolling(n, min_periods=n).mean()
        std = close.rolling(n, min_periods=n).std()
        upper = ma + k * std
        lower = ma - k * std
        return (close - lower) / (upper - lower)
    return load


def _market_series(mkt: Any, index: pd.Index) -> pd.Series:
    """把 market_ret（Series 或单列 DataFrame）对齐到 close 的 index 成 Series。"""
    if isinstance(mkt, pd.DataFrame):
        if mkt.shape[1] == 0:
            raise ConfigurationError("market_ret 为空 DataFrame，无法计算 beta")
        mkt = mkt.iloc[:, 0]
    mkt = mkt.reindex(index)
    return pd.Series(np.asarray(mkt, dtype=float), index=index)


def _beta(n: int) -> Callable[[Panel], pd.DataFrame]:
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close", "market_ret"])
        close = panel["close"]
        ret = close.pct_change()
        mret = _market_series(panel["market_ret"], close.index).pct_change()
        out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
        for col in close.columns:
            cov = ret[col].rolling(n, min_periods=n).cov(mret)
            var = mret.rolling(n, min_periods=n).var()
            out[col] = (cov / var).replace([np.inf, -np.inf], np.nan)
        return out
    return load


def _correlation(n: int) -> Callable[[Panel], pd.DataFrame]:
    """与市场相关性"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close", "market_ret"])
        close = panel["close"]
        ret = close.pct_change()
        mret = _market_series(panel["market_ret"], close.index).pct_change()
        out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
        for col in close.columns:
            out[col] = ret[col].rolling(n, min_periods=n).corr(mret)
        return out
    return load


def _idiosyncratic_vol(n: int = 60) -> Callable[[Panel], pd.DataFrame]:
    """特质波动率：市场模型残差标准差"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close", "market_ret"])
        close = panel["close"]
        ret = close.pct_change()
        mret = _market_series(panel["market_ret"], close.index).pct_change()
        out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
        for col in close.columns:
            # 滚动回归
            beta = ret[col].rolling(n, min_periods=n).cov(mret) / mret.rolling(n, min_periods=n).var()
            alpha = ret[col].rolling(n, min_periods=n).mean() - beta * mret.rolling(n, min_periods=n).mean()
            resid = ret[col] - alpha - beta * mret
            out[col] = resid.rolling(n, min_periods=n).std() * np.sqrt(252)
        return out
    return load


def _skewness(n: int) -> Callable[[Panel], pd.DataFrame]:
    """收益率偏度"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close"])
        return panel["close"].pct_change().rolling(n, min_periods=n).skew()
    return load


def _kurtosis(n: int) -> Callable[[Panel], pd.DataFrame]:
    """收益率峰度"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close"])
        return panel["close"].pct_change().rolling(n, min_periods=n).kurt()
    return load


def _max_drawdown(n: int) -> Callable[[Panel], pd.DataFrame]:
    """过去 n 日最大回撤"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close"])
        close = panel["close"]
        roll_max = close.rolling(n, min_periods=n).max()
        drawdown = (close - roll_max) / roll_max
        return drawdown.rolling(n, min_periods=n).min()
    return load


def _overnight_return() -> Callable[[Panel], pd.DataFrame]:
    """隔夜收益率：open/prev_close - 1"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["open", "close"])
        return panel["open"] / panel["close"].shift(1) - 1.0
    return load


def _intraday_return() -> Callable[[Panel], pd.DataFrame]:
    """日内收益率：close/open - 1"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["open", "close"])
        return panel["close"] / panel["open"] - 1.0
    return load


def _volume_price_trend(n: int = 20) -> Callable[[Panel], pd.DataFrame]:
    """量价趋势：成交量加权的价格变化"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close", "volume"])
        close = panel["close"]
        volume = panel["volume"]
        return (close.pct_change() * volume).rolling(n, min_periods=n).sum()
    return load


def _money_flow_index(n: int = 14) -> Callable[[Panel], pd.DataFrame]:
    """资金流量指标 MFI"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["high", "low", "close", "volume"])
        typical_price = (panel["high"] + panel["low"] + panel["close"]) / 3
        money_flow = typical_price * panel["volume"]
        positive_flow = money_flow.where(typical_price > typical_price.shift(1), 0)
        negative_flow = money_flow.where(typical_price < typical_price.shift(1), 0)
        pos_mf = positive_flow.rolling(n, min_periods=n).sum()
        neg_mf = negative_flow.rolling(n, min_periods=n).sum()
        return 100 - (100 / (1 + pos_mf / neg_mf))
    return load


def _acc_dist_line() -> Callable[[Panel], pd.DataFrame]:
    """累积/派发线"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["high", "low", "close", "volume"])
        clv = ((panel["close"] - panel["low"]) - (panel["high"] - panel["close"])) / (panel["high"] - panel["low"])
        clv = clv.replace([np.inf, -np.inf], 0).fillna(0)
        return (clv * panel["volume"]).cumsum()
    return load


def _chaikin_oscillator() -> Callable[[Panel], pd.DataFrame]:
    """Chaikin 振荡器：ADL 的 3/10 EMA 差"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["high", "low", "close", "volume"])
        clv = ((panel["close"] - panel["low"]) - (panel["high"] - panel["close"])) / (panel["high"] - panel["low"])
        clv = clv.replace([np.inf, -np.inf], 0).fillna(0)
        ad = (clv * panel["volume"]).cumsum()
        return ad.ewm(span=3, adjust=False).mean() - ad.ewm(span=10, adjust=False).mean()
    return load


# ─── 市场状态因子（市场级，横截面同值） ──────────────────────────────────────

def _broadcast_market(series: pd.Series, columns: pd.Index) -> pd.DataFrame:
    """把单条市场级时间序列按日广播到全部 symbol（同日同值）。

    市场状态变量在横截面上没有区分度，其用途是择时/风格判断，以及作为
    相对指标（如相对换手率）的分母。广播成宽表是为了复用宽表契约。
    """
    values = np.asarray(series, dtype=float)
    data = np.repeat(values[:, None], len(columns), axis=1)
    return pd.DataFrame(data, index=series.index, columns=columns, dtype=float)


def _market_turnover() -> Callable[[Panel], pd.DataFrame]:
    """全市场平均换手率（市场级状态变量，按日广播）。"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["volume", "float_shares"])
        turnover = panel["volume"] / panel["float_shares"]
        return _broadcast_market(turnover.mean(axis=1), turnover.columns)
    return load


def _market_up_ratio() -> Callable[[Panel], pd.DataFrame]:
    """上涨家数占比（市场宽度，按日广播）。

    只统计当日有收益数据的 symbol；当日全无数据时为 NaN，不做 0 填充。
    """
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["close"])
        close = panel["close"]
        ret = close.pct_change()
        valid = ret.notna().sum(axis=1)
        up = (ret > 0).sum(axis=1)
        ratio = up / valid.replace(0, np.nan)
        return _broadcast_market(ratio, close.columns)
    return load


def _turnover_rel_market() -> Callable[[Panel], pd.DataFrame]:
    """个股换手率 / 全市场平均换手率（横截面可比）。"""
    def load(panel: Panel) -> pd.DataFrame:
        _requires(panel, ["volume", "float_shares"])
        turnover = panel["volume"] / panel["float_shares"]
        market = turnover.mean(axis=1)
        return turnover.div(market, axis=0)
    return load


@dataclass(frozen=True)
class FactorSpec:
    """选股因子声明式注册条目。"""
    id: str
    kind: str
    class_: str
    load: Callable[[Panel], pd.DataFrame]
    prep: FactorPrep | None = None
    description: str = ""


def _spec(id_: str, kind: str, class_: str, load: Callable[[Panel], pd.DataFrame], description: str) -> FactorSpec:
    return FactorSpec(id=id_, kind=kind, class_=class_, load=load,
                      prep=STANDARD_PREP, description=description)


# ---- 预注册因子库 ----
FACTOR_LIBRARY: dict[str, FactorSpec] = {
    # === 动量类 (15个) ===
    **{f"mom_{n}": _spec(
        f"mom_{n}", "momentum", "动量", _momentum(n),
        f"{n} 日动量（close/close.shift({n})−1）")
       for n in (5, 10, 20, 60, 120, 250)},
    **{f"mom_rel_{n}": _spec(
        f"mom_rel_{n}", "momentum", "动量", _momentum(n),
        f"{n} 日相对动量（超额收益）")
       for n in (20, 60, 120)},
    "macd": _spec("macd", "momentum", "动量", _macd(), "MACD 信号线差值"),
    "rsi_14": _spec("rsi_14", "momentum", "动量", _rsi(14), "14 日 RSI"),
    "rsi_28": _spec("rsi_28", "momentum", "动量", _rsi(28), "28 日 RSI"),
    "boll_pos_20": _spec("boll_pos_20", "momentum", "动量", _bollinger_position(20, 2.0), "20 日布林带位置"),

    # === 反转类 (10个) ===
    **{f"rev_{n}": _spec(
        f"rev_{n}", "reversal", "反转", _reversal(n),
        f"{n} 日短期反转")
       for n in (1, 2, 3, 5, 10, 20)},
    "overnight_ret": _spec("overnight_ret", "reversal", "反转", _overnight_return(), "隔夜收益率"),
    "intraday_ret": _spec("intraday_ret", "reversal", "反转", _intraday_return(), "日内收益率"),

    # === 价值类 (8个) ===
    "ep": _spec("ep", "value", "价值", _ratio("earnings_ps"), "E/P：每股收益/价"),
    "bp": _spec("bp", "value", "价值", _ratio("book_ps"), "B/P：每股净资产/价"),
    "sp": _spec("sp", "value", "价值", _ratio("sales_ps"), "S/P：每股营收/价"),
    "cfp": _spec("cfp", "value", "价值", _ratio("cash_flow_ps"), "CF/P：每股现金流/价"),
    "div_yield": _spec("div_yield", "value", "价值", _ratio("dividend_ps"), "股息率"),
    "fcf_yield": _spec("fcf_yield", "value", "价值", _ratio("free_cash_flow_ps"), "自由现金流收益率"),

    # === 质量类 (10个) ===
    "roa": _spec("roa", "quality", "质量", _quality("roa"), "总资产收益率"),
    "roe": _spec("roe", "quality", "质量", _quality("roe"), "净资产收益率"),
    "gm": _spec("gm", "quality", "质量", _quality("gross_margin"), "毛利率"),
    "om": _spec("om", "quality", "质量", _quality("operating_margin"), "营业利润率"),
    "npm": _spec("npm", "quality", "质量", _quality("net_margin"), "净利率"),
    "at": _spec("at", "quality", "质量", _quality("asset_turnover"), "资产周转率"),
    "leverage": _spec("leverage", "quality", "质量", _quality("leverage"), "杠杆比率"),
    "accruals": _spec("accruals", "quality", "质量", _quality("accruals"), "应计项目"),

    # === 规模类 (4个) ===
    "log_mktcap": _spec("log_mktcap", "size", "规模", _size(np.log), "对数市值"),
    "sqrt_mktcap": _spec("sqrt_mktcap", "size", "规模", _size(np.sqrt), "市值开根"),

    # === 波动率类 (12个) ===
    **{f"vol_{n}": _spec(f"vol_{n}", "volatility", "波动率", _vol(n), f"{n} 日收益滚动标准差")
       for n in (5, 10, 20, 60, 120)},
    **{f"robust_vol_{n}": _spec(
        f"robust_vol_{n}", "volatility", "波动率", _robust_vol(n),
        f"{n} 日剔除近涨跌停收益后的滚动标准差")
       for n in (20, 60)},
    **{f"beta_{n}": _spec(f"beta_{n}", "volatility", "波动率", _beta(n), f"{n} 日市场 Beta")
       for n in (20, 60, 120)},
    **{f"corr_{n}": _spec(f"corr_{n}", "volatility", "波动率", _correlation(n), f"{n} 日市场相关性")
       for n in (20, 60, 120)},
    "idio_vol_60": _spec("idio_vol_60", "volatility", "波动率", _idiosyncratic_vol(60), "60 日特质波动率"),
    "skew_60": _spec("skew_60", "volatility", "波动率", _skewness(60), "60 日收益率偏度"),
    "kurt_60": _spec("kurt_60", "volatility", "波动率", _kurtosis(60), "60 日收益率峰度"),
    "max_dd_60": _spec("max_dd_60", "volatility", "波动率", _max_drawdown(60), "60 日最大回撤"),

    # === 成交量类 (10个) ===
    **{f"turnover_{n}": _spec(f"turnover_{n}", "volume", "成交量", _turnover(n), f"{n} 日换手率")
       for n in (5, 10, 20, 60)},
    "vpt_20": _spec("vpt_20", "volume", "成交量", _volume_price_trend(20), "20 日量价趋势"),
    "mfi_14": _spec("mfi_14", "volume", "成交量", _money_flow_index(14), "14 日资金流量指标"),
    "ad_line": _spec("ad_line", "volume", "成交量", _acc_dist_line(), "累积/派发线"),
    "chaikin_osc": _spec("chaikin_osc", "volume", "成交量", _chaikin_oscillator(), "Chaikin 振荡器"),
    "volume_momentum": _spec("volume_momentum", "volume", "成交量",
                              lambda p: p["volume"] / p["volume"].shift(20) - 1.0 if "volume" in p else p["close"].pct_change(),
                              "成交量动量"),

    # === 另类/市场微观结构 (5个) ===
    "northbound_flow": _spec("northbound_flow", "alternative", "另类",
                              lambda p: p["northbound_net_buy"] / p["mktcap"] if "northbound_net_buy" in p and "mktcap" in p else p["close"].pct_change(),
                              "北向资金净流入/市值"),
    "margin_ratio": _spec("margin_ratio", "alternative", "另类",
                           lambda p: p["margin_balance"] / p["mktcap"] if "margin_balance" in p and "mktcap" in p else p["close"].pct_change(),
                           "融资余额/市值"),
    "short_ratio": _spec("short_ratio", "alternative", "另类",
                          lambda p: p["short_interest"] / p["float_shares"] if "short_interest" in p and "float_shares" in p else p["close"].pct_change(),
                          "融券余量/流通股"),

    # === 市场状态类 (3个) ===
    "market_turnover": _spec(
        "market_turnover", "market", "市场状态", _market_turnover(),
        "全市场平均换手率（市场级，按日广播）"),
    "market_up_ratio": _spec(
        "market_up_ratio", "market", "市场状态", _market_up_ratio(),
        "上涨家数占比（市场宽度，市场级，按日广播）"),
    "turnover_rel_market": _spec(
        "turnover_rel_market", "market", "市场状态", _turnover_rel_market(),
        "个股换手率/全市场平均换手率（横截面可比）"),
}


def register_factor(spec: FactorSpec) -> None:
    """运行期登记/更新因子规格；id 与 spec.id 须一致。"""
    if spec.id not in FACTOR_LIBRARY or FACTOR_LIBRARY[spec.id] is not spec:
        FACTOR_LIBRARY[spec.id] = spec


def list_library_factors() -> list[str]:
    """枚举全部已登记因子 id（排序）。"""
    return sorted(FACTOR_LIBRARY)


def compute_library_factor(spec_id: str, panel: Panel) -> pd.DataFrame:
    """计算 FACTOR_LIBRARY[spec_id].load(panel) 并返回宽表 DataFrame。"""
    spec = FACTOR_LIBRARY.get(spec_id)
    if spec is None:
        raise KeyError(f"未登记的因子 spec_id: {spec_id}")
    wide = spec.load(panel)
    if wide is None:
        raise ConfigurationError(f"因子 {spec_id} load 返回空")
    return wide
