"""
LightGBM 特征工程模块 — 30+因子构造 + 鲁棒化处理
所有因子强制 lag=1，避免未来函数
"""

import numpy as np
import pandas as pd
from scipy import stats

from quant.data.fundamental import FundamentalRecord, FundamentalStore

_REQUIRED_DAILY_COLUMNS = (
    "ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount",
)
_MARKET_NUMERIC_COLUMNS = ("open", "high", "low", "close", "vol", "amount")
_BASIC_VALUE_COLUMNS = (
    "pe", "pe_ttm", "pb", "total_mv", "circ_mv", "float_share", "turnover_rate",
)
_RAW_COLUMNS = frozenset({
    "ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount",
    "pre_close", "change", "pct_chg",
})


def _rolling_return_std(series, window):
    """Calculate rolling standard deviation of simple returns."""
    return series.pct_change().rolling(window).std()


def _is_label_column(column):
    """Recognize common label names when ``_apply_lag`` is used directly."""
    name = column.lower()
    return name in {"label", "target", "y"} or name.startswith(
        ("label_", "target_", "forward_", "future_")
    )


def _last_percentile(values):
    """Percentile of the latest finite observation inside a rolling window."""
    array = np.asarray(values, dtype=float)
    if not array.size or not np.isfinite(array[-1]):
        return np.nan
    finite = array[np.isfinite(array)]
    return stats.percentileofscore(finite, array[-1])


def _rolling_last_percentile(series):
    return series.rolling(252, min_periods=60).apply(_last_percentile)


class FeatureEngineer:
    """A股量化特征工程"""

    def __init__(self, lag=1):
        if isinstance(lag, bool) or not isinstance(lag, (int, np.integer)) or lag < 1:
            raise ValueError("lag must be a positive integer")
        self.lag = int(lag)  # 所有因子至少滞后1日

    def compute_all(self, df_daily, df_basic=None):
        """
        计算全部因子
        df_daily: 日线数据 [ts_code, trade_date, open, high, low, close, vol, amount]
        df_basic: 基础指标 [ts_code, trade_date, pe, pb, total_mv, circ_mv, ...]

        输入行按股票和日期稳定排序，重复 ``(ts_code, trade_date)`` 会被拒绝。
        原始行情和任意命名的输入标签保持不变；估值与流动性源字段也视为
        特征，无论在哪个输入表中提供都会滞后。
        """
        df = self._validate_daily(df_daily)
        input_columns = set(df.columns)
        source_feature_columns = input_columns.intersection(_BASIC_VALUE_COLUMNS)
        protected_columns = input_columns.difference(source_feature_columns)

        # 基础数据先完成 PIT 对齐，后续特征只能看到对齐后的值。
        if df_basic is not None:
            df = self._fundamental_factors(df, df_basic)

        # === 1. 价量类因子 ===
        df = self._price_volume_factors(df)
        # === 2. 技术指标 ===
        df = self._technical_factors(df)
        # === 3. 流动性因子 ===
        df = self._liquidity_factors(df)
        # === 4. 波动率因子 ===
        df = self._volatility_factors(df)
        # === 5. 动量因子 ===
        df = self._momentum_factors(df)
        # === 6. 市场状态 ===
        df = self._market_state_factors(df)

        # 全部滞后1日；原始行情和外部标签不能参与滞后。
        return self._apply_lag(df, protected_columns=protected_columns)

    @staticmethod
    def _validate_daily(df_daily):
        missing = set(_REQUIRED_DAILY_COLUMNS).difference(df_daily.columns)
        if missing:
            raise ValueError(f"Missing daily columns: {sorted(missing)}")
        if df_daily.empty:
            raise ValueError("df_daily must not be empty")

        df = df_daily.copy()
        df["trade_date"] = pd.to_datetime(df["trade_date"], errors="raise")
        if df[["ts_code", "trade_date"]].isna().any().any():
            raise ValueError("ts_code and trade_date must not be missing")
        for column in _MARKET_NUMERIC_COLUMNS:
            df[column] = pd.to_numeric(df[column], errors="raise")
        if np.isinf(df[list(_MARKET_NUMERIC_COLUMNS)].to_numpy(dtype=float)).any():
            raise ValueError("Daily market data must not contain infinite values")
        if df.duplicated(["ts_code", "trade_date"]).any():
            raise ValueError("Duplicate (ts_code, trade_date) rows are not allowed")
        return df.sort_values(
            ["ts_code", "trade_date"], kind="mergesort",
        ).reset_index(drop=True)

    def _price_volume_factors(self, df):
        """价量类因子"""
        for window in [5, 10, 20]:
            # 涨幅
            df[f"ret_{window}d"] = df.groupby("ts_code")["close"].pct_change(window)
            # 绝对价格变化与相对收益率保留不同经济含义。
            df[f"chg_{window}d"] = df.groupby("ts_code")["close"].diff(window)

        # 量比
        df["vol_ratio_5"] = df["vol"] / df.groupby("ts_code")["vol"].transform(
            lambda x: x.rolling(5).mean()
        )
        df["vol_ratio_20"] = df["vol"] / df.groupby("ts_code")["vol"].transform(
            lambda x: x.rolling(20).mean()
        )

        # OBV
        df["price_dir"] = np.sign(df.groupby("ts_code")["close"].diff())
        signed_volume = df["vol"] * df["price_dir"]
        df["obv"] = signed_volume.groupby(df["ts_code"], sort=False).cumsum()
        df["obv_chg_5"] = df.groupby("ts_code")["obv"].pct_change(5)

        # amount/vol 只是原始单位下的比值，不是换手率，也不保证是 VWAP。
        df["amount_per_vol"] = df["amount"] / df["vol"].replace(0, np.nan)
        return self._turnover_factors(df)

    @staticmethod
    def _turnover_factors(df):
        """Build fractional turnover using explicit Tushare units.

        ``vol`` is in lots (100 shares), ``float_share`` is in 10k shares,
        and provider-supplied ``turnover_rate`` is a percentage. The canonical
        ``turnover`` output is a fraction: 0.025 means 2.5%.
        """
        rate = pd.Series(np.nan, index=df.index, dtype=float)
        if "turnover_rate" in df:
            rate = pd.to_numeric(df["turnover_rate"], errors="coerce") / 100.0
        from_float_share = pd.Series(np.nan, index=df.index, dtype=float)
        if "float_share" in df:
            float_share = pd.to_numeric(df["float_share"], errors="coerce")
            valid_share = float_share.where(float_share > 0)
            from_float_share = df["vol"] / (valid_share * 100.0)
        df["turnover"] = rate.fillna(from_float_share)
        df["turnover_rate"] = df["turnover"] * 100.0
        return df

    def _technical_factors(self, df):
        """技术指标因子 — MACD/RSI/布林带"""
        grouped = df.groupby("ts_code", sort=False)
        close = df["close"]

        ema12 = grouped["close"].transform(
            lambda x: x.ewm(span=12, adjust=False).mean()
        )
        ema26 = grouped["close"].transform(
            lambda x: x.ewm(span=26, adjust=False).mean()
        )
        df["macd"] = ema12 - ema26
        df["macd_signal"] = df.groupby("ts_code", sort=False)["macd"].transform(
            lambda x: x.ewm(span=9, adjust=False).mean()
        )
        df["macd_hist"] = df["macd"] - df["macd_signal"]
        df["macd_hist_area"] = df.groupby("ts_code", sort=False)[
            "macd_hist"
        ].transform(lambda x: x.rolling(5).sum())

        delta = grouped["close"].diff()
        gain = delta.where(delta > 0, 0).groupby(df["ts_code"], sort=False)
        loss = (-delta.where(delta < 0, 0)).groupby(df["ts_code"], sort=False)
        for window in (6, 14):
            avg_gain = gain.transform(lambda x, w=window: x.rolling(w).mean())
            avg_loss = loss.transform(lambda x, w=window: x.rolling(w).mean())
            relative_strength = avg_gain / (avg_loss + 1e-10)
            df[f"rsi_{window}"] = 100 - (100 / (1 + relative_strength))
        df["rsi_divergence"] = df["rsi_6"] - df["rsi_14"]

        df["bb_mid"] = grouped["close"].transform(lambda x: x.rolling(20).mean())
        bb_std = grouped["close"].transform(lambda x: x.rolling(20).std())
        df["bb_upper"] = df["bb_mid"] + 2 * bb_std
        df["bb_lower"] = df["bb_mid"] - 2 * bb_std
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]
        df["bb_position"] = (close - df["bb_lower"]) / (
            df["bb_upper"] - df["bb_lower"] + 1e-10
        )

        for window in (5, 10, 20, 60):
            df[f"ma{window}"] = grouped["close"].transform(
                lambda x, w=window: x.rolling(w).mean()
            )
        df["ma_alignment"] = (
            (df["ma5"] > df["ma10"]).astype(int)
            + (df["ma10"] > df["ma20"]).astype(int)
            + (df["ma20"] > df["ma60"]).astype(int)
        )
        return df

    def _liquidity_factors(self, df):
        """流动性因子"""
        # Amihud非流动性指标（越高越不流动）
        df["amihud"] = np.abs(df.groupby("ts_code")["close"].pct_change()) / (
            df["amount"] + 1e-10
        )
        df["amihud_20"] = df.groupby("ts_code")["amihud"].transform(
            lambda x: x.rolling(20).mean()
        )

        # 成交额稳定性
        df["amount_std_20"] = df.groupby("ts_code")["amount"].transform(
            lambda x: x.rolling(20).std()
        )
        df["amount_cv"] = df["amount_std_20"] / (
            df.groupby("ts_code")["amount"].transform(lambda x: x.rolling(20).mean())
            + 1e-10
        )

        return df

    def _volatility_factors(self, df):
        """波动率因子"""
        for window in [5, 20, 60]:
            df[f"volatility_{window}d"] = df.groupby("ts_code")["close"].transform(
                _rolling_return_std, window=window
            )

        # 高低价差
        df["hl_ratio"] = (df["high"] - df["low"]) / (df["close"] + 1e-10)
        df["hl_ratio_20"] = df.groupby("ts_code")["hl_ratio"].transform(
            lambda x: x.rolling(20).mean()
        )

        return df

    def _momentum_factors(self, df):
        """动量因子"""
        # 5/10/20 日简单动量与 ret_*d 完全相同，仅保留独立horizon。
        df["mom_60d"] = df.groupby("ts_code")["close"].pct_change(60)

        # 反转因子（短期反转效应）
        df["reversal_5d"] = -df.groupby("ts_code")["close"].pct_change(5)

        # 动量的稳定性（动量质量）
        df["mom_quality"] = df.groupby("ts_code")["ret_5d"].transform(
            lambda x: x.rolling(20).mean() / (x.rolling(20).std() + 1e-10)
        )
        return df

    def _fundamental_factors(self, df, df_basic):
        """Align daily snapshots or announced records before deriving factors."""
        basic, announced = self._validate_basic(df_basic)
        fields = [c for c in _BASIC_VALUE_COLUMNS if c in basic]
        overlap = set(fields).intersection(df.columns)
        if overlap:
            raise ValueError(
                f"Basic value columns also present in daily data: {sorted(overlap)}"
            )
        if announced:
            aligned = self._align_announced_basic(df, basic)
        else:
            aligned = df.merge(
                basic[["ts_code", "trade_date", *fields]],
                on=["ts_code", "trade_date"],
                how="left",
                sort=False,
                validate="one_to_one",
            )

        for column in ("pe_ttm", "pb", "circ_mv"):
            if column not in aligned:
                aligned[column] = np.nan

        # PE分位数（近1年滚动）
        aligned["pe_percentile_1y"] = aligned.groupby("ts_code")["pe_ttm"].transform(
            _rolling_last_percentile
        )

        # PB分位数
        aligned["pb_percentile_1y"] = aligned.groupby("ts_code")["pb"].transform(
            _rolling_last_percentile
        )

        # 市值对数
        valid_mv = aligned["circ_mv"].where(aligned["circ_mv"] >= 0)
        aligned["log_circ_mv"] = np.log(valid_mv + 1)
        return aligned

    @staticmethod
    def _validate_basic(df_basic):
        missing = {"ts_code", "trade_date"}.difference(df_basic.columns)
        if missing:
            raise ValueError(f"Missing basic columns: {sorted(missing)}")
        fields = [c for c in _BASIC_VALUE_COLUMNS if c in df_basic]
        if not fields:
            raise ValueError("df_basic contains no supported value columns")

        basic = df_basic.copy()
        basic["trade_date"] = pd.to_datetime(basic["trade_date"], errors="raise")
        announce_column = next(
            (c for c in ("announce_date", "ann_date") if c in basic), None,
        )
        statement_style = bool({"end_date", "report_period"}.intersection(basic))
        if statement_style and announce_column is None:
            raise ValueError("Statement-style data requires an announce_date/ann_date")
        if announce_column is not None:
            basic["announce_date"] = pd.to_datetime(
                basic[announce_column], errors="raise",
            )
            if basic["announce_date"].isna().any():
                raise ValueError("announce_date must not be missing")

        if basic[["ts_code", "trade_date"]].isna().any().any():
            raise ValueError("Basic ts_code and trade_date must not be missing")
        for column in fields:
            basic[column] = pd.to_numeric(basic[column], errors="raise")
        if np.isinf(basic[fields].to_numpy(dtype=float)).any():
            raise ValueError("Basic data must not contain infinite values")
        keys = ["ts_code", "trade_date"]
        if announce_column is not None:
            keys.append("announce_date")
        if basic.duplicated(keys).any():
            raise ValueError(f"Duplicate basic rows for keys: {keys}")
        return basic, announce_column is not None

    @staticmethod
    def _align_announced_basic(df, basic):
        fields = [c for c in _BASIC_VALUE_COLUMNS if c in basic]
        basic = basic.sort_values(
            ["ts_code", "announce_date", "trade_date"], kind="mergesort",
        )
        store = FundamentalStore(
            FundamentalRecord(
                symbol=row.ts_code,
                period=row.trade_date.strftime("%Y-%m-%d"),
                announce_date=row.announce_date.strftime("%Y-%m-%d"),
                data={field: getattr(row, field) for field in fields},
            )
            for row in basic.itertuples(index=False)
        )
        calendar = pd.DatetimeIndex(df["trade_date"].unique()).sort_values()
        symbols = sorted(df["ts_code"].unique())
        date_positions = calendar.get_indexer(df["trade_date"])
        symbol_positions = pd.Index(symbols).get_indexer(df["ts_code"])
        aligned = df.copy()
        for field in fields:
            wide = store.to_wide(field, calendar, symbols)
            aligned[field] = wide.to_numpy()[date_positions, symbol_positions]
        return aligned

    def _market_state_factors(self, df):
        """市场状态因子"""
        # 全市场平均换手率
        df["market_turnover"] = df.groupby("trade_date")["turnover"].transform("mean")
        df["turnover_ratio_to_market"] = df["turnover"] / (
            df["market_turnover"] + 1e-10
        )

        # 上涨家数占比；首根K线没有涨跌方向，不应计为下跌。
        price_change = df.groupby("ts_code")["close"].diff()
        is_up = (price_change > 0).astype(float).where(price_change.notna())
        df["up_ratio"] = is_up.groupby(df["trade_date"]).transform("mean")
        return df

    def _apply_lag(self, df, protected_columns=()):
        """强制滞后处理，标签为 T 日，所有特征只能是 T-1 及之前"""
        protected = _RAW_COLUMNS.union(protected_columns)
        factor_cols = [
            c
            for c in df.columns
            if c not in protected and not _is_label_column(c)
        ]
        for col in factor_cols:
            df[col] = df.groupby("ts_code")[col].shift(self.lag)
        return df


if __name__ == "__main__":
    print("✅ FeatureEngineer 模块加载成功")
    print("用法:")
    print("  from feature_engine import FeatureEngineer")
    print("  fe = FeatureEngineer(lag=1)")
    print("  df_features = fe.compute_all(df_daily, df_basic)")
