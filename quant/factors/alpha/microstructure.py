"""微观结构信号的日线 OHLCV 代理模板，而非逐笔或盘口因子。"""
from __future__ import annotations

from quant.factors.alpha import AlphaFactor, FactorCategory

MICROSTRUCTURE_FACTORS: list[AlphaFactor] = [
    AlphaFactor("Micro001", "VWAP deviation", "(close - (high + low + close) / 3) / close", FactorCategory.MICROSTRUCTURE, "Close deviation from typical price"),
    AlphaFactor("Micro002", "Amplitude ratio", "(high - low) / close", FactorCategory.MICROSTRUCTURE, "Intraday amplitude"),
    AlphaFactor("Micro003", "Body to range", "(close - open) / (high - low)", FactorCategory.MICROSTRUCTURE, "Candle body share of range"),
    AlphaFactor("Micro004", "Upper shadow", "(high - close) / (high - low)", FactorCategory.MICROSTRUCTURE, "Upper shadow ratio"),
    AlphaFactor("Micro005", "Lower shadow", "(open - low) / (high - low)", FactorCategory.MICROSTRUCTURE, "Lower shadow ratio"),
    AlphaFactor("Micro006", "Gap open", "(open - ts_delta(close, 1)) / ts_delta(close, 1)", FactorCategory.MICROSTRUCTURE, "Overnight gap"),
    AlphaFactor("Micro007", "Volume-weighted close", "close * volume", FactorCategory.MICROSTRUCTURE, "Volume weighted price proxy"),
    AlphaFactor("Micro008", "VWAP momentum", "ts_mean(close * volume, 5) / ts_mean(volume, 5)", FactorCategory.MICROSTRUCTURE, "5-day VWAP"),
    AlphaFactor("Micro009", "VWAP mean reversion", "close / (ts_mean(close * volume, 10) / ts_mean(volume, 10)) - 1", FactorCategory.MICROSTRUCTURE, "Reversion to VWAP"),
    AlphaFactor("Micro010", "Amplitude volatility", "ts_std((high - low) / close, 10)", FactorCategory.MICROSTRUCTURE, "Amplitude volatility"),
    AlphaFactor("Micro011", "Amplitude volume corr", "ts_corr((high - low) / close, volume, 10)", FactorCategory.MICROSTRUCTURE, "Amplitude-volume correlation"),
    AlphaFactor("Micro012", "Order flow imbalance", "(close - open) / (ts_mean(volume, 5) + 1)", FactorCategory.MICROSTRUCTURE, "Signed move per unit volume"),
    AlphaFactor("Micro013", "Volume pressure", "ts_sum(close - open, 5) / (ts_sum(volume, 5) + 1)", FactorCategory.MICROSTRUCTURE, "Cumulative signed move per volume"),
    AlphaFactor("Micro014", "High-low spread rank", "ts_rank((high - low) / close, 20)", FactorCategory.MICROSTRUCTURE, "Amplitude rank"),
    AlphaFactor("Micro015", "Efficiency ratio", "ts_delta(close, 10) / (ts_sum(ts_abs(ts_delta(close, 1)), 10) + 1)", FactorCategory.MICROSTRUCTURE, "Path efficiency"),
    AlphaFactor("Micro016", "Intraday reversal", "-1 * (close - open) / open", FactorCategory.MICROSTRUCTURE, "Intraday reversal proxy"),
    AlphaFactor("Micro017", "Range breakout", "(close - ts_min(low, 20)) / (ts_max(high, 20) - ts_min(low, 20))", FactorCategory.MICROSTRUCTURE, "Position in range"),
    AlphaFactor("Micro018", "Volume clock", "ts_sum(volume, 5) / ts_mean(volume, 60)", FactorCategory.MICROSTRUCTURE, "Short vs long volume"),
    AlphaFactor("Micro019", "Kyle lambda proxy", "ts_abs(ts_delta(close, 1)) / (volume + 1)", FactorCategory.MICROSTRUCTURE, "Price impact per volume"),
    AlphaFactor("Micro020", "Turnover proxy", "volume / ts_mean(volume, 20)", FactorCategory.MICROSTRUCTURE, "Relative turnover"),
    AlphaFactor("Micro021", "Signed volume", "ts_sign(close - open) * volume", FactorCategory.MICROSTRUCTURE, "Signed volume"),
    AlphaFactor("Micro022", "Signed volume momentum", "ts_sum(ts_sign(close - open) * volume, 5)", FactorCategory.MICROSTRUCTURE, "5-day signed volume"),
    AlphaFactor("Micro023", "Range compression", "ts_std((high - low) / close, 5) / ts_std((high - low) / close, 20)", FactorCategory.MICROSTRUCTURE, "Range compression ratio"),
    AlphaFactor("Micro024", "Close location value", "((close - low) - (high - close)) / (high - low)", FactorCategory.MICROSTRUCTURE, "Close location value"),
]

for _factor in MICROSTRUCTURE_FACTORS:
    _factor.source = "ohlcv_proxy"
    _factor.is_proxy = True


def get_microstructure_factors() -> list[AlphaFactor]:
    return list(MICROSTRUCTURE_FACTORS)


__all__ = ["MICROSTRUCTURE_FACTORS", "get_microstructure_factors"]
