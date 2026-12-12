"""另类信号的 OHLCV 代理模板，而非真实另类数据因子。"""
from __future__ import annotations

from quant.factors.alpha import AlphaFactor, FactorCategory

ALTERNATIVE_FACTORS: list[AlphaFactor] = [
    AlphaFactor("Alt001", "Earnings surprise proxy", "ts_delta(close, 5) / (ts_std(close, 20) + 1)", FactorCategory.ALTERNATIVE, "Post-announcement drift proxy"),
    AlphaFactor("Alt002", "Earnings momentum", "ts_rank(ts_delta(close, 20), 60)", FactorCategory.ALTERNATIVE, "Long-horizon earnings momentum"),
    AlphaFactor("Alt003", "Analyst revision proxy", "ts_mean(ts_delta(close, 1), 5) / (ts_std(ts_delta(close, 1), 20) + 1)", FactorCategory.ALTERNATIVE, "Smoothed revision proxy"),
    AlphaFactor("Alt004", "Analyst upgrade drift", "ts_rank(ts_mean(ts_delta(close, 1), 10), 60)", FactorCategory.ALTERNATIVE, "Upgrade drift proxy"),
    AlphaFactor("Alt005", "News sentiment proxy", "ts_sign(ts_delta(close, 1)) * ts_rank(volume, 20)", FactorCategory.ALTERNATIVE, "Sentiment-times-attention proxy"),
    AlphaFactor("Alt006", "News attention spike", "volume / (ts_mean(volume, 20) + 1)", FactorCategory.ALTERNATIVE, "Volume attention spike"),
    AlphaFactor("Alt007", "Fund flow proxy", "ts_sign(close - open) * volume / (ts_mean(volume, 20) + 1)", FactorCategory.ALTERNATIVE, "Signed flow proxy"),
    AlphaFactor("Alt008", "Net inflow momentum", "ts_sum(ts_sign(close - open) * volume, 10)", FactorCategory.ALTERNATIVE, "10-day net inflow"),
    AlphaFactor("Alt009", "Northbound flow proxy", "ts_corr(close, volume, 10) * ts_rank(volume, 20)", FactorCategory.ALTERNATIVE, "Foreign flow proxy"),
    AlphaFactor("Alt010", "Retail crowding proxy", "-1 * ts_rank(volume / ts_mean(volume, 60), 20)", FactorCategory.ALTERNATIVE, "Retail crowding reversal"),
    AlphaFactor("Alt011", "Sentiment reversal", "-1 * ts_rank(ts_delta(close, 1), 20)", FactorCategory.ALTERNATIVE, "Short-term sentiment reversal"),
    AlphaFactor("Alt012", "Sentiment dispersion", "ts_std(ts_delta(close, 1), 10) / (ts_std(ts_delta(close, 1), 60) + 0.000000001)", FactorCategory.ALTERNATIVE, "Cross-regime dispersion proxy"),
    AlphaFactor("Alt013", "Search interest proxy", "ts_rank(volume, 60)", FactorCategory.ALTERNATIVE, "Search interest proxy"),
    AlphaFactor("Alt014", "Supply-chain momentum", "ts_rank(ts_mean(close, 20) / ts_mean(close, 60) - 1, 40)", FactorCategory.ALTERNATIVE, "Supply-chain momentum"),
    AlphaFactor("Alt015", "ESG drift proxy", "ts_mean(ts_delta(close, 1), 60) / (ts_std(ts_delta(close, 1), 120) + 0.000000001)", FactorCategory.ALTERNATIVE, "Slow drift proxy"),
    AlphaFactor("Alt016", "Event-window jump", "ts_max(ts_abs(ts_delta(close, 1)), 5) / (ts_std(ts_delta(close, 1), 60) + 0.000000001)", FactorCategory.ALTERNATIVE, "Event jump magnitude"),
]

for _factor in ALTERNATIVE_FACTORS:
    _factor.source = "ohlcv_proxy"
    _factor.is_proxy = True


def get_alternative_factors() -> list[AlphaFactor]:
    return list(ALTERNATIVE_FACTORS)


__all__ = ["ALTERNATIVE_FACTORS", "get_alternative_factors"]
