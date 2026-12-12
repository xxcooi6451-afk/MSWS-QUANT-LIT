"""市场量价与流动性（方案第十一章）。

规则（C11-2）：流动性只影响交易风险讨论，绝不改写 P4 / 利润标准化。
C11-1：独立 market_state.liquidity — 成交额、换手近似、参考线与档位。
"""
from __future__ import annotations

from typing import Any

# 未校准参考线（元 / 换手率）；仅交易风险讨论，不进基本面折现
_DEFAULT_AMOUNT_THIN = 5.0e7  # 5,000 万
_DEFAULT_AMOUNT_LIQUID = 2.0e8  # 2 亿
_DEFAULT_TURNOVER_THIN = 0.005  # 0.5%
_DEFAULT_TURNOVER_LIQUID = 0.03  # 3%
_RULE_VERSION = "liquidity-c11-1-2026.12"


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
        if x != x:
            return None
    except (TypeError, ValueError):
        return None
    return x


def _band_from_thresholds(
    value: float | None,
    *,
    thin_below: float,
    liquid_above: float,
) -> str:
    if value is None:
        return "unknown"
    if value < thin_below:
        return "thin"
    if value >= liquid_above:
        return "liquid"
    return "normal"


def _composite_band(amount_band: str, turnover_band: str) -> str:
    """双维合成：取更保守档（thin < normal < liquid）；单维可用则用单维。"""
    order = {"thin": 0, "normal": 1, "liquid": 2}
    scores = []
    if amount_band in order:
        scores.append(order[amount_band])
    if turnover_band in order:
        scores.append(order[turnover_band])
    if not scores:
        return "unknown"
    inv = {0: "thin", 1: "normal", 2: "liquid"}
    return inv[min(scores)]


def _trading_risk_note(band: str) -> str:
    if band == "thin":
        return "成交偏稀，进出成本与冲击成本讨论权重升高；不改基本面价值"
    if band == "liquid":
        return "成交活跃，交易摩擦讨论权重较低；不改基本面价值"
    if band == "normal":
        return "流动性中性；交易风险与基本面分层讨论"
    return "量价不足，流动性档位未知；不改基本面价值"


def build_market_liquidity(
    market: dict[str, Any] | None,
    *,
    float_shares: float | None = None,
    amount_thin_below: float | None = None,
    amount_liquid_above: float | None = None,
    turnover_thin_below: float | None = None,
    turnover_liquid_above: float | None = None,
) -> dict[str, Any]:
    """独立流动性层：成交额、量、换手代理、双维参考线与合成档位。"""
    market = market or {}
    amount = _f(market.get("amount"))
    volume = _f(market.get("volume"))
    amount_avg_20 = _f(market.get("amount_avg_20"))
    volume_avg_20 = _f(market.get("volume_avg_20"))
    close = _f(market.get("close"))

    ref_amt_thin = float(amount_thin_below if amount_thin_below is not None else _DEFAULT_AMOUNT_THIN)
    ref_amt_liq = float(
        amount_liquid_above if amount_liquid_above is not None else _DEFAULT_AMOUNT_LIQUID
    )
    ref_to_thin = float(
        turnover_thin_below if turnover_thin_below is not None else _DEFAULT_TURNOVER_THIN
    )
    ref_to_liq = float(
        turnover_liquid_above if turnover_liquid_above is not None else _DEFAULT_TURNOVER_LIQUID
    )

    turnover = None
    if volume is not None and float_shares and float_shares > 0:
        # volume 通常为手(100股)或股；通达信 day 多为手 → ×100
        shares_traded = volume * 100.0
        turnover = shares_traded / float_shares

    amount_band = _band_from_thresholds(
        amount, thin_below=ref_amt_thin, liquid_above=ref_amt_liq
    )
    turnover_band = _band_from_thresholds(
        turnover, thin_below=ref_to_thin, liquid_above=ref_to_liq
    )
    band = _composite_band(amount_band, turnover_band)

    vs_avg_amount = None
    if amount is not None and amount_avg_20 and amount_avg_20 > 0:
        vs_avg_amount = amount / amount_avg_20

    vs_avg_volume = None
    if volume is not None and volume_avg_20 and volume_avg_20 > 0:
        vs_avg_volume = volume / volume_avg_20

    return {
        "amount": amount,
        "volume": volume,
        "amount_avg_20": amount_avg_20,
        "volume_avg_20": volume_avg_20,
        "turnover_approx": turnover,
        "vs_avg_amount": vs_avg_amount,
        "vs_avg_volume": vs_avg_volume,
        "amount_band": amount_band,
        "turnover_band": turnover_band,
        "liquidity_band": band,
        "reference_lines": {
            "amount_thin_below": ref_amt_thin,
            "amount_liquid_above": ref_amt_liq,
            "turnover_thin_below": ref_to_thin,
            "turnover_liquid_above": ref_to_liq,
            "note": "阈值未样本校准；仅交易风险参考，不改 P4/PE 利润基础",
        },
        "trading_risk_note": _trading_risk_note(band),
        "affects_fundamental_value": False,
        "rule_version": _RULE_VERSION,
        "note": (
            "流动性独立于基本面价值；不修改 P4/PE 利润基础。"
            f" close={close}"
        ),
    }


def assert_liquidity_does_not_touch_profit(
    profit_before: dict[str, Any],
    profit_after: dict[str, Any],
) -> None:
    """测试/运行期断言：流动性模块不得改动利润口径。"""
    keys = ("P1_reported", "P2_deducted", "P3_adjusted", "P4_normalized", "P5_cycle_mid")
    for key in keys:
        if profit_before.get(key) != profit_after.get(key):
            raise AssertionError(f"C11-2 violation: liquidity altered {key}")
