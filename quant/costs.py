"""P2 Task4 成本模型库：双边费率 fee_for + T+1 纯辅助。"""

import threading

from .instruments import instrument_type

_instrument_type_cache: dict[str, str] = {}
_instrument_type_lock = threading.Lock()


def clear_instrument_type_cache() -> None:
    """Clear the process-level instrument classification cache."""
    with _instrument_type_lock:
        _instrument_type_cache.clear()


def fee_for(amount: float, side: str, policy, code=None) -> float:
    """side: 'buy'|'sell'；卖率优先 policy.fee_rate_sell（None 时回退 policy.fee_rate）；
    结果不低于 policy.min_fee（当 amount>0 时）。"""
    if side == "sell":
        rate = (
            policy.fee_rate_sell
            if getattr(policy, "fee_rate_sell", None) is not None
            else policy.fee_rate
        )
    else:
        rate = policy.fee_rate
    fee = amount * rate
    if amount > 0:
        min_fee = getattr(policy, "min_fee", 0.0)
        if fee < min_fee:
            fee = min_fee
    return round(fee, 6)


def available_to_sell(
    holding: int, today_bought: int, enforce_t1: bool, code: str | None = None
) -> int:
    """返回当日可卖数量。enforce_t1 且非 ETF 时为 holding-today_bought，否则 holding；ETF 恒豁免。"""
    if enforce_t1 and code is not None:
        with _instrument_type_lock:
            instrument = _instrument_type_cache.get(code)
        if instrument is None:
            instrument = instrument_type(code)
            with _instrument_type_lock:
                _instrument_type_cache[code] = instrument
        if instrument != "etf":
            return holding - today_bought
    elif enforce_t1:
        return holding - today_bought
    return holding
