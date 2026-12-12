"""量化/ML 只读适配器：投影已算因子截面，禁止在此重算或当交易信号。"""
from __future__ import annotations

from typing import Any


def _code6(symbol: str) -> str:
    digits = "".join(ch for ch in str(symbol or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else digits


def _as_float(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return f


def project_quant_ml(
    symbol: str,
    *,
    factor_values: dict[str, Any] | None = None,
    data_quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """只读投影 ``context.factor_values``；空则 ok=False 并披露缺口。"""
    code = _code6(symbol)
    dq = dict(data_quality or {})
    factors_meta = dq.get("factors") if isinstance(dq.get("factors"), dict) else {}
    raw = dict(factor_values or {})
    values: dict[str, float] = {}
    for name, val in raw.items():
        num = _as_float(val)
        if num is not None:
            values[str(name)] = round(num, 6)

    status = str(factors_meta.get("status") or ("ok" if values else "empty"))
    if not values:
        return {
            "ok": False,
            "symbol": code,
            "factors": {},
            "top": [],
            "gap": "量化因子截面缺失",
            "source_module": "research_context.factors",
            "quality_status": status if status != "ok" else "empty",
            "disclaimer": "因子截面只读投影，非交易指令",
        }

    # 取绝对值较大的前几个做摘要（不解释为买卖）
    ranked = sorted(values.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top = [{"name": n, "value": v} for n, v in ranked[:5]]
    bits = [f"{t['name']}={t['value']}" for t in top[:3]]
    return {
        "ok": True,
        "symbol": code,
        "factors": values,
        "top": top,
        "summary": "因子 " + " · ".join(bits),
        "gap": None,
        "source_module": "research_context.factors",
        "quality_status": "ok",
        "observed_at": str(factors_meta.get("observed_at") or "")[:10],
        "disclaimer": "因子截面只读投影，非交易指令",
    }


__all__ = ["project_quant_ml"]
