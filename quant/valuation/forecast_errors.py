"""预测误差与分组指标（C16-2）。

输入为「预测 vs 事后实际」记录列表；PIT 不完整样本不得进入 STRICT 集（C16-3）。
"""
from __future__ import annotations

from typing import Any


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
        return None if x != x else x
    except (TypeError, ValueError):
        return None


def _abs_pct_error(pred: float, actual: float) -> float | None:
    if actual == 0:
        return None
    return abs(pred - actual) / abs(actual)


def filter_records(
    records: list[dict[str, Any]],
    *,
    tier: str = "STRICT",
) -> list[dict[str, Any]]:
    """按回测资格过滤。STRICT 排除 PIT 不完整。"""
    out: list[dict[str, Any]] = []
    for r in records or []:
        elig = str(r.get("backtest_eligibility") or r.get("tier") or "")
        pit = str(r.get("pit_status") or "")
        if tier == "STRICT":
            if elig == "EXCLUDED_PIT_INCOMPLETE" or pit not in ("", "PIT_OK"):
                if pit and pit != "PIT_OK":
                    continue
            if elig and elig.startswith("EXCLUDED"):
                continue
            if elig == "LOOSE":
                continue
        out.append(r)
    return out


def compute_point_errors(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """逐条：预测利润 vs 实际 → 误差、APE。"""
    rows: list[dict[str, Any]] = []
    for r in records or []:
        pred = _f(r.get("predicted") or r.get("forecast_np") or r.get("pred_profit"))
        actual = _f(r.get("actual") or r.get("realized_np") or r.get("actual_profit"))
        if pred is None or actual is None:
            rows.append(
                {
                    **{k: r.get(k) for k in ("symbol", "asof", "bucket", "horizon")},
                    "status": "N/A",
                    "reason": "缺 predicted/actual",
                }
            )
            continue
        err = pred - actual
        ape = _abs_pct_error(pred, actual)
        rows.append(
            {
                "symbol": r.get("symbol"),
                "asof": r.get("asof") or r.get("valuation_date"),
                "bucket": r.get("bucket") or "ALL",
                "horizon": r.get("horizon") or "Y1",
                "predicted": pred,
                "actual": actual,
                "error": err,
                "ape": ape,
                "status": "OK",
            }
        )
    return rows


def summarize_errors(
    point_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """整体 + 按 bucket / horizon 分组的 MAE、MAPE、Bias。"""
    ok = [r for r in point_rows if r.get("status") == "OK"]
    if not ok:
        return {
            "status": "N/A",
            "n": 0,
            "reason": "无有效误差样本",
            "overall": {},
            "by_bucket": {},
            "by_horizon": {},
        }

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        mae = sum(abs(float(r["error"])) for r in rows) / n
        biases = [float(r["error"]) for r in rows]
        bias = sum(biases) / n
        apes = [float(r["ape"]) for r in rows if r.get("ape") is not None]
        mape = (sum(apes) / len(apes)) if apes else None
        return {
            "n": n,
            "mae": mae,
            "bias": bias,
            "mape": mape,
        }

    by_bucket: dict[str, Any] = {}
    by_horizon: dict[str, Any] = {}
    for r in ok:
        by_bucket.setdefault(str(r.get("bucket") or "ALL"), []).append(r)
        by_horizon.setdefault(str(r.get("horizon") or "Y1"), []).append(r)

    return {
        "status": "PASS",
        "n": len(ok),
        "overall": _agg(ok),
        "by_bucket": {k: _agg(v) for k, v in sorted(by_bucket.items())},
        "by_horizon": {k: _agg(v) for k, v in sorted(by_horizon.items())},
        "note": "MAPE 在 actual=0 时跳过该点；STRICT 集已由 filter_records 隔离",
    }


def evaluate_forecast_errors(
    records: list[dict[str, Any]],
    *,
    tier: str = "STRICT",
) -> dict[str, Any]:
    """端到端：过滤 → 逐点 → 汇总。"""
    filtered = filter_records(records, tier=tier)
    points = compute_point_errors(filtered)
    summary = summarize_errors(points)
    return {
        "tier": tier,
        "input_n": len(records or []),
        "used_n": len(filtered),
        "excluded_n": len(records or []) - len(filtered),
        "points": points,
        "summary": summary,
    }
