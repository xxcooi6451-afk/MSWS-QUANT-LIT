"""数据勾稽与一致性检查（方案第四章 C4-2）。"""
from __future__ import annotations

from typing import Any


def _f(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if x != x:  # NaN check
        return None
    return x


def _balance_sheet_check(metrics: dict[str, Any]) -> dict[str, Any]:
    debt = _f(metrics.get("debt_to_asset"))
    equity_share = _f(metrics.get("equity_to_asset_pct"))
    if debt is not None and equity_share is not None:
        total = debt + equity_share
        if abs(total - 100.0) > 5.0:
            return {
                "check_id": "BS_IDENTITY",
                "severity": "WARN",
                "title": "资产负债率与股东权益比率勾稽偏离",
                "evidence": (
                    f"资产负债率({debt:.1f})+股东权益比率({equity_share:.1f})"
                    f"={total:.1f}，偏离 100 超过 5pp"
                ),
            }
        return {
            "check_id": "BS_IDENTITY",
            "severity": "INFO",
            "title": "资产负债结构勾稽通过",
            "evidence": f"负债%+权益%={total:.1f}",
        }
    return {
        "check_id": "BS_IDENTITY",
        "severity": "INFO",
        "title": "资产负债勾稽跳过",
        "evidence": "缺资产负债率或股东权益比率",
    }


def _cashflow_check(metrics: dict[str, Any], np_parent: float | None) -> dict[str, Any]:
    cfo_np = _f(metrics.get("cfo_to_np_pct"))
    if cfo_np is not None and np_parent is not None and np_parent > 0:
        if cfo_np < 30:
            return {
                "check_id": "CFO_VS_NP",
                "severity": "HOLD",
                "title": "经营现金流与净利润严重背离",
                "evidence": (
                    f"CFO/净利润={cfo_np:.1f}% < 30%，"
                    "利润现金含量过低（待校准阈值）"
                ),
            }
        if cfo_np < 50:
            return {
                "check_id": "CFO_VS_NP",
                "severity": "WARN",
                "title": "经营现金流与净利润背离",
                "evidence": f"CFO/净利润={cfo_np:.1f}% < 50%",
            }
        return {
            "check_id": "CFO_VS_NP",
            "severity": "INFO",
            "title": "现金流利润勾稽可接受",
            "evidence": f"CFO/净利润={cfo_np:.1f}%",
        }
    return {
        "check_id": "CFO_VS_NP",
        "severity": "INFO",
        "title": "现金流利润勾稽跳过",
        "evidence": "缺 CFO/净利润 比率或利润",
    }


def _market_cap_check(
    metrics: dict[str, Any], np_parent: float | None
) -> list[dict[str, Any]]:
    # 总资产与市值粗检（可选）：市值远大于总资产且无利润 → WARN
    total_assets = _f(metrics.get("total_assets"))
    mcap = _f(metrics.get("market_cap") or metrics.get("market_cap_total"))
    if total_assets and mcap and total_assets > 0:
        pb_proxy = mcap / total_assets
        if pb_proxy > 15 and (np_parent is None or np_parent <= 0):
            return [{
                "check_id": "MCAP_VS_ASSETS",
                "severity": "WARN",
                "title": "市值相对总资产极高且盈利弱",
                "evidence": f"市值/总资产≈{pb_proxy:.1f}x",
            }]
    return []


def run_consistency_checks(metrics: dict[str, Any]) -> dict[str, Any]:
    """最小勾稽集：资产负债结构、现金流与利润背离。

    返回 findings；severity 为 INFO/WARN/HOLD。
    """
    np_parent = _f(metrics.get("np_parent"))
    findings = [
        _balance_sheet_check(metrics),
        _cashflow_check(metrics, np_parent),
        *_market_cap_check(metrics, np_parent),
    ]

    severities = {f["severity"] for f in findings}
    if "HOLD" in severities:
        status = "HOLD"
    elif "WARN" in severities:
        status = "WARN"
    else:
        status = "PASS"

    return {
        "status": status,
        "findings": findings,
        "note": "勾稽阈值为待校准占位，不自动生成买卖结论",
    }


def apply_checks_to_data_quality(
    data_quality: dict[str, Any],
    checks: dict[str, Any],
) -> dict[str, Any]:
    """将勾稽结果并入 data_quality（只追加 warnings，可抬升 HOLD）。"""
    dq = dict(data_quality or {})
    warnings = list(dq.get("warnings") or [])
    for finding in checks.get("findings") or []:
        sev = finding.get("severity")
        if sev in ("WARN", "HOLD"):
            msg = f"勾稽{sev}:{finding.get('title')} — {finding.get('evidence')}"
            if msg not in warnings:
                warnings.append(msg)
    dq["warnings"] = warnings
    # 抬升状态：HOLD > WARN > 原状态
    cur = str(dq.get("status") or "PASS")
    chk = str(checks.get("status") or "PASS")
    order = {"PASS": 0, "WARN": 1, "HOLD": 2, "REJECT": 3}
    if order.get(chk, 0) > order.get(cur, 0):
        dq["status"] = chk
    dq["consistency_checks"] = checks
    return dq
