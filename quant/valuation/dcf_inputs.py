"""正式 DCF 输入解析（阶段 E）：CAPEX / ΔNWC / DA / 净债务。

规则：
- 不发明法定或预测代理值冒充正式输入
- 仅从：显式 inputs → 人工 CONFIRMED 台账 → CORE 三表 → 行内已知键 提取
- 缺 CAPEX 或 ΔNWC → 保留缺失，由 dcf_formal 输出 N/A
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]


def _manual_dir() -> Path:
    raw = os.environ.get("VIBE_VALUATION_DCF_INPUTS_DIR", "").strip()
    return Path(raw) if raw else (_ROOT / "home" / "data" / "valuation" / "dcf_inputs")

_CAPEX_KEYS = (
    "capex",
    "购建固定资产、无形资产和其他长期资产支付的现金",
    "购建固定资产等支付的现金",
    "资本支出",
)
_DA_KEYS = ("da", "depreciation", "折旧摊销", "固定资产折旧、油气资产折耗、生产性生物资产折旧")
_CASH_KEYS = ("cash", "货币资金", "现金及现金等价物")
_DEBT_KEYS = ("total_debt", "interest_bearing_debt", "有息负债", "短期借款", "长期借款")
_NWC_KEYS = ("nwc", "net_working_capital", "营运资本")
_AR_KEYS = ("ar", "accounts_receivable", "应收账款")
_INV_KEYS = ("inventory", "存货")
_AP_KEYS = ("ap", "accounts_payable", "应付账款")


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def _pick(mapping: dict[str, Any] | None, keys: tuple[str, ...]) -> float | None:
    if not mapping:
        return None
    for k in keys:
        if k in mapping:
            v = _f(mapping.get(k))
            if v is not None:
                return v
    return None


def _code6(symbol: str) -> str:
    digits = "".join(ch for ch in str(symbol or "") if ch.isdigit())[-6:]
    return digits if len(digits) == 6 else ""


def manual_dcf_inputs_path(symbol: str) -> Path:
    d = _manual_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{_code6(symbol)}.json"


def load_manual_dcf_inputs(symbol: str) -> dict[str, Any]:
    """人工 DCF 输入台账：仅 review_status=CONFIRMED 生效。"""
    code = _code6(symbol)
    path = manual_dcf_inputs_path(code) if code else None
    empty = {"code": code, "status": "empty", "fields": {}, "path": str(path or "")}
    if not code or not path or not path.is_file():
        return empty
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("read dcf inputs failed: %s", path)
        return {**empty, "status": "error"}
    fields: dict[str, Any] = {}
    for item in data.get("items") or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("review_status") or "").upper() != "CONFIRMED":
            continue
        key = str(item.get("field") or item.get("key") or "").strip()
        val = _f(item.get("value"))
        if key and val is not None:
            fields[key] = val
            fields[f"{key}__source"] = item.get("source") or "manual_confirmed"
    return {
        "code": code,
        "status": "ok",
        "fields": fields,
        "path": str(path),
        "note": data.get("note") or "",
    }


def _nwc_from_components(src: dict[str, Any] | None) -> float | None:
    if not src:
        return None
    direct = _pick(src, _NWC_KEYS)
    if direct is not None:
        return direct
    ar = _pick(src, _AR_KEYS)
    inv = _pick(src, _INV_KEYS)
    ap = _pick(src, _AP_KEYS)
    if ar is None and inv is None and ap is None:
        return None
    return (ar or 0.0) + (inv or 0.0) - (ap or 0.0)


def _delta_nwc_from_periods(
    latest: dict[str, Any] | None, prior: dict[str, Any] | None
) -> tuple[float | None, str]:
    n_latest = _nwc_from_components(latest)
    n_prior = _nwc_from_components(prior)
    if n_latest is None or n_prior is None:
        return None, ""
    return n_latest - n_prior, "nwc_latest - nwc_prior"


def _set_input(
    out: dict[str, Any],
    trace: dict[str, Any],
    field: str,
    value: float | None,
    source: str,
) -> None:
    if value is None or _f(out.get(field)) is not None:
        return
    out[field] = value
    trace["filled"][field] = {"value": value, "source": source}


def _apply_manual_inputs(
    out: dict[str, Any], trace: dict[str, Any], symbol: str
) -> None:
    manual = load_manual_dcf_inputs(symbol)
    for key in ("capex", "delta_nwc", "da", "nopat", "fcff", "cash", "total_debt", "net_debt"):
        if key in (manual.get("fields") or {}):
            _set_input(out, trace, key, _f(manual["fields"][key]), "manual_confirmed")


def _apply_core_inputs(
    out: dict[str, Any],
    trace: dict[str, Any],
    snap: dict[str, Any],
    latest_balance: dict[str, Any] | None,
    prior_balance: dict[str, Any] | None,
) -> None:
    _set_input(out, trace, "capex", _f(snap.get("capex")), "core_db.cashflow.capex")
    _set_input(out, trace, "da", _f(snap.get("da")), "core_db.cashflow.da")
    _set_input(out, trace, "cfo", _f(snap.get("cfo")), "core_db.cashflow.cfo")
    _set_input(out, trace, "cash", _f(snap.get("cash")), "core_db.balance.cash")
    _set_input(
        out, trace, "total_debt", _f(snap.get("total_debt")), "core_db.balance.total_debt"
    )
    if _f(snap.get("delta_nwc")) is not None:
        _set_input(out, trace, "delta_nwc", _f(snap.get("delta_nwc")), "core_db.delta_nwc")
    elif _f(out.get("delta_nwc")) is None:
        delta, how = _delta_nwc_from_periods(
            snap.get("balance_latest") or latest_balance,
            snap.get("balance_prior") or prior_balance,
        )
        if delta is not None:
            _set_input(
                out, trace, "delta_nwc", delta,
                f"core_db.{how}" if how else "core_db.nwc_delta",
            )


def _apply_alias_inputs(
    out: dict[str, Any],
    trace: dict[str, Any],
    latest_balance: dict[str, Any] | None,
    prior_balance: dict[str, Any] | None,
) -> None:
    _set_input(out, trace, "capex", _pick(out, _CAPEX_KEYS), "inputs_alias.capex")
    _set_input(out, trace, "da", _pick(out, _DA_KEYS), "inputs_alias.da")
    _set_input(out, trace, "cash", _pick(out, _CASH_KEYS), "inputs_alias.cash")
    _set_input(out, trace, "total_debt", _pick(out, _DEBT_KEYS), "inputs_alias.debt")
    if _f(out.get("delta_nwc")) is None:
        delta, how = _delta_nwc_from_periods(
            latest_balance or out.get("balance_latest"),
            prior_balance or out.get("balance_prior"),
        )
        if delta is not None:
            _set_input(out, trace, "delta_nwc", delta, how or "balance_delta")


def _derive_net_debt(out: dict[str, Any], trace: dict[str, Any]) -> None:
    if _f(out.get("net_debt")) is not None:
        return
    cash = _f(out.get("cash"))
    debt = _f(out.get("total_debt"))
    if cash is not None or debt is not None:
        _set_input(
            out, trace, "net_debt", (debt or 0.0) - (cash or 0.0), "derived.debt-cash"
        )


def resolve_dcf_formal_inputs(
    inputs: dict[str, Any],
    *,
    symbol: str | None = None,
    core_snapshot: dict[str, Any] | None = None,
    prior_balance: dict[str, Any] | None = None,
    latest_balance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """解析并回填正式 DCF 组件；返回新 inputs（含 dcf_input_trace）。"""
    out = dict(inputs or {})
    trace: dict[str, Any] = {"schema": "dcf_input_trace_v1", "filled": {}, "missing": []}

    _apply_manual_inputs(out, trace, symbol or out.get("symbol") or "")

    # 2) CORE 快照
    snap = core_snapshot or out.get("core_db_snapshot") or {}
    if isinstance(snap, dict) and snap:
        _apply_core_inputs(out, trace, snap, latest_balance, prior_balance)

    # 3) 行内别名（AkShare/缓存 raw 已映射到 inputs）
    _apply_alias_inputs(out, trace, latest_balance, prior_balance)

    # 净债务可由现金/有息负债推导（桥接可选，不阻断 FCFF）
    _derive_net_debt(out, trace)

    for req in ("capex", "delta_nwc"):
        if _f(out.get(req)) is None and _f(out.get("fcff")) is None:
            trace["missing"].append(req)

    out["dcf_input_trace"] = trace
    return out
