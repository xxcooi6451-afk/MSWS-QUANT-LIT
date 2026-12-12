"""参数校准跑批雏形（Stage D）：由样本通道建议 PE/EV 倍数。

不直接改生产 YAML；输出建议 + 须走 C19-1 审批后 promote。
"""
from __future__ import annotations

from typing import Any

from .pe_channel import build_pe_channel


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
        return None if x != x else x
    except (TypeError, ValueError):
        return None


def suggest_pe_bases(
    samples_by_type: dict[str, list[float] | dict[str, Any]],
    current_pe_cfg: dict[str, Any] | None = None,
    *,
    min_samples: int = 5,
) -> dict[str, Any]:
    """按企业类型样本建议 stable/growth/cyclical_base。

    ``samples_by_type`` 例::
        {
          "stable": [15,16,...] 或 {"pe_history": [...]},
          "growth": [...],
          "cyclical": [...],
        }
    """
    cfg = dict(current_pe_cfg or {})
    mapping = {
        "stable": "stable_base",
        "growth": "growth_base",
        "cyclical": "cyclical_base",
        "稳定成熟型": "stable_base",
        "成长制造型": "growth_base",
        "强周期型": "cyclical_base",
    }
    suggestions: dict[str, Any] = {}
    for key, raw in (samples_by_type or {}).items():
        param_key = mapping.get(str(key), None)
        if not param_key:
            continue
        metrics = raw if isinstance(raw, dict) else {"pe_history": raw}
        type_base = _f(cfg.get(param_key))
        ch = build_pe_channel(
            metrics, cfg, type_base_pe=type_base, min_samples=min_samples
        )
        cur = type_base
        sug = _f(ch.get("suggested_base_pe"))
        suggestions[param_key] = {
            "current": cur,
            "suggested": sug,
            "channel_status": ch.get("status"),
            "sample_count": ch.get("sample_count") or ch.get("sample_size"),
            "p25": ch.get("p25"),
            "p50": ch.get("p50"),
            "p75": ch.get("p75"),
            "review_required": True,
        }

    proposed = dict(cfg)
    for k, row in suggestions.items():
        if row.get("suggested") is not None and row.get("channel_status") == "OK":
            proposed[k] = float(row["suggested"])

    return {
        "status": "PASS" if suggestions else "N/A",
        "suggestions": suggestions,
        "proposed_pe_cfg": proposed,
        "calibration_status_if_applied": "sample_calibrated_pending_approval",
        "note": "仅建议；须 propose_parameter_change → 审批 → promote 后方可进生产",
    }


def suggest_ev_ebitda_multiple(
    samples: list[float] | None,
    current_cfg: dict[str, Any] | None = None,
    *,
    min_samples: int = 5,
) -> dict[str, Any]:
    """EV/EBITDA 倍数中位数建议。"""
    cfg = dict(current_cfg or {})
    xs = [float(x) for x in (samples or []) if _f(x) is not None and float(x) > 0]
    cur = _f(cfg.get("multiple") or cfg.get("base_multiple"))
    if len(xs) < min_samples:
        return {
            "status": "INSUFFICIENT",
            "current": cur,
            "suggested": cur,
            "sample_count": len(xs),
            "note": f"样本 n={len(xs)}<{min_samples}",
            "review_required": True,
        }
    ordered = sorted(xs)
    mid = ordered[len(ordered) // 2]
    return {
        "status": "OK",
        "current": cur,
        "suggested": mid,
        "sample_count": len(ordered),
        "proposed_cfg": {**cfg, "multiple": mid, "calibration_status": "sample_calibrated_pending_approval"},
        "review_required": True,
        "note": "中位数建议；未审批不得写入生产参数",
    }


def run_calibration_batch(
    *,
    current_params: dict[str, Any] | None,
    pe_samples_by_type: dict[str, list[float] | dict[str, Any]] | None = None,
    ev_ebitda_samples: list[float] | None = None,
    author: str = "calibrator",
    propose_change: bool = False,
    parameter_version: str | None = None,
    min_samples: int = 5,
) -> dict[str, Any]:
    """跑批：汇总 PE/EV 建议；可选生成 C19-1 PENDING 变更单（不改生产文件）。"""
    params = dict(current_params or {})
    val = dict(params.get("valuation") or {})
    pe_cfg = dict(val.get("pe") or {})
    ev_cfg = dict(val.get("ev_ebitda") or {})

    pe_result = suggest_pe_bases(
        pe_samples_by_type or {}, pe_cfg, min_samples=min_samples
    )
    ev_result = suggest_ev_ebitda_multiple(
        ev_ebitda_samples, ev_cfg, min_samples=min_samples
    )

    before_val = {
        "pe": {k: pe_cfg.get(k) for k in ("stable_base", "growth_base", "cyclical_base", "calibration_status")},
        "ev_ebitda": {
            "multiple": ev_cfg.get("multiple") or ev_cfg.get("base_multiple"),
            "calibration_status": ev_cfg.get("calibration_status"),
        },
    }
    after_pe = dict(pe_result.get("proposed_pe_cfg") or pe_cfg)
    after_ev = dict(ev_cfg)
    if ev_result.get("status") == "OK" and ev_result.get("suggested") is not None:
        after_ev["multiple"] = float(ev_result["suggested"])
        after_ev["calibration_status"] = "sample_calibrated_pending_approval"
    if pe_result.get("status") == "PASS":
        after_pe["calibration_status"] = "sample_calibrated_pending_approval"

    after_val = {"pe": after_pe, "ev_ebitda": after_ev}
    ver = parameter_version or str(
        (params.get("system") or {}).get("parameter_version") or "calibrated.draft"
    )

    change = None
    if propose_change:
        from .param_audit import propose_parameter_change

        change = propose_parameter_change(
            parameter_version=ver,
            before={"valuation": before_val},
            after={"valuation": after_val},
            author=author,
            note="校准跑批建议：PE 分位通道 + EV/EBITDA 中位数；待审批",
        )

    return {
        "schema": "calibration_batch_v1",
        "pe": pe_result,
        "ev_ebitda": ev_result,
        "before_valuation_slice": before_val,
        "after_valuation_slice": after_val,
        "parameter_change": change,
        "note": (
            "建议已生成；"
            + (
                f"已创建变更单 {change.get('change_id')}（PENDING）"
                if change
                else "未创建变更单（propose_change=false）"
            )
            + "；禁止未审批写入生产 YAML"
        ),
    }
