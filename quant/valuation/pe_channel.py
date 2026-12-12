"""历史/可比 PE 通道（Stage C）。

样本不足不强行改倍数；挂通道并标 REVIEW_REQUIRED。
"""
from __future__ import annotations

from typing import Any


def _f(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if x != x else x


def _clean_series(raw: Any) -> list[float]:
    if raw is None:
        return []
    if isinstance(raw, (int, float)):
        x = _f(raw)
        return [x] if x is not None and x > 0 else []
    out: list[float] = []
    for item in raw if isinstance(raw, (list, tuple)) else []:
        if isinstance(item, dict):
            x = _f(item.get("pe") or item.get("value") or item.get("ttm_pe"))
        else:
            x = _f(item)
        if x is not None and x > 0:
            out.append(x)
    return out


def _percentile(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * max(0.0, min(1.0, p))
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def collect_pe_samples(
    metrics: dict[str, Any] | None,
    pe_cfg: dict[str, Any] | None = None,
) -> list[float]:
    m = metrics or {}
    cfg = pe_cfg or {}
    hist = _clean_series(
        m.get("pe_history") or m.get("historical_pe") or cfg.get("pe_history")
    )
    peers = _clean_series(
        m.get("peer_pe")
        or m.get("comparable_pe")
        or m.get("peer_samples")
        or cfg.get("peer_pe")
        or cfg.get("peer_samples")
        or cfg.get("comparable_pe")
    )
    cur = _f(
        m.get("pe_ttm")
        or m.get("current_pe")
        or m.get("pe")
        or m.get("pe_ratio")
    )
    out = list(hist)
    for x in peers:
        if x not in out:
            out.append(x)
    if cur is not None and cur not in out:
        out.append(cur)
    return out


def _suggested_base_pe(type_base: float | None, p50: float | None) -> float:
    if type_base and type_base > 0 and p50 is not None:
        return 0.5 * float(p50) + 0.5 * float(type_base)
    if p50 is not None:
        return p50
    if type_base and type_base > 0:
        return type_base
    return 0.0


def build_pe_channel(
    metrics: dict[str, Any] | None,
    pe_cfg: dict[str, Any] | None = None,
    *,
    type_base_pe: float | None = None,
    min_samples: int | None = None,
) -> dict[str, Any]:
    """从历史/可比样本构建 PE 通道。"""
    m = metrics or {}
    cfg = pe_cfg or {}
    hist = _clean_series(
        m.get("pe_history") or m.get("historical_pe") or cfg.get("pe_history")
    )
    peers = _clean_series(
        m.get("peer_pe")
        or m.get("comparable_pe")
        or m.get("peer_samples")
        or cfg.get("peer_pe")
        or cfg.get("peer_samples")
        or cfg.get("comparable_pe")
    )
    current = _f(
        m.get("pe_ttm") or m.get("current_pe") or m.get("pe") or m.get("pe_ratio")
    )
    sample = collect_pe_samples(m, cfg)
    source = "historical" if hist else ("peer" if peers else ("current" if sample else None))
    min_n = int(
        min_samples if min_samples is not None else cfg.get("channel_min_samples", 5)
    )
    calib = str(cfg.get("calibration_status") or "uncalibrated")
    type_base = _f(type_base_pe)

    if not sample or len(sample) < min_n:
        return {
            "status": "INSUFFICIENT" if sample else "N/A",
            "reason": (
                f"历史/可比 PE 样本不足（n={len(sample)}<{min_n}）"
                if sample
                else "缺历史/可比 PE 样本，通道未校准"
            ),
            "sample_size": len(sample),
            "sample_count": len(sample),
            "min_samples": min_n,
            "samples": sample,
            "source": source,
            "type_base_pe": type_base,
            "suggested_base_pe": type_base,
            "p25": None,
            "p50": None,
            "p75": None,
            "calibration_status": calib,
            "review_required": True,
            "note": (
                f"样本不足 n={len(sample)}<{min_n}；沿用类型占位倍数，REVIEW_REQUIRED"
                if sample
                else "缺历史/可比 PE 样本，通道未校准"
            ),
        }

    ordered = sorted(sample)
    p10 = _percentile(ordered, 0.10)
    p25 = _percentile(ordered, 0.25)
    p50 = _percentile(ordered, 0.50)
    p75 = _percentile(ordered, 0.75)
    p90 = _percentile(ordered, 0.90)
    current_pct = None
    if current is not None and ordered:
        below = sum(1 for x in ordered if x <= current)
        current_pct = below / len(ordered)

    suggested = _suggested_base_pe(type_base, p50)

    return {
        "status": "OK",
        "source": source,
        "sample_size": len(ordered),
        "sample_count": len(ordered),
        "min_samples": min_n,
        "samples": ordered,
        "p10": p10,
        "p25": p25,
        "p50": p50,
        "median": p50,
        "p75": p75,
        "p90": p90,
        "current_pe": current,
        "current_percentile": current_pct,
        "type_base_pe": type_base,
        "suggested_base_pe": suggested,
        "band": {"low": p25, "base": p50, "high": p75},
        "calibration_status": calib,
        "review_required": calib in ("uncalibrated", "none", ""),
        "note": (
            f"PE 通道来源={source}，n={len(ordered)}；"
            f"p25/p50/p75={p25}/{p50}/{p75}；建议 base={suggested}；"
            f"校准态={calib}"
        ),
    }


def enrich_pe_with_channel(
    pe_model: dict[str, Any],
    channel: dict[str, Any] | None,
    *,
    adopt_median: bool = False,
    use_suggested: bool | None = None,
) -> dict[str, Any]:
    """把通道挂到 PE 模型；可选按建议 base 缩放情景。"""
    if use_suggested is not None:
        adopt_median = use_suggested
    if not pe_model or pe_model.get("status") != "PASS":
        return pe_model
    out = dict(pe_model)
    ch = channel or {}
    out["pe_channel"] = ch
    if ch.get("review_required"):
        out["review_required"] = True
        out["review_flag"] = "REVIEW_REQUIRED"
        if out.get("applicability") == "A":
            out["applicability"] = "B"
    if ch.get("status") not in ("OK", "PASS"):
        note = out.get("note") or ""
        extra = ch.get("note") or "缺历史/可比 PE 通道，倍数仍为参数占位"
        out["note"] = f"{note}；{extra}" if note else extra
        return out

    med = _f(ch.get("suggested_base_pe") or ch.get("median") or ch.get("p50"))
    if adopt_median and med is not None and med > 0:
        scenarios = dict(out.get("scenarios") or {})
        base_old = float((scenarios.get("base") or {}).get("pe") or 0)
        scale = (med / base_old) if base_old > 0 else 1.0
        for name, row in list(scenarios.items()):
            row = dict(row)
            pe = float(row.get("pe") or med)
            row["pe"] = med if name == "base" else pe * scale
            profit = float(row.get("profit") or 0.0)
            row["equity_value"] = row["pe"] * profit
            scenarios[name] = row
        out["scenarios"] = scenarios
        out["equity_value"] = (scenarios.get("base") or {}).get("equity_value")
        out["parameter_source"] = (
            str(out.get("parameter_source") or "") + "+pe_channel"
        )
        out["note"] = (
            (out.get("note") or "")
            + f"；已按通道建议缩放 PE（suggested={med:.1f}）"
        ).lstrip("；")
    else:
        note = out.get("note") or ""
        n = ch.get("sample_size") or ch.get("sample_count")
        extra = f"历史/可比通道可用（n={n}，中位={med}）；未自动改倍数"
        out["note"] = f"{note}；{extra}" if note else extra
    return out


def apply_channel_to_pe_model(
    pe_model: dict[str, Any],
    channel: dict[str, Any],
    *,
    use_suggested: bool = False,
) -> dict[str, Any]:
    """兼容别名。"""
    return enrich_pe_with_channel(pe_model, channel, use_suggested=use_suggested)
