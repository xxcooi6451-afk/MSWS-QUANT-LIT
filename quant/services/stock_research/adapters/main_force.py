"""主力行为适配器：规则输出，强制 NOT_REAL_INTENT。

优先走 StockDB 多周期；研究日线仅作降级输入，禁止用空分钟线堵死多周期加载。
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

INTENT_FLAG = "NOT_REAL_INTENT"


def _code6(symbol: str) -> str:
    digits = "".join(ch for ch in str(symbol or "") if ch.isdigit())
    return digits[-6:] if len(digits) >= 6 else digits


def _tf_digest(timeframes: dict[str, Any] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for tf, row in dict(timeframes or {}).items():
        if not isinstance(row, dict):
            continue
        if row.get("status") != "ok":
            continue
        beh = str(row.get("behavior") or "")
        if beh:
            out[str(tf)] = beh
    return out


def _layer_status(layers: dict[str, Any] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, row in dict(layers or {}).items():
        if isinstance(row, dict):
            out[str(name)] = str(row.get("status") or "unknown")
        else:
            out[str(name)] = "unknown"
    return out


def _layer_digest(layers: dict[str, Any] | None) -> dict[str, str]:
    """与个股分析页同口径的一行摘要（资金/换手/语境/微观）。"""
    layers = dict(layers or {})
    out: dict[str, str] = {}

    cf = layers.get("capital_flow") if isinstance(layers.get("capital_flow"), dict) else {}
    if cf.get("status") == "ok":
        bits = [f"连续+{cf.get('main_pos_streak') or 0}日"]
        if cf.get("mrs_proxy") is not None:
            bits.append(f"MRS{cf['mrs_proxy']}")
        if cf.get("fund_accel") is not None:
            bits.append(f"加速{cf['fund_accel']}")
        if cf.get("jumbo_share") is not None:
            bits.append(f"超大{cf['jumbo_share']}")
        div = cf.get("price_fund_div")
        if div and div != "none":
            bits.append(str(div))
        if cf.get("retail_driven"):
            bits.append("小单驱动")
        out["capital"] = " ".join(str(b) for b in bits)

    tc = layers.get("turnover_chip") if isinstance(layers.get("turnover_chip"), dict) else {}
    if tc.get("status") == "ok":
        bits = [str(tc["turnover"]) if tc.get("turnover") is not None else "—"]
        if tc.get("float_mv_bucket"):
            bits.append(str(tc["float_mv_bucket"]))
        if tc.get("climax_turnover"):
            bits.append("天量")
        if tc.get("amt_price_div"):
            bits.append("量价背离")
        if tc.get("dry_up"):
            bits.append("缩量")
        if tc.get("amplitude_stress"):
            bits.append("振幅压")
        out["turnover"] = "/".join(bits)

    cx = layers.get("context") if isinstance(layers.get("context"), dict) else {}
    if cx.get("status") and cx.get("status") != "empty":
        bits = []
        if cx.get("near_limit"):
            bits.append("近涨停")
        if cx.get("lb_stage") and cx.get("lb_stage") != "none":
            bits.append(f"连板{cx['lb_stage']}")
        elif cx.get("zt_recent"):
            bits.append(f"涨停史{cx['zt_recent']}")
        if cx.get("theme_heat") is not None:
            bits.append(f"热度{cx['theme_heat']}")
        if cx.get("board_rank_pct") is not None:
            bits.append(f"板块分位{cx['board_rank_pct']}")
        if cx.get("theme_fund_flow") is not None:
            tf = cx["theme_fund_flow"]
            bits.append(f"题材资{'+' if isinstance(tf, (int, float)) and tf > 0 else ''}{tf}")
        if cx.get("theme_summary"):
            bits.append(str(cx["theme_summary"])[:24])
        if bits:
            out["context"] = " / ".join(str(b) for b in bits)

    micro = layers.get("microstructure") if isinstance(layers.get("microstructure"), dict) else {}
    st = str(micro.get("status") or "")
    if st == "ok":
        mb = []
        if micro.get("sweep_buy"):
            mb.append("扫买")
        if micro.get("dump_sell"):
            mb.append("砸盘")
        if micro.get("auction_strong"):
            mb.append("竞价强")
        if micro.get("auction_weak"):
            mb.append("竞价弱")
        if micro.get("billboard_bias") and micro.get("billboard_bias") != "none":
            mb.append(f"龙虎{micro['billboard_bias']}")
        if micro.get("margin_crowded"):
            mb.append("两融拥挤")
        out["micro"] = "/".join(mb) if mb else "ok"
    elif st == "skipped":
        out["micro"] = "未加载"
    elif st == "empty":
        out["micro"] = str(micro.get("note") or "暂缺")[:48]

    cm = layers.get("chip_model") if isinstance(layers.get("chip_model"), dict) else {}
    if cm.get("status") == "ok":
        bits = [f"CYQ:{cm.get('phase') or '—'}"]
        if cm.get("slope_pct") is not None:
            bits.append(f"峰移{cm['slope_pct']}")
        if cm.get("shape"):
            bits.append(str(cm["shape"]))
        out["chip_model"] = "/".join(str(b) for b in bits)
    elif cm.get("status") == "empty":
        out["chip_model"] = str(cm.get("note") or "暂缺")[:40]

    sf = layers.get("session_flow") if isinstance(layers.get("session_flow"), dict) else {}
    if sf.get("status") == "ok":
        bits = ["L1代理"]
        if sf.get("dominant_session"):
            bits.append(f"主段{sf['dominant_session']}")
        if sf.get("tail_thrust_proxy"):
            bits.append("尾盘上攻")
        if sf.get("open_dump_proxy"):
            bits.append("开盘砸")
        out["session_flow"] = "/".join(bits)
    elif sf.get("status") == "empty":
        out["session_flow"] = "暂缺"

    return out


def project_main_force(
    symbol: str,
    *,
    bars: list[dict[str, Any]] | None = None,
    theme_ctx: dict[str, Any] | None = None,
    stockdb_home: str | None = None,
) -> dict[str, Any]:
    """轻量调用主力行为；失败返回 ok=False 的缺口说明（不抛）。"""
    code = _code6(symbol)
    if len(code) != 6:
        return {
            "ok": False,
            "primary_behavior": "",
            "intent_flag": INTENT_FLAG,
            "gap": "代码无效",
            "source_module": "main_force_behavior",
        }

    ctx = dict(theme_ctx or {})
    ctx.setdefault("code", code)
    # 语境过薄时补全题材/涨停/板块分位（与个股分析同源）
    thin_ctx = not any(
        ctx.get(k) is not None
        for k in (
            "theme_heat",
            "theme_fund_flow",
            "board_rank_pct",
            "theme_summary",
            "zt_history",
            "on_ladder",
        )
    )
    if thin_ctx:
        try:
            from quant.services.stock_dossier import load_main_force_theme_context

            filled = load_main_force_theme_context(code)
            for k, v in filled.items():
                if ctx.get(k) is None and v is not None:
                    ctx[k] = v
        except Exception:
            logger.debug("SIRE main_force theme context fill skipped", exc_info=True)

    try:
        from quant.analysis.main_force_behavior import analyze_main_force_behavior

        # 1) 优先 StockDB 多周期（bars_by_tf=None）
        raw = analyze_main_force_behavior(
            code,
            bars_by_tf=None,
            context=ctx,
            stockdb_home=stockdb_home,
            include_micro=False,
        )
        # 2) StockDB 空结果且研究侧有日线 → 仅日线降级再跑一次
        need_fallback = (
            (not raw.get("ok"))
            and bars
            and (
                not (raw.get("coverage") or {}).get("1d")
                or str(raw.get("error") or "").startswith("stockdb")
                or str(raw.get("status") or "") == "empty"
            )
        )
        if need_fallback:
            raw = analyze_main_force_behavior(
                code,
                bars_by_tf={
                    "1d": list(bars),
                    "5m": [],
                    "15m": [],
                    "30m": [],
                    "60m": [],
                },
                context=ctx,
                stockdb_home=stockdb_home,
                include_micro=False,
            )
            raw = dict(raw)
            raw["data_source"] = str(raw.get("data_source") or "research_bars_1d")
            note = str((raw.get("coverage") or {}).get("note") or "")
            fallback_note = "StockDB 多周期不可用，已降级研究日线"
            if isinstance(raw.get("coverage"), dict):
                raw["coverage"] = {
                    **raw["coverage"],
                    "note": (note + "；" if note else "") + fallback_note,
                }
    except Exception as exc:
        logger.exception("SIRE main_force adapter failed code=%s", code)
        return {
            "ok": False,
            "primary_behavior": "观望",
            "confidence": "低",
            "intent_flag": INTENT_FLAG,
            "gap": f"主力行为不可用: {exc}",
            "source_module": "main_force_behavior",
            "error": str(exc),
        }

    ok = bool(raw.get("ok"))
    primary = str(raw.get("primary_behavior") or "")
    summary = str(raw.get("summary") or "")
    agreement = dict(raw.get("agreement") or {})
    conflict_note = str(agreement.get("conflict_note") or "")
    trajectory = dict(raw.get("trajectory") or {})
    adjustments = list(raw.get("adjustments") or [])[:6]
    layers_raw = raw.get("layers") if isinstance(raw.get("layers"), dict) else {}
    tf_digest = _tf_digest(raw.get("timeframes") if isinstance(raw.get("timeframes"), dict) else {})
    layers_status = _layer_status(layers_raw)
    layer_digest = _layer_digest(layers_raw)

    gap = None if ok else (summary or raw.get("error") or "主力行为数据缺失")
    return {
        "ok": ok,
        "primary_behavior": primary,
        "confidence": raw.get("confidence"),
        "summary": summary,
        "intent_flag": raw.get("intent_flag") or INTENT_FLAG,
        "status": raw.get("status"),
        "source_module": "main_force_behavior",
        "gap": gap,
        "conflict_note": conflict_note or None,
        "timeframes": tf_digest,
        "layers_status": layers_status,
        "layer_digest": layer_digest,
        "trajectory_path": trajectory.get("path_text"),
        "adjustments": [
            {
                "rule": a.get("rule"),
                "note": a.get("note"),
            }
            for a in adjustments
            if isinstance(a, dict)
        ],
        "coverage": raw.get("coverage"),
        "rule_version": raw.get("rule_version"),
        "data_source": raw.get("data_source"),
        "disclaimer": raw.get("disclaimer")
        or "价量/资金行为推断≠真实主力意图，≠买卖建议",
        "raw_keys": sorted(raw.keys())[:24],
    }


__all__ = ["INTENT_FLAG", "project_main_force", "_layer_digest"]
