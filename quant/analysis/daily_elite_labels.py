"""每日精英四标签（V2）：emotion_stage / trade_mode / dragon_id / effect。

纯函数；代理规则可后续换成模型，接口保持不变。
依据：docs/research/LIANBAN_PIPELINE_PRO_UPGRADE_V2_ELITE_2026-11-27.md Phase A

实盘口径（科比四段 × 养家效应 × 交易模式）：
  emotion_stage  主跌 / 低位试错 / 高位震荡 / 主升
  effect         恐慌 / 中性 / 赚钱
  trade_mode     空仓 / 切换 / 补涨 / 龙头
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from quant.analysis.yijiner_promote import market_emotion


def _i(v: Any, default: int = 0) -> int:
    try:
        if v is None or v == "":
            return default
        return int(v)
    except (TypeError, ValueError):
        return default


def _f(v: Any, default: float | None = None) -> float | None:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def infer_day_climate_from_stage(stage: Mapping[str, Any] | None) -> dict[str, Any]:
    """用题材日切交接推断日气候门（可选接入流水线）。

    成员口径不变，只读 stay/enter/exit 家数：
      交接退潮：掉出多、承接少、新进弱
      升温接力：新进多且仍有承接
      平淡可做：进出都少、承接占主导
    """
    stage = stage or {}
    days = [d for d in (stage.get("days") or []) if not d.get("missing")]
    if len(days) < 2:
        return {"day_climate_gate": "", "reason": "交接样本不足", "stats": {}}
    asof = days[-1]
    enter_n = len(asof.get("enter") or [])
    exit_n = len(asof.get("exit") or [])
    stay_n = len(asof.get("stay") or [])
    stats = {
        "stay_n": stay_n,
        "enter_n": enter_n,
        "exit_n": exit_n,
        "asof_date": str(asof.get("date") or "")[:10],
    }
    if exit_n >= 3 and exit_n > stay_n and enter_n <= 1:
        return {
            "day_climate_gate": "交接退潮",
            "reason": f"掉出{exit_n}>承接{stay_n}且新进弱，亏钱接力风险",
            "stats": stats,
        }
    if enter_n >= 3 and stay_n >= 2:
        return {
            "day_climate_gate": "升温接力",
            "reason": f"新进{enter_n}且承接{stay_n}，题材扩散",
            "stats": stats,
        }
    if (enter_n + exit_n) <= 1 and stay_n >= 5:
        return {
            "day_climate_gate": "平淡可做",
            "reason": f"进出稀少、承接{stay_n}主导，节奏偏稳",
            "stats": stats,
        }
    return {
        "day_climate_gate": "",
        "reason": f"承接{stay_n}/新进{enter_n}/掉出{exit_n}，气候中性",
        "stats": stats,
    }


def infer_emotion_stage(
    *,
    max_lbts: int,
    zt_count: int,
    emotion_gate: str = "",
    day_climate_gate: str = "",
    promote_proxy: float | None = None,
) -> str:
    """映射日环境 → 科比四段。

    主跌：退潮门 / 交接退潮 / 高度塌且家数少
    低位试错：平淡或最高板≤3
    主升：情绪主升或最高板≥6
    高位震荡：其余可做区间

    promote_proxy 仅作辅证说明，不改变上述门槛（功能锁死）。
    """
    _ = promote_proxy
    gate = str(emotion_gate or "")
    day = str(day_climate_gate or "")
    if gate == "退潮" or "退潮" in day or day == "缺日":
        return "主跌"
    if max_lbts <= 2 and zt_count < 25:
        return "主跌"
    if max_lbts >= 6 or gate == "主升":
        return "主升"
    if max_lbts <= 3 or "平淡" in day:
        return "低位试错"
    return "高位震荡"


def infer_effect(
    *,
    emotion_gate: str = "",
    day_climate_gate: str = "",
    promote_proxy: float | None = None,
    break_rate: float | None = None,
) -> str:
    """养家：赚钱 / 中性 / 恐慌。"""
    gate = str(emotion_gate or "")
    day = str(day_climate_gate or "")
    if gate == "退潮" or "退潮" in day:
        return "恐慌"
    if break_rate is not None and break_rate >= 0.35:
        return "恐慌"
    if promote_proxy is not None and promote_proxy < 0.12 and gate != "主升":
        return "恐慌"
    if gate == "主升" or (promote_proxy is not None and promote_proxy >= 0.28):
        return "赚钱"
    if "升温" in day or "接力" in day:
        return "赚钱"
    return "中性"


def infer_trade_mode(*, emotion_stage: str, effect: str) -> str:
    """科比模式：龙头 / 补涨 / 切换 / 空仓。"""
    if emotion_stage == "主跌" or effect == "恐慌":
        return "空仓"
    if emotion_stage == "主升":
        return "龙头"
    if emotion_stage == "低位试错":
        return "切换"
    if emotion_stage == "高位震荡":
        return "补涨"
    return "空仓"


def pick_dragon_id(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """当日最高标；并列则 unique=false。"""
    best_lb = -1
    cands: list[dict[str, Any]] = []
    for r in rows or []:
        lb = _i(r.get("lbts"))
        code = str(r.get("code") or "")
        if not code or lb <= 0:
            continue
        if lb > best_lb:
            best_lb = lb
            cands = [dict(r)]
        elif lb == best_lb:
            cands.append(dict(r))
    if not cands or best_lb <= 0:
        return {
            "code": "",
            "name": "",
            "lbts": 0,
            "theme": "",
            "unique": False,
            "codes": [],
        }
    cands.sort(key=lambda x: str(x.get("code") or ""))
    top = cands[0]
    theme = str(top.get("theme") or top.get("best_concept") or top.get("concept") or "")
    return {
        "code": str(top.get("code") or ""),
        "name": str(top.get("name") or ""),
        "lbts": best_lb,
        "theme": theme,
        "unique": len(cands) == 1,
        "codes": [str(c.get("code") or "") for c in cands],
    }


def position_cap_cheng(emotion_stage: str, effect: str) -> float:
    """仓位上限（成）。试错≤2；可做/高位≤6；主升≤8；主跌/恐慌≤1。"""
    if emotion_stage == "主跌" or effect == "恐慌":
        return 1.0
    if emotion_stage == "低位试错":
        return 2.0
    if emotion_stage == "主升" and effect == "赚钱":
        return 8.0
    if emotion_stage == "主升":
        return 6.0
    if emotion_stage == "高位震荡":
        return 3.0
    return 0.0


def trial_single_cap_cheng(emotion_stage: str) -> float:
    """一进二试错期单票上限（成）。"""
    if emotion_stage == "低位试错":
        return 2.0
    if emotion_stage == "主跌":
        return 0.0
    return 2.5


def _explain_labels(
    *,
    stage: str,
    effect: str,
    mode: str,
    gate: str,
    day_climate_gate: str,
    max_lb: int,
    zt_n: int,
    promote_proxy: float | None,
    break_rate: float | None,
    gate_reason: str = "",
) -> str:
    bits = [
        f"情绪门={gate or '—'}",
        f"周期={stage}",
        f"效应={effect}",
        f"模式={mode}",
        f"最高{max_lb}板/涨停{zt_n}",
    ]
    if promote_proxy is not None:
        bits.append(f"连板占比{promote_proxy * 100:.0f}%")
    if break_rate is not None:
        bits.append(f"炸板率{break_rate * 100:.0f}%")
    if day_climate_gate:
        bits.append(f"日气候={day_climate_gate}")
    if gate_reason:
        bits.append(gate_reason)
    return " · ".join(bits)


def build_daily_elite_labels(
    rows: Sequence[Mapping[str, Any]],
    *,
    date: str = "",
    day_climate_gate: str = "",
    emotion: Mapping[str, Any] | None = None,
    break_rate: float | None = None,
) -> dict[str, Any]:
    """从当日梯子行生成四标签 + 仓位上限。"""
    emo = dict(emotion) if emotion else market_emotion(list(rows or []))
    if break_rate is None:
        broke = 0
        for r in rows or []:
            bt = str(r.get("board_type") or "")
            if "炸" in bt or r.get("broke") or r.get("break"):
                broke += 1
        n = len(list(rows or []))
        break_rate = round(broke / n, 4) if n else None

    max_lb = _i(emo.get("max_lbts"))
    zt_n = _i(emo.get("zt_count"), len(list(rows or [])))
    gate = str(emo.get("emotion_gate") or "")
    proxy = _f(emo.get("promote_proxy"))
    gate_reason = str(emo.get("emotion_gate_reason") or "")

    stage = infer_emotion_stage(
        max_lbts=max_lb,
        zt_count=zt_n,
        emotion_gate=gate,
        day_climate_gate=day_climate_gate,
        promote_proxy=proxy,
    )
    effect = infer_effect(
        emotion_gate=gate,
        day_climate_gate=day_climate_gate,
        promote_proxy=proxy,
        break_rate=break_rate,
    )
    mode = infer_trade_mode(emotion_stage=stage, effect=effect)
    dragon = pick_dragon_id(rows)
    cap = position_cap_cheng(stage, effect)
    trial_cap = trial_single_cap_cheng(stage)
    explain = _explain_labels(
        stage=stage,
        effect=effect,
        mode=mode,
        gate=gate,
        day_climate_gate=day_climate_gate,
        max_lb=max_lb,
        zt_n=zt_n,
        promote_proxy=proxy,
        break_rate=break_rate,
        gate_reason=gate_reason,
    )

    return {
        "date": str(date or "")[:10],
        "emotion_stage": stage,
        "trade_mode": mode,
        "dragon_id": dragon,
        "effect": effect,
        "position_cap_cheng": cap,
        "trial_single_cap_cheng": trial_cap,
        "zt_count": zt_n,
        "max_lbts": max_lb,
        "emotion_gate": gate,
        "emotion_gate_reason": gate_reason,
        "day_climate_gate": str(day_climate_gate or ""),
        "promote_proxy": proxy,
        "break_rate": break_rate,
        "height_board_n": _i(emo.get("height_board_n")),
        "mid_board_n": _i(emo.get("mid_board_n")),
        "three_plus_board_n": _i(emo.get("three_plus_board_n")),
        "first_board_n": _i(emo.get("first_board_n")),
        "label_explain": explain,
    }


def format_labels_markdown(labels: Mapping[str, Any]) -> str:
    """候选 MD 文首块。"""
    d = labels.get("dragon_id") or {}
    uniq = "唯一" if d.get("unique") else "并列"
    dragon_s = (
        f"{d.get('code') or '-'} {d.get('name') or ''} H{d.get('lbts') or 0} ({uniq})"
    ).strip()
    theme = d.get("theme") or "-"
    return "\n".join(
        [
            "## 日标签 V2",
            "",
            f"- 日期：`{labels.get('date') or '-'}`",
            f"- emotion_stage：**{labels.get('emotion_stage')}**",
            f"- trade_mode：**{labels.get('trade_mode')}**",
            f"- effect：**{labels.get('effect')}**",
            f"- dragon_id：`{dragon_s}` · 题材 `{theme}`",
            f"- 总仓上限：{labels.get('position_cap_cheng')} 成"
            f"（试错单票≤{labels.get('trial_single_cap_cheng')} 成）",
            f"- 代理：最高板={labels.get('max_lbts')} · 涨停={labels.get('zt_count')}"
            f" · 情绪门={labels.get('emotion_gate')}"
            f" · 日气候={labels.get('day_climate_gate') or '-'}",
            f"- 释义：{labels.get('label_explain') or '-'}",
            "",
        ]
    )
