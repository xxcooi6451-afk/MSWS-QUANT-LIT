"""ResearchCase：研究身份层（对标题材 identity / structure）。

在跑分析师之前先判定「这是什么案子」，再决定角色权重与默认持有窗。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from quant.agent.research_data import load_case_identity

CASE_TYPES = (
    "theme_beta",
    "event",
    "trend",
    "mean_revert",
    "risk_off",
)

STRUCTURE_ROLES = ("leader", "core", "follower", "standalone")


def _identity() -> dict[str, Any]:
    data = load_case_identity()
    return data if isinstance(data, dict) else {}


def _role_weights() -> dict[str, dict[str, float]]:
    raw = _identity().get("role_weights") or {}
    return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}


def _default_horizon() -> dict[str, int]:
    raw = _identity().get("default_horizon_days") or {}
    out: dict[str, int] = {}
    for k, v in raw.items():
        try:
            out[str(k)] = int(v)
        except (TypeError, ValueError):
            continue
    return out


def _kill_templates() -> dict[str, str]:
    raw = _identity().get("kill_templates") or {}
    return {str(k): str(v) for k, v in raw.items()}


# 兼容旧导入：启动时装入；改 JSON 后清 research_data cache 或重启
ROLE_WEIGHTS: dict[str, dict[str, float]] = _role_weights()
_DEFAULT_HORIZON = _default_horizon()
_KILL_TEMPLATES = _kill_templates()


@dataclass(frozen=True)
class ResearchCase:
    """个股研究身份：类型 + 结构角色 + 默认证伪条件。"""

    case_type: str
    structure_role: str = "standalone"
    theme_label: str = ""
    theme_id: str = ""
    lifecycle: str = ""
    holding_horizon_days: int = 5
    kill_criteria: str = ""
    role_weights: dict[str, float] = field(default_factory=dict)
    questions: tuple[str, ...] = ()
    source: str = ""
    last_open_premium: float | None = None
    last_bar_date: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm_structure_role(raw: str) -> str:
    s = str(raw or "").strip().lower()
    mapping = dict(_identity().get("structure_role_aliases") or {})
    mapping.setdefault("", "standalone")
    mapping.setdefault("standalone", "standalone")
    if s in mapping:
        return str(mapping[s])
    if raw and str(raw).strip() in mapping:
        return str(mapping[str(raw).strip()])
    return "standalone"


def _infer_from_theme(theme_ctx: dict[str, Any]) -> tuple[str, str, str, str, str]:
    if not theme_ctx:
        return "", "standalone", "", "", ""
    label = str(theme_ctx.get("theme_name") or theme_ctx.get("theme_label") or "")
    theme_id = str(theme_ctx.get("theme_id") or label)
    lifecycle = str(theme_ctx.get("lifecycle") or "")
    role = _norm_structure_role(
        str(theme_ctx.get("structure_role") or theme_ctx.get("role_zh") or "")
    )
    source = str(theme_ctx.get("source") or "")
    return label, role, theme_id, lifecycle, source


def _has_event_pressure(news: list[dict[str, Any]]) -> bool:
    from quant.agent.roles.news import classify_event

    hits = 0
    for item in news[:15]:
        title = str(item.get("title") or "")
        cat = classify_event(title)
        if cat and cat != "other":
            hits += 1
    return hits >= 2


def _price_hints(bars: list[dict[str, Any]]) -> dict[str, Any]:
    closes = [
        float(b.get("close") or 0) for b in (bars or []) if b.get("close") is not None
    ]
    if len(closes) < 5:
        return {}
    high = max(closes)
    low = min(closes)
    current = closes[-1]
    pos = (current - low) / (high - low) if high > low else 0.5
    recent = sum(closes[-5:]) / 5
    longer = sum(closes[-20:]) / 20 if len(closes) >= 20 else recent
    return {
        "near_high": pos > 0.8,
        "near_low": pos < 0.2,
        "uptrend": recent > longer,
        "downtrend": recent < longer * 0.995,
    }


def _last_open_premium(bars: list[dict[str, Any]]) -> tuple[float | None, str]:
    """最近一根相对昨收的开盘溢价。"""
    rows = [b for b in (bars or []) if isinstance(b, dict)]
    if len(rows) < 2:
        return None, ""
    prev = rows[-2]
    last = rows[-1]
    try:
        prev_c = float(prev.get("close", 0) or 0)
        op = float(last.get("open", 0) or 0)
    except (TypeError, ValueError):
        return None, str(last.get("date") or "")
    if prev_c <= 0:
        return None, str(last.get("date") or "")
    return round(op / prev_c - 1.0, 6), str(last.get("date") or "")


def _questions_for(case_type: str, structure_role: str) -> tuple[str, ...]:
    q = _identity().get("questions") or {}
    base_list = q.get(case_type) or []
    base = tuple(str(x) for x in base_list)
    if structure_role == "follower":
        return base + tuple(str(x) for x in (q.get("follower_extra") or []))
    if structure_role == "leader":
        return base + tuple(str(x) for x in (q.get("leader_extra") or []))
    return base


def _pe_ratio(fundamentals: dict[str, Any]) -> float:
    try:
        return float(fundamentals.get("pe_ratio") or 0)
    except (TypeError, ValueError):
        return 0.0


def _infer_case_type(
    *,
    theme_label: str,
    structure_role: str,
    bars: list[dict[str, Any]],
    news: list[dict[str, Any]],
    pe: float,
    hints: dict[str, Any],
) -> str:
    event_pressure = _has_event_pressure(news)
    if theme_label:
        case_type = "event" if event_pressure else "theme_beta"
    elif event_pressure:
        case_type = "event"
    elif hints.get("downtrend") and hints.get("near_low"):
        case_type = "risk_off"
    elif hints.get("near_low") and (pe <= 0 or pe > 40):
        # 低位但估值不可用/偏贵 → 先风险回避；低位低估另议
        case_type = "mean_revert" if 0 < pe < 20 else "risk_off"
    elif hints.get("near_low") and 0 < pe < 20:
        case_type = "mean_revert"
    elif hints.get("uptrend") or hints.get("near_high"):
        case_type = "trend"
    else:
        case_type = "trend" if bars else "mean_revert"

    # 跟风股：削弱纯基本面叙事，偏主题β/风险
    if structure_role == "follower" and case_type == "mean_revert":
        return "theme_beta" if theme_label else "risk_off"
    return case_type


def _weights_for(case_type: str, structure_role: str) -> dict[str, float]:
    weights_map = _role_weights()
    weights = dict(weights_map.get(case_type) or weights_map.get("trend") or {})
    if structure_role == "follower":
        weights["fundamentals"] = round(weights.get("fundamentals", 0.1) * 0.5, 3)
        weights["risk"] = round(weights.get("risk", 0.2) + 0.1, 3)
        weights["market"] = round(weights.get("market", 0.2) + 0.05, 3)
    elif structure_role == "leader":
        weights["news"] = round(weights.get("news", 0.1) + 0.05, 3)
    if structure_role in ("follower", "leader"):
        total = sum(weights.values()) or 1.0
        weights = {k: round(v / total, 3) for k, v in weights.items()}
    return weights


def build_research_case(
    symbol: str,
    *,
    theme_ctx: dict[str, Any] | None = None,
    bars: list[dict[str, Any]] | None = None,
    news: list[dict[str, Any]] | None = None,
    fundamentals: dict[str, Any] | None = None,
) -> ResearchCase:
    """根据题材上下文 + 浅层证据推断研究身份。"""
    del symbol  # 统一研究入口保留标的参数；身份推断只依赖证据上下文。
    theme_ctx = dict(theme_ctx or {})
    bars = list(bars or [])
    news = list(news or [])
    fundamentals = dict(fundamentals or {})

    theme_label, structure_role, theme_id, lifecycle, source = _infer_from_theme(
        theme_ctx
    )
    hints = _price_hints(bars)
    last_open, last_date = _last_open_premium(bars)
    case_type = _infer_case_type(
        theme_label=theme_label,
        structure_role=structure_role,
        bars=bars,
        news=news,
        pe=_pe_ratio(fundamentals),
        hints=hints,
    )
    weights = _weights_for(case_type, structure_role)

    horizon = _default_horizon().get(case_type, 5)
    kill = _kill_templates().get(case_type, "关键假设被证伪")

    return ResearchCase(
        case_type=case_type,
        structure_role=structure_role
        if structure_role in STRUCTURE_ROLES
        else "standalone",
        theme_label=theme_label,
        theme_id=theme_id or theme_label,
        lifecycle=lifecycle,
        holding_horizon_days=horizon,
        kill_criteria=kill,
        role_weights=weights,
        questions=_questions_for(case_type, structure_role),
        source=source,
        last_open_premium=last_open,
        last_bar_date=last_date,
    )


__all__ = [
    "CASE_TYPES",
    "ROLE_WEIGHTS",
    "ResearchCase",
    "STRUCTURE_ROLES",
    "build_research_case",
]
