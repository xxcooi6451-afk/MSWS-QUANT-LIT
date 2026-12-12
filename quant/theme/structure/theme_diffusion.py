"""题材内部结构分化（P2）：龙头/中军强弱、跟风扩缩、高低位切换。"""
from __future__ import annotations

from typing import Any

from quant.theme.structure.theme_roles import (
    ROLE_CAPACITY_CORE,
    ROLE_FOLLOWER,
    ROLE_LIMITUP_LEADER,
    ROLE_LOW_START,
    ROLE_TREND_LEADER,
    ROLE_WEAK_FOLLOWER,
    classify_theme_roles,
)


def _f(v: Any, default: float = 0.0) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def _leader_core_signals(
    roles: list[dict[str, Any]], cores: list[dict[str, Any]]
) -> tuple[bool, bool, bool]:
    leader_feat = None
    for role in roles:
        if role.get("stock_role") in (ROLE_LIMITUP_LEADER, ROLE_TREND_LEADER):
            leader_feat = role.get("features") or {}
            break
    core_amts = [
        _f((role.get("features") or {}).get("amount"))
        for role in roles
        if role.get("stock_role") == ROLE_CAPACITY_CORE
    ]
    leader_strong = False
    leader_weak = False
    if leader_feat:
        lb = _f(leader_feat.get("lbts"))
        turn = _f(leader_feat.get("turnover"))
        pct = _f(leader_feat.get("pct_chg"))
        leader_strong = lb >= 2 or (pct >= 7 and turn >= 8)
        leader_weak = pct < 2 or turn >= 28
    core_strong = bool(core_amts) and max(core_amts) > 0
    if cores and leader_feat:
        leader_amount = _f(leader_feat.get("amount"))
        if core_amts and leader_amount > 0 and max(core_amts) > leader_amount * 1.2:
            core_strong = True
            leader_weak = leader_weak or True
    return leader_strong, leader_weak, core_strong


def _diffusion_tags(
    leader_strong: bool,
    leader_weak: bool,
    core_strong: bool,
    followers: list[dict[str, Any]],
    prev_follower_n: int | None,
    low_starts: list[dict[str, Any]],
    roles: list[dict[str, Any]],
) -> tuple[list[str], list[str], bool, bool]:
    tags: list[str] = []
    evidence: list[str] = []
    if leader_strong and not core_strong:
        tags.append("LEADER_STRONG_CORE_WEAK")
        evidence.append("龙头强、中军弱")
    elif (not leader_strong or leader_weak) and core_strong:
        tags.append("LEADER_WEAK_CORE_STRONG")
        evidence.append("龙头弱、中军强")
    elif leader_strong and core_strong:
        tags.append("LEADER_CORE_SYNC")
        evidence.append("龙头与中军同步增强")
    follower_n = len(followers)
    if prev_follower_n is not None:
        if follower_n > prev_follower_n:
            tags.append("FOLLOWER_EXPAND")
            evidence.append(f"跟风增多 {prev_follower_n}→{follower_n}")
        elif follower_n < prev_follower_n:
            tags.append("FOLLOWER_SHRINK")
            evidence.append(f"跟风减少 {prev_follower_n}→{follower_n}")
    high_weak_low_active = False
    if leader_weak and low_starts:
        high_weak_low_active = True
        tags.append("HIGH_WEAK_LOW_ACTIVE")
        evidence.append("高位股走弱、低位股活跃")
    core_weak_theme_active = False
    zt_like = sum(
        1
        for role in roles
        if _f((role.get("features") or {}).get("lbts")) >= 1
        or _f((role.get("features") or {}).get("pct_chg")) >= 5
    )
    if leader_weak and zt_like >= 3:
        core_weak_theme_active = True
        tags.append("CORE_WEAK_THEME_ACTIVE")
        evidence.append("核心股走弱但板块仍活跃")
    return tags, evidence, high_weak_low_active, core_weak_theme_active


def analyze_structure_diffusion(
    stocks: list[dict[str, Any]] | None = None,
    *,
    roles_payload: dict[str, Any] | None = None,
    theme_id: str = "",
    theme_name: str = "",
    prev_follower_n: int | None = None,
) -> dict[str, Any]:
    """输出结构状态标签与证据。"""
    roles_payload = roles_payload or classify_theme_roles(
        stocks or [], theme_id=theme_id, theme_name=theme_name
    )
    roles = list(roles_payload.get("roles") or [])
    by = roles_payload.get("by_role") or {}

    leaders = by.get(ROLE_LIMITUP_LEADER) or by.get(ROLE_TREND_LEADER) or []
    cores = by.get(ROLE_CAPACITY_CORE) or []
    followers = (by.get(ROLE_FOLLOWER) or []) + (by.get(ROLE_WEAK_FOLLOWER) or [])
    low_starts = by.get(ROLE_LOW_START) or []

    leader_strong, leader_weak, core_strong = _leader_core_signals(roles, cores)

    tags, evidence, high_weak_low_active, core_weak_theme_active = _diffusion_tags(
        leader_strong, leader_weak, core_strong, followers, prev_follower_n, low_starts, roles
    )
    fn = len(followers)

    structure_state = tags[0] if tags else "BALANCED"
    return {
        "theme_id": theme_id or roles_payload.get("theme_id"),
        "theme_name": theme_name or roles_payload.get("theme_name"),
        "structure_state": structure_state,
        "structure_tags": tags,
        "evidence": evidence,
        "counts": {
            "leader": len(leaders),
            "core": len(cores),
            "follower": fn,
            "low_start": len(low_starts),
            "total": len(roles),
        },
        "flags": {
            "leader_strong": leader_strong,
            "leader_weak": leader_weak,
            "core_strong": core_strong,
            "high_weak_low_active": high_weak_low_active,
            "core_weak_theme_active": core_weak_theme_active,
        },
        "roles": roles_payload,
        "rule_version": "theme-diffusion-p2-2026.12",
    }
