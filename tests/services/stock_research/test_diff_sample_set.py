"""浪 2 差异化样本集：换股后「问题 + 证据 + 跳过角色」必须变化。"""
from __future__ import annotations

from quant.services.stock_research.dossier_card import attach_dossier_card
from quant.services.stock_research.routing import profile_stock, route_research
from quant.services.stock_research.schema import SKIP_REASONS


def _bundle(
    *,
    theme: bool = False,
    mf_ok: bool = True,
    val_ok: bool = False,
    fund_ok: bool = True,
    pe: float | None = 18.0,
):
    items = [
        {
            "evidence_id": "ev_bars",
            "asset_id": "bars.daily",
            "quality_status": "ok",
            "value": {"last_close": 11.0},
        },
        {
            "evidence_id": "ev_snap",
            "asset_id": "snapshot.price",
            "quality_status": "ok",
            "value": {"current": 11.0, "ma20": 10.0, "dist_ma20": 0.1},
        },
        {
            "evidence_id": "ev_fund",
            "asset_id": "fundamentals.basic",
            "quality_status": "ok" if fund_ok else "empty",
            "value": {"pe": pe} if fund_ok and pe is not None else {},
        },
        {
            "evidence_id": "ev_mf",
            "asset_id": "capital.main_force",
            "quality_status": "ok" if mf_ok else "empty",
            "value": {"primary_behavior": "试探买入" if mf_ok else None},
        },
        {
            "evidence_id": "ev_val",
            "asset_id": "valuation.summary",
            "quality_status": "ok" if val_ok else "empty",
            "value": {"upside_vs_close": 0.12} if val_ok else {},
        },
        {
            "evidence_id": "ev_theme",
            "asset_id": "theme.role",
            "quality_status": "ok" if theme else "empty",
            "value": {
                "applicable": theme,
                "skip_reason": None if theme else "NOT_APPLICABLE",
                "theme_name": "固态电池" if theme else "",
            },
        },
    ]
    by = {i["asset_id"]: i["evidence_id"] for i in items}
    return {"items": items, "by_asset": by, "data_gaps": []}


# 覆盖：龙头/独立、题材/无题材、高估提示/低估、资金强/弱、财务缺失
_SAMPLES = [
    {
        "id": "leader_theme_strong",
        "bundle": lambda: _bundle(theme=True, mf_ok=True, val_ok=True, pe=22.0),
        "theme_ctx": {"theme_name": "固态电池", "structure_role": "leader", "rank": 1},
        "case": {
            "case_type": "theme_beta",
            "structure_role": "leader",
            "questions": ["龙头溢价能否持续？"],
        },
        "main_force": {"ok": True, "primary_behavior": "持续流入"},
        "valuation": {"ok": True, "method": "valuation_run"},
    },
    {
        "id": "standalone_no_theme",
        "bundle": lambda: _bundle(theme=False, mf_ok=False, val_ok=False),
        "theme_ctx": {},
        "case": {
            "case_type": "trend",
            "structure_role": "standalone",
            "questions": ["均线能否守住？"],
        },
        "main_force": {"ok": False, "gap": "主力行为数据缺失"},
        "valuation": {"ok": False, "gap": "估值缺失"},
    },
    {
        "id": "follower_theme_weak_fund",
        "bundle": lambda: _bundle(theme=True, mf_ok=False, val_ok=False, fund_ok=False),
        "theme_ctx": {"theme_name": "算力", "structure_role": "follower"},
        "case": {
            "case_type": "theme_beta",
            "structure_role": "follower",
            "questions": ["跟风溢价是否透支？"],
        },
        "main_force": {"ok": False, "gap": "主力行为数据缺失"},
        "valuation": {"ok": False, "gap": "估值缺失"},
    },
    {
        "id": "undervalued_standalone",
        "bundle": lambda: _bundle(theme=False, mf_ok=True, val_ok=True, pe=8.0),
        "theme_ctx": {},
        "case": {
            "case_type": "mean_reversion",
            "structure_role": "standalone",
            "questions": ["低估修复空间？"],
        },
        "main_force": {"ok": True, "primary_behavior": "试探买入"},
        "valuation": {"ok": True, "method": "fundamentals_basic", "pe": 8.0},
    },
]


def _fingerprint(profile: dict, routed: dict, dossier: dict) -> tuple:
    skips = tuple(sorted(
        f"{s.get('role')}:{s.get('skip_reason')}"
        for s in (routed.get("skipped_roles") or [])
        if isinstance(s, dict)
    ))
    return (
        tuple(sorted((profile.get("summary_labels") or {}).items())),
        tuple(routed.get("activated_roles") or []),
        skips,
        tuple(routed.get("questions") or [])[:2],
        str(dossier.get("core_conflict") or "")[:40],
    )


def test_diff_sample_set_changes_question_evidence_skips():
    fps: dict[str, tuple] = {}
    for sample in _SAMPLES:
        bundle = sample["bundle"]()
        profile = profile_stock(
            bundle,
            theme_ctx=sample["theme_ctx"],
            case=sample["case"],
            main_force=sample["main_force"],
            valuation=sample["valuation"],
        )
        routed = route_research(
            profile,
            bundle=bundle,
            case=sample["case"],
            llm_enabled=False,
        )
        for sk in routed.get("skipped_roles") or []:
            assert sk["skip_reason"] in SKIP_REASONS
        verdict = attach_dossier_card(
            {
                "tradeable": False,
                "action_zh": "观望不下单",
                "facts": [
                    {"text": "现价 11.00", "evidence_id": "ev_snap"},
                    {"text": "MA20 10.00", "evidence_id": "ev_bars"},
                    {"text": "量比 1.20", "evidence_id": "ev_bars"},
                ],
                "kill": "跌破MA20",
                "snapshot": {"current": 11.0, "ma20": 10.0, "vol_ratio": 1.2},
            },
            syn={
                "bull_case": "price偏多",
                "bear_case": "macro偏空" if sample["id"] != "undervalued_standalone" else "event偏空",
                "strategy_playbook": {"action": "watch", "tradeable": False},
            },
            intelligence={
                "routing": routed,
                "stock_hypothesis": {
                    "verify_conditions": [
                        {"id": "kill_ma20", "kind": "price_below", "ref_value": 10.0},
                        {"id": "kill_vol", "kind": "vol_spike_with_break", "threshold": 1.5},
                        {"id": "metric", "kind": "metric", "metric": "next_open_premium"},
                    ],
                },
            },
        )
        fps[sample["id"]] = _fingerprint(profile, routed, verdict["dossier"])

    # 任意两只样本指纹不得完全相同（换股后研究结构必须变）
    ids = list(fps)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            assert fps[a] != fps[b], f"样本无差异: {a} vs {b}"
