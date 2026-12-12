"""Research data files drive playbook / roles — no silent missing files."""

from __future__ import annotations

from quant.agent.research_data import (
    clear_research_data_cache,
    fmt,
    load_backtest_brief,
    load_case_identity,
    load_labels,
    load_playbook,
    load_role_verdicts,
    load_t1_ops,
    load_taxonomies,
    research_data_dir,
)
from quant.agent.strategy_playbook import (
    build_execution_envelope,
    build_strategy_playbook,
    build_t1_ops,
)


def test_research_data_dir_has_all_files():
    root = research_data_dir()
    for name in (
        "playbook",
        "labels",
        "case_identity",
        "taxonomies",
        "t1_ops",
        "role_verdicts",
        "ui_labels",
        "backtest_brief",
    ):
        assert (root / f"{name}.json").is_file(), name


def test_loaders_return_expected_keys():
    clear_research_data_cache()
    pb = load_playbook()
    assert "auction_band" in pb
    assert "tier_size" in pb
    assert load_labels().get("role", {}).get("core") == "中军"
    assert "role_weights" in load_case_identity()
    assert "event_taxonomy" in load_taxonomies()
    assert "phases" in load_t1_ops()
    assert "market" in load_role_verdicts()
    from quant.agent.research_data import load_ui_labels
    ui = load_ui_labels()
    assert ui.get("analyst_role", {}).get("market") == "行情"
    assert ui.get("action", {}).get("enter") == "可开仓"
    brief = load_backtest_brief()
    assert "verdict" in brief
    assert "upgrade" in brief
    assert "dual_ma" in (brief.get("strategy_zh") or {})


def test_fmt_and_t1_ops_from_json():
    assert "中军" in fmt("T+1 · {role_zh}", role_zh="中军")
    ops = build_t1_ops(
        role="core",
        tier="B",
        action="enter",
        horizon=1,
        kill="主题退潮",
        universe=["002843", "000811"],
        max_position_pct=0.07,
        size_mult=1.0,
        auction_mode="sweet",
        last_open_premium=0.003,
        last_bar_date="2026-11-27",
    )
    assert "中军" in ops["headline"]
    assert {p["id"] for p in ops["phases"]} >= {
        "pre", "auction", "open", "intraday", "exit",
    }


def test_playbook_still_builds_after_data_extract():
    pb = build_strategy_playbook(
        "000811",
        soft_stance="positive",
        case={
            "structure_role": "core",
            "lifecycle": "ferment",
            "case_type": "theme_beta",
            "last_open_premium": 0.003,
            "last_bar_date": "2026-11-27",
        },
        theme_ctx={
            "theme_name": "通用设备",
            "structure_role": "core",
            "fund_pos_streak": 2,
            "fund_score": 66,
        },
        position_envelope={"max_position_pct": 0.09, "holding_horizon_days": 1},
    )
    assert pb.execution.get("t1_ops", {}).get("headline")
    assert (
        pb.execution.get("auction_sweet_hi")
        == load_playbook()["auction_band"]["sweet_hi"]
    )


def _execution_envelope(**overrides):
    params = {
        "role": "leader",
        "horizon": 1,
        "kill": "主题退潮",
        "action": "enter",
        "universe": ["002843"],
    }
    params.update(overrides)
    return build_execution_envelope(**params)


def test_execution_envelope_entry_rule_extras():
    solo = _execution_envelope()
    reduce = _execution_envelope(action="reduce")
    light = _execution_envelope(action="light")
    pool = _execution_envelope(universe=["002843", "000811"])
    extra = load_t1_ops()["entry_rules_extra"]

    assert extra["leader_solo"] in solo["entry_rules"]
    assert extra["leader_pool"] in pool["entry_rules"]
    assert extra["leader_solo"] not in pool["entry_rules"]
    assert extra["reduce"] in reduce["entry_rules"]
    assert extra["light"] in light["entry_rules"]


def test_execution_envelope_thresholds_and_metrics():
    envelope = _execution_envelope()
    playbook = load_playbook()

    assert envelope["open_gap_soft"] == playbook["open_gap"]["leader"]["soft"]
    assert envelope["open_gap_hard"] == playbook["open_gap"]["leader"]["hard"]
    assert envelope["auction_sweet_lo"] == playbook["auction_band"]["sweet_lo"]
    assert envelope["auction_sweet_hi"] == playbook["auction_band"]["sweet_hi"]
    assert envelope["auction_extreme"] == playbook["auction_band"]["strong_hi"]
    assert envelope["take_profit"] == playbook["take_profit"]
    assert envelope["stop_mae"] == playbook["stop_mae"]
    assert envelope["half_day_rule"] == "relative_open_weak_vs_sector"
    assert envelope["metrics"] == [
        "next_open_premium",
        "intraday_high_premium",
        "intraday_low_premium",
        "next_close_premium",
        "max_adverse_excursion",
        "max_favorable_excursion",
        "path_pnl",
    ]
    assert envelope["t1_ops"]["headline"]


def _t1_ops(**overrides):
    params = {
        "role": "core",
        "tier": "B",
        "action": "enter",
        "horizon": 1,
        "kill": "主题退潮",
        "universe": ["002843"],
        "max_position_pct": 0.07,
    }
    params.update(overrides)
    return build_t1_ops(**params)


def _phase(ops, phase_id):
    return next(phase for phase in ops["phases"] if phase["id"] == phase_id)


def test_t1_ops_pre_action_branches():
    template = load_t1_ops()["phases"]["pre"]
    veto = _phase(_t1_ops(action="veto"), "pre")["steps"]
    watch = _phase(_t1_ops(action="watch"), "pre")["steps"]
    zero = _phase(_t1_ops(max_position_pct=0), "pre")["steps"]
    reduce = _phase(_t1_ops(action="reduce"), "pre")["steps"]

    assert template["if_not_tradeable"] in veto
    assert template["if_not_tradeable"] in watch
    assert template["if_not_tradeable"] in zero
    assert template["if_reduce"] in reduce
    assert template["if_not_tradeable"] not in reduce


def test_t1_ops_weak_open_uses_tier_specific_templates():
    template = load_t1_ops()["phases"]
    ops = _t1_ops(
        tier="A",
        auction_mode="weak",
        last_open_premium=-0.03,
        last_bar_date="2026-11-27",
    )
    auction = _phase(ops, "auction")["steps"]
    open_steps = _phase(ops, "open")["steps"]

    assert any(template["auction"]["weak_open_A"] in step for step in auction)
    assert any(template["auction"]["strong_open_solo"] in step for step in auction)
    assert any("最近样本 2026-11-27 开盘-3.0%" in step for step in open_steps)
    assert any("应按规则放弃" in step for step in open_steps)

    other = _t1_ops(
        auction_mode="weak",
        last_open_premium=-0.03,
        last_bar_date="2026-11-27",
    )
    assert any("应按规则放弃" in step for step in _phase(other, "open")["steps"])


def test_t1_ops_pool_strong_open_and_no_sample_templates():
    template = load_t1_ops()["phases"]
    pooled = _t1_ops(
        role="leader",
        universe=["002843", "000811"],
        auction_mode="strong",
        last_open_premium=0.05,
        last_bar_date="2026-11-27",
    )

    assert any(
        template["auction"]["strong_open_with_pool"] in step
        for step in _phase(pooled, "auction")["steps"]
    )
    assert any("属强开" in step for step in _phase(pooled, "open")["steps"])

    no_sample = _t1_ops()
    assert template["open"]["by_mode"]["no_sample"] in _phase(
        no_sample, "open"
    )["steps"]
