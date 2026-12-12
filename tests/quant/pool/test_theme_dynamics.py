"""题材日池跨日变化：回流 / 掉出 / 衰减 / 资金翻转。"""
from __future__ import annotations

from quant.pool.theme_dynamics import (
    build_theme_trail,
    classify_fund_dynamics,
    classify_theme_dynamics,
)


def test_classify_reclaim_exit_decay():
    today = [
        {"name": "回流甲", "height": 5, "seal": 3, "count": 3},
        {"name": "衰减乙", "height": 2, "seal": 1, "count": 2},
        {"name": "稳态丙", "height": 4, "seal": 4, "count": 4},
    ]
    prev = [
        {"name": "衰减乙", "height": 8, "seal": 5, "count": 5},
        {"name": "稳态丙", "height": 4, "seal": 4, "count": 4},
        {"name": "掉出丁", "height": 6, "seal": 3, "count": 3},
    ]
    # 不依赖磁盘：直接传入 today/prev；回流需要 hist，这里用 monkeypatch 较重，
    # 先验证掉出与衰减；回流在无 hist 时不应误标。
    out = classify_theme_dynamics(
        asof="2099-01-02",
        today_concepts=today,
        prev_concepts=prev,
        lookback=5,
    )
    exit_names = {r["name"] for r in out["exit"]}
    decay_names = {r["name"] for r in out["decay"]}
    reclaim_names = {r["name"] for r in out["reclaim"]}
    assert "掉出丁" in exit_names
    assert "衰减乙" in decay_names
    assert "稳态丙" not in decay_names
    assert "回流甲" not in reclaim_names  # 无历史窗证据时不算回流
    assert out["counts"]["exit"] == 1
    assert out["counts"]["decay"] == 1


def test_classify_reclaim_with_hist(monkeypatch):
    today = [{"name": "回流甲", "height": 5, "seal": 2, "count": 2}]
    prev = [{"name": "其他", "height": 3, "seal": 1, "count": 1}]

    # asof 有「昨日」与更早一日，回流=更早出现过、昨日缺席、今日回归
    monkeypatch.setattr(
        "quant.pool.theme_dynamics.list_day_asofs",
        lambda: ["2099-01-01", "2099-01-02", "2099-01-03"],
    )
    monkeypatch.setattr(
        "quant.pool.theme_dynamics._hist_names",
        lambda asofs: {"回流甲"} if asofs else set(),
    )
    out = classify_theme_dynamics(
        asof="2099-01-03",
        today_concepts=today,
        prev_concepts=prev,
        lookback=5,
    )
    assert any(r["name"] == "回流甲" for r in out["reclaim"])


def test_classify_fund_dynamics_turn(monkeypatch):
    import deploy.theme_radar as tr

    today = {
        "回流资": {"name": "回流资", "net_inflow": 8e8, "pct": 1.2, "lead_stock": "甲"},
        "转出资": {"name": "转出资", "net_inflow": -3e8, "pct": -2.0, "lead_stock": "乙"},
        "稳态资": {"name": "稳态资", "net_inflow": 2e8, "pct": 0.5, "lead_stock": "丙"},
    }
    prev = {
        "回流资": {"name": "回流资", "net_inflow": -1e8},
        "转出资": {"name": "转出资", "net_inflow": 6e8},
        "稳态资": {"name": "稳态资", "net_inflow": 1.5e8},
    }

    def _snap(date):
        ymd = str(date)[:10]
        if ymd == "2099-01-02":
            return ymd, today
        return ymd, prev

    monkeypatch.setattr(tr, "_load_concept_fund_snapshot", _snap)
    monkeypatch.setattr(tr, "_match_fund_snap", lambda name, m: m.get(name))

    out = classify_fund_dynamics(asof="2099-01-02", prev_asof="2099-01-01", min_abs_net=5e7)
    assert out["fund_ready"] is True
    assert any(r["name"] == "回流资" for r in out["fund_in"])
    assert any(r["name"] == "转出资" for r in out["fund_out"])
    assert all(r["name"] != "稳态资" for r in out["fund_in"] + out["fund_out"])


def test_build_theme_trail_points(monkeypatch):
    snaps = {
        "2099-01-01": {"concepts": [{"name": "轨迹甲", "height": 6, "seal": 3}]},
        "2099-01-02": {"concepts": [{"name": "其他", "height": 2, "seal": 1}]},
        "2099-01-03": {"concepts": [{"name": "轨迹甲", "height": 4, "seal": 2}]},
    }
    funds = {
        "2099-01-01": {"轨迹甲": {"name": "轨迹甲", "net_inflow": -1e8, "pct": -1}},
        "2099-01-02": {"轨迹甲": {"name": "轨迹甲", "net_inflow": -2e7, "pct": 0.5}},
        "2099-01-03": {"轨迹甲": {"name": "轨迹甲", "net_inflow": 3e8, "pct": 2.1}},
    }
    monkeypatch.setattr(
        "quant.pool.theme_dynamics.list_day_asofs",
        lambda: ["2099-01-01", "2099-01-02", "2099-01-03"],
    )
    monkeypatch.setattr(
        "quant.pool.theme_dynamics.load_day_snapshot",
        lambda asof: snaps.get(str(asof)[:10]),
    )
    import deploy.theme_radar as tr
    monkeypatch.setattr(tr, "_load_concept_fund_history", lambda: funds)
    monkeypatch.setattr(tr, "_match_fund_snap", lambda name, m: m.get(name))
    monkeypatch.setattr(
        tr,
        "_extract_fund_fields",
        lambda snap: {
            "net_inflow": (snap or {}).get("net_inflow"),
            "pct": (snap or {}).get("pct"),
        },
    )
    trail = build_theme_trail("轨迹甲", asof="2099-01-03", days=10)
    assert trail["ok"] is True
    assert len(trail["points"]) == 3
    assert trail["points"][0]["on_ladder"] is True
    assert trail["points"][1]["on_ladder"] is False
    assert trail["summary"]["ladder_days"] == 2
    assert trail["summary"]["net_turn"] == "fund_in"
