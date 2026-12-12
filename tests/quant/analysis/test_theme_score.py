"""五维题材评分：边界与可复现性。"""
from __future__ import annotations

import json

from quant.analysis.theme_score import (
    DEFAULT_WEIGHTS,
    load_weights,
    score_theme_5d,
)


def _base(**kw):
    args = {
        "overlap_count": 4,
        "zt_total": 20,
        "seal": 8,
        "height": 3,
        "total_height": 10,
        "pct": 3.5,
        "net_inflow": 1.5e8,
        "member_count": 120,
        "max_lbts": 3,
        "promote_rate": 40.0,
        "break_count": 0.5,
        "reason_hit_ratio": 0.5,
        "theme_zt_count": 4,
        "keyword_hits": 1,
    }
    args.update(kw)
    return score_theme_5d(**args)


def test_score_theme_5d_bounds_and_keys():
    out = _base()
    assert set(out["dims"]) == {"msg", "fund", "seal", "resonance", "board"}
    assert 0 <= out["score"] <= 99
    for v in out["dims"].values():
        assert 0 <= v <= 100
    assert out["dominant"] in out["dims"]


def test_wide_theme_resonance_penalty():
    narrow = _base(member_count=80)
    wide = _base(member_count=900)
    assert wide["dims"]["resonance"] < narrow["dims"]["resonance"]
    assert wide["score"] <= narrow["score"]


def test_negative_fund_lower_than_inflow():
    pos = _base(net_inflow=3e8, pct=2.0)
    neg = _base(net_inflow=-3e8, pct=2.0)
    assert neg["dims"]["fund"] < pos["dims"]["fund"]


def test_load_weights_normalize(tmp_path):
    path = tmp_path / "w.json"
    payload = {
        "msg": 1,
        "fund": 1,
        "seal": 1,
        "resonance": 1,
        "board": 1,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    w = load_weights(str(path))
    assert abs(sum(w.values()) - 1.0) < 1e-6
    assert set(w) == set(DEFAULT_WEIGHTS)


def test_score_reproducible():
    a = _base()
    b = _base()
    assert a == b


def test_default_weights_remain_frozen_and_path_is_disabled():
    assert DEFAULT_WEIGHTS == {
        "msg": 0.15,
        "fund": 0.20,
        "seal": 0.25,
        "resonance": 0.25,
        "board": 0.15,
        "path": 0.0,
    }
    out = _base(path_votes=100, path_avg_sim=1.0, path_n=20)
    assert "path" not in out["dims"]
    assert "path" not in out["weights"]
