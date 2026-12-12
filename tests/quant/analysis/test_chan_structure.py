"""缠论结构几何层 S0 单测。"""
from quant.analysis.chan_structure import (
    analyze_structure,
    build_bis,
    build_zhongshu,
    find_fractals,
    merge_containment,
)
from quant.analysis.main_force_behavior import apply_layer_adjustments


def _bar(i: int, high: float, low: float, close: float | None = None) -> dict:
    return {
        "date": f"2026-01-{i+1:02d}",
        "high": high,
        "low": low,
        "close": close if close is not None else (high + low) / 2,
        "open": close if close is not None else (high + low) / 2,
    }


def test_merge_containment_reduces_noise():
    # 中间一根被完全包含
    bars = [
        _bar(0, 10, 8),
        _bar(1, 9.5, 8.5),  # contained
        _bar(2, 11, 9),
    ]
    m = merge_containment(bars)
    assert len(m) == 2
    assert m[0]["n"] >= 2


def test_build_bi_alternating_up_down():
    # 构造清晰的底-顶-底-顶 分型序列（合并后间距够）
    bars = []
    # rising swing to top
    seq = [
        (10, 9), (10.2, 9.1), (10.5, 9.3), (11, 9.5), (11.5, 10),  # up
        (11.2, 9.8), (10.8, 9.4), (10.3, 9.0), (9.8, 8.5), (9.5, 8.2),  # down
        (9.8, 8.4), (10.2, 8.8), (10.8, 9.2), (11.4, 9.6), (12.0, 10.0),  # up
        (11.6, 9.8), (11.0, 9.3), (10.4, 8.9), (9.9, 8.4), (9.4, 8.0),  # down
    ]
    for i, (h, l) in enumerate(seq):
        bars.append(_bar(i, h, l))

    out = analyze_structure(bars, tf="1d")
    assert out["ok"] is True
    assert out["counts"]["bi"] >= 1
    assert out["checks"]["bi_alternating"] is True
    if out["counts"]["zs"]:
        assert out["checks"]["zs_zg_gt_zd"] is True
    assert out["intent_flag"] == "NOT_REAL_INTENT"


def test_zhongshu_three_bi_overlap():
    bis = [
        {"dir": "up", "high": 12, "low": 10, "start_dt": "a", "end_dt": "b"},
        {"dir": "down", "high": 11.5, "low": 9.5, "start_dt": "b", "end_dt": "c"},
        {"dir": "up", "high": 12.2, "low": 10.2, "start_dt": "c", "end_dt": "d"},
    ]
    zss = build_zhongshu(bis)
    assert len(zss) == 1
    assert zss[0]["zg"] > zss[0]["zd"]
    assert zss[0]["bi_n"] >= 3


def test_structure_adjustment_inside_zs_softens_rally():
    structure = {
        "ok": True,
        "status": "ok",
        "pos": "inside",
        "stance": "consolidate",
        "last_close": 10.5,
        "invalidation": 10.0,
    }
    behavior, conf, adj = apply_layer_adjustments(
        "拉升",
        "高",
        capital={"status": "empty"},
        turnover={"status": "empty"},
        context={"status": "empty"},
        structure=structure,
    )
    assert behavior == "拉升"
    assert any(a["rule"] == "struct_inside_zs" for a in adj)
    assert conf in ("中", "低")  # 降权


def test_find_fractals_basic():
    merged = [
        {"high": 10, "low": 9, "dt": "1", "i1": 0},
        {"high": 12, "low": 10, "dt": "2", "i1": 1},  # top
        {"high": 11, "low": 9.5, "dt": "3", "i1": 2},
        {"high": 10.5, "low": 8, "dt": "4", "i1": 3},  # bottom
        {"high": 11, "low": 9, "dt": "5", "i1": 4},
    ]
    fxs = find_fractals(merged)
    kinds = [f["kind"] for f in fxs]
    assert "top" in kinds
    assert "bottom" in kinds
    bis = build_bis(fxs, min_bars=3)
    assert isinstance(bis, list)
