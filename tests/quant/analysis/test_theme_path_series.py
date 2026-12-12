"""路径收益与相似度单测（零网络）。"""
from __future__ import annotations

import math

from quant.analysis.theme_path_series import (
    bars_to_return_path,
    build_theme_path_from_bars,
    equal_weight_theme_path,
    log_returns,
    path_similarity,
    zscore,
)


def test_log_returns_and_perfect_corr():
    closes = [100, 110, 105, 120, 118]
    r = log_returns(closes)
    assert len(r) == 4
    assert abs(r[0] - math.log(1.1)) < 1e-9
    # 恒定收益方差为 0 → Pearson 无定义；用非恒定路径自相关 = 1
    assert abs(path_similarity(r, r) - 1.0) < 1e-9
    assert path_similarity([0.1, 0.1, 0.1], [0.1, 0.1, 0.1]) is None


def test_orthogonal_near_zero():
    # 中心化后不一定正交，用已知负相关对
    x = zscore([1, 2, 3, 4])
    y = zscore([4, 3, 2, 1])
    s = path_similarity(x, y)
    assert s is not None and s < -0.99


def test_path_similarity_length_mismatch():
    assert path_similarity([1, 2], [1]) is None
    assert path_similarity([], []) is None


def test_bars_to_return_path_and_theme():
    def _bars(closes):
        out = []
        from datetime import datetime, timedelta
        d0 = datetime(2026, 1, 1)
        for i, c in enumerate(closes):
            day = (d0 + timedelta(days=i)).strftime("%Y-%m-%d")
            out.append({"date": day, "open": c, "high": c, "low": c, "close": c})
        return out

    a = _bars([10, 11, 12, 13, 14])
    b = _bars([10, 11, 12, 13, 14])
    theme = build_theme_path_from_bars({"000001": a, "000002": b})
    assert theme["n"] >= 3
    assert theme["n_members"] == 2
    # 等权应与单股一致
    pa = bars_to_return_path(a)
    assert abs(theme["returns"][0] - pa["returns"][0]) < 1e-9


def test_equal_weight_theme_path():
    t = equal_weight_theme_path(
        {"a": [0.1, 0.2, 0.0], "b": [0.3, 0.0, 0.2]},
        dates=["d1", "d2", "d3"],
    )
    assert t["n"] == 3
    assert abs(t["returns"][0] - 0.2) < 1e-9
