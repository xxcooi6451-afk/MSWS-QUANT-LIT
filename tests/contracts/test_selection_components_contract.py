"""选股组件契约（plan 2.2）：pipeline → screener → A 股股数、正交化/打分、信号融合。

与 `test_selection_pipeline_contract.py` 互补：那份测"选股器 → 组合层交接"，
这份测**组件之间**的接口稳定性（正交化/打分/截面前打分/信号融合），
这些组件此前在 CI 契约范围内几乎没有覆盖。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.factors.screener import rank_scores, targets_from_ranking
from quant.selection import (
    create_orthogonalizer,
    create_pipeline,
    create_scorer,
    fuse_signals,
    signals_from_score_map,
)

CASH = 1_000_000.0


def _panel(n_dates: int = 90, n_assets: int = 12, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=n_dates, freq="D")
    cols = [f"S{i:02d}" for i in range(n_assets)]
    close = pd.DataFrame(
        100 + np.cumsum(rng.normal(0, 1, (n_dates, n_assets)), axis=0),
        index=dates,
        columns=cols,
    )
    volume = pd.DataFrame(
        np.abs(rng.normal(1e6, 1e5, (n_dates, n_assets))), index=dates, columns=cols
    )
    return {"close": close, "volume": volume}, cols, close


def _factors(n: int = 10) -> dict[str, dict[str, float]]:
    return {
        "f1": {f"S{i:02d}": float(i) for i in range(n)},
        "f2": {f"S{i:02d}": float(n - i) for i in range(n)},
        "f3": {f"S{i:02d}": float((i % 3) - 1) for i in range(n)},
    }


def test_pipeline_to_screener_yields_lot_sized_ashare_targets():
    panel, cols, close = _panel()

    values = create_pipeline().compute(panel, universe=cols)
    assert values, "factor pipeline 必须产出因子值"

    ranked = rank_scores(values)
    assert ranked
    assert {symbol for symbol, _ in ranked} <= set(cols)
    # ranking 必须降序（下游 top_n 直接截取）
    scores = [score for _, score in ranked]
    assert scores == sorted(scores, reverse=True)

    prices = {symbol: float(close[symbol].iloc[-1]) for symbol in cols}
    targets = targets_from_ranking(ranked, prices, CASH, top_n=5)

    assert targets
    assert len(targets) == 5
    assert all(qty % 100 == 0 for qty in targets.values())
    spent = sum(qty * prices[symbol] for symbol, qty in targets.items())
    assert spent <= CASH + 1e-6


@pytest.mark.parametrize(
    "method", ["none", "pca", "gram_schmidt", "ic_decorrelate"]
)
def test_orthogonalizers_preserve_the_cross_section_contract(method):
    factors = _factors()
    out = create_orthogonalizer(method).transform(factors)

    assert isinstance(out, dict)
    assert out, f"{method} 不得把因子全丢掉"
    allowed_symbols = set(factors["f1"])
    for inner in out.values():
        assert isinstance(inner, dict)
        assert set(inner) <= allowed_symbols
        assert all(isinstance(v, float) for v in inner.values())


def test_no_orthogonalizer_is_a_pure_passthrough():
    factors = _factors()
    assert create_orthogonalizer("none").transform(factors) == factors


@pytest.mark.parametrize("method", ["equal", "ic_weighted", "risk_parity"])
def test_scorers_emit_a_composite_over_the_same_symbols(method):
    factors = _factors()
    scores = create_scorer(method).score(factors)

    assert "composite" in scores
    composite = scores["composite"]
    assert composite
    assert set(composite) <= set(factors["f1"])


def test_signal_fusion_downstream_contract():
    scores = {f"S{i:02d}": float(i) for i in range(6)}
    source = signals_from_score_map(
        scores, name="momentum", weight=1.0, symbol="S05"
    )

    bundle = fuse_signals("S05", [source])

    assert bundle.symbol == "S05"
    assert bundle.action in {"buy", "hold", "sell"}
    assert "momentum" in bundle.sources
    payload = bundle.to_dict()
    assert {"symbol", "action", "score", "confidence", "sources"} <= set(payload)


def test_empty_signal_set_holds_instead_of_crashing():
    bundle = fuse_signals("S00", [])
    assert bundle.action == "hold"
    assert "no_signal" in bundle.notes
