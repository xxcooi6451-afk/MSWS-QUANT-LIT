"""B2-b：factor 多因子组合策略（等权 + IC 加权）契约测试。

覆盖 composite.rank_ic / ic_weights / composite_scores，
并验证与 screener.rank_scores 的等权一致性。
"""
import pytest

from quant.factors.composite import (
    composite_scores,
    ic_weights,
    rank_ic,
)
from quant.factors.screener import rank_scores


class TestRankIc:
    def test_perfect_positive_correlation_is_one(self):
        ranks = {"a": 1, "b": 2, "c": 3, "d": 4}
        fwd = {"a": 1, "b": 2, "c": 3, "d": 4}
        assert rank_ic(ranks, fwd) == pytest.approx(1.0)

    def test_perfect_negative_correlation_is_minus_one(self):
        ranks = {"a": 1, "b": 2, "c": 3, "d": 4}
        fwd = {"a": 4, "b": 3, "c": 2, "d": 1}
        assert rank_ic(ranks, fwd) == pytest.approx(-1.0)

    def test_intersection_only(self):
        ranks = {"a": 1, "b": 2, "c": 3}
        fwd = {"b": 1, "c": 3, "x": 99}
        # 交集 {b,c}：rank(1,2) vs fwd(1,3)
        assert rank_ic(ranks, fwd) == pytest.approx(1.0)

    def test_short_intersection_returns_zero(self):
        assert rank_ic({"a": 1}, {"a": 1}) == 0.0
        assert rank_ic({"a": 1}, {"b": 1}) == 0.0
        assert rank_ic({}, {}) == 0.0

    def test_deterministic(self):
        ranks = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 1}
        fwd = {"a": 3, "b": 1, "c": 4, "d": 2, "e": 5}
        assert rank_ic(ranks, fwd) == rank_ic(ranks, fwd)


class TestIcWeights:
    def test_normalizes_to_unit_positive(self):
        w = ic_weights({"mom": 0.2, "value": 0.6})
        assert sum(w.values()) == pytest.approx(1.0)
        assert w["value"] > w["mom"]

    def test_negative_ic_keeps_sign(self):
        w = ic_weights({"f1": 0.3, "f2": -0.3})
        assert w["f1"] > 0 and w["f2"] < 0
        assert abs(w["f1"]) == pytest.approx(abs(w["f2"]))

    def test_empty_or_all_zero_returns_as_is(self):
        assert ic_weights({}) == {}
        assert ic_weights({"a": 0.0, "b": 0.0}) == {"a": 0.0, "b": 0.0}


class TestCompositeScores:
    def _fv(self):
        return {
            "mom": {"a": 10.0, "b": 5.0, "c": 3.0},
            "value": {"a": 2.0, "b": 4.0, "c": 6.0},
        }

    def test_equal_weight_matches_rank_scores(self):
        fv = self._fv()
        assert composite_scores(fv) == rank_scores(fv)
        assert composite_scores(fv, weights={"mom": 1.0, "value": 1.0}) == \
            rank_scores(fv)

    def test_ic_weighted_prefers_high_ic_factor(self):
        fv = self._fv()
        # mom 强 IC 正向、value 低 IC：合成分应更贴近 mom 排名 (a>c>b)
        scored = composite_scores(
            fv, ic={"mom": 1.0, "value": 0.0})
        ranked = [sid for sid, _ in scored]
        # mom 秩 a=1, b=0.5, c=0（value 权重 0 无贡献）→ a 居首
        assert ranked[0] == "a"
        assert ranked == ["a", "b", "c"]

    def test_ic_and_weights_conflict_raises(self):
        fv = self._fv()
        with pytest.raises(ValueError):
            composite_scores(fv, weights={"mom": 1.0}, ic={"mom": 0.9})

    def test_intersection_excludes_missing_sid(self):
        fv = {
            "mom": {"a": 1.0, "b": 2.0},
            "value": {"a": 3.0, "b": 4.0, "c": 5.0},
        }
        scored = composite_scores(fv)
        sids = {sid for sid, _ in scored}
        assert "c" not in sids
        assert "a" in sids and "b" in sids

    def test_empty_input_returns_empty(self):
        assert composite_scores({}) == []
        assert composite_scores({"mom": {}}) == []

    def test_targets_consumable(self):
        # 输出可直接喂给 screener.targets_from_ranking
        from quant.factors.screener import targets_from_ranking
        fv = self._fv()
        scored = composite_scores(fv)
        prices = {"a": 10.0, "b": 20.0, "c": 30.0}
        tgt = targets_from_ranking(scored, prices, cash=10_000, top_n=2,
                                   lot_size=100)
        assert set(tgt) <= {"a", "b", "c"}

    def test_deterministic(self):
        fv = self._fv()
        assert composite_scores(fv) == composite_scores(fv)
