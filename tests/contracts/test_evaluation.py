"""factors/evaluation 因子评价模块契约测试。

逐日期-横截面的 IC / rank_IC / ICIR / 分层收益 / 换手 / 自相关。
数据用合成 dict (日期 -> 标的 -> 值) 契约数据，覆盖正相关、负相关、随机、
空、<2 标的、常数序列、n_groups=2 等边界。
"""
import pytest

from quant.common.errors import ConfigurationError
from quant.factors.evaluation import (
    autocorr,
    evaluate_factor,
    evaluate_many,
    grouped_returns,
    ic,
    ic_positive_ratio,
    icir,
    rank_ic,
    turnover,
)

DAYS = ["d1", "d2", "d3", "d4", "d5"]
SIDS = ["a", "b", "c", "d", "e", "f"]
N = len(SIDS)


def make_positive_pairs():
    """因子与收益同向递增：每期单调因子 = 收益序。"""
    xs, rets = {}, {}
    for d in DAYS:
        xs[d] = {s: float(i) for i, s in enumerate(SIDS)}
        rets[d] = {s: float(i) for i, s in enumerate(SIDS)}
    return xs, rets


def make_negative_pairs():
    """因子与收益反向：每期完美负相关。"""
    xs, rets = {}, {}
    for d in DAYS:
        xs[d] = {s: float(i) for i, s in enumerate(SIDS)}
        rets[d] = {s: float(N - 1 - i) for i, s in enumerate(SIDS)}
    return xs, rets


def make_random_pairs():
    """随机噪声：收益与因子正交。"""
    xs, rets = {}, {}
    xs[DAYS[0]] = {"a": 3.0, "b": 1.0, "c": 2.0}
    rets[DAYS[0]] = {"a": -0.5, "b": 0.7, "c": 0.1}
    xs[DAYS[1]] = {"a": 1.0, "b": 4.0, "c": 2.0}
    rets[DAYS[1]] = {"a": 0.2, "b": -0.1, "c": 0.3}
    return xs, rets


class TestIc:
    def test_sign_correct_positive(self):
        xs, rets = make_positive_pairs()
        vals = ic(xs, rets)
        assert len(vals) == len(DAYS)
        assert all(v > 0.99 for v in vals)

    def test_sign_correct_negative(self):
        xs, rets = make_negative_pairs()
        vals = ic(xs, rets)
        assert len(vals) == len(DAYS)
        assert all(v < -0.99 for v in vals)

    def test_intersection_and_short_symbols_skipped(self):
        xs, rets = {}, {}
        xs["p1"] = {"a": 1.0, "b": 2.0, "c": 3.0}
        rets["p1"] = {"a": 1.0, "b": 2.0}
        # b,c... 交集 {a,b} = 2 合格 → 有值
        assert len(ic(xs, rets)) == 1
        xs["p2"] = {"a": 1.0, "b": 2.0}
        rets["p2"] = {"a": 1.0, "b": 2.0}
        assert len(ic(xs, rets)) == 2

    def test_short_intraday_skipped(self):
        xs = {"d": {"a": 1.0}}
        rets = {"d": {"a": 0.1}}
        assert ic(xs, rets) == []

    def test_constant_factor_skipped(self):
        rets = make_positive_pairs()[1]
        xs_const = {d: dict.fromkeys(SIDS, 5.0) for d in DAYS}
        assert ic(xs_const, rets) == []

    def test_empty(self):
        assert ic({}, {}) == []


class TestRankIc:
    def test_consistent_with_ic_under_monotonic(self):
        xs, rets = make_positive_pairs()
        xs_mono = {d: {s: v * v for s, v in xs[d].items()} for d in xs}
        r = rank_ic(xs_mono, rets)
        c = ic(xs_mono, rets)
        assert len(r) == len(DAYS)
        assert all(abs(v - 1.0) < 1e-9 for v in r)  # 单调变换秩不变
        for rv, cv in zip(r, c, strict=False):
            assert abs(rv - cv) < 0.05

    def test_empty(self):
        assert rank_ic({}, {}) == []


class TestIcir:
    def test_mean_over_std(self):
        # icir = mean / std; with n=2, ddof=0 → std=0.5, ICIR=2.0
        # ddof=1 → std=sqrt(0.5)≈0.7071, ICIR=sqrt(2)≈1.4142
        # evaluation.py uses ddof=1 to match ic_evaluator.py; test reflects this.
        assert icir([1.5, 0.5]) == pytest.approx(1.4142135623730951)

    def test_constant_periods_zero(self):
        assert icir([1.0, 1.0, 1.0]) == 0.0

    def test_empty_zero(self):
        assert icir([]) == 0.0


class TestIcPositiveRatio:
    def test_basic_ratio(self):
        assert ic_positive_ratio([-0.1, 0.2, 0.3]) == pytest.approx(2 / 3)

    def test_empty_zero(self):
        assert ic_positive_ratio([]) == 0.0


class TestGroupedReturns:
    def test_layering_monotonic_and_sign(self):
        xs, rets = make_positive_pairs()
        g = grouped_returns(xs, rets, n_groups=5)
        means = g["means"]
        vals = [means[k] for k in sorted(means)]
        assert len(means) == 5
        assert vals == sorted(vals)
        assert g["long_short"] > 0
        assert g["n"] == 5

    def test_two_groups_sign_and_sizes(self):
        xs, rets = make_positive_pairs()
        g = grouped_returns(xs, rets, n_groups=2)
        assert sorted(g["means"]) == [0, 1]
        assert g["long_short"] > 0
        assert g["n"] == 2

    def test_negative_relation_long_short_negative(self):
        xs, rets = make_negative_pairs()
        g = grouped_returns(xs, rets, n_groups=2)
        assert g["long_short"] < 0

    def test_rejects_n_groups_below_two(self):
        xs, rets = make_positive_pairs()
        for bad in (0, 1):
            with pytest.raises(ConfigurationError):
                grouped_returns(xs, rets, n_groups=bad)

    def test_empty_returns_zero(self):
        g = grouped_returns({}, {}, n_groups=5)
        assert g["means"] == {}
        assert g["long_short"] == 0.0


class TestTurnover:
    def test_zero_when_ordering_unchanged(self):
        seq = [
            {"a": 0, "b": 1, "c": 2},
            {"a": 0, "b": 1, "c": 2},
            {"a": 0, "b": 1, "c": 2},
        ]
        assert turnover(seq) == 0.0

    def test_reordered_positions(self):
        seq = [
            {"a": 0, "b": 1, "c": 2},
            {"c": 0, "b": 1, "a": 2},
        ]
        # a:0->2 (2), b:1->1 (0), c:2->0 (2) → mean = 4/3
        assert turnover(seq) == pytest.approx(4 / 3)

    def test_common_symbols_only(self):
        seq = [
            {"a": 0, "b": 1, "x": 2},
            {"a": 1, "b": 0, "y": 2},
        ]
        # 公共 {a,b}: |0-1| + |1-0| → 2/2 = 1
        assert turnover(seq) == pytest.approx(1.0)

    def test_single_rank_zero(self):
        assert turnover([{"a": 0, "b": 1}]) == 0.0


class TestAutocorr:
    def test_constant_zero(self):
        assert autocorr([1.0, 1.0, 1.0, 1.0, 1.0]) == 0.0

    def test_linear_positive(self):
        assert autocorr([1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.0)

    def test_alternating_negative(self):
        # x=[1,2,1], y=[2,1,2] → Pearson -1
        assert autocorr([1.0, 2.0, 1.0, 2.0]) == pytest.approx(-1.0)


class TestEvaluateFactor:
    def test_fields_complete_and_sign(self):
        xs, rets = make_positive_pairs()
        rep = evaluate_factor(xs, rets, n_groups=2)
        for k in (
            "ic_mean", "ic", "rank_ic_mean", "rank_ic", "icir",
            "ic_positive_ratio", "groups", "long_short", "observations",
        ):
            assert k in rep
        assert rep["ic_mean"] > 0
        assert rep["rank_ic_mean"] > 0
        assert rep["long_short"] > 0
        assert rep["observations"] == len(DAYS)
        assert rep["ic_positive_ratio"] == 1.0

    def test_empty_returns_zero(self):
        rep = evaluate_factor({}, {})
        assert rep["ic"] == []
        assert rep["rank_ic"] == []
        for k in ("ic_mean", "rank_ic_mean", "icir", "ic_positive_ratio",
                  "long_short", "observations"):
            assert rep[k] == 0.0
        assert rep["groups"] == {}

    def test_constant_factor_zero(self):
        rets = make_positive_pairs()[1]
        xs_const = {d: dict.fromkeys(SIDS, 5.0) for d in DAYS}
        rep = evaluate_factor(xs_const, rets)
        assert rep["ic_mean"] == 0.0
        assert rep["observations"] == 0
        assert rep["icir"] == 0.0


class TestEvaluateMany:
    def _library(self):
        good_xs, good_y = {}, {}
        for d in DAYS:
            good_xs[d] = {s: float(i) for i, s in enumerate(SIDS)}
            if d == "d4" or (False):
                good_y[d] = {s: float(N - 1 - i) for i, s in enumerate(SIDS)}
            else:
                good_y[d] = {s: float(i) for i, s in enumerate(SIDS)}
        bad_xs, bad_y = make_negative_pairs()
        return {"good": (good_xs, good_y), "bad": (bad_xs, bad_y)}

    def test_sorted_by_icir_then_long_short(self):
        lib = self._library()
        res = evaluate_many(lib, n_groups=5)
        names = [r["factor"] for r in res]
        assert names == ["good", "bad"]
        for a, b in zip(res, res[1:], strict=False):
            assert (a["icir"], a["long_short"]) >= (b["icir"], b["long_short"])

    def test_empty_library(self):
        assert evaluate_many({}) == []
