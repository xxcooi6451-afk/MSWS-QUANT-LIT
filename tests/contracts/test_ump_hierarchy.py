"""契约：UMP 二级裁判（用一级规则的命中向量再学一层配合方式）。

对标 abu 第 16 节第 6 条「让裁判自己学习怎么配合」：单条规则可能都不准，
但规则之间的**组合**往往有强区分度。这里构造一份这样的样本，验证
:class:`quant.ump.hierarchy.MetaJudge` 学到的组合判定优于任何单条规则。
"""
from __future__ import annotations

import pytest

from quant.exceptions import ConfigurationError
from quant.ump.committee import UmpCommittee
from quant.ump.dataset import TradeSample
from quant.ump.edge import EdgeJudge, EdgeRule, learn_weights
from quant.ump.hierarchy import (
    MetaJudge,
    build_hit_vectors,
    build_jurisdiction_digest,
    hit_vector,
)


def _combo_rules() -> list[EdgeRule]:
    """两条各自都不准、但组合起来很准的规则。"""
    return [
        EdgeRule(name="rule_a", feature="fa", direction="above",
                 threshold=0.5, bad_ratio=0.5, support=80),
        EdgeRule(name="rule_b", feature="fb", direction="above",
                 threshold=0.5, bad_ratio=0.5, support=80),
    ]


def _combo_samples(n_bad: int = 40, n_good: int = 40) -> list[TradeSample]:
    """坏交易：两条规则同时命中；好交易：只有一条命中。"""
    samples: list[TradeSample] = []
    for i in range(n_bad):
        samples.append(TradeSample(
            "AAA", f"bad{i}", f"xb{i}", {"fa": 1.0, "fb": 1.0},
            pnl=-100.0, label=0))
    for i in range(n_good):
        samples.append(TradeSample(
            "AAA", f"ga{i}", f"xg{i}", {"fa": 1.0, "fb": 0.0},
            pnl=100.0, label=1))
    for i in range(n_good):
        samples.append(TradeSample(
            "AAA", f"gb{i}", f"xg{i}", {"fa": 0.0, "fb": 1.0},
            pnl=100.0, label=1))
    return samples


def _accuracy(samples, predict) -> float:
    """拦截判定是否与「这笔是坏交易」一致。"""
    hits = sum(1 for s in samples if predict(s.features) == (s.label == 0))
    return hits / len(samples)


# ── 命中向量 ──────────────────────────────────────────────────────────────

def test_hit_vector_marks_only_blocking_rules():
    rules = _combo_rules()

    assert hit_vector({"fa": 1.0, "fb": 0.0}, rules) == [1.0, 0.0]
    assert hit_vector({"fa": 0.0, "fb": 1.0}, rules) == [0.0, 1.0]
    assert hit_vector({"fa": 1.0, "fb": 1.0}, rules) == [1.0, 1.0]
    # 缺特征 → 该规则不适用 → 记为未命中（与「适用但没触发」同为 0）
    assert hit_vector({"fa": 1.0}, rules) == [1.0, 0.0]


def test_build_hit_vectors_pairs_rows_with_labels():
    samples = _combo_samples()
    matrix, labels = build_hit_vectors(samples, _combo_rules())

    assert len(matrix) == len(labels) == len(samples)
    assert matrix[0] == [1.0, 1.0] and labels[0] == 0
    assert matrix[-1] == [0.0, 1.0] and labels[-1] == 1


# ── 二级裁判 ──────────────────────────────────────────────────────────────

def test_single_rules_are_uninformative_on_combo_samples():
    """先确认前提：任一单条规则都不能区分好坏（精确率 ≈ 0.5）。"""
    _, reports = learn_weights(_combo_samples(), _combo_rules(),
                               min_precision=0.5)

    assert all(r.precision == pytest.approx(0.5) for r in reports)


def test_meta_judge_learns_the_combination():
    samples = _combo_samples()
    meta = MetaJudge.fit(samples, _combo_rules())

    assert meta.bad_probability({"fa": 1.0, "fb": 1.0}) > 0.5
    assert meta.bad_probability({"fa": 1.0, "fb": 0.0}) < 0.5
    assert meta.bad_probability({"fa": 0.0, "fb": 1.0}) < 0.5
    assert meta.decide({"fa": 1.0, "fb": 1.0}).block is True
    assert meta.decide({"fa": 1.0, "fb": 0.0}).block is False
    assert meta.feature_names == ("fa", "fb")


def test_meta_judge_beats_every_single_rule():
    samples = _combo_samples()
    rules = _combo_rules()
    meta = MetaJudge.fit(samples, rules)

    # 单规则：命中即拦 —— 每条都会误伤一半好交易
    assert _accuracy(
        samples, lambda f: rules[0].evaluate(f).block) == pytest.approx(2 / 3)
    # 二级裁判只在「两条同时命中」时拦 → 全对
    assert _accuracy(samples, lambda f: meta.decide(f).block) == 1.0


def test_meta_judge_dump_load_roundtrip(tmp_path):
    samples = _combo_samples()
    meta = MetaJudge.fit(samples, _combo_rules())
    path = meta.dump(tmp_path / "meta.json")

    reloaded = MetaJudge.load(path)

    probes = [
        {"fa": 1.0, "fb": 1.0},
        {"fa": 1.0, "fb": 0.0},
        {"fa": 0.0, "fb": 1.0},
    ]
    assert [meta.decide(p).block for p in probes] == [
        reloaded.decide(p).block for p in probes
    ]
    assert reloaded.intercept == pytest.approx(meta.intercept)
    assert reloaded.coefficients == pytest.approx(meta.coefficients)
    assert [r.name for r in reloaded.rules] == [r.name for r in meta.rules]


def test_meta_judge_rejects_bad_input():
    with pytest.raises(ConfigurationError):
        MetaJudge.fit(_combo_samples(), [])                     # 没有一级规则
    with pytest.raises(ConfigurationError):
        MetaJudge.fit([], _combo_rules())                       # 没有样本

    only_bad = [s for s in _combo_samples() if s.label == 0]
    with pytest.raises(ConfigurationError):
        MetaJudge.fit(only_bad, _combo_rules())                 # 只有一类标签


def test_jurisdiction_digest_counts_hit_patterns():
    digest = build_jurisdiction_digest(_combo_samples(), _combo_rules())

    assert digest["rule_names"] == ["rule_a", "rule_b"]
    assert digest["patterns"]["11"]["bad"] == 40
    assert digest["patterns"]["10"]["good"] == 40
    assert digest["hit_counts"] == {"rule_a": 80, "rule_b": 80}


# ── 综合裁决的二级模式 ────────────────────────────────────────────────────

def _meta_committee() -> UmpCommittee:
    samples = _combo_samples()
    edges = EdgeJudge(rules=_combo_rules(), threshold=0.6)
    return UmpCommittee(edges=edges, meta=MetaJudge.fit(samples, _combo_rules()),
                        mode="meta")


def test_committee_meta_mode_delegates_to_meta_judge():
    committee = _meta_committee()

    assert committee.decide({"fa": 1.0, "fb": 1.0}).block is True
    assert committee.decide({"fa": 1.0, "fb": 0.0}).block is False
    assert committee.blocked_by.get("meta") == 1
    assert committee.feature_names == ("fa", "fb")


def test_committee_meta_mode_requires_a_meta_judge():
    with pytest.raises(ConfigurationError):
        UmpCommittee(edges=EdgeJudge(rules=_combo_rules()), mode="meta")


def test_committee_meta_dump_load(tmp_path):
    committee = _meta_committee()
    base = committee.dump(tmp_path / "combo")

    reloaded = UmpCommittee.load(base)

    probes = [{"fa": 1.0, "fb": 1.0}, {"fa": 1.0, "fb": 0.0}]
    assert reloaded.mode == "meta"
    assert reloaded.meta is not None
    assert [reloaded.decide(p).block for p in probes] == [
        committee.decide(p).block for p in probes
    ]
