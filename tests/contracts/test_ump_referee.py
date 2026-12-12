"""契约：UMP 裁判系统（特征 → 数据集 → 主裁 → 评估 → 风控插件）。"""
from __future__ import annotations

import numpy as np
import pytest

from quant.exceptions import ConfigurationError
from quant.ump.dataset import (
    TradeSample,
    build_feature_table,
    round_trip_samples,
)
from quant.ump.evaluate import evaluate_blocking
from quant.ump.features import FeatureConfig, extract_features
from quant.ump.main import UmpConfig, UmpMain
from quant.ump.plugin import UmpRiskPlugin


def _bars(n: int = 120, step: float = 0.002) -> list[dict]:
    rows = []
    price = 100.0
    for i in range(n):
        # 步长随 i 变化（始终为正）：价格单调上涨，但日收益有波动
        effective = step * (1.0 + 0.6 * np.sin(i))
        price *= (1 + effective)
        rows.append({
            "date": f"2026-{i:04d}",
            "open": price * 0.999,
            "high": price * 1.01,
            "low": price * 0.99,
            "close": price,
        })
    return rows


def _feature_frame(price_rank: float, bars_seen: float = 120.0) -> dict:
    return {
        "price_rank_20": price_rank,
        "vol_20": 0.01,
        "ret_5": 0.005,
        "gap_up_days": 10.0,
        "bars_seen": bars_seen,
    }


def _training_set(n_good: int = 120, n_bad: int = 120) -> list[TradeSample]:
    rng = np.random.default_rng(7)
    samples: list[TradeSample] = []
    for i in range(n_good):
        rank = float(np.clip(rng.normal(0.2, 0.08), 0.0, 1.0))
        features = _feature_frame(rank)
        samples.append(TradeSample("AAA", f"e{i}", f"x{i}", features,
                                   pnl=120.0, label=1))
    for i in range(n_bad):
        rank = float(np.clip(rng.normal(0.9, 0.05), 0.0, 1.0))
        features = _feature_frame(rank)
        samples.append(TradeSample("AAA", f"b{i}", f"y{i}", features,
                                   pnl=-150.0, label=0))
    return samples


# ── 特征层 ────────────────────────────────────────────────────────────────

def test_features_extract_price_rank_and_warmup():
    bars = _bars(60)
    cfg = FeatureConfig(price_rank_windows=(20,), vol_windows=(5,),
                        ret_windows=(5,), gap_lookback=20)

    early = extract_features(bars, 5, cfg)
    late = extract_features(bars, 59, cfg)

    assert early["warmup"] == 1.0          # 历史不足
    assert late["warmup"] == 0.0
    assert 0.0 <= late["price_rank_20"] <= 1.0
    assert late["price_rank_20"] == 1.0    # 单调上涨 → 当天是窗口内最高
    assert late["vol_5"] > 0.0


def test_features_reject_out_of_range_index():
    with pytest.raises(IndexError):
        extract_features(_bars(5), 5)


def test_build_feature_table_covers_every_bar():
    bars_map = {"AAA": _bars(30)}

    table = build_feature_table(bars_map)

    assert len(table) == 30
    assert ("AAA", bars_map["AAA"][29]["date"]) in table


# ── 数据集 ────────────────────────────────────────────────────────────────

def test_round_trip_samples_pairs_buy_and_sell():
    trades = [
        {"security_id": "AAA", "date": "d1", "side": "buy",
         "qty": 100, "price": 10.0, "fee": 1.0},
        {"security_id": "AAA", "date": "d2", "side": "sell",
         "qty": 100, "price": 11.0, "fee": 1.0},
    ]
    table = {("AAA", "d1"): _feature_frame(0.5)}

    samples = round_trip_samples(trades, table)

    assert len(samples) == 1
    sample = samples[0]
    assert sample.entry_date == "d1" and sample.exit_date == "d2"
    assert sample.pnl == pytest.approx(98.0)      # (11-10)*100 - 1 - 1
    assert sample.label == 1


def test_round_trip_samples_marks_losing_trade_as_bad():
    trades = [
        {"security_id": "AAA", "date": "d1", "side": "buy",
         "qty": 100, "price": 10.0, "fee": 0.0},
        {"security_id": "AAA", "date": "d2", "side": "sell",
         "qty": 100, "price": 9.0, "fee": 0.0},
    ]
    samples = round_trip_samples(
        trades, {("AAA", "d1"): _feature_frame(0.5)})

    assert samples[0].label == 0
    assert samples[0].pnl < 0


# ── 主裁 ──────────────────────────────────────────────────────────────────

def test_ump_main_learns_a_blocking_cluster():
    ump = UmpMain(UmpConfig(n_components=2, bad_ratio_threshold=0.6,
                            min_cluster_size=5))

    report = ump.fit(_training_set())

    assert report.n_samples == 240
    assert report.n_bad == 120
    assert report.blocked_clusters, "高乖离样本簇应被判为拦截簇"
    assert ump.decide(_feature_frame(0.95)).block is True
    assert ump.decide(_feature_frame(0.15)).block is False


def test_ump_requires_enough_samples():
    ump = UmpMain(UmpConfig(n_components=4))
    with pytest.raises(ConfigurationError):
        ump.fit(_training_set(n_good=1, n_bad=1))


def test_ump_decide_before_fit_is_rejected():
    with pytest.raises(ConfigurationError):
        UmpMain().decide(_feature_frame(0.5))


def test_ump_dump_load_roundtrip_keeps_decisions(tmp_path):
    ump = UmpMain(UmpConfig(n_components=2, bad_ratio_threshold=0.6))
    ump.fit(_training_set())
    path = ump.dump(tmp_path / "ump_main.json")

    reloaded = UmpMain.load(path)

    probes = [_feature_frame(0.1), _feature_frame(0.5), _feature_frame(0.95)]
    assert [ump.decide(p).block for p in probes] == [
        reloaded.decide(p).block for p in probes
    ]
    assert reloaded.report is not None
    assert reloaded.report.n_samples == 240


# ── 评估 ──────────────────────────────────────────────────────────────────

def test_evaluate_blocking_reports_counts_and_pnl():
    ump = UmpMain(UmpConfig(n_components=2, bad_ratio_threshold=0.6))
    samples = _training_set()
    ump.fit(samples)

    report = evaluate_blocking(samples, ump)

    assert report["total"] == 240
    assert report["blocked"] > 0
    assert report["correct_blocks"] + report["wrong_blocks"] == report["blocked"]
    # 被拦截的以坏交易为主 → 拦截后整体盈亏改善
    assert report["pnl_delta"] > 0
    assert 0.0 <= (report["block_precision"] or 0.0) <= 1.0


# ── 风控插件 ──────────────────────────────────────────────────────────────

def test_ump_plugin_blocks_buy_but_never_blocks_sell():
    from quant.portfolio.risk import OrderIntent, RiskContext

    ump = UmpMain(UmpConfig(n_components=2, bad_ratio_threshold=0.6))
    ump.fit(_training_set())
    table = {("AAA", "d1"): _feature_frame(0.95)}
    plugin = UmpRiskPlugin(ump, table)
    ctx = RiskContext(bar={"close": 10.0}, cash=1000.0, shares={},
                      avg_cost={}, date="d1")

    blocked = plugin.evaluate(ctx, OrderIntent("AAA", 100, 10.0, "buy", "d1"))
    allowed_sell = plugin.evaluate(
        ctx, OrderIntent("AAA", 100, 10.0, "sell", "d1"))

    assert blocked.action == "block"
    assert blocked.plugin == "ump_main"
    assert allowed_sell.action == "allow"
    assert plugin.checked == 1
    assert plugin.blocked == 1


def test_ump_plugin_allows_when_features_missing():
    from quant.portfolio.risk import OrderIntent, RiskContext

    ump = UmpMain(UmpConfig(n_components=2))
    ump.fit(_training_set())
    plugin = UmpRiskPlugin(ump, feature_table={})
    ctx = RiskContext(bar={"close": 10.0}, cash=1000.0, shares={},
                      avg_cost={}, date="missing")

    decision = plugin.evaluate(ctx, OrderIntent("AAA", 100, 10.0, "buy",
                                                "missing"))

    assert decision.action == "allow"
    assert plugin.checked == 0


# ── 训练 / 样本外验证 ────────────────────────────────────────────────────

def _dated_training_set(n: int = 240) -> list[TradeSample]:
    """好坏交易交替，日期递增 → 训练/测试两半都含两类样本。"""
    samples: list[TradeSample] = []
    for i in range(n):
        bad = (i % 2 == 1)
        rank = 0.9 if bad else 0.2
        samples.append(TradeSample(
            security_id="AAA",
            entry_date=f"2026-{i:04d}",
            exit_date=f"2026-{i:04d}-x",
            features=_feature_frame(rank),
            pnl=-150.0 if bad else 120.0,
            label=0 if bad else 1,
        ))
    return samples


def test_split_samples_keeps_chronological_order():
    from quant.ump.training import split_samples

    train, test = split_samples(_dated_training_set(100), train_ratio=0.7)

    assert len(train) == 70 and len(test) == 30
    assert max(s.entry_date for s in train) < min(s.entry_date for s in test)


def test_split_samples_rejects_degenerate_ratio():
    from quant.ump.training import split_samples

    with pytest.raises(ConfigurationError):
        split_samples(_dated_training_set(10), train_ratio=1.0)


def test_train_and_validate_reports_out_of_sample_effect():
    from quant.ump.training import train_and_validate

    model, report = train_and_validate(
        _dated_training_set(), config=UmpConfig(n_components=2,
                                                bad_ratio_threshold=0.6))

    assert report.train_size == 168 and report.test_size == 72
    assert report.test_bad == 36
    assert report.blocked_clusters
    assert report.out_of_sample["total"] == report.test_size
    # 坏交易被拦 → 样本外净改善
    assert report.improved is True
    assert report.out_of_sample["pnl_delta"] > 0


# ── 风控链接入 ────────────────────────────────────────────────────────────

def test_attach_ump_risk_chain_appends_plugin(tmp_path):
    from quant.ump.integration import attach_ump_risk_chain

    ump = UmpMain(UmpConfig(n_components=2, bad_ratio_threshold=0.6))
    ump.fit(_dated_training_set())
    path = ump.dump(tmp_path / "ump.json")
    bars_map = {"AAA": _bars(30)}

    config = attach_ump_risk_chain({}, model_path=path, bars_map=bars_map)

    chain = config["risk_chain"]
    assert len(chain) == 1
    assert isinstance(chain[0], UmpRiskPlugin)
    assert config["ump"]["features"] == 30
    assert config["ump"]["blocked_clusters"]


def test_attach_ump_risk_chain_keeps_existing_plugins(tmp_path):
    from quant.portfolio.risk import PositionCap
    from quant.ump.integration import attach_ump_risk_chain

    ump = UmpMain(UmpConfig(n_components=2, bad_ratio_threshold=0.6))
    ump.fit(_dated_training_set())
    path = ump.dump(tmp_path / "ump.json")

    config = attach_ump_risk_chain(
        {"risk_chain": [PositionCap(max_qty=5_000)]},
        model_path=path, bars_map={"AAA": _bars(20)})

    chain = config["risk_chain"]
    assert isinstance(chain[0], PositionCap)      # 硬性风控仍在前
    assert isinstance(chain[-1], UmpRiskPlugin)   # 裁判追加在链尾


def test_attach_uses_feature_config_persisted_with_main_model(tmp_path):
    from quant.ump.integration import attach_ump_risk_chain

    feature_config = FeatureConfig(
        price_rank_windows=(10,), vol_windows=(5,), ret_windows=(5,),
        gap_lookback=10,
    )
    samples = []
    for i in range(20):
        good = i % 2 == 0
        samples.append(TradeSample(
            "AAA", f"event-{i}", f"exit-{i}",
            {"price_rank_10": 0.2 if good else 0.9, "vol_5": 0.01},
            pnl=100.0 if good else -100.0, label=1 if good else 0,
        ))
    ump = UmpMain(UmpConfig(
        n_components=2, bad_ratio_threshold=0.6,
        feature_config=feature_config,
    ))
    ump.fit(samples)
    path = ump.dump(tmp_path / "custom-windows.json")

    loaded = UmpMain.load(path)
    assert loaded.config.feature_config == feature_config

    bars = _bars(30)
    config = attach_ump_risk_chain(
        {}, model_path=path, bars_map={"AAA": bars})
    features = config["risk_chain"][0].feature_table[("AAA", bars[-1]["date"])]
    assert "price_rank_10" in features
    assert "price_rank_20" not in features
    assert set(loaded.feature_names) <= set(features)


# ── 边裁 ──────────────────────────────────────────────────────────────────

def _edge_frame(vol: float, rank: float = 0.5) -> dict:
    return {"vol_20": vol, "price_rank_20": rank, "gap_up_days": 10.0,
            "bars_seen": 120.0}


def _volatility_separated_set(n: int = 120) -> list[TradeSample]:
    """高波动 → 坏交易；低波动 → 好交易（边裁应当学到这条规则）。"""
    rng = np.random.default_rng(3)
    samples: list[TradeSample] = []
    for i in range(n):
        good = (i % 2 == 0)
        vol = float(rng.normal(0.006, 0.001)) if good \
            else float(rng.normal(0.05, 0.004))
        samples.append(TradeSample(
            "AAA", f"e{i}", f"x{i}", _edge_frame(vol),
            pnl=100.0 if good else -100.0,
            label=1 if good else 0,
        ))
    return samples


def _uninformative_set(n: int = 120) -> list[TradeSample]:
    """标签与特征无关（按 vol 排序后严格交替）→ 主裁/边裁都学不到规则。"""
    rng = np.random.default_rng(5)
    vols = sorted(0.005 + 0.004 * float(rng.random()) for _ in range(n))
    samples: list[TradeSample] = []
    for i, vol in enumerate(vols):
        good = (i % 2 == 0)          # 在 vol 排序后交替 → 任何区间都约 50% 坏
        samples.append(TradeSample(
            "AAA", f"e{i}", f"x{i}", _edge_frame(vol, rank=(i % 5) / 5),
            pnl=100.0 if good else -100.0,
            label=1 if good else 0,
        ))
    return samples


def test_edge_rule_learns_high_volatility_threshold():
    from quant.ump.edge import EdgeRule, EdgeRuleConfig

    rule = EdgeRule.learn(
        _volatility_separated_set(),
        EdgeRuleConfig(feature="vol_20", direction="above",
                       target_bad_ratio=0.8, min_support=5),
    )

    assert rule is not None
    assert rule.feature == "vol_20"
    # 阈值落在「低波动组最大值」附近，即两簇之间
    assert 0.005 < rule.threshold < 0.05
    assert rule.bad_ratio >= 0.8
    assert rule.evaluate(_edge_frame(0.06)).block is True
    assert rule.evaluate(_edge_frame(0.005)).block is False


def test_edge_rule_returns_none_without_signal():
    from quant.ump.edge import EdgeRule, EdgeRuleConfig

    rule = EdgeRule.learn(
        _uninformative_set(),
        EdgeRuleConfig(feature="vol_20", direction="above",
                       target_bad_ratio=0.99, min_support=5),
    )

    assert rule is None


def test_edge_judge_learn_and_weighted_vote():
    from quant.ump.edge import EdgeJudge, EdgeRuleConfig

    judge = EdgeJudge.learn(
        _volatility_separated_set(),
        [EdgeRuleConfig(feature="vol_20", direction="above",
                        target_bad_ratio=0.8, min_support=5)],
        threshold=0.6,
    )

    assert judge.rules, "应学到至少一条规则"
    assert judge.decide(_edge_frame(0.06)).block is True
    assert judge.decide(_edge_frame(0.005)).block is False
    assert judge.feature_names == ("vol_20",)


def test_edge_judge_persist_roundtrip(tmp_path):
    from quant.ump.edge import EdgeJudge, EdgeRuleConfig

    judge = EdgeJudge.learn(
        _volatility_separated_set(),
        [EdgeRuleConfig(feature="vol_20", direction="above",
                        target_bad_ratio=0.8, min_support=5)],
    )
    path = judge.dump(tmp_path / "edges.json")

    reloaded = EdgeJudge.load(path)

    probe = _edge_frame(0.06)
    assert judge.decide(probe).block == reloaded.decide(probe).block is True
    assert reloaded.rules[0].threshold == judge.rules[0].threshold


# ── 综合裁决 ──────────────────────────────────────────────────────────────

def _committee_with_signal_edge():
    from quant.ump.committee import UmpCommittee
    from quant.ump.edge import EdgeJudge, EdgeRuleConfig

    # 主裁在无信息数据上训练 → 不产生拦截簇（对任何输入都放行）
    main = UmpMain(UmpConfig(n_components=2, bad_ratio_threshold=1.0))
    main.fit(_uninformative_set())
    edges = EdgeJudge.learn(
        _volatility_separated_set(),
        [EdgeRuleConfig(feature="vol_20", direction="above",
                        target_bad_ratio=0.8, min_support=5)],
    )
    return UmpCommittee(main=main, edges=edges, mode="any")


def test_committee_any_mode_blocks_when_edge_flags(tmp_path):
    committee = _committee_with_signal_edge()

    blocked = committee.decide(_edge_frame(0.06))
    allowed = committee.decide(_edge_frame(0.005))

    assert blocked.block is True
    assert "edge" in blocked.reason
    assert allowed.block is False
    assert committee.blocked_by.get("edge") == 1


def test_committee_all_mode_requires_agreement(tmp_path):
    from dataclasses import replace

    committee = _committee_with_signal_edge()
    strict = replace(committee, mode="all")

    # 主裁放行 + 边裁拦截 → all 模式下不拦
    assert strict.decide(_edge_frame(0.06)).block is False


def test_committee_dump_load(tmp_path):
    from quant.ump.committee import UmpCommittee

    committee = _committee_with_signal_edge()
    base = committee.dump(tmp_path / "model")

    reloaded = UmpCommittee.load(base)

    probe = _edge_frame(0.06)
    assert reloaded.decide(probe).block == committee.decide(probe).block is True
    assert reloaded.feature_names == committee.feature_names


def test_plugin_accepts_committee():
    from quant.portfolio.risk import OrderIntent, RiskContext

    committee = _committee_with_signal_edge()
    plugin = UmpRiskPlugin(committee, {("AAA", "d1"): _edge_frame(0.06)})
    ctx = RiskContext(bar={"close": 10.0}, cash=1000.0, shares={},
                      avg_cost={}, date="d1")

    decision = plugin.evaluate(ctx, OrderIntent("AAA", 100, 10.0, "buy", "d1"))

    assert decision.action == "block"
    assert "edge" in decision.reason


# ── 边裁权重自动学习 ──────────────────────────────────────────────────────

def _two_rule_samples(n: int = 30) -> list[TradeSample]:
    """f_good 只在高坏交易里出现；f_noisy 好坏都出现。"""
    samples: list[TradeSample] = []
    for i in range(n):
        samples.append(TradeSample(
            "AAA", f"bad{i}", f"xb{i}",
            {"f_good": 0.9, "f_noisy": 0.8}, pnl=-100.0, label=0))
    for i in range(n):
        samples.append(TradeSample(
            "AAA", f"good{i}", f"xg{i}",
            {"f_good": 0.1, "f_noisy": 0.8}, pnl=100.0, label=1))
    return samples


def test_learn_weights_rewards_the_precise_rule():
    from quant.ump.edge import EdgeRule, learn_weights

    samples = _two_rule_samples()
    rules = [
        EdgeRule(name="good", feature="f_good", direction="above",
                 threshold=0.5, bad_ratio=1.0, support=30),
        EdgeRule(name="noisy", feature="f_noisy", direction="above",
                 threshold=0.5, bad_ratio=0.5, support=60),
    ]

    weighted, reports = learn_weights(samples, rules, min_precision=0.4)

    by_name = {r.name: r for r in weighted}
    assert by_name["good"].weight == pytest.approx(1.0)      # 精确率最高 → 归一化到 1
    assert 0 < by_name["noisy"].weight < by_name["good"].weight

    stats = {r.name: r for r in reports}
    assert stats["good"].precision == 1.0 and stats["good"].hits == 30
    assert stats["noisy"].precision == 0.5 and stats["noisy"].hits == 60


def test_learn_weights_zeroes_noisy_rule_below_precision_floor():
    from quant.ump.edge import EdgeRule, learn_weights

    rules = [
        EdgeRule(name="good", feature="f_good", direction="above",
                 threshold=0.5, bad_ratio=1.0, support=30),
        EdgeRule(name="noisy", feature="f_noisy", direction="above",
                 threshold=0.5, bad_ratio=0.5, support=60),
    ]

    weighted, reports = learn_weights(_two_rule_samples(), rules,
                                      min_precision=0.6)

    by_name = {r.name: r for r in weighted}
    assert by_name["good"].weight == pytest.approx(1.0)
    assert by_name["noisy"].weight == 0.0


def test_learn_weights_validates_inputs():
    from quant.ump.edge import EdgeRule, learn_weights

    rule = EdgeRule(name="r", feature="f_good", direction="above",
                    threshold=0.5, bad_ratio=1.0, support=30)
    with pytest.raises(ConfigurationError):
        learn_weights([], [rule])
    with pytest.raises(ConfigurationError):
        learn_weights(_two_rule_samples(), [rule], min_hits=0)
    with pytest.raises(ConfigurationError):
        learn_weights(_two_rule_samples(), [rule], alpha=1.5)


def test_edge_judge_learn_with_weights_end_to_end():
    """端到端：学规则 → 自动赋权 → 加权投票生效。"""
    from quant.ump.edge import EdgeJudge, EdgeRuleConfig

    samples = _two_rule_samples()
    judge, reports = EdgeJudge.learn_with_weights(
        samples,
        [EdgeRuleConfig(feature="f_good", direction="above",
                        target_bad_ratio=0.8, min_support=5),
         EdgeRuleConfig(feature="f_noisy", direction="above",
                        target_bad_ratio=0.4, min_support=5)],
        threshold=0.6, min_precision=0.4,
    )

    assert judge.rules, "应学到至少一条规则"
    assert all(r.weight >= 0 for r in judge.rules)
    weights = {r.feature: r.weight for r in judge.rules}
    assert weights["f_good"] > weights["f_noisy"]
    stats = {r.name: r for r in reports}
    good_name = next(r.name for r in judge.rules if r.feature == "f_good")
    assert stats[good_name].precision == 1.0
