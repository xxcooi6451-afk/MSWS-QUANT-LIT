"""P2 Task5 契约测试：多因子打分 → 横截面排名 → targets（纯库函数，零网络）。"""
from quant.factors.screener import (
    rank_scores,
    targets_from_ranking,
    zscore,
)


def test_zscore_basic():
    z = zscore([1.0, 2.0, 3.0])
    assert abs(sum(z)) < 1e-9


def test_rank_scores_combines_factors():
    # a 在两因子上均显著最好（mom 秩 1.0、turnover 秩 1.0），c 均显著最差，
    # 故最高分 a 与最低分 c 由多因子合成决定，而非 sid 键序 tie-break 落位。
    fv = {"mom_20":    {"a": 0.9,  "b": 0.1,  "c": -0.5},
          "turnover":  {"a": 5.0,  "b": 1.0,  "c": 0.2}}
    ranked = rank_scores(fv)
    assert ranked[0][0] == "a"   # 两个因子 a 均最好
    assert ranked[-1][0] == "c"


def test_missing_factor_excludes_sid():
    fv = {"f1": {"a": 1.0, "b": 2.0}, "f2": {"a": 1.0}}
    ranked = rank_scores(fv)
    assert [sid for sid, _ in ranked] == ["a"]


def test_targets_top_n_equal_weight():
    ranked = [("a", 1.0), ("b", 0.5), ("c", 0.1)]
    t = targets_from_ranking(ranked, {"a": 10.0, "b": 10.0, "c": 10.0},
                             cash=200_000, top_n=2)
    assert set(t) == {"a", "b"}
    assert t["a"] == 10000 and t["b"] == 10000  # 各 10 万 / 价 10 = 1 万股


def test_top_n_larger_than_universe():
    ranked = [("a", 1.0)]
    t = targets_from_ranking(ranked, {"a": 10.0}, 100_000, top_n=5)
    assert t == {"a": 10000}


def test_zscore_degenerate_returns_zero():
    # 单点、恒值序列、空序列的 std=0 分支：不抛错，返回全零/空。
    assert zscore([5.0]) == [0.0]
    assert zscore([3.0, 3.0, 3.0]) == [0.0, 0.0, 0.0]
    assert zscore([]) == []


def test_rank_scores_weights_dominates_ordering():
    # 两因子排名互补：a 在 f1 最好、b 在 f2 最好，等权时打成平手；
    # 给首要因子 f1 更高权重（2.0 vs 1.0）后 a 明显领先，验证加权主导排序。
    fv = {"f1": {"a": 100.0, "b": 0.0},
          "f2": {"a": 0.0,   "b": 100.0}}
    ranked = rank_scores(fv, weights={"f1": 2.0, "f2": 1.0})
    assert ranked[0][0] == "a"
    assert ranked[0][1] > ranked[1][1]   # a 综合分严格高于 b


def test_rank_scores_empty_universe_and_empty_factor():
    # 空宇宙与空因子：返回空 list，不抛错。
    assert rank_scores({}) == []
    assert rank_scores({"f1": {}}) == []


def test_step4_integration_factor_shape():
    """Step4 集成冒烟：接口形状对接验证（不拉真实数据）。

    Registry.fetch → {date: {factor: return}}（日期×因子维度）。
    screener.rank_scores 需要 {factor: {sid: value}}（因子×标的）维度。
    这里用个带 fetch() 的最小假对象（鸭子类型）模拟 Registry，
    验证其 dict 输出形状可转成 rank_scores 所需形状，并断言排名顺序。
    """
    class FakeFactorRegistry:
        provider_id = "fake"

        def fetch(self, factors, start, end):
            return {
                "2026-09-14": {"mom_20": 0.10, "turnover": 1.0},
                "2026-09-13": {"mom_20": 0.05, "turnover": 2.0},
                "2026-09-12": {"mom_20": -0.02, "turnover": 3.0},
            }

    fake = FakeFactorRegistry()
    raw = fake.fetch(["mom_20", "turnover"], "2026-09-12", "2026-09-14")

    # 形状转换：{date: {factor: x}} → {factor: {sid: x}}
    # 日期在此充当 sid 占位，仅做接口形状对接演示（真实语义由标的解析层提供）。
    factor_sid = {}
    for _date, row in raw.items():
        for factor, value in row.items():
            factor_sid.setdefault(factor, {})[_date] = value

    ranked = rank_scores(factor_sid)
    # rank_scores 逐因子名次 [0,1]：mom 最优 14 落后 12，turnover 反之，
    # 三行合成总分相等 → 借 key 升序稳定排序 → 12、13、14。
    assert [sid for sid, _ in ranked] == ["2026-09-12", "2026-09-13", "2026-09-14"]
    assert ranked[0][0] == "2026-09-12"
    assert ranked[-1][0] == "2026-09-14"
