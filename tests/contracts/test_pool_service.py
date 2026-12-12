import pytest

from quant.pool.filters import FilterError, apply_filters, validate_filter
from quant.pool.service import PoolError, PoolService
from quant.pool.store import PoolStore


class TestLimitFilter:
    def test_limit(self):
        out = apply_filters(["a", "b", "c"], [{"type": "limit", "n": 2}], {})
        assert out == ["a", "b"]

    def test_limit_invalid(self):
        with pytest.raises(FilterError):
            apply_filters(["a"], [{"type": "limit", "n": 0}], {})


class TestFactorFilter:
    def _bars(self, code, n=30):
        close = 10.5 if code == "A" else 10.0
        return [
            {"date": f"2024-01-{i + 1:02d}", "open": 10 + i, "close": close + i,
             "high": 12 + i, "low": 9 + i, "volume": 1000}
            for i in range(n)
        ]

    def test_missing_alpha_ids_rejected(self):
        ctx = {"fetch_bars": lambda c, s, e=None: self._bars(c)}
        with pytest.raises(FilterError):
            apply_filters(["A"], [{"type": "factor", "alpha_ids": []}], ctx)

    def test_insufficient_bars_return_empty(self):
        ctx = {"fetch_bars": lambda c, s, e=None: self._bars(c, n=1)}
        out = apply_filters(["A", "B"],
                            [{"type": "factor", "alpha_ids": ["alpha101_001"], "top_n": 1}], ctx)
        assert out == []

    def test_ranking_respects_top_n_and_ascending(self):
        ctx = {"fetch_bars": lambda c, s, e=None: self._bars(c)}
        spec = {"type": "factor", "alpha_ids": ["alpha101_001"], "top_n": 1}
        assert apply_filters(["A", "B"], [spec], ctx) == ["B"]
        assert apply_filters(["A", "B"], [{**spec, "ascending": True}], ctx) == ["A"]


class TestNewsFilter:
    def test_intersection(self):
        ctx = {"hotspot_scores": lambda **kw: {"sh600519": 2.0, "sz000001": 0.5}}
        out = apply_filters(["sh600519", "sz000001", "sh000300"],
                            [{"type": "news", "min_score": 1.0}], ctx)
        assert out == ["sh600519"]

    def test_missing_capability(self):
        with pytest.raises(FilterError):
            apply_filters(["sh600519"], [{"type": "news"}], {})

    def test_negative_excludes(self):
        ctx = {"negative_scores": lambda codes: {"sh600519": 3, "sz000001": 0}}
        out = apply_filters(["sh600519", "sz000001", "sh000300"],
                            [{"type": "news", "mode": "negative", "min_score": 1.0}], ctx)
        assert out == ["sz000001", "sh000300"]

    def test_negative_missing_capability(self):
        with pytest.raises(FilterError):
            apply_filters(["sh600519"], [{"type": "news", "mode": "negative"}], {})

    def test_positive_keeps(self):
        ctx = {"positive_scores": lambda codes: {"sh600519": 2, "sz000001": 0}}
        out = apply_filters(["sh600519", "sz000001", "sh000300"],
                            [{"type": "news", "mode": "positive", "min_score": 1.0}], ctx)
        assert out == ["sh600519"]

    def test_positive_missing_capability(self):
        with pytest.raises(FilterError):
            apply_filters(["sh600519"], [{"type": "news", "mode": "positive"}], {})

    def test_negative_keep_selects(self):
        ctx = {"negative_scores": lambda codes: {"sh600519": 3, "sz000001": 0}}
        out = apply_filters(["sh600519", "sz000001"],
                            [{"type": "news", "mode": "negative_keep", "min_score": 1.0}], ctx)
        assert out == ["sh600519"]

    def test_invalid_scores_are_treated_as_zero(self):
        ctx = {"negative_scores": lambda codes: {"sh600519": "invalid"}}
        out = apply_filters(["sh600519"],
                            [{"type": "news", "mode": "negative_keep", "min_score": 1.0}], ctx)
        assert out == []

    def test_hot_capability_without_keyword_arguments(self):
        ctx = {"hotspot_scores": lambda: {"sh600519": 2.0}}
        out = apply_filters(["sh600519", "sz000001"],
                            [{"type": "news", "min_score": 1.0}], ctx)
        assert out == ["sh600519"]


class TestNegativeNewsFilter:
    CTX = {"negative_scores": lambda codes: {"sh600519": 3, "sz000001": 0}}

    def test_exclude(self):
        out = apply_filters(["sh600519", "sz000001"],
                            [{"type": "negative_news", "mode": "exclude", "min_score": 1.0}],
                            self.CTX)
        assert out == ["sz000001"]

    def test_keep(self):
        out = apply_filters(["sh600519", "sz000001"],
                            [{"type": "negative_news", "mode": "keep", "min_score": 1.0}],
                            self.CTX)
        assert out == ["sh600519"]

    def test_default_mode_exclude(self):
        out = apply_filters(["sh600519", "sz000001"],
                            [{"type": "negative_news"}], self.CTX)
        assert out == ["sz000001"]

    def test_bad_mode_rejected(self):
        with pytest.raises(FilterError):
            apply_filters(["sh600519"], [{"type": "negative_news", "mode": "xxx"}], self.CTX)

    def test_missing_capability(self):
        with pytest.raises(FilterError):
            apply_filters(["sh600519"], [{"type": "negative_news"}], {})

    def test_positive_mode_keeps_good_news(self):
        ctx = {"positive_scores": lambda codes: {"sh600519": 2}, "negative_scores": lambda codes: {}}
        out = apply_filters(["sh600519", "sz000001"],
                            [{"type": "negative_news", "mode": "positive", "min_score": 1.0}], ctx)
        assert out == ["sh600519"]

    def test_positive_missing_capability(self):
        with pytest.raises(FilterError):
            apply_filters(["sh600519"], [{"type": "negative_news", "mode": "positive"}], {})


class TestStrategyFilter:
    def _bars(self, code="A", n=30):
        return [{
            "date": f"2024-01-{i + 1:02d}", "open": 10, "close": 10 + i * 0.1,
            "high": 11, "low": 9, "volume": 1000, "code": code
        } for i in range(n)]

    def test_keep_buy_signal(self):

        def gen(bars, stype, params):
            sig = [0] * len(bars)
            if bars and bars[0]["code"] == "A":
                sig[-1] = 1
            return sig

        ctx = {"fetch_bars": lambda c, s, e=None: self._bars(c),
               "gen_signals": gen}
        out = apply_filters(["A", "B"],
                            [{"type": "strategy", "strategy": "ma_cross",
                              "params": {}, "recent": 3}], ctx)
        assert out == ["A"]


class TestValidate:
    def test_unknown_type(self):
        with pytest.raises(FilterError):
            validate_filter({"type": "magic"})

    def test_disabled_skipped(self):
        assert apply_filters(["a", "b"],
                             [{"type": "limit", "n": 1, "enabled": False}], {}) == ["a", "b"]


@pytest.fixture
def store(tmp_path):
    return PoolStore(str(tmp_path / "pools.json"))


class TestResolve:
    def test_layered_filters(self, store):
        root = store.create("backtest", "根", members=["a", "b", "c", "d"])
        mid = store.create("backtest", "中", parent_id=root["id"],
                           filters=[{"type": "limit", "n": 3}])
        leaf = store.create("backtest", "叶", parent_id=mid["id"],
                            filters=[{"type": "limit", "n": 2}])
        svc = PoolService(store, ctx={})
        r = svc.resolve(leaf["id"])
        assert r["members"] == ["a", "b"]
        assert [(t["in"], t["out"]) for t in r["timeline"]] == [(4, 4), (4, 3), (3, 2)]
        assert store.get(leaf["id"])["resolved"]["members"] == ["a", "b"]

    def test_resolve_missing_pool(self, store):
        svc = PoolService(store, ctx={})
        with pytest.raises(PoolError):
            svc.resolve("p_nope")


class _FakeBacktest:
    def __init__(self, table):
        self.table = table

    def __call__(self, config):
        key = config["params"].get("long") if "params" in config else None
        if "portfolio" in config:
            alpha = tuple(config["portfolio"].get("alpha_ids") or [])
            score = self.table.get(("alpha", alpha), 0.0)
        else:
            score = self.table.get(("strategy", key), 0.0)
        return {"id": "run_x", "metrics": {"total_return": score, "sharpe": score}}


class TestOptimize:
    def test_strategy_grid_picks_best(self, store):
        p = store.create("backtest", "A", members=["sh600519"])
        bt = _FakeBacktest({("strategy", 20): 0.05, ("strategy", 30): 0.12})
        svc = PoolService(store, backtest_run=bt, ctx={})
        r = svc.optimize(p["id"], {"kind": "strategy", "types": ["ma_cross"],
                                   "params_grid": {"long": [20, 30]},
                                   "metric": "total_return"}, apply_best=True)
        assert r["best"]["candidate"]["params"]["long"] == 30
        assert r["applied"] is True
        assert store.get(p["id"])["strategy"] == {"type": "ma_cross",
                                                  "params": {"long": 30}}

    def test_alpha_grid_picks_best(self, store):
        p = store.create("backtest", "A", members=["sh600519"])
        bt = _FakeBacktest({("alpha", ("roc20",)): 0.03,
                            ("alpha", ("roc20", "rank60")): 0.09})
        svc = PoolService(store, backtest_run=bt, ctx={})
        r = svc.optimize(p["id"], {"kind": "alpha",
                                   "alpha_sets": [["roc20"], ["roc20", "rank60"]],
                                   "top_n": [5], "metric": "total_return"},
                         apply_best=True)
        assert r["best"]["candidate"]["alpha_ids"] == ["roc20", "rank60"]
        cfg = store.get(p["id"])["backtest_cfg"]
        assert cfg["mode"] == "alpha_screen" and cfg["alpha_ids"] == ["roc20", "rank60"]

    def test_empty_pool_rejected(self, store):
        p = store.create("backtest", "A")
        svc = PoolService(store, backtest_run=_FakeBacktest({}), ctx={})
        with pytest.raises(PoolError):
            svc.optimize(p["id"], {"kind": "strategy", "types": ["ma_cross"]})


class TestSync:
    def test_sync_copies_strategy_and_filters(self, store):
        bt = store.create("backtest", "BT", members=["a"],
                          filters=[{"type": "limit", "n": 5}],
                          strategy={"type": "rsi", "params": {"n": 14}})
        pr = store.create("predict", "PR", linked_pool_id=bt["id"])
        svc = PoolService(store, ctx={})
        r = svc.sync_from_backtest(pr["id"])
        assert "strategy" in r["changed"] and "filters" in r["changed"]
        pool = store.get(pr["id"])
        assert pool["strategy"] == {"type": "rsi", "params": {"n": 14}}
        assert pool["filters"] == [{"type": "limit", "n": 5}]

    def test_sync_rejects_same_kind(self, store):
        a = store.create("backtest", "A", members=["x"])
        b = store.create("backtest", "B", members=["y"])
        svc = PoolService(store, ctx={})
        with pytest.raises(PoolError):
            svc.sync_from_backtest(b["id"], backtest_pool_id=a["id"])
