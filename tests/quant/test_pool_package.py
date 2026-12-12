"""直测 quant.pool（filters / store / service），此前 0% 覆盖。"""
import json

import pytest

from quant.exceptions import ConfigurationError
from quant.pool.filters import FILTER_TYPES, FilterError, apply_filters, validate_filter
from quant.pool.service import PoolError, PoolService
from quant.pool.store import KINDS, PoolStore, normalize_codes


class TestNormalizeCodes:
    def test_adds_exchange_prefix(self):
        assert normalize_codes(["600519", "000001", "300750"]) == [
            "sh600519", "sz000001", "sz300750",
        ]

    def test_keeps_existing_prefix_and_lowercases(self):
        assert normalize_codes(["SH600000", "sz000002"]) == ["sh600000", "sz000002"]

    def test_beijing_exchange(self):
        assert normalize_codes(["430047", "830799"]) == ["bj430047", "bj830799"]

    def test_deduplicates(self):
        assert normalize_codes(["600519", "sh600519", "SH600519"]) == ["sh600519"]

    def test_strips_spaces_and_ignores_blank(self):
        assert normalize_codes([" sh600519 ", "", None]) == ["sh600519"]

    def test_unknown_prefix_passes_through(self):
        assert normalize_codes(["hk00700"]) == ["hk00700"]

    def test_empty(self):
        assert normalize_codes([]) == []
        assert normalize_codes(None) == []


class TestValidateFilter:
    @pytest.mark.parametrize("ftype", FILTER_TYPES)
    def test_accepts_supported_types(self, ftype):
        assert validate_filter({"type": ftype}) is True

    def test_rejects_non_dict(self):
        with pytest.raises(FilterError):
            validate_filter("limit")

    def test_rejects_unknown_type(self):
        with pytest.raises(FilterError):
            validate_filter({"type": "nope"})

    def test_rejects_missing_type(self):
        with pytest.raises(FilterError):
            validate_filter({})


class TestApplyFilters:
    def test_limit_filter(self):
        members = ["a", "b", "c", "d"]
        out = apply_filters(members, [{"type": "limit", "n": 2}], {})
        assert out == ["a", "b"]

    def test_limit_default_is_20(self):
        members = ["s%02d" % i for i in range(30)]
        assert len(apply_filters(members, [{"type": "limit"}], {})) == 20

    def test_limit_non_positive_raises(self):
        with pytest.raises(FilterError):
            apply_filters(["a"], [{"type": "limit", "n": 0}], {})

    def test_disabled_filter_is_skipped(self):
        out = apply_filters(["a", "b"], [{"type": "limit", "n": 1, "enabled": False}], {})
        assert out == ["a", "b"]

    def test_unknown_type_raises(self):
        with pytest.raises(FilterError):
            apply_filters(["a"], [{"type": "nope"}], {})

    def test_empty_filters_is_passthrough(self):
        assert apply_filters(["a", "b"], [], {}) == ["a", "b"]
        assert apply_filters(["a"], None, {}) == ["a"]

    def test_empty_result_short_circuits(self):
        # 第一条过滤清空后不应再执行后续过滤
        filters = [{"type": "limit", "n": 1}, {"type": "limit", "n": 5}]
        assert apply_filters(["a", "b"], filters, {}) == ["a"]

    def test_negative_news_exclude(self):
        ctx = {"negative_scores": lambda members: dict.fromkeys(members, 2.0)}
        out = apply_filters(["sh600519", "sz000001"], [
            {"type": "negative_news", "mode": "exclude", "min_score": 1.0},
        ], ctx)
        assert out == []

    def test_negative_news_keep(self):
        ctx = {"negative_scores": lambda members: {"600519": 2.0, "000001": 0.1}}
        out = apply_filters(["sh600519", "sz000001"], [
            {"type": "negative_news", "mode": "keep", "min_score": 1.0},
        ], ctx)
        assert out == ["sh600519"]

    def test_news_exclude_negative_ignores_zero_scores(self):
        ctx = {"negative_scores": lambda members: {"600519": 0.0}}
        out = apply_filters(["sh600519", "sz000001"], [
            {"type": "news", "mode": "negative", "min_score": 0.5},
        ], ctx)
        assert out == ["sh600519", "sz000001"]

    def test_news_positive_mode_keeps_hot_items(self):
        ctx = {"positive_scores": lambda members: {"600519": 3.0}}
        out = apply_filters(["sh600519", "sz000001"], [
            {"type": "news", "mode": "positive", "min_score": 1.0},
        ], ctx)
        assert out == ["sh600519"]

    def test_positive_news_requires_ctx(self):
        with pytest.raises(FilterError):
            apply_filters(["sh600519"], [{"type": "news", "mode": "positive"}], {})

    def test_news_hot_uses_hotspot_scores(self):
        ctx = {"hotspot_scores": lambda **kw: {"600519": 5.0}}
        out = apply_filters(["sh600519", "sz000001"], [
            {"type": "news", "mode": "hot", "min_score": 1.0},
        ], ctx)
        assert out == ["sh600519"]

    def test_hot_scores_falls_back_without_kwargs(self):
        ctx = {"hotspot_scores": lambda: {"000001": 9.0}}
        out = apply_filters(["sh600519", "sz000001"], [
            {"type": "news", "mode": "hot", "min_score": 1.0},
        ], ctx)
        assert out == ["sz000001"]

    def test_hot_scores_rejects_bad_values(self):
        ctx = {"hotspot_scores": lambda **kw: {"600519": "bad", "000001": 2.0}}
        out = apply_filters(["sh600519", "sz000001"], [
            {"type": "news", "mode": "hot", "min_score": 1.0},
        ], ctx)
        assert out == ["sz000001"]

    def test_strategy_filter_keeps_recent_signal(self):
        bars = [{"date": "2024-01-01", "close": 1.0}, {"date": "2024-01-02", "close": 1.0}]
        ctx = {"fetch_bars": lambda code, start, end: bars,
               "gen_signals": lambda b, stype, params: [0, 1]}
        out = apply_filters(["sh600519", "sz000001"], [
            {"type": "strategy", "strategy": "ma_cross", "mode": "buy", "recent": 1},
        ], ctx)
        assert out == ["sh600519", "sz000001"]

    def test_strategy_filter_no_buy_drops_hit(self):
        bars = [{"date": "2024-01-01", "close": 1.0}, {"date": "2024-01-02", "close": 1.0}]
        ctx = {"fetch_bars": lambda code, start, end: bars,
               "gen_signals": lambda b, stype, params: [0, 1]}
        out = apply_filters(["sh600519"], [
            {"type": "strategy", "strategy": "ma_cross", "mode": "no_buy", "recent": 1},
        ], ctx)
        assert out == []

    def test_strategy_filter_skips_failing_fetch(self):
        def boom(code, start, end):
            raise RuntimeError("数据源故障")

        ctx = {"fetch_bars": boom, "gen_signals": lambda b, stype, params: [0, 1]}
        out = apply_filters(["sh600519"], [
            {"type": "strategy", "strategy": "ma_cross"},
        ], ctx)
        assert out == []

    def test_factor_filter_requires_alpha_ids(self):
        with pytest.raises(FilterError):
            apply_filters(["sh600519"], [{"type": "factor"}], {})

    def test_factor_filter_requires_fetch_bars(self):
        with pytest.raises(FilterError):
            apply_filters(["sh600519"],
                          [{"type": "factor", "alpha_ids": ["a1"]}], {})

    @staticmethod
    def _factor_ctx(bars):
        return {"fetch_bars": lambda code, start, end: bars}

    @staticmethod
    def _stub_factor_pipeline(monkeypatch, ranked):
        import quant.factors.screener as screener
        import quant.factors.zoo_screener as zoo

        seen = {}

        def fake_compute_factors(alpha_ids, panel):
            seen["alpha_ids"] = list(alpha_ids)
            seen["symbols"] = list(panel["close"].columns)
            return {"a1": dict.fromkeys(seen["symbols"], 1.0)}

        def fake_rank_scores(factor_values, weights=None):
            return list(ranked)

        monkeypatch.setattr(zoo, "compute_factors", fake_compute_factors)
        monkeypatch.setattr(screener, "rank_scores", fake_rank_scores)
        return seen

    def test_factor_filter_selects_top_ranked(self, monkeypatch):
        bars = [{"date": "2024-01-0%d" % i, "open": 1.0, "close": 1.0,
                 "high": 1.0, "low": 1.0, "volume": 100.0} for i in (1, 2, 3)]
        seen = self._stub_factor_pipeline(
            monkeypatch, [("sz000001", 2.0), ("sh600519", 1.0)])
        out = apply_filters(["sh600519", "sz000001"], [
            {"type": "factor", "alpha_ids": ["a1"], "top_n": 1},
        ], self._factor_ctx(bars))
        assert out == ["sz000001"]
        assert seen["alpha_ids"] == ["a1"]
        assert seen["symbols"] == ["sh600519", "sz000001"]

    def test_factor_filter_ascending_reverses_ranking(self, monkeypatch):
        bars = [{"date": "2024-01-0%d" % i, "open": 1.0, "close": 1.0,
                 "high": 1.0, "low": 1.0, "volume": 100.0} for i in (1, 2, 3)]
        self._stub_factor_pipeline(
            monkeypatch, [("sz000001", 2.0), ("sh600519", 1.0)])
        out = apply_filters(["sh600519", "sz000001"], [
            {"type": "factor", "alpha_ids": ["a1"], "ascending": True},
        ], self._factor_ctx(bars))
        assert out == ["sh600519", "sz000001"]

    def test_factor_filter_without_bars_returns_empty(self, monkeypatch):
        self._stub_factor_pipeline(monkeypatch, [("sh600519", 1.0)])
        out = apply_filters(["sh600519"], [
            {"type": "factor", "alpha_ids": ["a1"]},
        ], self._factor_ctx([]))
        assert out == []

    def test_factor_filter_single_bar_panel_returns_empty(self, monkeypatch):
        bars = [{"date": "2024-01-01", "open": 1.0, "close": 1.0,
                 "high": 1.0, "low": 1.0, "volume": 100.0}]
        self._stub_factor_pipeline(monkeypatch, [("sh600519", 1.0)])
        out = apply_filters(["sh600519"], [
            {"type": "factor", "alpha_ids": ["a1"]},
        ], self._factor_ctx(bars))
        assert out == []

    def test_factor_filter_skips_failing_fetch(self, monkeypatch):
        self._stub_factor_pipeline(monkeypatch, [("sh600519", 1.0)])

        def boom(code, start, end):
            raise RuntimeError("数据源故障")

        out = apply_filters(["sh600519"], [
            {"type": "factor", "alpha_ids": ["a1"]},
        ], {"fetch_bars": boom})
        assert out == []

    def test_strategy_filter_requires_strategy_field(self):
        with pytest.raises(FilterError):
            apply_filters(["sh600519"], [{"type": "strategy"}], {})

    def test_strategy_filter_requires_fetch_bars(self):
        with pytest.raises(FilterError):
            apply_filters(["sh600519"], [{"type": "strategy", "strategy": "ma_cross"}], {})


@pytest.fixture()
def store(tmp_path):
    return PoolStore(str(tmp_path / "pools.json"))


class TestPoolStore:
    def test_create_returns_full_record(self, store):
        pool = store.create("backtest", "我的回测池", members=["600519", "000001"])
        assert pool["id"].startswith("p_")
        assert pool["name"] == "我的回测池"
        assert pool["kind"] == "backtest"
        assert pool["members"] == ["sh600519", "sz000001"]   # 已规范化
        assert pool["version"] == 1
        assert store.get(pool["id"])["id"] == pool["id"]

    def test_create_rejects_bad_kind(self, store):
        with pytest.raises(ConfigurationError):
            store.create("nope", "x")

    def test_create_rejects_blank_name(self, store):
        with pytest.raises(ConfigurationError):
            store.create("backtest", "   ")

    def test_create_rejects_missing_parent(self, store):
        with pytest.raises(ConfigurationError):
            store.create("backtest", "child", parent_id="p_missing")

    def test_create_rejects_mixed_kind_parent(self, store):
        parent = store.create("backtest", "root")["id"]
        with pytest.raises(ConfigurationError):
            store.create("predict", "child", parent_id=parent)

    def test_linked_pool_must_be_other_kind(self, store):
        backtest = store.create("backtest", "b")["id"]
        with pytest.raises(ConfigurationError):
            store.create("backtest", "b2", linked_pool_id=backtest)
        pool = store.create("predict", "p", linked_pool_id=backtest)
        assert pool["linked_pool_id"] == backtest

    def test_create_rejects_missing_linked_pool(self, store):
        with pytest.raises(ConfigurationError):
            store.create("predict", "p", linked_pool_id="p_missing")

    def test_default_backtest_cfg_is_applied(self, store):
        pool = store.create("backtest", "p")
        assert pool["backtest_cfg"]["mode"] == "equal_weight"
        assert pool["backtest_cfg"]["top_n"] == 5

    def test_supported_kinds(self):
        assert set(KINDS) == {"backtest", "predict", "theme"}

    def test_list_pools_filters_by_kind(self, store):
        store.create("backtest", "b1")
        store.create("predict", "p1")
        assert len(store.list_pools()) == 2
        assert len(store.list_pools(kind="predict")) == 1

    def test_get_missing_returns_none(self, store):
        assert store.get("p_missing") is None

    def test_get_returns_isolated_copy(self, store):
        pid = store.create("backtest", "p", members=["600519"])["id"]
        got = store.get(pid)
        got["members"].append("sz000001")
        assert store.get(pid)["members"] == ["sh600519"]

    def test_children_and_chain_and_tree(self, store):
        root = store.create("backtest", "root")["id"]
        child = store.create("backtest", "child", parent_id=root)["id"]
        grand = store.create("backtest", "grand", parent_id=child)["id"]
        assert [p["id"] for p in store.children(root)] == [child]
        chain_ids = [p["id"] for p in store.chain(grand)]
        assert chain_ids[0] == root and chain_ids[-1] == grand
        assert len(chain_ids) == 3
        assert [p["id"] for p in store.chain("p_missing")] == []

    def test_chain_is_root_first(self, store):
        root = store.create("backtest", "root")["id"]
        child = store.create("backtest", "child", parent_id=root)["id"]
        assert [p["name"] for p in store.chain(child)] == ["root", "child"]

    def test_tree_nests_children(self, store):
        root = store.create("backtest", "root")["id"]
        child = store.create("backtest", "child", parent_id=root)["id"]
        tree = store.tree("backtest")
        assert len(tree) == 1
        assert tree[0]["id"] == root
        assert [c["id"] for c in tree[0]["children"]] == [child]

    def test_update_bumps_version(self, store):
        pid = store.create("backtest", "p")["id"]
        before = store.get(pid)["version"]
        store.update(pid, {"name": "renamed"})
        after = store.get(pid)
        assert after["name"] == "renamed"
        assert after["version"] > before

    def test_update_normalizes_members(self, store):
        pid = store.create("backtest", "p")["id"]
        updated = store.update(pid, {"members": ["600519", "sh600519"]})
        assert updated["members"] == ["sh600519"]

    def test_update_ignores_unknown_fields(self, store):
        pid = store.create("backtest", "p")["id"]
        updated = store.update(pid, {"id": "p_hacked", "kind": "predict"})
        assert updated["id"] == pid
        assert updated["kind"] == "backtest"

    def test_update_optimistic_lock(self, store):
        pid = store.create("backtest", "p")["id"]
        v = store.get(pid)["version"]
        store.update(pid, {"name": "ok"}, expected_version=v)
        with pytest.raises(ConfigurationError):
            store.update(pid, {"name": "stale"}, expected_version=v)

    def test_update_missing_pool_raises(self, store):
        with pytest.raises(ConfigurationError):
            store.update("p_missing", {"name": "x"})

    def test_update_rejects_reparent_under_descendant(self, store):
        root = store.create("backtest", "root")["id"]
        child = store.create("backtest", "child", parent_id=root)["id"]
        grand = store.create("backtest", "grand", parent_id=child)["id"]
        with pytest.raises(ConfigurationError):
            store.update(root, {"parent_id": grand})

    def test_update_parent_must_exist(self, store):
        pid = store.create("backtest", "p")["id"]
        with pytest.raises(ConfigurationError):
            store.update(pid, {"parent_id": "p_missing"})

    def test_update_rejects_mixed_kind_parent(self, store):
        pid = store.create("predict", "p")["id"]
        backtest = store.create("backtest", "b")["id"]
        with pytest.raises(ConfigurationError):
            store.update(pid, {"parent_id": backtest})

    def test_delete_with_cascade(self, store):
        root = store.create("backtest", "root")["id"]
        child = store.create("backtest", "child", parent_id=root)["id"]
        deleted = store.delete(root, cascade=True)
        assert sorted(deleted) == sorted([root, child])
        assert store.get(root) is None
        assert store.get(child) is None

    def test_delete_without_cascade_blocks_with_children(self, store):
        root = store.create("backtest", "root")["id"]
        store.create("backtest", "child", parent_id=root)
        with pytest.raises(ConfigurationError):
            store.delete(root, cascade=False)

    def test_delete_missing_is_noop(self, store):
        assert store.delete("p_missing") == []
        assert store.list_pools() == []

    def test_cascade_delete_clears_linked_pool_id(self, store):
        backtest = store.create("backtest", "b")["id"]
        predict = store.create("predict", "p", linked_pool_id=backtest)["id"]
        store.delete(backtest)
        assert store.get(predict)["linked_pool_id"] is None

    def test_set_runtime_persists_whitelisted_fields(self, store):
        pid = store.create("backtest", "p")["id"]
        store.set_runtime(pid, resolved={"members": ["sh600519"]},
                          last_backtest={"run_id": "r1"},
                          optimize_meta={"kind": "strategy"},
                          bogus="ignored")
        pool = store.get(pid)
        assert pool["resolved"] == {"members": ["sh600519"]}
        assert pool["last_backtest"] == {"run_id": "r1"}
        assert pool["optimize_meta"] == {"kind": "strategy"}
        assert "bogus" not in pool

    def test_set_runtime_missing_pool_raises(self, store):
        with pytest.raises(ConfigurationError):
            store.set_runtime("p_missing", resolved=None)

    def test_persisted_to_disk_as_json(self, store):
        store.create("backtest", "p")
        with open(store.path, encoding="utf-8") as f:
            data = json.load(f)
        assert isinstance(data, dict)
        assert len(data["items"]) == 1

    def test_reload_from_same_path(self, store):
        pid = store.create("backtest", "p")["id"]
        again = PoolStore(store.path)
        assert again.get(pid)["name"] == "p"

    def test_corrupt_file_is_quarantined(self, tmp_path):
        path = tmp_path / "pools.json"
        path.write_text("{ this is not json", encoding="utf-8")
        store = PoolStore(str(path))
        assert store.list_pools() == []
        backups = list(tmp_path.glob("pools.json.corrupt.*"))
        assert len(backups) == 1
        assert backups[0].read_text(encoding="utf-8") == "{ this is not json"
        # 隔离后仍可继续写入，不会覆盖原始损坏文件
        store.create("backtest", "fresh")
        assert len(store.list_pools()) == 1

    def test_wrong_structure_is_quarantined(self, tmp_path):
        path = tmp_path / "pools.json"
        path.write_text('{"items": "not-a-list"}', encoding="utf-8")
        store = PoolStore(str(path))
        assert store.list_pools() == []
        assert list(tmp_path.glob("pools.json.corrupt.*"))


class TestPoolService:
    def test_construct_with_store(self, store):
        assert PoolService(store) is not None

    def test_resolve_missing_pool_raises(self, store):
        svc = PoolService(store)
        with pytest.raises(PoolError):
            svc.resolve("p_missing", save=False)

    def test_resolve_applies_child_filters(self, store):
        root = store.create("backtest", "root",
                            members=["600519", "000001", "300750"])["id"]
        child = store.create("backtest", "child", parent_id=root,
                             filters=[{"type": "limit", "n": 2}])["id"]
        # 池继承的是祖先链上的过滤器，因此要解析子池才会带上子池过滤
        result = PoolService(store).resolve(child, save=False)
        assert result["members"] == ["sh600519", "sz000001"]
        assert [t["pool_id"] for t in result["timeline"]] == [root, child]
        assert result["timeline"][-1]["out"] == 2

    def test_resolve_saves_runtime_when_requested(self, store):
        pid = store.create("backtest", "p", members=["600519"])["id"]
        PoolService(store).resolve(pid)
        assert store.get(pid)["resolved"]["members"] == ["sh600519"]

    def test_validate_missing_pool_reports_problem(self, store):
        result = PoolService(store).validate("p_missing")
        assert result == {"ok": False, "problems": ["池不存在"]}

    def test_validate_healthy_chain(self, store):
        pid = store.create("backtest", "root", members=["600519"])["id"]
        result = PoolService(store).validate(pid)
        assert result["ok"] is True
        assert result["chain"] == ["root"]
        assert result["problems"] == []

    def test_validate_flags_empty_root_and_bad_filter(self, store):
        pid = store.create("backtest", "root",
                           filters=[{"type": "nope"}])["id"]
        result = PoolService(store).validate(pid)
        assert result["ok"] is False
        assert any("没有种子成员" in p for p in result["problems"])
        assert any("过滤器非法" in p for p in result["problems"])

    def test_backtest_requires_injected_runner(self, store):
        with pytest.raises(PoolError):
            PoolService(store).backtest("p_missing")

    def test_backtest_passes_portfolio_config(self, store):
        pid = store.create("backtest", "p", members=["600519", "000001"])["id"]
        calls = []

        def runner(cfg):
            calls.append(cfg)
            return {"id": "run1", "metrics": {"total_return": 0.1}}

        out = PoolService(store, backtest_run=runner).backtest(pid)
        assert out["members"] == 2
        assert out["record"]["run_id"] == "run1"
        assert calls[0]["portfolio"]["codes"] == ["sh600519", "sz000001"]
        assert calls[0]["portfolio"]["mode"] == "equal_weight"
        assert store.get(pid)["last_backtest"]["metrics"]["total_return"] == 0.1

    def test_backtest_empty_pool_raises(self, store):
        pid = store.create("backtest", "p")["id"]
        with pytest.raises(PoolError):
            PoolService(store, backtest_run=lambda cfg: {}).backtest(pid)

    def test_backtest_alpha_screen_requires_alpha_ids(self, store):
        pid = store.create("backtest", "p", members=["600519"],
                           backtest_cfg={"mode": "alpha_screen"})["id"]
        with pytest.raises(PoolError):
            PoolService(store, backtest_run=lambda cfg: {}).backtest(pid)

    def test_backtest_alpha_screen_forwards_alpha_ids(self, store):
        pid = store.create("backtest", "p", members=["600519"],
                           backtest_cfg={"mode": "alpha_screen",
                                         "alpha_ids": ["a1"],
                                         "top_n": 3})["id"]
        seen = {}
        def runner(cfg):
            return seen.update(cfg) or {"metrics": {"sharpe": 1.5}}
        out = PoolService(store, backtest_run=runner).backtest(pid)
        assert seen["portfolio"]["alpha_ids"] == ["a1"]
        assert seen["portfolio"]["top_n"] == 3
        assert out["record"]["config"]["alpha_ids"] == ["a1"]

    def test_optimize_rejects_empty_grid(self, store):
        with pytest.raises(PoolError):
            PoolService(store, backtest_run=lambda cfg: {}).optimize("p", {})

    def test_optimize_rejects_bad_metric(self, store):
        pid = store.create("backtest", "p", members=["600519"])["id"]
        with pytest.raises(PoolError):
            PoolService(store, backtest_run=lambda cfg: {}).optimize(
                pid, {"kind": "strategy", "metric": "nope"})

    def test_optimize_strategy_picks_best(self, store):
        pid = store.create("backtest", "p", members=["600519"])["id"]

        def runner(cfg):
            short = cfg["params"]["short"]
            return {"id": "run%d" % short,
                    "metrics": {"total_return": float(short)}}

        out = PoolService(store, backtest_run=runner).optimize(pid, {
            "kind": "strategy", "metric": "total_return",
            "types": ["ma_cross"], "params_grid": {"short": [3, 9]},
        })
        assert out["best"]["candidate"]["params"]["short"] == 9
        assert out["applied"] is False
        assert store.get(pid)["optimize_meta"]["metric"] == "total_return"

    def test_optimize_apply_best_writes_strategy(self, store):
        pid = store.create("backtest", "p", members=["600519"])["id"]

        def runner(cfg):
            return {"metrics": {"sharpe": float(cfg["params"]["short"])}}

        out = PoolService(store, backtest_run=runner).optimize(pid, {
            "kind": "strategy", "metric": "sharpe",
            "types": ["ma_cross"], "params_grid": {"short": [2, 7]},
        }, apply_best=True)
        assert out["applied"] is True
        assert store.get(pid)["strategy"]["params"]["short"] == 7

    def test_optimize_alpha_sets_requires_sets(self, store):
        pid = store.create("backtest", "p", members=["600519"])["id"]
        with pytest.raises(PoolError):
            PoolService(store, backtest_run=lambda cfg: {}).optimize(
                pid, {"kind": "alpha", "metric": "sharpe"})

    def test_sync_from_backtest_requires_predict_pool(self, store):
        backtest = store.create("backtest", "b")["id"]
        with pytest.raises(PoolError):
            PoolService(store).sync_from_backtest(backtest)

    def test_sync_copies_strategy_and_cfg(self, store):
        backtest = store.create(
            "backtest", "b", members=["600519"],
            strategy={"type": "ma_cross", "params": {"short": 5}},
            filters=[{"type": "limit", "n": 1}],
            backtest_cfg={"mode": "equal_weight", "top_n": 8})["id"]
        predict = store.create("predict", "p")["id"]
        out = PoolService(store).sync_from_backtest(predict, backtest,
                                                    include_members=True)
        assert set(out["changed"]) == {"strategy", "filters", "backtest_cfg", "members"}
        pool = store.get(predict)
        assert pool["strategy"]["type"] == "ma_cross"
        assert pool["members"] == ["sh600519"]
        assert pool["linked_pool_id"] == backtest

    def test_sync_requires_linked_pool(self, store):
        predict = store.create("predict", "p")["id"]
        with pytest.raises(PoolError):
            PoolService(store).sync_from_backtest(predict)

    def test_sync_rejects_wrong_source_kind(self, store):
        predict = store.create("predict", "p")["id"]
        other = store.create("predict", "p2")["id"]
        with pytest.raises(PoolError):
            PoolService(store).sync_from_backtest(predict, other)


class TestPoolServiceOptimize:
    def test_metric_of_tolerates_non_numeric(self):
        from quant.pool.service import _metric_of

        assert _metric_of({"metrics": {"sharpe": "n/a"}}, "sharpe") == float("-inf")
        assert _metric_of(None, "sharpe") == float("-inf")
        assert _metric_of({"metrics": {"sharpe": 2}}, "sharpe") == 2.0

    def test_members_are_cached_until_refresh(self, store):
        pid = store.create("backtest", "p", members=["600519"])["id"]
        svc = PoolService(store, backtest_run=lambda cfg: {})
        svc.resolve(pid)
        pool, members = svc._members_for(pid)
        assert pool["id"] == pid
        assert members == ["sh600519"]
        assert svc._members_for(pid, refresh=True)[1] == ["sh600519"]

    def test_backtest_fixed_weight_mode(self, store):
        pid = store.create("backtest", "p", members=["600519"],
                           backtest_cfg={"mode": "fixed_weight",
                                         "weights": {"sh600519": 0.5}})["id"]
        seen = {}
        def runner(cfg):
            return seen.update(cfg) or {"metrics": {}}
        PoolService(store, backtest_run=runner).backtest(pid)
        assert seen["portfolio"]["weights"] == {"sh600519": 0.5}
        assert seen["portfolio"]["mode"] == "fixed_weight"

    def test_optimize_alpha_sets_scores_each_combo(self, store):
        pid = store.create("backtest", "p", members=["600519"])["id"]

        def runner(cfg):
            alpha_ids = cfg["portfolio"]["alpha_ids"]
            return {"id": "run-" + alpha_ids[0],
                    "metrics": {"sharpe": float(len(alpha_ids))}}

        out = PoolService(store, backtest_run=runner).optimize(pid, {
            "kind": "alpha", "metric": "sharpe",
            "alpha_sets": [["a1"], ["a1", "a2"]], "top_n": [5],
        })
        assert out["best"]["candidate"]["alpha_ids"] == ["a1", "a2"]
        assert out["best"]["metric"] == 2.0
        assert out["best"]["run_id"] == "run-a1"
        assert len(out["results"]) == 2

    def test_optimize_alpha_apply_best_writes_cfg(self, store):
        pid = store.create("backtest", "p", members=["600519"])["id"]

        def runner(cfg):
            return {"metrics": {"sharpe": float(len(cfg["portfolio"]["alpha_ids"]))}}

        out = PoolService(store, backtest_run=runner).optimize(pid, {
            "kind": "alpha", "metric": "sharpe",
            "alpha_sets": [["a1"], ["a1", "a2"]], "top_n": [3],
        }, apply_best=True)
        cfg = store.get(pid)["backtest_cfg"]
        assert out["applied"] is True
        assert cfg["mode"] == "alpha_screen"
        assert cfg["alpha_ids"] == ["a1", "a2"]
        assert cfg["top_n"] == 3

    def test_optimize_alpha_records_candidate_errors(self, store):
        pid = store.create("backtest", "p", members=["600519"])["id"]

        def runner(cfg):
            raise RuntimeError("回测失败")

        out = PoolService(store, backtest_run=runner).optimize(pid, {
            "kind": "alpha", "metric": "sharpe", "alpha_sets": [["a1"]],
        })
        assert out["best"] is None
        assert out["results"][0]["error"] == "回测失败"

    def test_optimize_max_drawdown_prefers_smaller_magnitude(self, store):
        pid = store.create("backtest", "p", members=["600519"])["id"]

        def runner(cfg):
            return {"metrics": {"max_drawdown": -cfg["params"]["short"] / 10.0}}

        out = PoolService(store, backtest_run=runner).optimize(pid, {
            "kind": "strategy", "metric": "max_drawdown",
            "types": ["ma_cross"], "params_grid": {"short": [1, 5]},
        })
        assert out["best"]["candidate"]["params"]["short"] == 1

    def test_optimize_skips_failing_candidates(self, store):
        pid = store.create("backtest", "p", members=["600519"])["id"]

        def runner(cfg):
            raise RuntimeError("boom")

        out = PoolService(store, backtest_run=runner).optimize(pid, {
            "kind": "strategy", "metric": "sharpe",
            "types": ["ma_cross"], "params_grid": {"short": [5]},
        })
        assert out["results"] == []
        assert out["best"] is None
