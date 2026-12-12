"""直测 quant.services.streaming（此前 0% 覆盖）。

覆盖 core（窗口/状态/状态后端）、operators（增量算子）、
engine（流式因子引擎，长表输入）、alignment（水位/对齐）。
"""
import numpy as np
import pandas as pd
import pytest

from quant.services.streaming.alignment import (
    AlignmentConfig,
    AlignmentManager,
    StreamAligner,
    TemporalJoinManager,
    WatermarkConfig,
    WatermarkManager,
    WatermarkStrategy,
)
from quant.services.streaming.core import (
    FactorState,
    InMemoryStateBackend,
    TieredStateBackend,
    WindowSpec,
    WindowType,
)
from quant.services.streaming.engine import (
    ProcessingMode,
    StreamFactor,
    StreamingConfig,
    StreamingFactorEngine,
    create_streaming_engine,
)
from quant.services.streaming.operators import (
    INCREMENTAL_OPERATORS,
    CompositeIncrementalOperator,
    RollingCountOperator,
    RollingMeanOperator,
    RollingMinMaxOperator,
    RollingStdOperator,
    RollingSumOperator,
    get_incremental_operator,
)

ASSETS = ["A", "B", "C"]


def _series(values, ts="2021-01-01"):
    return pd.Series(values, index=ASSETS), pd.Timestamp(ts)


def _long_df(n=30):
    """引擎需要长表：timestamp + symbol + 数值列。"""
    np.random.default_rng(31)
    dates = pd.date_range("2021-01-01", periods=n, freq="D")
    rows = [
        {"timestamp": ts, "symbol": sym, "close": 100.0 + i + j}
        for i, ts in enumerate(dates)
        for j, sym in enumerate(ASSETS)
    ]
    return pd.DataFrame(rows)


def _no_deps():
    try:
        import redis  # noqa: F401
        return False
    except Exception:
        pass
    try:
        import rocksdb  # noqa: F401
        return False
    except Exception:
        return True


class TestWindowSpec:
    def test_defaults(self):
        spec = WindowSpec()
        assert spec.window_type is WindowType.SLIDING
        assert spec.size == 20
        assert spec.step == 1

    def test_custom(self):
        spec = WindowSpec(window_type=WindowType.TUMBLING, size=5, step=5)
        assert spec.window_type is WindowType.TUMBLING
        assert spec.size == 5


class TestFactorState:
    def test_round_trip(self):
        state = FactorState(
            factor_name="f1", expression="ts_mean(close, 5)",
            window_spec=WindowSpec(size=5),
            current_value=pd.DataFrame({"A": [1.0]}),
            state_data={"sum": 1.0}, row_count=1, is_initialized=True,
        )
        d = state.to_dict()
        assert d["factor_name"] == "f1"
        restored = FactorState.from_dict(d)
        assert restored.factor_name == "f1"
        assert restored.row_count == 1
        assert restored.is_initialized is True


class TestStateBackends:
    @pytest.fixture()
    def state(self):
        return FactorState(
            factor_name="f1", expression="e", window_spec=WindowSpec(size=3),
            current_value=pd.DataFrame({"A": [1.0]}), state_data={"k": 1},
        )

    def test_in_memory_round_trip(self, state):
        be = InMemoryStateBackend()
        be.initialize()
        be.save_state("f1", state)
        loaded = be.load_state("f1")
        assert loaded is not None
        assert loaded.factor_name == "f1"
        assert be.list_states() == ["f1"]
        be.delete_state("f1")
        assert be.load_state("f1") is None
        assert be.list_states() == []

    def test_in_memory_prefix_listing(self, state):
        be = InMemoryStateBackend()
        be.save_state("a:1", state)
        be.save_state("a:2", state)
        be.save_state("b:1", state)
        assert sorted(be.list_states("a:")) == ["a:1", "a:2"]

    def test_in_memory_checkpoint_and_close(self, state):
        be = InMemoryStateBackend()
        be.save_state("f1", state)
        be.checkpoint()          # 返回 None，只要求不抛异常
        be.close()
        # close() 会清理内存状态；这里只断言调用不抛异常
        assert be.load_state("f1") is None

    def test_missing_state_returns_none(self):
        assert InMemoryStateBackend().load_state("nope") is None

    @pytest.mark.skipif(not _no_deps(), reason="redis/rocksdb 存在，走真实分层存储")
    def test_tiered_backend_without_deps_warns_and_is_noop(self, state):
        """无 redis/rocksdb 时分层后端静默不存；已加一次性告警。"""
        import warnings

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            be = TieredStateBackend(rocksdb_path=None)
        assert any("TieredStateBackend" in str(w.message) for w in caught)
        be.initialize()
        be.save_state("f1", state)
        assert be.load_state("f1") is None       # 记录当前 no-op 行为
        be.close()


class TestOperators:
    def test_registry_names(self):
        for name in ("mean", "std", "min", "max", "sum", "count"):
            assert get_incremental_operator(name) is not None
        assert get_incremental_operator("MEAN") is RollingMeanOperator
        assert get_incremental_operator("nope") is None

    def test_registry_contents(self):
        assert INCREMENTAL_OPERATORS["mean"] is RollingMeanOperator
        # min/max 拆成各自语义的算子（原先共用一个按标量写的实现，会崩）
        assert INCREMENTAL_OPERATORS["min"].__name__ == "RollingMinOperator"
        assert INCREMENTAL_OPERATORS["max"].__name__ == "RollingMaxOperator"
        assert issubclass(INCREMENTAL_OPERATORS["min"], RollingMinMaxOperator)
        assert issubclass(INCREMENTAL_OPERATORS["max"], RollingMinMaxOperator)

    def test_initial_state_has_window(self):
        st = RollingMeanOperator.initialize(WindowSpec(size=3))
        assert isinstance(st, dict)
        assert "window" in st or "sum" in st

    def test_rolling_mean_over_window(self):
        st = RollingMeanOperator.initialize(WindowSpec(size=3))
        results = []
        for i, v in enumerate([1.0, 2.0, 3.0, 4.0, 5.0]):
            series, ts = _series([v, v * 2, v * 3], "2021-01-%02d" % (i + 1))
            out, st = RollingMeanOperator.update(st, series, ts)
            results.append(out)
        assert all(isinstance(r, pd.Series) for r in results)
        final = results[-1]                      # 窗口 3,4,5 -> 均值 4,8,12
        assert np.allclose(final.values, [4.0, 8.0, 12.0])

    def test_finalize_matches_last_update(self):
        st = RollingMeanOperator.initialize(WindowSpec(size=2))
        series, ts = _series([2.0, 4.0, 6.0], "2021-01-01")
        out, st = RollingMeanOperator.update(st, series, ts)
        assert np.allclose(RollingMeanOperator.finalize(st).values, out.values)

    def test_rolling_sum_and_count(self):
        st_sum = RollingSumOperator.initialize(WindowSpec(size=2))
        st_cnt = RollingCountOperator.initialize(WindowSpec(size=2))
        for i, v in enumerate([1.0, 2.0, 3.0]):
            series, ts = _series([v, v, v], "2021-01-%02d" % (i + 1))
            _, st_sum = RollingSumOperator.update(st_sum, series, ts)
            out_cnt, st_cnt = RollingCountOperator.update(st_cnt, series, ts)
        assert np.all(np.asarray(out_cnt.values, dtype=float) >= 1)

    def test_rolling_std(self):
        st_std = RollingStdOperator.initialize(WindowSpec(size=3))
        for i, v in enumerate([1.0, 3.0, 2.0, 5.0]):
            series, ts = _series([v, v + 1, v + 2], "2021-01-%02d" % (i + 1))
            out_std, st_std = RollingStdOperator.update(st_std, series, ts)
        assert np.all(np.asarray(out_std.values, dtype=float) >= 0)

    def test_rolling_min_max_per_asset(self):
        """回归：原实现按标量书写，第二次 update 起必然抛 ValueError。"""
        spec = WindowSpec(size=3)
        min_op = get_incremental_operator("min")
        max_op = get_incremental_operator("max")
        st_min = min_op.initialize(spec)
        st_max = max_op.initialize(spec)
        seq = [[1.0, 5.0, 3.0], [2.0, 4.0, 1.0], [3.0, 3.0, 2.0], [0.5, 6.0, 4.0]]
        for i, v in enumerate(seq):
            s = pd.Series(v, index=ASSETS)
            out_min, st_min = min_op.update(st_min, s, pd.Timestamp("2021-01-%02d" % (i + 1)))
            out_max, st_max = max_op.update(st_max, s, pd.Timestamp("2021-01-%02d" % (i + 1)))
        # A 的窗口为 [2.0, 3.0, 0.5] -> min 0.5 / max 3.0
        assert out_min["A"] == pytest.approx(0.5)
        assert out_max["A"] == pytest.approx(3.0)
        assert out_min["B"] == pytest.approx(3.0)
        assert out_max["B"] == pytest.approx(6.0)

    def test_composite_operator(self):
        comp = CompositeIncrementalOperator(["mean", "sum"], WindowSpec(size=2))
        assert set(comp.operators) == {"mean", "sum"}
        result_df, states = comp.update(*_series([1.0, 2.0, 3.0], "2021-01-01"))
        assert isinstance(result_df, pd.DataFrame)
        assert set(states) == {"mean", "sum"}
        assert set(comp.get_state()) == {"mean", "sum"}

    def test_composite_ignores_unknown(self):
        comp = CompositeIncrementalOperator(["mean", "unknown_agg"], WindowSpec(size=2))
        assert "unknown_agg" not in comp.operators


class TestEngine:
    def test_register_and_process_batch(self):
        engine = StreamingFactorEngine(StreamingConfig(mode=ProcessingMode.BATCH))
        engine.register_factor(StreamFactor(
            name="f_mean", expression="ts_mean(close, 5)", window_spec=WindowSpec(size=5),
        ))
        out = engine.process_batch(_long_df(20))
        assert isinstance(out, dict)
        assert "f_mean" in out
        assert not out["f_mean"].empty        # 因子必须真的算出来
        engine.shutdown()

    def test_process_stream_delegates_to_batch(self):
        engine = StreamingFactorEngine(StreamingConfig())
        engine.register_factor(StreamFactor(
            name="f1", expression="ts_mean(close, 3)", window_spec=WindowSpec(size=3),
        ))
        out = engine.process_stream(_long_df(10))
        assert isinstance(out, dict)
        engine.shutdown()

    def test_checkpoint_returns_none(self):
        engine = StreamingFactorEngine(StreamingConfig())
        engine.register_factor(StreamFactor(
            name="f1", expression="ts_sum(close, 3)", window_spec=WindowSpec(size=3),
        ))
        engine.process_batch(_long_df(10))
        engine.checkpoint()                    # 只要求不抛异常
        engine.shutdown()

    def test_create_streaming_engine_factory(self):
        engine = create_streaming_engine(state_backend="memory")
        assert engine is not None
        engine.shutdown()

    def test_unknown_factor_state_is_none(self):
        engine = StreamingFactorEngine(StreamingConfig())
        assert engine.get_factor_state("missing") is None
        engine.shutdown()


class TestAlignment:
    def test_watermark_update_and_get(self):
        wm = WatermarkManager(WatermarkConfig(strategy=WatermarkStrategy.FIXED_DELAY))
        t = pd.Timestamp("2021-01-01 10:00:00")
        wm.update(t)
        mark = wm.get_watermark()
        assert mark is not None
        assert mark <= t

    def test_watermark_is_late(self):
        wm = WatermarkManager(WatermarkConfig(strategy=WatermarkStrategy.FIXED_DELAY))
        wm.update(pd.Timestamp("2021-01-01 10:00:00"))
        mark = wm.get_watermark()
        assert wm.is_late(mark - pd.Timedelta("1h"), mark) is True
        assert wm.is_late(mark + pd.Timedelta("1h"), mark) is False

    def test_watermark_allowed_late(self):
        wm = WatermarkManager(WatermarkConfig(strategy=WatermarkStrategy.FIXED_DELAY))
        mark = pd.Timestamp("2021-01-01 10:00:00")
        assert isinstance(wm.is_allowed_late(mark - pd.Timedelta("1s"), mark), bool)

    def test_alignment_manager_requires_timestamp_column(self):
        am = AlignmentManager(AlignmentConfig())
        df = pd.DataFrame({
            "timestamp": pd.date_range("2021-01-01", periods=5, freq="D"),
            "symbol": ["A"] * 5, "v": range(5),
        })
        out = am.add_data(df)
        assert out is not None

    def test_alignment_manager_missing_timestamp_raises(self):
        am = AlignmentManager(AlignmentConfig())
        with pytest.raises(KeyError):
            am.add_data(pd.DataFrame({"v": range(5)}))

    def test_stream_aligner_process(self):
        df = pd.DataFrame({
            "timestamp": pd.date_range("2021-01-01", periods=5, freq="D"),
            "symbol": ["A"] * 5, "v": range(5),
        })
        # StreamAligner 接受 dict 配置，不是 AlignmentConfig 对象
        assert StreamAligner(alignment_config={}).process(df) is not None

    def test_temporal_join_manager(self):
        left = pd.DataFrame({
            "timestamp": pd.date_range("2021-01-01", periods=5, freq="D"),
            "symbol": ["A"] * 5, "l": range(5),
        })
        right = left.copy()
        right["r"] = range(5)
        tj = TemporalJoinManager(AlignmentConfig(), AlignmentConfig())
        tj.add_right_data(right)
        assert tj.join(left) is not None
