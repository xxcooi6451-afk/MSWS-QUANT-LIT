"""BacktestService 路由契约测试（M0–M3 全阶段守护）。

守护原则：
  1. 默认 engine_version="next_open"（V2 引擎，M2 后默认）
  2. 显式 engine_version="legacy" 走 core.run_engine（@deprecated）
  3. 前端返回格式零差异（M0 行为保真）
  4. legacy 路径不写 DB（IFC §6：DB 必经 Store 层）
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))

# ── 测试配置（真实 K 线数据fixture）─────────────────────────────────────────────

_MOCK_BARS = [
    {"date": "2018-01-02", "open": 100.0, "close": 101.0, "high": 102.0, "low": 99.0, "volume": 1000000},
    {"date": "2018-01-03", "open": 101.0, "close": 102.0, "high": 103.0, "low": 100.5, "volume": 1100000},
    {"date": "2018-01-04", "open": 102.0, "close": 103.0, "high": 104.0, "low": 101.5, "volume": 1200000},
    {"date": "2018-01-05", "open": 103.0, "close": 104.0, "high": 105.0, "low": 102.5, "volume": 1300000},
    {"date": "2018-01-08", "open": 104.0, "close": 103.0, "high": 105.0, "low": 102.0, "volume": 1250000},
    {"date": "2018-01-09", "open": 103.0, "close": 102.0, "high": 104.0, "low": 101.5, "volume": 1200000},
    {"date": "2018-01-10", "open": 102.0, "close": 101.0, "high": 103.0, "low": 100.5, "volume": 1150000},
    {"date": "2018-01-11", "open": 101.0, "close": 102.0, "high": 103.0, "low": 100.5, "volume": 1100000},
    {"date": "2018-01-12", "open": 102.0, "close": 103.0, "high": 104.0, "low": 101.5, "volume": 1200000},
    {"date": "2018-01-15", "open": 103.0, "close": 104.0, "high": 105.0, "low": 102.5, "volume": 1300000},
    {"date": "2018-01-16", "open": 104.0, "close": 105.0, "high": 106.0, "low": 103.5, "volume": 1400000},
    {"date": "2018-01-17", "open": 105.0, "close": 106.0, "high": 107.0, "low": 104.5, "volume": 1500000},
] * 5   # 60 天（> 40 满足 len(bars)<40 检查）


def _mock_config():
    return {
        "code": "sh600519",
        "start": "2018-01-01",
        "end": "2018-01-31",
        "type": "ma_cross",
        "params": {"short": 5, "long": 20},
        "cash": 100000.0,
        "fee": 0.0003,
        "slippage": 0.001,
        "strategy_name": "双均线 5/20",
        "data_source": "tencent",
    }


# ── 辅助 mock ─────────────────────────────────────────────────────────────────

class _MockCore:
    @staticmethod
    def norm_code(c):
        c = (c or "").strip().lower()
        if not c:
            return ""
        return c

    @staticmethod
    def tencent_klines(code, start, end):
        if code == "sh600519":
            return _MOCK_BARS
        return []

    @staticmethod
    def signals_ma(closes, short, long_):
        # 简单：全部返回 0（用于行为保真测试）
        return [0] * len(closes)

    @staticmethod
    def signals_macd(closes, fast, slow, signal):
        return [0] * len(closes)

    @staticmethod
    def signals_rsi(closes, n, low, high):
        return [0] * len(closes)

    @staticmethod
    def signals_kdj(bars, n, m1, m2):
        return [0] * len(bars)

    @staticmethod
    def signals_boll(closes, n, k):
        return [0] * len(closes)

    @staticmethod
    def run_engine(bars, signals, cash0, fee, slip):
        # legacy engine 返回确定性值
        nav = [{"date": b["date"], "value": cash0} for b in bars]
        return nav, []

    @staticmethod
    def metrics(nav, bench_nav):
        return {
            "total_return": 0.0,
            "annual_return": 0.0,
            "max_drawdown": 0.0,
            "sharpe": 0.0,
            "win_rate": 0.0,
            "days": len(nav),
            "final_value": nav[-1]["value"] if nav else 0.0,
        }


# ── 核心测试 ─────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _isolate_snapshots(monkeypatch, tmp_path):
    """隔离真实快照目录：存在 SNAP-* 时 _load_bars 会优先绑定快照，导致 mock 取数失效。"""
    import quant.data.snapshot as _snap
    monkeypatch.setattr(_snap, "DEFAULT_SNAPSHOT_ROOT", tmp_path / "_no_snapshots")


@pytest.fixture(autouse=True)
def _provider_fetch_offline(monkeypatch):
    """P1-2：tencent 分支收口后经 provider._core 取数——patch core 模块属性，
    使本文件的取数 mock 对 Provider 链路同样生效（需要不同数据的用例
    可在用例内再次 setattr 覆盖，monkeypatch 按 LIFO 还原）。"""
    import quant.data.provider as _prov
    monkeypatch.setattr(
        _prov._core, "tencent_klines", _MockCore.tencent_klines)


class TestBacktestServiceRouting:
    """M0 Engine 路由契约。"""

    def test_default_engine_is_next_open(self, tmp_path, monkeypatch):
        """默认 engine_version 为 "next_open"（V2 Integrity 链路）。"""
        # patch core → mock
        monkeypatch.setitem(sys.modules, "core", _MockCore())
        mock_core = _MockCore()
        monkeypatch.setattr(
            "quant.services.backtest_service._core", mock_core)
        monkeypatch.setattr(
            "quant.backtest.strategy._core", mock_core)
        # patch DB path
        import quant.services.backtest_service as bs
        monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
        monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
        bs._instance = None   # reset singleton

        svc = bs.BacktestService()
        cfg = _mock_config()
        result = svc.run(cfg)
        assert "id" in result
        assert result["execution_timing"] == "next_open"

    def test_legacy_engine_preserves_m1_behavior(self, tmp_path, monkeypatch):
        """engine_version="legacy" → core.run_engine（M-1 行为锚定）。"""
        monkeypatch.setitem(sys.modules, "core", _MockCore())
        mock_core = _MockCore()
        monkeypatch.setattr(
            "quant.services.backtest_service._core", mock_core)
        monkeypatch.setattr(
            "quant.backtest.strategy._core", mock_core)
        import quant.services.backtest_service as bs
        monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
        monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
        bs._instance = None

        svc = bs.BacktestService()
        cfg = _mock_config()
        cfg["engine_version"] = "legacy"
        result = svc.run(cfg)
        assert result["execution_timing"] == "same_bar_close"
        assert result["engine_version"] == "legacy"

    def test_missing_code_raises_value_error(self, tmp_path, monkeypatch):
        """code 缺失时抛 ValueError（前端返回 400）。"""
        monkeypatch.setitem(sys.modules, "core", _MockCore())
        mock_core = _MockCore()
        monkeypatch.setattr(
            "quant.services.backtest_service._core", mock_core)
        monkeypatch.setattr(
            "quant.backtest.strategy._core", mock_core)
        import quant.services.backtest_service as bs
        monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
        monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
        bs._instance = None

        svc = bs.BacktestService()
        cfg = _mock_config()
        cfg["code"] = ""
        with pytest.raises(ValueError, match="请填写标的代码"):
            svc.run(cfg)

    def test_insufficient_bars_raises_value_error(self, tmp_path, monkeypatch):
        """数据少于 40 根时抛 ValueError。"""
        monkeypatch.setitem(sys.modules, "core", _MockCore())
        mock_core = _MockCore()
        monkeypatch.setattr(
            "quant.services.backtest_service._core", mock_core)
        monkeypatch.setattr(
            "quant.backtest.strategy._core", mock_core)

        class _ShortCore(_MockCore):
            @staticmethod
            def tencent_klines(code, start, end):
                return [{"date": "2018-01-01", "open": 100, "close": 101,
                         "high": 102, "low": 99, "volume": 100}] * 5

        monkeypatch.setattr(
            "quant.services.backtest_service._core", _ShortCore())
        # P1-2：覆盖 autouse 的取数 patch——provider._core 也要拿到 5 根短数据
        import quant.data.provider as _prov
        monkeypatch.setattr(
            _prov._core, "tencent_klines", _ShortCore.tencent_klines)
        import quant.services.backtest_service as bs
        monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
        monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
        bs._instance = None

        svc = bs.BacktestService()
        cfg = _mock_config()
        with pytest.raises(ValueError, match="历史数据不足"):
            svc.run(cfg)


class TestBacktestServiceOutputContract:
    """前端兼容格式零差异（M0 核心保真契约）。"""

    def test_result_has_all_required_front_end_fields(self, tmp_path, monkeypatch):
        """返回字典含前端所有必要字段（id / metrics / nav / bench / trades）。"""
        monkeypatch.setitem(sys.modules, "core", _MockCore())
        mock_core = _MockCore()
        monkeypatch.setattr(
            "quant.services.backtest_service._core", mock_core)
        monkeypatch.setattr(
            "quant.backtest.strategy._core", mock_core)
        import quant.services.backtest_service as bs
        monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
        monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
        bs._instance = None

        svc = bs.BacktestService()
        result = svc.run(_mock_config())

        REQUIRED = {"id", "symbol", "start", "end", "strategy",
                    "strategy_type", "params", "cash", "fee", "slippage",
                    "engine_version", "execution_timing",
                    "metrics", "nav", "bench", "trades", "created"}
        assert REQUIRED.issubset(result.keys()), \
            f"缺字段: {REQUIRED - set(result.keys())}"

    def test_metrics_has_required_fields(self, tmp_path, monkeypatch):
        """metrics 子对象含核心指标字段。"""
        monkeypatch.setitem(sys.modules, "core", _MockCore())
        mock_core = _MockCore()
        monkeypatch.setattr(
            "quant.services.backtest_service._core", mock_core)
        monkeypatch.setattr(
            "quant.backtest.strategy._core", mock_core)
        import quant.services.backtest_service as bs
        monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
        monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
        bs._instance = None

        svc = bs.BacktestService()
        result = svc.run(_mock_config())
        m = result["metrics"]
        assert "total_return" in m
        assert "annual_return" in m
        assert "max_drawdown" in m
        assert "sharpe" in m

    def test_json_written_to_runs_dir(self, tmp_path, monkeypatch):
        """回测结果写入 deploy/runs/{run_id}.json（M0 行为不变）。"""
        monkeypatch.setitem(sys.modules, "core", _MockCore())
        mock_core = _MockCore()
        monkeypatch.setattr(
            "quant.services.backtest_service._core", mock_core)
        monkeypatch.setattr(
            "quant.backtest.strategy._core", mock_core)
        import quant.services.backtest_service as bs
        monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
        runs_dir = tmp_path / "runs"
        monkeypatch.setattr(bs, "RUNS_D", str(runs_dir))
        bs._instance = None

        svc = bs.BacktestService()
        result = svc.run(_mock_config())
        rid = result["id"]

        json_file = runs_dir / f"{rid}.json"
        assert json_file.exists(), "M0：回测结果必须写 deploy/runs/"
        with open(json_file, encoding="utf-8") as f:
            saved = json.load(f)
        assert saved["id"] == rid
        assert saved["symbol"] == "sh600519"


class TestBacktestServiceSeedInjection:
    """seed 注入语义：方案 A 下，submit_to_store 路径必须保证 random_seed 非 NULL。

    契约：
      1. config 未传 random_seed → Service 层注入确定性派生 seed（同 config 同 seed）
      2. config 显式传 random_seed → 原样保留（Service 不得覆盖用户选择）
    """

    def _svc(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "core", _MockCore())
        mock_core = _MockCore()
        monkeypatch.setattr(
            "quant.services.backtest_service._core", mock_core)
        monkeypatch.setattr(
            "quant.backtest.strategy._core", mock_core)
        import quant.services.backtest_service as bs
        monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
        monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
        bs._instance = None
        return bs.BacktestService()

    def _stored_runs(self, svc):
        return svc.store.list_runs()

    def test_seed_injected_when_missing(self, tmp_path, monkeypatch):
        """未传 random_seed + submit_to_store → 入库 run 的 seed 非 NULL。"""
        svc = self._svc(tmp_path, monkeypatch)
        cfg = _mock_config()
        cfg["submit_to_store"] = True
        svc.run(cfg)
        runs = self._stored_runs(svc)
        assert len(runs) == 1
        assert runs[0]["random_seed"] is not None, \
            "Service 层必须注入默认 seed，不能让 NULL 穿透到 Gate"
        assert isinstance(runs[0]["random_seed"], int)

    def test_seed_deterministic_for_same_config(self, tmp_path, monkeypatch):
        """同一份 config 两次回测 → 注入的 seed 相同（可复现性语义）。"""
        svc = self._svc(tmp_path, monkeypatch)
        cfg = _mock_config()
        cfg["submit_to_store"] = True
        svc.run(cfg)
        svc.run(dict(cfg))
        runs = self._stored_runs(svc)
        assert len(runs) == 2
        assert runs[0]["random_seed"] == runs[1]["random_seed"], \
            "同 config 应派生同 seed: {!r} vs {!r}".format(
                runs[0]["random_seed"], runs[1]["random_seed"])

    def test_explicit_seed_respected(self, tmp_path, monkeypatch):
        """用户显式传 random_seed=42 → 落库 42，Service 不得覆盖。"""
        svc = self._svc(tmp_path, monkeypatch)
        cfg = _mock_config()
        cfg["submit_to_store"] = True
        cfg["random_seed"] = 42
        svc.run(cfg)
        runs = self._stored_runs(svc)
        assert len(runs) == 1
        assert runs[0]["random_seed"] == 42


class TestDeriveSeed:
    """_derive_seed 纯函数单元测试：确定性、灵敏度、取值域。"""

    def test_deterministic_same_config(self):
        """同一 config 调用两次 → 结果完全相同（进程内确定性）。"""
        from quant.services.backtest_service import _derive_seed
        cfg = _mock_config()
        assert _derive_seed(cfg) == _derive_seed(dict(cfg))

    def test_sensitive_to_params(self):
        """params 变化 → seed 变化（策略参数是复现身份的一部分）。"""
        from quant.services.backtest_service import _derive_seed
        a = _derive_seed(_mock_config())
        cfg2 = _mock_config()
        cfg2["params"] = {"short": 10, "long": 30}
        assert _derive_seed(cfg2) != a

    def test_sensitive_to_code(self):
        """股票代码变化 → seed 变化。"""
        from quant.services.backtest_service import _derive_seed
        a = _derive_seed(_mock_config())
        cfg2 = _mock_config()
        cfg2["code"] = "sz000001"
        assert _derive_seed(cfg2) != a

    def test_value_domain_int_32bit(self):
        """返回值是 int，且落在 [0, 0xFFFFFFFF]（sha256 前 8 位十六进制）。"""
        from quant.services.backtest_service import _derive_seed
        seed = _derive_seed(_mock_config())
        assert isinstance(seed, int)
        assert 0 <= seed <= 0xFFFFFFFF

    def test_stable_across_processes(self):
        """跨进程稳定：硬编码已知 config 的期望值（sha256 语义锁定）。

        若 _derive_seed 内部实现改动（如改变参与哈希的字段），此测试会失败，
        提醒改动可能破坏既有 run 的可复现审计。
        """
        import hashlib
        import json as _json

        from quant.services.backtest_service import _derive_seed, map_frontend_params
        cfg = map_frontend_params(_mock_config())
        cfg.pop("strategy_name", None)
        blob = _json.dumps({
            "code": "sh600519", "start": "2018-01-01", "end": "2018-01-31",
            "type": "ma_cross", "params": {"short": 5, "long": 20},
            "fee_rate": 0.000003, "slippage_rate": 1e-05, "cash": 100000.0,
        }, sort_keys=True, ensure_ascii=False).encode()
        expected = int(hashlib.sha256(blob).hexdigest()[:8], 16)
        assert _derive_seed(map_frontend_params(_mock_config())) == expected


class TestSeedEdgeCases:
    """random_seed 边界：显式 0 与 None 的语义区分。"""

    def _svc(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "core", _MockCore())
        mock_core = _MockCore()
        monkeypatch.setattr(
            "quant.services.backtest_service._core", mock_core)
        monkeypatch.setattr(
            "quant.backtest.strategy._core", mock_core)
        import quant.services.backtest_service as bs
        monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
        monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
        bs._instance = None
        return bs.BacktestService()

    def test_explicit_zero_seed_preserved(self, tmp_path, monkeypatch):
        """显式传 random_seed=0 → 落库 0（0 是合法显式值，不得被派生覆盖）。"""
        svc = self._svc(tmp_path, monkeypatch)
        cfg = _mock_config()
        cfg["submit_to_store"] = True
        cfg["random_seed"] = 0
        svc.run(cfg)
        run = svc.store.list_runs()[0]
        assert run["random_seed"] == 0
        assert run["random_seed"] is not None

    def test_none_seed_treated_as_missing(self, tmp_path, monkeypatch):
        """random_seed=None → 视为未设，注入派生 seed（非 NULL、非 0 派生覆盖语义）。"""
        svc = self._svc(tmp_path, monkeypatch)
        cfg = _mock_config()
        cfg["submit_to_store"] = True
        cfg["random_seed"] = None
        svc.run(cfg)
        run = svc.store.list_runs()[0]
        assert run["random_seed"] is not None

    def test_missing_and_none_produce_same_seed(self, tmp_path, monkeypatch):
        """缺省与 None 等价：两次入库的 seed 相同。"""
        svc = self._svc(tmp_path, monkeypatch)
        cfg = _mock_config()
        cfg["submit_to_store"] = True
        svc.run(cfg)
        cfg2 = _mock_config()
        cfg2["submit_to_store"] = True
        cfg2["random_seed"] = None
        svc.run(cfg2)
        runs = svc.store.list_runs()
        assert len(runs) == 2
        assert runs[0]["random_seed"] == runs[1]["random_seed"]


class TestBacktestServiceNoSqliteWrite:
    """BacktestService 不直写 sqlite3（IFC §6：DB 必经 Store 层）。

    本测试用 mock 直接拦截 RunStore.insert_run 等"写"操作。
    验证 BacktestService.run(legacy, submit_to_store=False) 链路内
    不应触发 insert_run / save_payload 等"业务写"操作。
    """
    def test_legacy_path_does_not_call_insert_run(self, tmp_path, monkeypatch):
        """engine_version=legacy + submit_to_store=False 时不应入库。"""
        # patch core → mock
        monkeypatch.setitem(sys.modules, "core", _MockCore())
        mock_core = _MockCore()
        monkeypatch.setattr(
            "quant.services.backtest_service._core", mock_core)
        monkeypatch.setattr(
            "quant.backtest.strategy._core", mock_core)
        import quant.services.backtest_service as bs
        monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
        monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
        bs._instance = None

        # 拦截 RunStore 的方法
        from quant.store import run_store as rs_mod
        insert_calls = []
        save_calls = []
        monkeypatch.setattr(
            rs_mod, "save_payload",
            lambda db, rid, p: save_calls.append(rid) or "/tmp/x")
        # 直接 wrap RunStore.insert_run
        def tracking_insert(self, record):
            insert_calls.append(record)
            return "BT-FAKE-0001"
        monkeypatch.setattr(rs_mod.RunStore, "insert_run", tracking_insert)

        svc = bs.BacktestService()
        cfg = _mock_config()
        cfg["engine_version"] = "legacy"
        cfg["submit_to_store"] = False
        svc.run(cfg)

        # legacy 路径不写 DB
        assert insert_calls == [], f"legacy 不应 insert_run: {insert_calls}"
        assert save_calls == [], f"legacy 不应 save_payload: {save_calls}"
