"""M2 切换默认契约测试（MIG §4 / ADR-0001）。

守护 M2 语义：
  1. 默认引擎 = next_open（V2），旧 body（无 engine_version）行为即新默认
  2. legacy（same_bar_close）仅可通过显式 engine_version / execution.timing 调用，
     且结果必须标 validation_status = REFERENCE_ONLY（MIG §迁移路线 第 69 行）
  3. config 化提交（MIG §3.6）：execution:{timing} + cost:{fee/slippage 百分数}
     由 _normalize_config 提升、map_frontend_params 统一换算
  4. 显式 engine_version 优先于 execution.timing
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "deploy"))

_MOCK_BARS = (
    [{"date": f"2018-01-{(i % 28) + 1:02d}",
      "open": 100.0 + i, "close": 101.0 + i, "high": 102.0 + i,
      "low": 99.0 + i, "volume": 1000000 + i * 10000}
     for i in range(60)]
)


class _MockCore:
    @staticmethod
    def norm_code(c):
        return (c or "").strip().lower()

    @staticmethod
    def tencent_klines(code, start, end):
        return _MOCK_BARS if code == "sh600519" else []

    @staticmethod
    def signals_ma(closes, short, long_):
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
        return [{"date": b["date"], "value": cash0} for b in bars], []


@pytest.fixture()
def svc(tmp_path, monkeypatch):
    import quant.backtest.strategy as st
    import quant.data.provider as _prov
    import quant.services.backtest_service as bs
    mock_core = _MockCore()
    monkeypatch.setitem(sys.modules, "core", mock_core)
    monkeypatch.setattr(bs, "_core", mock_core)
    monkeypatch.setattr(st, "_core", mock_core)
    # P1-2：tencent 分支经 provider._core 取数——替换 bs._core 引用不影响它，
    # 必须直接 patch core 模块属性
    monkeypatch.setattr(
        _prov._core, "tencent_klines", _MockCore.tencent_klines)
    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "gate.db"))
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    bs._instance = None
    return bs.BacktestService()


def _base_config():
    return {
        "code": "sh600519",
        "start": "2018-01-01",
        "end": "2018-03-01",
        "type": "ma_cross",
        "params": {"short": 5, "long": 20},
        "cash": 100000.0,
        "fee": 0.03,
        "slippage": 0.1,
        "data_source": "tencent",
    }


class TestM2DefaultEngine:
    def test_default_is_next_open(self, svc):
        r = svc.run(_base_config())
        assert r["engine_version"] == "next_open"
        assert r["execution_timing"] == "next_open"
        assert "validation_status" not in r

    def test_explicit_legacy_tagged_reference_only(self, svc):
        cfg = {**_base_config(), "engine_version": "legacy"}
        r = svc.run(cfg)
        assert r["engine_version"] == "legacy"
        assert r["execution_timing"] == "same_bar_close"
        assert r["validation_status"] == "REFERENCE_ONLY", (
            "M2 起 legacy 结果必须标 REFERENCE_ONLY（MIG §迁移路线）")

    def test_legacy_not_reachable_by_default(self, svc):
        """不传任何引擎字段 → 永远 next_open，legacy 只能显式触达。"""
        r = svc.run(_base_config())
        assert r["execution_timing"] != "same_bar_close"


class TestM2ConfigShapedBody:
    def test_execution_timing_next_open(self, svc):
        cfg = _base_config()
        cfg["execution"] = {"timing": "next_open"}
        r = svc.run(cfg)
        assert r["engine_version"] == "next_open"
        assert r["execution_timing"] == "next_open"

    def test_execution_timing_same_bar_close_routes_legacy(self, svc):
        cfg = _base_config()
        cfg["execution"] = {"timing": "same_bar_close"}
        r = svc.run(cfg)
        assert r["engine_version"] == "legacy"
        assert r["execution_timing"] == "same_bar_close"
        assert r["validation_status"] == "REFERENCE_ONLY"

    def test_cost_block_percent_mapped(self, svc):
        cfg = _base_config()
        del cfg["fee"], cfg["slippage"]
        cfg["cost"] = {"fee": 0.03, "slippage": 0.1}
        r = svc.run(cfg)
        assert r["fee"] == pytest.approx(0.0003)     # 百分数 → rate
        assert r["slippage"] == pytest.approx(0.001)

    def test_cost_block_rate_passthrough(self, svc):
        cfg = _base_config()
        del cfg["fee"], cfg["slippage"]
        cfg["cost"] = {"fee_rate": 0.0005, "slippage_rate": 0.002}
        r = svc.run(cfg)
        assert r["fee"] == pytest.approx(0.0005)
        assert r["slippage"] == pytest.approx(0.002)

    def test_explicit_engine_version_overrides_timing(self, svc):
        cfg = _base_config()
        cfg["execution"] = {"timing": "same_bar_close"}
        cfg["engine_version"] = "next_open"
        r = svc.run(cfg)
        assert r["execution_timing"] == "next_open"


class TestM2StoreDefault:
    def test_submit_to_store_default_true(self, svc):
        """M2：默认入库（backtest_run 表出现该 run 记录）。"""
        from quant.store.run_store import RunStore
        svc.run(_base_config())
        import quant.services.backtest_service as bs
        rs = RunStore(bs.DB_PATH)
        rows = rs.list_runs()
        assert rows, "M2 默认 submit_to_store=True，backtest_run 表应有记录"
        assert rows[0]["status"] == "COMPLETED"

    def test_submit_to_store_false_disables(self, svc):
        import quant.services.backtest_service as bs
        from quant.store.run_store import RunStore
        cfg = {**_base_config(), "submit_to_store": False}
        svc.run(cfg)
        rs = RunStore(bs.DB_PATH)
        assert rs.list_runs() == []


class TestC1FeeRateNoDoubleConversion:
    """C1 修复守护：adapter → service 全链路费率恒定，不得出现二次 /100。"""

    def test_adapter_defaults_through_service(self, svc):
        """adapter 缺省费率（百分语义 0.03/0.1）→ service 换算为 rate 0.0003/0.001。"""
        from quant.store.legacy_adapter import LegacyBacktestAdapter
        canonical = LegacyBacktestAdapter.from_request({
            "code": "sh600519", "data_source": "tencent"})
        canonical["submit_to_store"] = False
        rec = svc.run(canonical)
        assert rec["fee"] == 0.0003, "费率二次 /100（100 倍静默 bug）"
        assert rec["slippage"] == 0.001

    def test_adapter_explicit_percent_through_service(self, svc):
        """显式百分数 fee=0.05 → 0.0005，恰好一次换算。"""
        from quant.store.legacy_adapter import LegacyBacktestAdapter
        canonical = LegacyBacktestAdapter.from_request({
            "code": "sh600519", "fee": 0.05, "slippage": 0.2,
            "data_source": "tencent"})
        canonical["submit_to_store"] = False
        rec = svc.run(canonical)
        assert rec["fee"] == 0.0005
        assert rec["slippage"] == 0.002


class TestC2SnapshotHonesty:
    """C2 修复守护：血缘只采信显式 snapshot_id，缺省如实 UNKNOWN。"""

    def test_no_auto_binding_records_unknown(self, svc):
        """未指定 snapshot_id 时不得自动绑定磁盘快照；入库 meta 记 UNKNOWN。"""
        import quant.services.backtest_service as bs
        from quant.store.run_store import RunStore
        svc.run(_base_config())
        rows = RunStore(bs.DB_PATH).list_runs()
        assert rows[0]["snapshot_id"] == "UNKNOWN"

    def _make_snapshot(self, tmp_path, monkeypatch, snap_id="SNAP-TEST-001"):
        """在 tmp 快照根下造一个真实快照，并把默认快照根指过去。"""
        from quant.data.snapshot import SnapshotManager
        src = tmp_path / "src"
        (src / "market").mkdir(parents=True)
        (src / "market" / "daily.csv").write_text(
            "date,open,close,high,low,volume\n"
            + "\n".join(
                f"{(date(2018, 1, 1) + timedelta(days=index)).isoformat()},"
                f"{100.0 + index},{101.0 + index},{102.0 + index},"
                f"{99.0 + index},{1000000 + index}"
                for index in range(60)
            ) + "\n", encoding="utf-8")
        snap_root = tmp_path / "snaps"
        mgr = SnapshotManager(root=snap_root)
        mgr.create(snapshot_id=snap_id, source_dir=src,
                   dataset_name="t", dataset_version="v1")
        import quant.data.snapshot as snap_mod
        monkeypatch.setattr(snap_mod, "DEFAULT_SNAPSHOT_ROOT", snap_root)
        return snap_root

    def test_explicit_snapshot_id_recorded(self, svc, tmp_path, monkeypatch):
        import quant.services.backtest_service as bs
        from quant.store.run_store import RunStore
        self._make_snapshot(tmp_path, monkeypatch)
        cfg = {**_base_config(), "snapshot_id": "SNAP-TEST-001"}
        svc.run(cfg)
        rows = RunStore(bs.DB_PATH).list_runs()
        assert rows[0]["snapshot_id"] == "SNAP-TEST-001"

    def test_tampered_snapshot_raises_integrity_error(
            self, svc, tmp_path, monkeypatch):
        """I2：显式快照被篡改 → checksum 校验失败，回测拒绝执行。"""
        import pytest
        snap_root = self._make_snapshot(tmp_path, monkeypatch)
        (snap_root / "SNAP-TEST-001" / "market" / "daily.csv").write_text(
            "date,open,close,high,low,volume\n"
            "2018-01-02,1.0,1.0,1.0,1.0,1\n", encoding="utf-8")
        cfg = {**_base_config(), "snapshot_id": "SNAP-TEST-001",
               "submit_to_store": False}
        from quant.common.errors import QuantError
        with pytest.raises(QuantError, match="完整性校验失败"):
            svc.run(cfg)

    def test_unknown_snapshot_id_raises(self, svc, tmp_path, monkeypatch):
        """显式 snapshot_id 不存在同样拒绝（不得带病入库）。"""
        import pytest
        self._make_snapshot(tmp_path, monkeypatch)
        cfg = {**_base_config(), "snapshot_id": "SNAP-NOPE-999",
               "submit_to_store": False}
        from quant.common.errors import QuantError
        with pytest.raises(QuantError):
            svc.run(cfg)
