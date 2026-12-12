"""P0 DoD 验收测试：snapshot → BacktestService → RunStore → reproduce → evaluate。

覆盖 P0 实施文档 §8 DoD 第 3 项：
  "一次端到端：snapshot 创建 → context 回测（next_open）→ run 入库 → 复跑一致"

运行方式：
  python -m pytest tests/e2e/test_full_pipeline.py -v
  python tests/e2e/test_full_pipeline.py              # 直接运行

⚠️ 测试期间对 `core` 模块全局 mock，禁止任何联网调用。
"""
import csv
import hashlib
import sys
from pathlib import Path

import pytest

# ── 路径 setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
GOLDEN_CSV = ROOT / "tests" / "golden" / "dataset" / "sh600519_2018.csv"
DEPLOY_DIR = ROOT / "deploy"
RUNS_DIR = DEPLOY_DIR / "runs"

# quant/ 路径
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DEPLOY_DIR))


# ── 全局 Mock core（防止任何回测走 tencent_klines 联网）─────────────────────
# 纯函数（signals_ma/run_engine/metrics 等）一律委托真实 deploy/core.py，
# 只把联网接口替换为离线桩，避免与真实实现语义漂移（Golden 对账依赖一致语义）。
import importlib.util as _ilu  # noqa: E402

_spec = _ilu.spec_from_file_location("_real_core", DEPLOY_DIR / "core.py")
_real_core = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_real_core)


class _OfflineCore:
    """Offline 版本的 core：纯函数直接委托 deploy/core.py，仅阻断联网。"""

    # 纯函数/指标：一律复用真实实现（Golden 验收的正确性前提）
    norm_code = staticmethod(_real_core.norm_code)
    ma = staticmethod(_real_core.ma)
    ema_series = staticmethod(_real_core.ema_series)
    signals_ma = staticmethod(_real_core.signals_ma)
    signals_macd = staticmethod(_real_core.signals_macd)
    signals_rsi = staticmethod(_real_core.signals_rsi)
    signals_kdj = staticmethod(_real_core.signals_kdj)
    signals_boll = staticmethod(_real_core.signals_boll)
    run_engine = staticmethod(_real_core.run_engine)
    metrics = staticmethod(_real_core.metrics)

    # —— 联网接口：离线桩，测试必须自带 bars fixture ——
    @staticmethod
    def tencent_klines(code, start, end):
        return []

    @staticmethod
    def tencent_quotes(codes):
        return {
            c: {"name": c, "price": 0.0, "pct": 0.0, "time": ""}
            for c in (_real_core.norm_code(x) for x in codes)
        }

    # P1-2：provider._core 回填为守卫后，_tencent_intraday_klines 还会经
    # _core.Request / _core.urlopen 访问（分钟级分支）。Request 是纯构造器
    # （不联网），委托真实实现；urlopen 是联网接口，默认阻断——需要真实
    # 构造请求的用例（如 contracts/test_provider_period）可 monkeypatch 覆盖。
    Request = staticmethod(_real_core.Request)

    @staticmethod
    def urlopen(*args, **kwargs):
        raise AssertionError(
            "离线守卫：_OfflineCore.urlopen 被真实调用（用例需自行 monkeypatch）")


# 写入 sys.modules，全局生效
sys.modules["core"] = _OfflineCore()

# 然后再 import quant（触发 _core 捕获）
_core = _OfflineCore()
from quant import run_service
from quant.backtest.performance import PerformanceEngine
from quant.data import DataSnapshot, SnapshotLoader, SnapshotManager
from quant.db import init_all
from quant.services.backtest_service import BacktestService
from quant.store.run_store import RunStore, save_payload

# 防守：pytest 同进程内 contracts/test_backtest_service.py 可能先 import 过
# backtest_service 并在 monkeypatch 还原后把模块顶层 _core 留成旧引用。
# 这里强制 patch，让 BacktestService.run 看到的 _core == _OfflineCore。
# P1-2：tencent 分支经 provider._core 取数——provider 模块的 _core 同样要
# 回填为离线桩（sys.modules 替换不影响已捕获的模块级引用）


@pytest.fixture(autouse=True)
def _offline_core_patch(monkeypatch):
    """Patch the legacy core only while an E2E test is active."""
    import quant.backtest.legacy_engine as legacy_engine
    import quant.backtest.strategy as strategy
    import quant.data.provider as provider
    import quant.services.backtest_service as service

    monkeypatch.setitem(sys.modules, "core", _core)
    monkeypatch.setattr(service, "_core", _core)
    monkeypatch.setattr(strategy, "_core", _core)
    monkeypatch.setattr(provider, "_core", _core)
    monkeypatch.setattr(legacy_engine, "_core", _core)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _golden_bars():
    """从 golden CSV 加载 bars（offline 测试，不联网）。"""
    bars = []
    with open(GOLDEN_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bars.append({
                "date": row["date"],
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]) if row.get("volume") else 0.0,
            })
    return bars


def _temp_snapshot(bars, tmp_path):
    """在 tmp_path/snapshots 下创建 fake snapshot 源目录。

    布局（与 SnapshotManager.create 兼容）：
      tmp_path/snapshots/market/daily.csv
      tmp_path/snapshots/meta/security.csv

    SnapshotManager.create 会自动把 src_dir 复制到 dst/{snapshot_id}/ 下。
    """
    snap_root = tmp_path / "snapshots"
    snap_id = "SNAP-E2E-001"

    market = snap_root / "market"
    market.mkdir(parents=True)
    meta = snap_root / "meta"
    meta.mkdir(parents=True)

    with open(market / "daily.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "open", "high", "low", "close", "volume"])
        w.writeheader()
        for b in bars:
            w.writerow(b)

    with open(meta / "security.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["code", "name", "listing_date", "delisting_date", "exchange"])
        w.writeheader()
        w.writerow({
            "code": "sh600519", "name": "贵州茅台",
            "listing_date": "2001-08-27", "delisting_date": "", "exchange": "SH",
        })

    return str(snap_root), snap_id


def _temp_db(tmp_path):
    """创建临时 DB（含所有 quant 表）。"""
    db_path = str(tmp_path / "test_quant.db")
    init_all(db_path)
    return db_path


def _inject_payload(db_path, run_id, bars_subset):
    """写 sidecar payload（evaluate_run 需要）。"""
    payload = {
        "scenario": {"params": {"short": 20, "long": 60}},
        "dataset_sha256": "",
        "signals": [0] * len(bars_subset),
        "trades": [],
        "equity_curve": [{"date": b["date"], "value": 100000.0} for b in bars_subset],
    }
    save_payload(db_path, run_id, payload)


# ── 测试用例 ──────────────────────────────────────────────────────────────────

def test_snapshot_lifecycle(tmp_path):
    """0. Snapshot 创建 → 加载 → market/securities 数据正确。"""
    bars = _golden_bars()
    snap_root, snap_id = _temp_snapshot(bars, tmp_path)

    # 创建
    mgr = SnapshotManager(root=snap_root)
    snap = mgr.create(
        snapshot_id=snap_id,
        source_dir=snap_root,
        dataset_name="A股日线测试",
        dataset_version="e2e-v1",
        source="csv",
        effective_start="2018-01-02",
        effective_end="2018-12-28",
        record_count=len(bars),
    )
    assert isinstance(snap, DataSnapshot)
    assert snap.snapshot_id == snap_id
    assert snap.dataset_name == "A股日线测试"
    assert snap.record_count == len(bars)
    assert snap.timezone == "Asia/Shanghai"
    assert len(snap.checksum) == 64

    # 加载
    loader = SnapshotLoader(root=snap_root)
    loaded = loader.load(snap_id)
    assert loaded.snapshot_id == snap_id
    assert loaded.checksum == snap.checksum

    # 加载 market data
    loaded_bars = loader.load_market_data(snap_id)
    assert len(loaded_bars) == len(bars)
    assert loaded_bars[0]["date"] == "2018-01-02"

    # 加载 securities
    secs = loader.load_securities(snap_id)
    assert len(secs) == 1
    assert secs[0]["code"] == "sh600519"


def test_backtest_service_legacy_no_store(tmp_path):
    """1. BacktestService（engine_version=legacy，submit_to_store=False）。

    ⚠️ 因 _core 已 Mock，pass = tencent_klines 返回空 → 报"历史数据不足"。
    所以本测试仅验证 mock 链路完整性；用 bars fixture 走 V2 路径在 test_full_pipeline_e2e。
    """
    db_path = _temp_db(tmp_path)

    import quant.services.backtest_service as bs_mod
    orig_db, orig_runs, orig_inst = bs_mod.DB_PATH, bs_mod.RUNS_D, bs_mod._instance
    bs_mod.DB_PATH = db_path
    bs_mod.RUNS_D = str(tmp_path / "runs")
    bs_mod._instance = None

    try:
        svc = BacktestService(store=RunStore(db_path))
        config = {
            "code": "sh600519",
            "start": "2018-01-01",
            "end": "2018-12-31",
            "type": "ma_cross",
            "params": {"short": 20, "long": 60},
            "cash": 100000.0,
            "fee": 0.0003,
            "slippage": 0.001,
            "engine_version": "legacy",
            "submit_to_store": False,
        }
        # 因 _core 是 mock，tencent_klines 返回 [] → 应抛 ValueError("历史数据不足")
        try:
            svc.run(config)
            raise AssertionError("应有'历史数据不足'异常")
        except ValueError as e:
            assert "历史数据不足" in str(e), f"实际: {e}"
        finally:
            pass
    finally:
        bs_mod.DB_PATH, bs_mod.RUNS_D, bs_mod._instance = orig_db, orig_runs, orig_inst


def test_run_store_insert_and_get(tmp_path):
    """2. RunStore.insert_run() → get_run() 往返。"""
    db_path = _temp_db(tmp_path)
    store = RunStore(db_path)

    record = {
        "strategy_id": "ma_cross",
        "strategy_version": "1.0.0",
        "snapshot_id": "SNAP-E2E-001",
        "universe_id": "A_SH",
        "universe_version": "2018-Q4",
        "parameter_hash": "abc123",
        "engine_version": "next_open",
        "execution_timing": "next_open",
        "random_seed": 42,
        "start_date": "2018-01-02",
        "end_date": "2018-12-28",
        "status": "COMPLETED",
        "integrity_status": "PENDING",
        "integrity_score": None,
    }
    run_id = store.insert_run(record)
    assert run_id.startswith("BT-")

    run = store.get_run(run_id)
    assert run is not None
    assert run["strategy_id"] == "ma_cross"
    assert run["integrity_score"] == 0.0


def test_seed_unset_is_null_not_soft_scored(tmp_path):
    """方案 A：submit_run 时用户未显式设 random_seed → 落库 NULL（不兜底 0），
    Gate 软项 seed_fixed 不得分（3 项 × 25 = 75 < 85 → FAILED）。"""
    db_path = _temp_db(tmp_path)
    store = RunStore(db_path)
    bars = _golden_bars()[:60]
    # 完整血缘 meta（无 UNKNOWN 触发源），scenario 故意不含 random_seed
    meta = {
        "strategy_id": "ma_cross", "strategy_version": "1.0.0",
        "snapshot_id": "SNAP-E2E-001", "universe_id": "A_SH",
        "universe_version": "v1",
        "dataset_sha256": hashlib.sha256(GOLDEN_CSV.read_bytes()).hexdigest(),
    }
    scenario = {"params": {"short": 5, "long": 20},
                "fee_rate": 0.0003, "slippage_rate": 0.001, "cash": 100000,
                "execution_timing": "next_open"}
    run_id = run_service.submit_run(store, scenario, bars, meta, _core.signals_ma)

    run = store.get_run(run_id)
    assert run["random_seed"] is None, \
        "未设 seed 应落库 NULL，不得兜底为 0，实际: {!r}".format(run["random_seed"])

    ev = run_service.evaluate_run(store, run_id)
    assert ev["score"] == 75.0, \
        "seed_fixed 未设不得计 25 分，实际 score: {!r}".format(ev["score"])
    assert ev["integrity_status"] == "FAILED"
    assert "random_seed 已固定" in ev["reasons"]


def test_integrity_gate_three_states(tmp_path):
    """3. Integrity Gate 三态：PASS / FAIL / UNKNOWN。

    ⚠️ 三个场景都需要 sidecar payload（evaluate_run 必读 payload）。
    """
    db_path = _temp_db(tmp_path)
    store = RunStore(db_path)
    bars = _golden_bars()[:30]   # subset 已足够触发 LookAhead check
    bars_subset = bars[:10]

    # ── UNKNOWN 场景 ────────────────────────────────────────────────────────
    run_id_unk = store.insert_run({
        "strategy_id": "test", "strategy_version": "1.0.0",
        "snapshot_id": "UNKNOWN", "universe_version": "UNKNOWN",
        "engine_version": "next_open", "execution_timing": "next_open",
        "status": "COMPLETED", "integrity_status": "PENDING",
    })
    _inject_payload(db_path, run_id_unk, bars_subset)

    ev_unk = run_service.evaluate_run(store, run_id_unk)
    assert ev_unk["integrity_status"] == "UNKNOWN", \
        f"snapshot_id=UNKNOWN 应 UNKNOWN，实际: {ev_unk}"

    # ── FAIL 场景 ──────────────────────────────────────────────────────────
    run_id_fail = store.insert_run({
        "strategy_id": "test", "strategy_version": "1.0.0",
        "snapshot_id": "SNAP-E2E-001", "universe_version": "v1",
        "engine_version": "next_open", "execution_timing": "next_open",
        "status": "COMPLETED", "integrity_status": "NOT_REPRODUCIBLE",
    })
    _inject_payload(db_path, run_id_fail, bars_subset)

    ev_fail = run_service.evaluate_run(store, run_id_fail)
    assert ev_fail["integrity_status"] == "FAILED", \
        f"NOT_REPRODUCIBLE 应 FAIL，实际: {ev_fail}"

    # ── PASS 场景 ──────────────────────────────────────────────────────────
    run_id_pass = store.insert_run({
        "strategy_id": "test", "strategy_version": "1.0.0",
        "snapshot_id": "SNAP-E2E-001", "universe_id": "A_SH",
        "universe_version": "v1",
        "engine_version": "next_open", "execution_timing": "next_open",
        "random_seed": 42,
        "status": "COMPLETED", "integrity_status": "PENDING",
    })
    _inject_payload(db_path, run_id_pass, bars_subset)
    ev_pass = run_service.evaluate_run(store, run_id_pass)
    # 4 软项 × 25 = 100 ≥ 85 → VERIFIED；元数据齐无 UNKNOWN 触发
    assert ev_pass["integrity_status"] in ("VERIFIED", "PASS"), \
        f"实际: {ev_pass}"


def test_full_pipeline_e2e(tmp_path):
    """P0 DoD 核心：snapshot → BacktestService → RunStore → reproduce → PASS。

    ⚠️ 因 _core 已 Mock，本测试用直接生成 bars + engine_v2 真执行
    （engine_v2 不依赖 core.tencent_klines，只依赖 bars 输入）。
    """
    bars = _golden_bars()
    db_path = _temp_db(tmp_path)
    snap_root, snap_id = _temp_snapshot(bars, tmp_path)

    # 创建 snapshot
    mgr = SnapshotManager(root=snap_root)
    mgr.create(
        snapshot_id=snap_id, source_dir=snap_root,
        dataset_name="E2E测试", dataset_version="v1", source="csv",
        effective_start=bars[0]["date"], effective_end=bars[-1]["date"],
        record_count=len(bars),
    )

    # 加载 snapshot 验证
    loader = SnapshotLoader(root=snap_root)
    loaded_bars = loader.load_market_data(snap_id)
    assert len(loaded_bars) == len(bars)

    # 用 engine_v2 直接执行（V2 链路 + 入库 + sidecar）
    store = RunStore(db_path)
    from quant.engine_v2 import run_next_open
    from quant.policies import CostPolicy, ExecutionPolicy

    closes = [b["close"] for b in loaded_bars]
    sig = _core.signals_ma(closes, 20, 60)
    cost = CostPolicy(fee_rate=0.0003, slippage_rate=0.001)
    exe = ExecutionPolicy(timing="next_open", delay_bars=1, max_wait_bars=10)
    nav, trades = run_next_open(loaded_bars, sig, cost, exe, 100000.0)

    PerformanceEngine.compute(nav, None)

    # 入库
    scenario = {
        "cash": 100000.0, "fee_rate": 0.0003, "slippage_rate": 0.001,
        "execution_timing": "next_open", "delay_bars": 1,
        "max_wait_bars": 10, "random_seed": 20260909,
        "params": {"short": 20, "long": 60},
    }
    meta = {
        "strategy_id": "ma_cross", "strategy_version": "1.0.0",
        "snapshot_id": snap_id, "universe_id": "A_SH",
        "universe_version": "E2E-v1",
        "parameter_hash": "abc",
        "dataset_sha256": hashlib.sha256(GOLDEN_CSV.read_bytes()).hexdigest(),
        "config_hash": "", "environment_hash": "",
    }

    # 用 submit_run 入库 + sidecar
    run_service.bind_signals(lambda closes, s, l: _core.signals_ma(closes, s, l))
    run_id = run_service.submit_run(
        store, scenario, loaded_bars, meta,
        signals_impl=lambda closes, s, l: _core.signals_ma(closes, s, l),
    )

    # store 中可查到该 run
    run = store.get_run(run_id)
    assert run is not None
    assert run["snapshot_id"] == snap_id
    assert run["integrity_score"] == 0.0
    assert run["integrity_status"] == "PENDING"

    # evaluate → snapshot_id + universe_version 均存在 → 应非 UNKNOWN
    ev = run_service.evaluate_run(store, run_id)
    assert ev["integrity_status"] != "UNKNOWN", \
        f"snapshot_id + universe_version 应能评估: {ev}"

    # reproduce → 同一 scenario 重跑，无差异
    errs = run_service.reproduce(store, run_id, scenario, loaded_bars)
    assert errs == [], f"reproduce 应无差异: {errs}"

    print(f"\n[P0 DoD ✅] snapshot={snap_id} run_id={run_id} "
          f"integrity={ev['integrity_status']} trades={len(trades)}")


# ── 直接运行支持 ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))
