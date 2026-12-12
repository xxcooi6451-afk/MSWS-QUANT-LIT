"""P2-4：回测研究事实必须进 RunStore，不能只落 UI JSON。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tests.contracts.test_backtest_service import (  # noqa: E402
    _mock_config,
    _MockCore,
)


def test_storage_boundary_doc_exists():
    note = Path("deploy/STORAGE_BOUNDARY.md")
    assert note.is_file()
    text = note.read_text(encoding="utf-8")
    assert "RunStore" in text
    assert "strategies.json" in text
    assert "submit_to_store" in text


def test_backtest_with_store_persists_run(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "core", _MockCore())
    mock_core = _MockCore()
    monkeypatch.setattr("quant.services.backtest_service._core", mock_core)
    monkeypatch.setattr("quant.backtest.strategy._core", mock_core)

    import quant.services.backtest_service as bs

    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    bs._instance = None
    svc = bs.BacktestService()

    before = len(svc.store.list_runs())
    cfg = _mock_config()
    cfg["submit_to_store"] = True
    # 生产路径禁止旁路 Integrity；本契约只验入库，显式关闭评估
    cfg["evaluate_integrity"] = False
    svc.run(cfg)
    after = svc.store.list_runs()
    assert len(after) == before + 1
    assert after[0].get("strategy_id") or after[0].get("strategy_version")


def test_submit_to_store_false_skips_runstore(tmp_path, monkeypatch):
    """显式关闭入库时允许不写 store（仅测试/烟雾）；默认必须写。"""
    monkeypatch.setitem(sys.modules, "core", _MockCore())
    mock_core = _MockCore()
    monkeypatch.setattr("quant.services.backtest_service._core", mock_core)
    monkeypatch.setattr("quant.backtest.strategy._core", mock_core)

    import quant.services.backtest_service as bs

    monkeypatch.setattr(bs, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(bs, "RUNS_D", str(tmp_path / "runs"))
    bs._instance = None
    svc = bs.BacktestService()

    cfg = _mock_config()
    cfg["submit_to_store"] = False
    cfg["evaluate_integrity"] = False
    svc.run(cfg)
    assert svc.store.list_runs() == []
