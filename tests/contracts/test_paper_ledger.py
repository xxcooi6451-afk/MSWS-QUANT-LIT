"""PaperLedger：append-only 事件日志 + 重启 replay 重建完全一致的状态。"""
import json
from dataclasses import dataclass

from quant.ledger.paper import PaperLedger
from quant.ledger.port import CashAdjustmentEvent, CorrectionEvent


@dataclass(frozen=True)
class _Fill:
    security_id: str
    side: str
    quantity: int
    fill_price: float
    commission: float = 0.0


def _dotest_body(led):
    led.apply_fill(_Fill("a", "buy", 100, 10.0, commission=1.0))
    led.apply_fill(_Fill("b", "buy", 200, 5.0))
    led.mark_to_market("a", 11.0, date="2026-09-19")
    led.apply_correction(CorrectionEvent(
        corrects="fill-1", security_id="a", side="sell", quantity=100,
        fill_price=10.0, commission=0.0, reason="成交价错误"))
    led.apply_cash_adjustment(CashAdjustmentEvent(delta=500.0, reason="注资"))
    return led


def test_persists_events_append_only(tmp_path):
    path = tmp_path / "ledger.jsonl"
    led = PaperLedger(1e5, event_log_path=str(path))
    _dotest_body(led)
    lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert lines[0]["type"] == "header" and lines[0]["initial_cash"] == 1e5
    types = [l["type"] for l in lines[1:]]
    assert types == ["fill", "fill", "correction", "cash_adjustment"]  # mark 不入日志
    # 一定是追加写：再开一次不覆盖
    PaperLedger(1e5, event_log_path=str(path)).apply_cash_adjustment(
        CashAdjustmentEvent(delta=1.0, reason="x"))
    assert len(path.read_text(encoding="utf-8").splitlines()) == len(lines) + 2  # 新 header + 1 事件


def test_replay_rebuilds_identical_state(tmp_path):
    path = tmp_path / "ledger.jsonl"
    led = _dotest_body(PaperLedger(1e5, event_log_path=str(path)))
    restored = PaperLedger.replay(str(path))
    assert restored.snapshot() == led.snapshot()
    assert restored.corrections() == led.corrections()
    assert restored.cash_adjustments() == led.cash_adjustments()


def test_replay_uses_latest_header(tmp_path):
    """同一文件多次追加：replay 以最后一个 header 之后的事件为准（新账本会话）。"""
    path = tmp_path / "ledger.jsonl"
    _dotest_body(PaperLedger(1e5, event_log_path=str(path)))
    PaperLedger(2e5, event_log_path=str(path)).apply_fill(_Fill("c", "buy", 10, 1.0))
    restored = PaperLedger.replay(str(path))
    snap = restored.snapshot()
    assert "a" not in snap["positions"] and "b" not in snap["positions"]
    assert snap["positions"]["c"]["qty"] == 10


def test_without_path_behaves_like_plain_ledger():
    led = PaperLedger(1e5)
    led.apply_fill(_Fill("a", "buy", 100, 10.0))
    assert led.snapshot()["positions"]["a"]["qty"] == 100
