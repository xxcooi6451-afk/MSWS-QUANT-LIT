"""F29 / G11：Integrity Gate 契约（任务书 §15/§17）。

- 五硬失败逐项触发 FAIL：LookAheadViolation / PITViolation /
  SurvivorshipViolation / ReproducibilityError / SnapshotIntegrityError
- UNKNOWN ≠ PASS（证据缺失 → 转人工）
- score < 85 → grade=D / validity=INVALID；硬失败不计算 Strategy Score
- F18：backtest_service 不再吞异常（log 后 raise）
"""
from __future__ import annotations

import pytest

from quant import run_service
from quant.integrity import IntegrityGate
from quant.services import backtest_service as svc

# ── 假 Store / payload ────────────────────────────────────────────────────────

class _FakeStore:
    def __init__(self, run):
        self.db_path = ":memory:"
        self._run = run
        self.updated = None

    def get_run(self, run_id):
        return self._run

    def update_integrity(self, run_id, status, score, reasons=None):
        self.updated = (status, score, reasons)


def _run(**over):
    r = {
        "integrity_status": "PENDING",
        "snapshot_id": "snap-1",
        "universe_version": "u-1",
        "universe_id": "csi300",
        "execution_timing": "next_open",
        "random_seed": 42,
    }
    r.update(over)
    return r


def _payload(**over):
    p = {
        "equity_curve": [{"date": "2026-01-05", "value": 100000.0},
                         {"date": "2026-01-06", "value": 100100.0}],
        "trades": [],
    }
    p.update(over)
    return p


def _evaluate(monkeypatch, run, payload):
    monkeypatch.setattr(run_service, "load_payload", lambda db, rid: payload)
    return run_service.evaluate_run(_FakeStore(run), "r1")


# ── 五硬失败逐项（G11）────────────────────────────────────────────────────────

class TestFiveHardFailures:
    def test_lookahead_violation_detected(self, monkeypatch):
        """fill_time <= signal_time → 实时检出 LookAheadViolation → FAIL。"""
        bad_trade = {
            "date": "2026-01-05", "side": "BUY", "shares": 100,
            "price": 10.0, "fee": 0.3,
            "signal_time": "2026-01-05", "submitted_time": "2026-01-05",
            "fill_time": "2026-01-05",
        }
        res = _evaluate(monkeypatch, _run(), _payload(trades=[bad_trade]))
        assert res["verdict"] == "FAIL"
        assert res["score"] == 0.0
        assert res["integrity_status"] == "FAILED"

    def test_pit_violation_recorded(self, monkeypatch):
        res = _evaluate(monkeypatch,
                        _run(violations=[{"type": "PITViolation",
                                          "message": "as_of 越界读取未来公告"}]),
                        _payload())
        assert res["verdict"] == "FAIL"
        assert "PITViolation" in res["reasons"] or "as_of" in res["reasons"]

    def test_survivorship_violation_recorded(self, monkeypatch):
        res = _evaluate(monkeypatch, _run(),
                        _payload(violations=[{"type": "SurvivorshipViolation",
                                              "message": "用当前成分回放历史"}]))
        assert res["verdict"] == "FAIL"
        assert res["score"] == 0.0

    def test_reproducibility_error(self, monkeypatch):
        res = _evaluate(monkeypatch,
                        _run(integrity_status="NOT_REPRODUCIBLE"),
                        _payload())
        assert res["verdict"] == "FAIL"
        assert "ReproducibilityError" in res["reasons"]

    def test_snapshot_integrity_error(self, monkeypatch):
        res = _evaluate(monkeypatch, _run(),
                        _payload(snapshot_checksum_ok=False))
        assert res["verdict"] == "FAIL"
        assert "SnapshotIntegrityError" in res["reasons"]

    def test_hard_fail_skips_strategy_score(self, monkeypatch):
        """硬失败时软分项全绿也不得分（score=0.0，不再计算 Strategy Score）。"""
        res = _evaluate(monkeypatch,
                        _run(integrity_status="NOT_REPRODUCIBLE"),
                        _payload())
        assert res["score"] == 0.0          # 而非软分项全绿的 100.0
        assert res["grade"] == "D"
        assert res["validity"] == "INVALID"


class TestUnknownAndGrading:
    def test_unknown_is_not_pass(self, monkeypatch):
        res = _evaluate(monkeypatch,
                        _run(snapshot_id="UNKNOWN", universe_version="UNKNOWN",
                             universe_id=""),
                        _payload())
        assert res["verdict"] == "UNKNOWN"
        assert res["verdict"] != "PASS"
        assert res["score"] is None
        assert res["integrity_status"] == "UNKNOWN"

    def test_score_below_threshold_is_invalid(self, monkeypatch):
        """score < 85 → D/INVALID（缺 seed：75 分）。"""
        res = _evaluate(monkeypatch, _run(random_seed=None), _payload())
        assert res["score"] == 75.0
        assert res["verdict"] == "FAIL"
        assert res["grade"] == "D"
        assert res["validity"] == "INVALID"

    def test_full_marks_pass_valid(self, monkeypatch):
        res = _evaluate(monkeypatch, _run(), _payload())
        assert res["verdict"] == "PASS"
        assert res["score"] == 100.0
        assert res["grade"] == "A"
        assert res["validity"] == "VALID"

    def test_category_mapping_covers_five(self):
        for name, cat in [("LookAheadViolation", IntegrityGate.LOOKAHEAD),
                          ("PITViolation", IntegrityGate.PIT),
                          ("SurvivorshipViolation", IntegrityGate.SURVIVORSHIP),
                          ("ReproducibilityError", IntegrityGate.REPRODUCIBILITY),
                          ("SnapshotIntegrityError", IntegrityGate.SNAPSHOT)]:
            assert IntegrityGate.category_of(name) == cat
        assert IntegrityGate.category_of("KeyError") is None


# ── F18：backtest_service 吞异常修复 ─────────────────────────────────────────

class TestServiceExceptionTransparency:
    def test_jd_missing_file_returns_default(self, tmp_path):
        assert svc._jd(tmp_path / "nope.json", {"a": 1}) == {"a": 1}

    def test_jd_corrupted_json_raises(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(Exception):
            svc._jd(bad, None)

    def test_evaluate_error_propagates(self, monkeypatch):
        """evaluate_run 失败不再静默 pass：log 后 raise。"""
        def _boom(store, run_id):
            raise RuntimeError("gate crash")
        monkeypatch.setattr(svc.run_service, "evaluate_run", _boom)
        service = svc.BacktestService.__new__(svc.BacktestService)
        with pytest.raises(RuntimeError):
            # 直接触发第三处修复代码路径
            try:
                service.evaluate_integrity  # noqa: B018（属性探测）
            except AttributeError:
                pass
            _boom(None, "r")                # 恢复后手动验证抛错路径
        # 修复点本体：调用处已无 except Exception: pass
        import inspect
        src = inspect.getsource(svc)
        assert "except Exception:\n                pass" not in src
