"""PaperLedger：可持久化的模拟盘账本（IFC §3.12/§10 append-only）。

事件日志 JSONL：
- 首条（每次构造带 path 时）为 header：{"type":"header","initial_cash":...}
- 之后为 fill / correction / cash_adjustment 事件，一律追加写，禁止原地改。
- mark_to_market 不入日志（mark 可由行情侧重放；curve 不在持久化范围）。
- 同一 path 再次构造 = 开个新账本会话（新 header）；replay 取最后一个 header 起始。
"""
import json
import os

from quant.ledger.ledger import Ledger
from quant.ledger.port import CashAdjustmentEvent, CorrectionEvent


class PaperLedger(Ledger):
    def __init__(self, initial_cash, event_log_path=None, audit_log_path=None):
        super().__init__(initial_cash)
        self._log_path = None
        self._in_correction = False
        self._audit = None
        if audit_log_path is not None:
            try:  # tamper-evident audit chain (plan 7.3), optional
                from quant.ledger.audit import AuditLog

                self._audit = AuditLog(audit_log_path)
            except Exception:  # pragma: no cover - audit must not block trading
                self._audit = None
        if event_log_path is not None:
            self._log_path = str(event_log_path)
            self._append({"type": "header", "initial_cash": float(initial_cash)})

    def _audit_record(self, action, subject, payload):
        audit = getattr(self, "_audit", None)
        if audit is None:
            return
        try:
            audit.append("ledger", action, subject=str(subject), payload=payload)
        except Exception:  # pragma: no cover - audit must not block trading
            pass

    # ---- 写侧：先走父类校验，再落日志（校验失败不落盘）----
    def apply_fill(self, fill):
        applied = super().apply_fill(fill)
        if not applied:
            return False
        if self._in_correction:
            return True  # Ledger.apply_correction 内部经 self.apply_fill 转发，避免双记
        self._append({"type": "fill", "security_id": fill.security_id,
                      "side": fill.side, "quantity": int(fill.quantity),
                      "fill_price": float(fill.fill_price),
                      "commission": float(fill.commission),
                      "fill_id": getattr(fill, "fill_id", None)})
        self._audit_record("apply_fill", fill.security_id, {
            "side": fill.side, "quantity": int(fill.quantity),
            "fill_price": float(fill.fill_price),
            "commission": float(fill.commission),
        })
        return True

    def apply_correction(self, event):
        self._in_correction = True
        try:
            super().apply_correction(event)
        finally:
            self._in_correction = False
        o = self._corrections[-1]
        self._append({"type": "correction", "corrects": o.corrects,
                      "security_id": o.security_id, "side": o.side,
                      "quantity": o.quantity, "fill_price": o.fill_price,
                      "commission": o.commission, "reason": o.reason})
        self._audit_record("apply_correction", o.security_id, {
            "corrects": o.corrects, "side": o.side, "quantity": o.quantity,
            "reason": o.reason,
        })

    def apply_cash_adjustment(self, event):
        super().apply_cash_adjustment(event)
        o = self._cash_adjustments[-1]
        self._append({"type": "cash_adjustment", "delta": o.delta,
                      "reason": o.reason})
        self._audit_record("apply_cash_adjustment", "", {
            "delta": o.delta, "reason": o.reason,
        })

    # ---- 内部 ----
    def _append(self, record):
        if self._log_path is None:
            return
        with open(self._log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    # ---- replay ----
    @classmethod
    def replay(cls, path):
        header = None
        events = []
        with open(path, encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                rec = json.loads(raw)
                if rec.get("type") == "header":
                    header = rec  # 取最后一个 header，其前事件作废（新会话）
                    events = []
                else:
                    events.append(rec)
        if header is None:
            raise ValueError(f"事件日志缺少 header: {path!r}")
        led = cls(header["initial_cash"])  # 不带 path：replay 过程不再写日志
        for rec in events:
            t = rec["type"]
            if t == "fill":
                led.apply_fill(_RecFill(rec))
            elif t == "correction":
                led.apply_correction(CorrectionEvent(
                    corrects=rec["corrects"], security_id=rec["security_id"],
                    side=rec["side"], quantity=rec["quantity"],
                    fill_price=rec["fill_price"], commission=rec["commission"],
                    reason=rec["reason"]))
            elif t == "cash_adjustment":
                led.apply_cash_adjustment(CashAdjustmentEvent(
                    delta=rec["delta"], reason=rec["reason"]))
            else:
                raise ValueError(f"未知事件类型: {t!r}")
        led._log_path = str(path)  # 重放后仍可继续追加同一日志
        return led


class _RecFill:
    """replay 用最小 Fill（满足 FillLike 结构）。"""
    __slots__ = ("security_id", "side", "quantity", "fill_price", "commission",
                 "fill_id")

    def __init__(self, rec):
        self.security_id = rec["security_id"]
        self.side = rec["side"]
        self.quantity = rec["quantity"]
        self.fill_price = rec["fill_price"]
        self.commission = rec["commission"]
        self.fill_id = rec.get("fill_id")
