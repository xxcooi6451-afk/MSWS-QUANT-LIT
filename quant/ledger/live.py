"""LiveLedger：外部权威账户对账（仓库不做实盘接口——"live" = 对账语义）。

规则（IFC §3.12 / §10）：
- 持仓差异 → CorrectionEvent 冲正差额（以当前 last_price 定价）；
  无可用冲正价（内部无该标的持仓记录）→ 记入 skipped，不强行入账。
- 现金差异 → CashAdjustmentEvent(delta=权威-内部)。
- 永不原地修改历史；buy 方向冲正现金不足时照常抛 LedgerViolation。
"""
from quant.ledger.paper import PaperLedger
from quant.ledger.port import CashAdjustmentEvent, CorrectionEvent

_EPS = 1e-6


class LiveLedger(PaperLedger):
    def reconcile(self, authority):
        cash_ext = float(authority.get("cash", 0.0))
        pos_ext = {sid: int(q) for sid, q in authority.get("positions", {}).items()}

        result = {"position_corrections": 0, "cash_adjustment": 0.0, "skipped": []}
        seq0 = len(self._corrections)

        # 持仓差异（并集）
        sids = set(self._positions) | set(pos_ext)
        for sid in sorted(sids):
            internal = self._positions[sid].qty if sid in self._positions else 0
            external = pos_ext.get(sid, 0)
            diff = external - internal
            if diff == 0:
                continue
            side = "buy" if diff > 0 else "sell"
            price = self._positions[sid].last_price if sid in self._positions else 0.0
            if price <= 0:
                # 无冲正定价依据：跳过并让调用方知道
                result["skipped"].append(sid)
                continue
            self.apply_correction(CorrectionEvent(
                corrects="reconcile-%d" % (seq0 + result["position_corrections"]),
                security_id=sid, side=side, quantity=abs(diff),
                fill_price=price, commission=0.0, reason="对账差异冲正"))
            result["position_corrections"] += 1

        # 现金差异
        cash_diff = cash_ext - self._cash
        if abs(cash_diff) > _EPS:
            self.apply_cash_adjustment(CashAdjustmentEvent(
                delta=cash_diff, reason="对账现金差异"))
            result["cash_adjustment"] = cash_diff

        mismatches = (
            int(result["position_corrections"])
            + (1 if abs(result["cash_adjustment"]) > _EPS else 0)
            + len(result["skipped"])
        )
        try:  # monitoring must never break reconciliation
            from quant.common.monitoring import record_ledger_check

            record_ledger_check("live_reconcile", mismatches)
        except Exception:
            pass
        return result
