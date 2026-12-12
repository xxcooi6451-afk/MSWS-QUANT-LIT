"""Order matching and portfolio state execution for PortfolioEngine."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from quant.policies import bar_is_tradeable, blocked_by_price_limit

from .engine_summary import append_nav

if TYPE_CHECKING:
    from .engine_types import ExecutionSetup


def _fee(amount: float, side: str, cost_policy: Any, code: str) -> float:
    """Apply either the legacy fee calculation or the custom cost policy."""
    if getattr(cost_policy, "fee_rate_sell", None) is None \
            and getattr(cost_policy, "min_fee", 0.0) == 0.0:
        return amount * float(cost_policy.fee_rate)
    from .. import costs
    return float(costs.fee_for(amount, side, cost_policy, code))


def _price_limit_blocks(
    direction: int, prev_close: float | None, fill_price: float,
    policy: Any, security_id: str | None = None
) -> bool:
    """Return whether a directional price limit blocks this order.

    口径统一在 quant.policies.blocked_by_price_limit，板块宽度按 security_id
    自适应（主板 10% / 科创创业 20% / 北交所 30%）。
    """
    return bool(blocked_by_price_limit(
        direction, prev_close, fill_price, policy, security_id
    ))


class PortfolioExecution:
    """Mutable execution state for one validated portfolio run."""

    setup: "ExecutionSetup"

    def __init__(self, setup: "ExecutionSetup"):
        self.setup = setup
        self.context = setup.context
        self.cash: float = setup.cash0
        self.shares: dict[str, int] = dict.fromkeys(setup.sids, 0)
        self.t1_enforce: bool = bool(getattr(setup.cost_policy, "enforce_t1", False))
        self.bought_today: dict[str, int] = dict.fromkeys(setup.sids, 0)
        self.orders: dict[str, list[dict[str, Any]]] = {sid: [] for sid in setup.sids}
        self.issued_target: dict[str, int] = {}
        self.ledger_seen: set[str] = set()
        self.avg_cost: dict[str, float] = {}
        self.rejected: list[dict[str, Any]] = []
        self.nav: list[dict[str, Any]] = []
        self.trades: list[dict[str, Any]] = []
        self.cancelled: list[dict[str, Any]] = []

    def execute(self) -> PortfolioExecution:
        for index, date in enumerate(self.setup.dates):
            self._reset_t1(index, date)
            for sid in self.setup.sids:
                self._process_bar(sid, index, date)
            append_nav(self, date, index)
            self._mark_ledger(date, index)
        return self

    def _reset_t1(self, index: int, date: str) -> None:
        if index and self.t1_enforce and date != self.setup.dates[index - 1]:
            for sid in self.bought_today:
                self.bought_today[sid] = 0

    def _process_bar(self, sid: str, index: int, date: str) -> None:
        bar = self.setup.bars_map[sid][index]
        prev_close: float | None = (
            self.setup.bars_map[sid][index - 1]["close"]
            if index > 0
            else None
        )
        self._process_pending_orders(sid, index, date, bar, prev_close)
        self._create_intent(sid, index, date, bar, prev_close)

    def _cancel(self, sid: str, order: dict[str, Any], date: str, reason: str) -> None:
        self.cancelled.append({
            "security_id": sid,
            "signal_time": order["signal_time"],
            "submitted_time": order["submitted_time"],
            "direction": order["direction"],
            "reason": reason,
            "cancelled_at": date + "T09:30:00",
        })

    def _process_pending_orders(
        self, sid: str, index: int, date: str, bar: dict[str, Any], prev_close: float | None
    ) -> None:
        remaining: list[dict[str, Any]] = []
        for order in self.orders[sid]:
            wait = index - order["order_idx"]
            same_bar_now = order.get("same_bar") and index == order["order_idx"]
            if not same_bar_now and index <= order["order_idx"]:
                remaining.append(order)
                continue
            if wait > self.setup.max_wait_bars:
                self._cancel(sid, order, date, "max_wait_bars_exceeded")
            elif not bar_is_tradeable(bar):
                remaining.append(order)
            else:
                result = self._try_pending_fill(
                    sid, order, date, bar, prev_close
                )
                if result == "deferred":
                    remaining.append(order)

        self.orders[sid] = remaining

    def _try_pending_fill(
        self, sid: str, order: dict[str, Any], date: str,
        bar: dict[str, Any], prev_close: float | None
    ) -> str:
        reference = bar[self.setup.price_field]
        if _price_limit_blocks(
            order["direction"], prev_close, reference,
            self.setup.price_limit_policy, sid,
        ):
            return "deferred"

        price = self._slippage_price(reference, order["direction"])
        return self._apply_fill(sid, order, price, date, bar, reference)

    def _slippage_price(self, reference: float, direction: int) -> float:
        if direction == 1:
            return reference * (1 + self.setup.slippage_rate)
        return reference * (1 - self.setup.slippage_rate)

    def _create_intent(self, sid: str, index: int, date: str,
                       bar: dict[str, Any], prev_close: float | None) -> None:
        target = self.setup.targets[sid][index]
        diff = target - self.shares[sid]
        if diff == 0 or self.orders[sid] or self.issued_target.get(sid) == target:
            return

        self.issued_target[sid] = target
        signal_time = date + "T15:00:00"
        order: dict[str, Any] = {
            "direction": 1 if diff > 0 else -1,
            "qty": abs(diff),
            "signal_time": signal_time,
            "submitted_time": signal_time,
            "order_idx": index,
            "same_bar": self.setup.same_bar_fill,
        }
        order.update(self._attribution(sid, index))
        if self.setup.same_bar_fill:
            self._try_same_bar_fill(sid, order, date, bar, prev_close)
        else:
            self.orders[sid].append(order)

    def _attribution(self, sid: str, index: int) -> dict[str, Any]:
        """取该 bar 的因子归属（未提供 factor_map 时返回空 dict）。"""
        factor_map = self.setup.factor_map
        if not factor_map:
            return {}
        series = factor_map.get(sid) or []
        if index >= len(series):
            return {}
        entry = series[index] or {}
        out: dict[str, Any] = {}
        if entry.get("entry_factor"):
            out["entry_factor"] = entry["entry_factor"]
        if entry.get("exit_factor"):
            out["exit_factor"] = entry["exit_factor"]
        # 数量加权的多因子归属（同一 bar 多个因子同时开/平仓时不再互相覆盖）
        if entry.get("entry"):
            entry_val = entry["entry"]
            if isinstance(entry_val, dict):
                out["entry_factors"] = dict(entry_val)
        if entry.get("exit"):
            exit_val = entry["exit"]
            if isinstance(exit_val, dict):
                out["exit_factors"] = dict(exit_val)
        return out

    def _try_same_bar_fill(
        self, sid: str, order: dict[str, Any], date: str,
        bar: dict[str, Any], prev_close: float | None
    ) -> None:
        if not bar_is_tradeable(bar):
            self.orders[sid].append(order)
            return

        reference = bar[self.setup.price_field]
        if _price_limit_blocks(
            order["direction"], prev_close, reference,
            self.setup.price_limit_policy, sid,
        ):
            self.orders[sid].append(order)
            return

        price = self._slippage_price(reference, order["direction"])
        if self._apply_fill(sid, order, price, date, bar, reference) == "deferred":
            self.orders[sid].append(order)

    def _apply_fill(
        self, sid: str, order: dict[str, Any], price: float,
        date: str, bar: dict[str, Any], base_price: float | None = None
    ) -> str:
        qty = order["qty"]
        if self.setup.slippage_config is not None:
            from ..backtest.slippage import compute_fill_price

            price = compute_fill_price(
                price,
                order["direction"],
                abs(qty * price),
                bar,
                self.setup.slippage_config,
            )

        reference = base_price if base_price is not None else price
        if order["direction"] == 1:
            if self._risk_block(sid, order, qty, price, date, bar):
                return "blocked"
            status, fee = self._execute_buy(sid, order, qty, price, reference, date)
        else:
            status, fee = self._execute_sell(sid, order, qty, price, date)

        if status == "filled":
            self._record_trade(sid, order, date, price, qty, fee)
        return status

    def _risk_block(self, sid: str, order: dict[str, Any], qty: int,
                    price: float, date: str, bar: dict[str, Any]) -> bool:
        if order["direction"] != 1 or self.setup.risk_chain is None:
            return False

        from .risk import OrderIntent, RiskContext

        intent = OrderIntent(sid, qty, price, "buy", date)
        risk_context = RiskContext(
            bar=order,
            cash=self.cash,
            shares=self.shares,
            avg_cost=self.avg_cost,
            date=date,
        )
        decision, _ = self.setup.risk_chain.evaluate(risk_context, intent)
        if decision.action == "block":
            self.rejected.append({
                "security_id": sid,
                "plugin": decision.plugin,
                "reason": decision.reason,
                "date": date,
            })
            return True
        return False

    def _execute_buy(
        self, sid: str, order: dict[str, Any], qty: int, price: float,
        reference: float, date: str
    ) -> tuple[str, float | None]:
        notional = abs(qty * reference)
        if notional > self.setup.cash0 * self.setup.max_order_value_pct + 1e-9:
            self._cancel(sid, order, date, "max_order_value_pct")
            return "blocked", None

        projected = (self.shares[sid] + qty) * reference
        if projected > self.setup.cash0 * self.setup.max_position_pct + 1e-9:
            self._cancel(sid, order, date, "max_position_pct")
            return "blocked", None

        cost = qty * price
        fee = _fee(cost, "buy", self.setup.cost_policy, sid)
        if cost + fee > self.cash + 1e-9:
            self._cancel(sid, order, date, "insufficient_cash")
            return "blocked", None

        self.cash -= cost + fee
        shares_before = self.shares[sid]
        self.shares[sid] += qty
        self.bought_today[sid] += qty
        total_before = shares_before * self.avg_cost.get(sid, 0.0) + fee
        self.avg_cost[sid] = (total_before + cost) / self.shares[sid]
        return "filled", fee

    def _execute_sell(
        self, sid: str, order: dict[str, Any], qty: int,
        price: float, date: str
    ) -> tuple[str, float | None]:
        if self.t1_enforce:
            from .. import costs

            available = costs.available_to_sell(
                self.shares[sid], self.bought_today[sid], True, sid
            )
            if available < qty:
                return "deferred", None

        qty = min(qty, self.shares[sid])
        if qty <= 0:
            return "blocked", None

        amount = qty * price
        fee = _fee(amount, "sell", self.setup.cost_policy, sid)
        self.cash += amount - fee
        self.shares[sid] -= qty
        if self.shares[sid] == 0:
            self.avg_cost[sid] = 0.0
        return "filled", fee

    def _record_trade(
        self, sid: str, order: dict[str, Any], date: str, price: float,
        qty: int, fee: float | None
    ) -> None:
        side = "buy" if order["direction"] == 1 else "sell"
        trade: dict[str, Any] = {
            "security_id": sid,
            "date": date,
            "side": side,
            "price": round(price, 4),
            "qty": qty,
            "fee": round(fee, 4) if fee is not None else 0.0,
            "signal_time": order["signal_time"],
            "submitted_time": order["submitted_time"],
            "fill_time": date + self.setup.fill_suffix,
        }
        # 因子归属：逐笔优先，其次回落到装配级的单一归属；
        # 未提供归属信息时交易字典形状保持不变。
        entry_factor = order.get("entry_factor") or self.setup.entry_factor
        exit_factor = order.get("exit_factor") or self.setup.exit_factor
        if entry_factor:
            trade["entry_factor"] = entry_factor
        if exit_factor:
            trade["exit_factor"] = exit_factor
        if order.get("entry_factors"):
            trade["entry_factors"] = dict(order["entry_factors"])
        if order.get("exit_factors"):
            trade["exit_factors"] = dict(order["exit_factors"])
        self.trades.append(trade)
        if self.setup.ledger is not None:
            from quant.events import Fill

            self.setup.ledger.apply_fill(Fill(
                fill_id=f"{self.context.run_id}-{len(self.trades)}",
                run_id=self.context.run_id,
                order_id=order["submitted_time"],
                fill_time=date + self.setup.fill_suffix,
                fill_price=price,
                quantity=qty,
                commission=fee,
                security_id=sid,
                side=side,
                direction=order["direction"],
                submitted_time=order["submitted_time"],
                signal_time=order["signal_time"],
            ))
            self.ledger_seen.add(sid)

    def _mark_ledger(self, date: str, index: int) -> None:
        if self.setup.ledger is None:
            return
        for sid in self.setup.sids:
            if sid in self.ledger_seen:
                self.setup.ledger.mark_to_market(
                    sid,
                    self.setup.bars_map[sid][index]["close"],
                    date=date,
                )
