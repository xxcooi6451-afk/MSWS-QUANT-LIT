"""
LightGBM 实时风控监控
独立进程运行，监控实盘风险
"""
from collections import deque
from typing import Any


class RiskMonitor:
    """实时风控监控器"""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.max_single_weight: float = 0.10   # 单票最大权重
        self.max_industry_weight: float = 0.30  # 行业最大权重
        self.daily_loss_limit: float = 0.05    # 日亏损限制
        self.max_drawdown: float = 0.20        # 总回撤熔断
        self.trailing_stop: float = 0.08       # 移动止损

        if config:
            for k, v in config.items():
                if hasattr(self, k):
                    setattr(self, k, v)

        self.alerts: deque[dict[str, Any]] = deque(maxlen=100)
        self.blocked: bool = False
        self.daily_pnl_history: list[float] = []
        self.peak_value: float = 0.0
        self._price_peaks: dict[str, float] = {}

    def check_position_limits(self, positions: list[dict[str, Any]], total_value: float) -> list[dict[str, Any]]:
        """检查持仓集中度"""
        alerts: list[dict[str, Any]] = []

        for pos in positions:
            weight = pos['market_value'] / total_value if total_value > 0 else 0.0
            if weight > self.max_single_weight:
                alerts.append({
                    'level': 'WARN',
                    'code': pos['stock_code'],
                    'message': f'单票超限 {weight:.1%} > {self.max_single_weight:.0%}',
                    'action': f'建议减仓至 {self.max_single_weight:.0%}'
                })

        return alerts

    def check_industry_concentration(
        self, positions: list[dict[str, Any]], industry_map: dict[str, str]
    ) -> list[dict[str, Any]]:
        """检查行业集中度。industry_map 为 {ts_code: industry}。"""
        industry_weights: dict[str, float] = {}
        total_value = sum(p.get('market_value', 0.0) for p in positions)

        for pos in positions:
            ind = industry_map.get(pos['stock_code'], '未知')
            industry_weights[ind] = industry_weights.get(ind, 0.0) + pos.get('market_value', 0.0)

        alerts: list[dict[str, Any]] = []
        for ind, val in industry_weights.items():
            w = val / total_value if total_value > 0 else 0.0
            if w > self.max_industry_weight:
                alerts.append({
                    'level': 'WARN',
                    'code': ind,
                    'message': (
                        f'行业({ind})超限 {w:.1%} > '
                        f'{self.max_industry_weight:.0%}'
                    ),
                })

        return alerts

    def check_daily_loss(self, daily_pnl: float, total_value: float) -> list[dict[str, Any]]:
        """日亏损熔断"""
        loss = max(0.0, -float(daily_pnl))
        if total_value > 0 and loss > total_value * self.daily_loss_limit:
            self.blocked = True
            return [{
                'level': 'CRITICAL',
                'message': (
                    f'日亏损超限 ¥{loss:,.0f} > '
                    f'¥{total_value * self.daily_loss_limit:,.0f}'
                ),
                'action': '熔断 — 禁止新开仓，建议减仓',
            }]
        return []

    def check_drawdown(self, total_value: float) -> list[dict[str, Any]]:
        """Update the equity peak and block losses beyond the drawdown limit."""
        self.peak_value = max(self.peak_value, float(total_value))
        if self.peak_value <= 0:
            return []
        drawdown = (self.peak_value - total_value) / self.peak_value
        if drawdown <= self.max_drawdown:
            return []
        self.blocked = True
        return [{
            'level': 'CRITICAL',
            'message': (
                f'总回撤超限 {drawdown:.1%} > {self.max_drawdown:.0%}'
            ),
            'action': '熔断 — 禁止新开仓，建议减仓',
        }]

    def check_trailing_stop(
        self,
        positions: list[dict[str, Any]],
        current_prices: dict[str, float],
        cost_prices: dict[str, float],
    ) -> list[dict[str, Any]]:
        """Trigger stops relative to each position's highest observed price."""
        alerts: list[dict[str, Any]] = []
        active_codes = {pos['stock_code'] for pos in positions}
        self._price_peaks = {
            code: peak for code, peak in self._price_peaks.items()
            if code in active_codes
        }
        for pos in positions:
            code = pos['stock_code']
            if code in current_prices and code in cost_prices:
                current = current_prices[code]
                cost = cost_prices[code]
                peak = max(
                    float(cost), float(current), self._price_peaks.get(code, 0.0),
                )
                self._price_peaks[code] = peak
                pnl_pct = (current - peak) / peak if peak > 0 else 0.0

                if pnl_pct <= -self.trailing_stop:
                    alerts.append({
                        'level': 'CRITICAL',
                        'code': code,
                        'message': f'{code} 移动止损触发 {pnl_pct:.1%}',
                        'action': '立即卖出'
                    })

        return alerts

    def run_checks(
        self,
        positions: list[dict[str, Any]],
        total_value: float,
        industry_map: dict[str, str] | None = None,
        current_prices: dict[str, float] | None = None,
        cost_prices: dict[str, float] | None = None,
    ) -> list[dict[str, Any]]:
        """执行所有风控检查"""
        all_alerts: list[dict[str, Any]] = []

        all_alerts.extend(self.check_position_limits(positions, total_value))

        if industry_map:
            all_alerts.extend(
                self.check_industry_concentration(positions, industry_map)
            )

        latest_daily_pnl = self.daily_pnl_history[-1] if self.daily_pnl_history else 0.0
        all_alerts.extend(self.check_daily_loss(latest_daily_pnl, total_value))
        all_alerts.extend(self.check_drawdown(total_value))

        if current_prices and cost_prices:
            all_alerts.extend(
                self.check_trailing_stop(
                    positions, current_prices, cost_prices,
                )
            )

        self.alerts.extend(all_alerts)

        # 打印关键告警
        criticals = [a for a in all_alerts if a['level'] == 'CRITICAL']
        for alert in criticals:
            print(
                f'🚨 {alert["level"]}: {alert["message"]} '
                f'→ {alert.get("action", "")}'
            )

        return all_alerts

    def status(self) -> dict[str, Any]:
        return {
            'blocked': self.blocked,
            'alerts_24h': len(self.alerts),
            'latest_alert': self.alerts[-1] if self.alerts else None
        }
