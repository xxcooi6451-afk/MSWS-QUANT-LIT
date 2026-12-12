"""Research-only rolling Top-K simulation with next-session execution.

Production validation must use ``quant.backtest`` and its complete trading
rules; this adapter intentionally remains a small experimental simulator.
"""
import numpy as np
import pandas as pd
from typing import Any


class RollingBacktest:
    """Simplified research simulator; signals execute on the next trade date."""

    def __init__(self, initial_capital: float = 1000000, top_k: int = 20, max_weight: float = 0.1,
                 commission: float = 0.0003, stamp_tax: float = 0.001, slippage: float = 0.001) -> None:
        self.initial_capital = initial_capital
        self.top_k = top_k              # 每日持仓数
        self.max_weight = max_weight    # 单票最大权重
        self.commission = commission
        self.stamp_tax = stamp_tax
        self.slippage = slippage

    def run(self, predictions: pd.DataFrame, prices: pd.DataFrame,
            trade_dates: list[Any], start_date: Any | None = None) -> pd.DataFrame:
        """
        predictions: DataFrame [ts_code, trade_date, score]
        prices: DataFrame [ts_code, trade_date, open, close]
        trade_dates: 交易日列表
        """
        if start_date is None:
            start_date = trade_dates[0]

        capital = self.initial_capital
        holdings: dict[str, dict[str, float]] = {}  # {ts_code: {'shares': int, 'cost': float}}
        daily_records: list[dict[str, Any]] = []
        pending_picks = predictions.iloc[0:0]

        for date in trade_dates:
            if date < start_date:
                continue

            date_str = str(date)
            today_picks = pending_picks
            pick_codes = set(today_picks['ts_code'].values)
            capital = self._sell_dropped_holdings(
                prices, date_str, holdings, pick_codes, capital, daily_records,
            )
            capital = self._buy_new_picks(
                today_picks, prices, date_str, holdings, capital, daily_records,
            )
            market_value = self._calculate_market_value(
                prices, date_str, holdings, capital,
            )

            daily_records.append({
                'date': date_str, 'action': 'SNAPSHOT',
                'capital': capital, 'market_value': market_value,
                'holdings_count': len(holdings)
            })
            pending_picks = predictions[predictions['trade_date'] == date_str]

        # 汇总
        return self._summarize(daily_records)

    def _sell_dropped_holdings(
            self, prices: pd.DataFrame, date_str: str, holdings: dict[str, dict[str, float]],
            pick_codes: set[str], capital: float, records: list[dict[str, Any]]) -> float:
        """卖出不在今日候选池中的持仓，并返回剩余现金。"""
        to_sell = [code for code in holdings if code not in pick_codes]
        for code in to_sell:
            sell_price = self._get_price(prices, code, date_str, 'open')
            if not sell_price or sell_price <= 0:
                continue

            shares = holdings[code]['shares']
            revenue = shares * sell_price * (
                1 - self.commission - self.stamp_tax - self.slippage
            )
            capital += revenue
            pnl = revenue - holdings[code]['cost']
            records.append({
                'date': date_str, 'code': code, 'action': 'SELL',
                'price': sell_price, 'shares': shares, 'pnl': pnl,
            })
            del holdings[code]
        return capital

    def _buy_new_picks(
            self, today_picks: pd.DataFrame, prices: pd.DataFrame, date_str: str,
            holdings: dict[str, dict[str, float]], capital: float, records: list[dict[str, Any]]) -> float:
        """按固定权重买入新增Top-K标的，并返回剩余现金。"""
        if today_picks.empty or len(holdings) >= self.top_k:
            return capital

        top_codes = today_picks.nlargest(
            self.top_k, 'score',
        )['ts_code'].tolist()
        new_codes = [code for code in top_codes if code not in holdings]
        if not new_codes:
            return capital

        per_stock_capital = capital * self.max_weight
        for code in new_codes:
            buy_price = self._get_price(prices, code, date_str, 'open')
            if not buy_price or buy_price <= 0:
                continue

            shares = int(per_stock_capital / buy_price / 100) * 100
            if shares < 100:
                continue

            cost = shares * buy_price * (1 + self.commission + self.slippage)
            if cost > capital * 0.95:
                continue

            capital -= cost
            holdings[code] = {'shares': shares, 'cost': cost}
            records.append({
                'date': date_str, 'code': code, 'action': 'BUY',
                'price': buy_price, 'shares': shares,
            })
        return capital

    def _calculate_market_value(self, prices: pd.DataFrame, date_str: str,
                                 holdings: dict[str, dict[str, float]], capital: float) -> float:
        """按当日收盘价计算现金与持仓总市值。"""
        market_value = capital
        for code, holding in holdings.items():
            close_price = self._get_price(prices, code, date_str, 'close')
            if close_price:
                market_value += holding['shares'] * close_price
        return market_value

    def _get_price(self, prices: pd.DataFrame, code: str, date_str: str, price_type: str = 'close') -> float | None:
        """安全获取价格"""
        try:
            mask = (prices['ts_code'] == code) & (prices['trade_date'] == date_str)
            row = prices[mask]
            if len(row) > 0:
                return float(row.iloc[0][price_type])
        except KeyError:
            return None
        return None

    def _summarize(self, records: list[dict[str, Any]]) -> pd.DataFrame:
        """汇总回测结果"""
        snapshots = [r for r in records if r['action'] == 'SNAPSHOT']
        if not snapshots:
            return pd.DataFrame()

        df = pd.DataFrame(snapshots)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')
        df['daily_return'] = df['market_value'].pct_change()

        return df


def compute_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """从回测结果计算绩效指标"""
    if len(df) < 2:
        return {}

    start_val = float(df['market_value'].iloc[0])
    end_val = float(df['market_value'].iloc[-1])
    days = (df['date'].iloc[-1] - df['date'].iloc[0]).days
    annual_return = (end_val / start_val) ** (365 / max(days, 1)) - 1

    cummax = df['market_value'].cummax()
    max_dd = float(((df['market_value'] - cummax) / cummax).min())

    sharpe = np.sqrt(252) * float(df['daily_return'].mean()) / (
        float(df['daily_return'].std()) + 1e-10
    )

    print('\n📊 回测结果:')
    print(f'  区间: {df["date"].iloc[0].date()} → {df["date"].iloc[-1].date()}')
    print(f'  初始: ¥{start_val:,.0f} → 最终: ¥{end_val:,.0f}')
    print(f'  年化: {annual_return:.2%} | 最大回撤: {max_dd:.2%} | 夏普: {sharpe:.2f}')

    return {
        'start_date': str(df['date'].iloc[0].date()),
        'end_date': str(df['date'].iloc[-1].date()),
        'start_value': start_val,
        'end_value': end_val,
        'total_return': end_val / start_val - 1,
        'annual_return': annual_return,
        'max_drawdown': max_dd,
        'sharpe_ratio': sharpe,
        'trading_days': len(df)
    }
