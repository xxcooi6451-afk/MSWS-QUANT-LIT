"""DuckDB 投资组合存储层（每日快照、持仓历史、交易记录）。

用于替代 JSON 文件存储，提供更高效的查询和聚合能力。
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb

# DDL
_DDL = """
CREATE TABLE IF NOT EXISTS portfolio_snapshots (
    date           VARCHAR PRIMARY KEY,      -- YYYY-MM-DD
    total_value    DOUBLE,                   -- 总资产
    cash           DOUBLE,                   -- 现金
    market_value   DOUBLE,                   -- 持仓市值
    pnl            DOUBLE,                   -- 累计盈亏
    pnl_pct        DOUBLE,                   -- 累计盈亏比例
    holdings_json  VARCHAR,                  -- 持仓详情 JSON
    created_at     VARCHAR                   -- 创建时间
);

CREATE SEQUENCE IF NOT EXISTS position_history_id_seq START 1;
CREATE TABLE IF NOT EXISTS position_history (
    id             BIGINT PRIMARY KEY DEFAULT nextval('position_history_id_seq'),      -- 自增 ID
    date           VARCHAR,                  -- YYYY-MM-DD
    code           VARCHAR,                  -- 证券代码
    name           VARCHAR,                  -- 证券名称
    shares         INTEGER,                  -- 持仓数量
    cost           DOUBLE,                   -- 成本价
    price          DOUBLE,                   -- 当前价
    value          DOUBLE,                   -- 市值
    pnl            DOUBLE,                   -- 盈亏
    pnl_pct        DOUBLE,                   -- 盈亏比例
    day_pct        DOUBLE,                   -- 当日涨跌幅
    UNIQUE(date, code)
);

CREATE SEQUENCE IF NOT EXISTS trade_history_id_seq START 1;
CREATE TABLE IF NOT EXISTS trade_history (
    id             BIGINT PRIMARY KEY DEFAULT nextval('trade_history_id_seq'),      -- 自增 ID
    date           VARCHAR,                  -- 交易日期
    code           VARCHAR,                  -- 证券代码
    name           VARCHAR,                  -- 证券名称
    action         VARCHAR,                  -- buy / sell
    shares         INTEGER,                  -- 成交数量
    price          DOUBLE,                   -- 成交价格
    amount         DOUBLE,                   -- 成交金额
    fee            DOUBLE,                   -- 手续费
    strategy       VARCHAR,                  -- 策略名称
    run_id         VARCHAR                   -- 回测 run_id
);

CREATE INDEX IF NOT EXISTS idx_position_date ON position_history(date);
CREATE INDEX IF NOT EXISTS idx_trade_date ON trade_history(date);
CREATE INDEX IF NOT EXISTS idx_trade_code ON trade_history(code);
"""

_DUMPS = json.dumps


class PortfolioStore:
    """DuckDB 投资组合存储。

    线程安全：单一连接 + 写锁。
    """

    def __init__(self, path: str = "deploy/data/portfolio.duckdb"):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._conn = duckdb.connect(str(self._path))
        self._conn.execute(_DDL)

    def close(self) -> None:
        self._conn.close()

    # 投资组合快照
    def upsert_snapshot(self, date: str, total: float, cash: float, mv: float,
                         pnl: float, pnl_pct: float,
                         holdings: list[dict[str, Any]]) -> None:
        """写入/更新每日投资组合快照。"""
        with self._write_lock:
            self._conn.execute("""
                INSERT OR REPLACE INTO portfolio_snapshots
                (date, total_value, cash, market_value, pnl, pnl_pct, holdings_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, [date, total, cash, mv, pnl, pnl_pct,
                  _DUMPS(holdings, ensure_ascii=False),
                  time.strftime("%Y-%m-%d %H:%M:%S")])

    def get_snapshot(self, date: str) -> dict[str, Any] | None:
        """获取指定日期的快照。"""
        row = self._conn.execute(
            "SELECT * FROM portfolio_snapshots WHERE date = ?", [date]).fetchone()
        if row is None:
            return None
        cols = [d[0] for d in self._conn.description]
        r = dict(zip(cols, row, strict=False))
        r["holdings"] = json.loads(r["holdings_json"] or "[]")
        return r

    def get_snapshots(self, start: str | None = None, end: str | None = None,
                       limit: int = 400) -> list[dict[str, Any]]:
        """获取快照序列（用于历史曲线）。"""
        sql = "SELECT date, total_value, cash, market_value, pnl, pnl_pct FROM portfolio_snapshots WHERE 1=1"
        args: list[Any] = []
        if start:
            sql += " AND date >= ?"
            args.append(start)
        if end:
            sql += " AND date <= ?"
            args.append(end)
        sql += " ORDER BY date DESC LIMIT ?"
        args.append(limit)
        rows = self._conn.execute(sql, args).fetchall()
        cols = [d[0] for d in self._conn.description]
        return [dict(zip(cols, row, strict=False)) for row in rows]

    def get_latest_snapshot(self) -> dict[str, Any] | None:
        """获取最新快照。"""
        row = self._conn.execute(
            "SELECT * FROM portfolio_snapshots ORDER BY date DESC LIMIT 1").fetchone()
        if row is None:
            return None
        cols = [d[0] for d in self._conn.description]
        r = dict(zip(cols, row, strict=False))
        r["holdings"] = json.loads(r["holdings_json"] or "[]")
        return r

    # 持仓历史
    def upsert_positions(self, date: str,
                         holdings: list[dict[str, Any]]) -> None:
        """批量写入/更新持仓历史。"""
        with self._write_lock:
            for h in holdings:
                self._conn.execute("""
                    INSERT INTO position_history
                    (date, code, name, shares, cost, price, value, pnl, pnl_pct, day_pct)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT (date, code) DO UPDATE SET
                        name = excluded.name,
                        shares = excluded.shares,
                        cost = excluded.cost,
                        price = excluded.price,
                        value = excluded.value,
                        pnl = excluded.pnl,
                        pnl_pct = excluded.pnl_pct,
                        day_pct = excluded.day_pct
                """, [date, h.get("code"), h.get("name"), h.get("shares"),
                      h.get("cost"), h.get("price"), h.get("value"),
                      h.get("pnl"), h.get("pnl_pct"), h.get("day_pct", 0)])

    def get_positions(self, date: str) -> list[dict[str, Any]]:
        """获取指定日期的持仓。"""
        rows = self._conn.execute(
            "SELECT * FROM position_history WHERE date = ? ORDER BY value DESC", [date]).fetchall()
        if not rows:
            return []
        cols = [d[0] for d in self._conn.description]
        return [dict(zip(cols, row, strict=False)) for row in rows]

    def get_position_history(self, code: str, start: str | None = None,
                              end: str | None = None,
                              limit: int = 400) -> list[dict[str, Any]]:
        """获取单只股票的持仓历史。"""
        sql = "SELECT * FROM position_history WHERE code = ?"
        args: list[Any] = [code]
        if start:
            sql += " AND date >= ?"
            args.append(start)
        if end:
            sql += " AND date <= ?"
            args.append(end)
        sql += " ORDER BY date DESC LIMIT ?"
        args.append(limit)
        rows = self._conn.execute(sql, args).fetchall()
        if not rows:
            return []
        cols = [d[0] for d in self._conn.description]
        return [dict(zip(cols, row, strict=False)) for row in rows]

    # 交易历史
    def insert_trade(self, trade: dict[str, Any]) -> int:
        """写入单笔交易记录。"""
        with self._write_lock:
            row = self._conn.execute("""
                INSERT INTO trade_history
                (date, code, name, action, shares, price, amount, fee, strategy, run_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING id
            """, [trade.get("date"), trade.get("code"), trade.get("name"),
                  trade.get("action"), trade.get("shares"), trade.get("price"),
                  trade.get("amount"), trade.get("fee", 0),
                  trade.get("strategy"), trade.get("run_id")]).fetchone()
            # DuckDB has no last_insert_rowid(); read the id back via RETURNING.
            return int(row[0])

    def get_trades(self, start: str | None = None, end: str | None = None,
                    code: str | None = None,
                    limit: int = 200) -> list[dict[str, Any]]:
        """查询交易历史。"""
        sql = "SELECT * FROM trade_history WHERE 1=1"
        args: list[Any] = []
        if start:
            sql += " AND date >= ?"
            args.append(start)
        if end:
            sql += " AND date <= ?"
            args.append(end)
        if code:
            sql += " AND code = ?"
            args.append(code)
        sql += " ORDER BY date DESC, id DESC LIMIT ?"
        args.append(limit)
        rows = self._conn.execute(sql, args).fetchall()
        if not rows:
            return []
        cols = [d[0] for d in self._conn.description]
        return [dict(zip(cols, row, strict=False)) for row in rows]

    def get_trades_by_run(self, run_id: str) -> list[dict[str, Any]]:
        """获取某次回测的所有交易。"""
        rows = self._conn.execute(
            "SELECT * FROM trade_history WHERE run_id = ? ORDER BY date, id", [run_id]).fetchall()
        if not rows:
            return []
        cols = [d[0] for d in self._conn.description]
        return [dict(zip(cols, row, strict=False)) for row in rows]

    # 统计/聚合
    def get_summary_stats(self, days: int = 30) -> dict[str, Any]:
        """获取统计摘要（最近 N 天）。"""
        start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        row = self._conn.execute(
            "SELECT total_value FROM portfolio_snapshots WHERE date >= ? ORDER BY date ASC LIMIT 1",
            [start_date]).fetchone()
        first_value = row[0] if row else None

        latest = self.get_latest_snapshot()
        if latest and first_value and first_value > 0:
            period_return = (latest["total_value"] - first_value) / first_value * 100
        else:
            period_return = 0

        return {
            "days": days,
            "start_value": first_value,
            "current_value": latest["total_value"] if latest else 0,
            "period_return_pct": round(period_return, 2),
            "total_pnl": latest["pnl"] if latest else 0,
            "total_pnl_pct": latest["pnl_pct"] if latest else 0,
        }
