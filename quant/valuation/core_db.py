"""CORE 事实层 SQLite（方案 3.2 / C3-4）。

首期落地：company_master + financial_statement + operating_metrics。
原始行只追加；标准化读取不覆盖 raw。
"""
from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DB = _ROOT / "home" / "data" / "valuation_core.sqlite"

DDL = """
CREATE TABLE IF NOT EXISTS company_master (
  company_id TEXT PRIMARY KEY,
  security_code TEXT NOT NULL,
  exchange TEXT,
  company_name TEXT,
  industry_l1 TEXT,
  industry_l2 TEXT,
  business_type TEXT,
  listing_date TEXT,
  currency TEXT DEFAULT 'CNY',
  accounting_standard TEXT DEFAULT 'CAS',
  status TEXT DEFAULT 'listed',
  UNIQUE(security_code, exchange)
);

CREATE TABLE IF NOT EXISTS financial_statement (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  company_id TEXT NOT NULL,
  report_period TEXT NOT NULL,
  publish_date TEXT,
  statement_type TEXT NOT NULL,  -- income|balance|cashflow
  metric_code TEXT NOT NULL,
  metric_name TEXT,
  value REAL,
  unit TEXT DEFAULT 'CNY',
  currency TEXT DEFAULT 'CNY',
  source_id TEXT,
  source_page TEXT,
  data_version TEXT,
  restatement_flag INTEGER DEFAULT 0,
  created_at TEXT DEFAULT (datetime('now')),
  UNIQUE(company_id, report_period, statement_type, metric_code, data_version)
);

CREATE TABLE IF NOT EXISTS operating_metrics (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  company_id TEXT NOT NULL,
  period TEXT NOT NULL,
  publish_date TEXT,
  metric_code TEXT NOT NULL,
  metric_name TEXT,
  metric_value REAL,
  unit TEXT,
  source_id TEXT,
  confidence_level TEXT,
  manually_verified INTEGER DEFAULT 0,
  UNIQUE(company_id, period, metric_code, source_id)
);

CREATE INDEX IF NOT EXISTS idx_fs_company_period
  ON financial_statement(company_id, report_period);
CREATE INDEX IF NOT EXISTS idx_ops_company_period
  ON operating_metrics(company_id, period);
"""


def default_db_path() -> Path:
    raw = os.environ.get("VIBE_VALUATION_CORE_DB", "").strip()
    return Path(raw) if raw else _DEFAULT_DB


def connect(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else default_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(DDL)
    conn.commit()


def upsert_company(conn: sqlite3.Connection, row: dict[str, Any]) -> str:
    cid = str(row["company_id"])
    conn.execute(
        """
        INSERT INTO company_master (
          company_id, security_code, exchange, company_name,
          industry_l1, industry_l2, business_type, listing_date,
          currency, accounting_standard, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(company_id) DO UPDATE SET
          company_name=excluded.company_name,
          industry_l1=excluded.industry_l1,
          industry_l2=excluded.industry_l2,
          business_type=excluded.business_type,
          status=excluded.status
        """,
        (
            cid,
            row.get("security_code") or "",
            row.get("exchange"),
            row.get("company_name"),
            row.get("industry_l1"),
            row.get("industry_l2"),
            row.get("business_type"),
            row.get("listing_date"),
            row.get("currency") or "CNY",
            row.get("accounting_standard") or "CAS",
            row.get("status") or "listed",
        ),
    )
    conn.commit()
    return cid


def insert_financial_rows(
    conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]
) -> int:
    n = 0
    for row in rows:
        conn.execute(
            """
            INSERT OR IGNORE INTO financial_statement (
              company_id, report_period, publish_date, statement_type,
              metric_code, metric_name, value, unit, currency,
              source_id, source_page, data_version, restatement_flag
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["company_id"],
                row["report_period"],
                row.get("publish_date"),
                row["statement_type"],
                row["metric_code"],
                row.get("metric_name"),
                row.get("value"),
                row.get("unit") or "CNY",
                row.get("currency") or "CNY",
                row.get("source_id"),
                row.get("source_page"),
                row.get("data_version") or "v1",
                1 if row.get("restatement_flag") else 0,
            ),
        )
        n += 1
    conn.commit()
    return n


def list_periods(conn: sqlite3.Connection, company_id: str) -> list[str]:
    cur = conn.execute(
        """
        SELECT DISTINCT report_period FROM financial_statement
        WHERE company_id=? ORDER BY report_period
        """,
        (company_id,),
    )
    return [r[0] for r in cur.fetchall()]


def fetch_statement_pivot(
    conn: sqlite3.Connection,
    company_id: str,
    report_period: str,
    statement_type: str,
) -> dict[str, float | None]:
    cur = conn.execute(
        """
        SELECT metric_code, value FROM financial_statement
        WHERE company_id=? AND report_period=? AND statement_type=?
        """,
        (company_id, report_period, statement_type),
    )
    return {r["metric_code"]: r["value"] for r in cur.fetchall()}


def find_company_id(conn: sqlite3.Connection, security_code: str) -> str | None:
    code = "".join(ch for ch in str(security_code or "") if ch.isdigit())[-6:]
    if len(code) != 6:
        return None
    cur = conn.execute(
        "SELECT company_id FROM company_master WHERE security_code=? LIMIT 1",
        (code,),
    )
    row = cur.fetchone()
    return str(row[0]) if row else None


def _annual_history(
    conn: sqlite3.Connection,
    company_id: str,
    periods: list[str],
    latest: str,
    publish_date: str | None,
) -> list[dict[str, Any]]:
    history = []
    for period in periods:
        income = fetch_statement_pivot(conn, company_id, period, "income")
        if not income:
            continue
        history.append(
            {
                "report_date": period,
                "publish_date": publish_date if period == latest else None,
                "np_parent": income.get("np_parent"),
                "np_adj": income.get("np_adj"),
                "revenue": income.get("revenue"),
                "source": "core_db",
            }
        )
    return history


def _nwc(balance: dict[str, Any]) -> float | None:
    if not balance:
        return None
    if balance.get("nwc") is not None:
        try:
            return float(balance["nwc"])
        except (TypeError, ValueError):
            return None
    parts = [balance.get("ar"), balance.get("inventory"), balance.get("ap")]
    if all(part is None for part in parts):
        return None
    return float(parts[0] or 0) + float(parts[1] or 0) - float(parts[2] or 0)


def _delta_nwc(
    balance: dict[str, Any], balance_prior: dict[str, Any]
) -> float | None:
    latest = _nwc(balance)
    prior = _nwc(balance_prior)
    return latest - prior if latest is not None and prior is not None else None


def load_core_snapshot(
    conn: sqlite3.Connection,
    security_code: str,
    *,
    cutoff: str | None = None,
) -> dict[str, Any] | None:
    """只读快照：若 CORE 有该公司，返回最近一期三表指标 + 年报历史。

    不覆盖调用方已有字段；由 loader 按「仅填空」策略合并。
    """
    cid = find_company_id(conn, security_code)
    if not cid:
        return None
    periods = list_periods(conn, cid)
    if cutoff:
        periods = [p for p in periods if p <= cutoff[:10]]
    if not periods:
        return None
    latest = periods[-1]
    prior = periods[-2] if len(periods) >= 2 else None
    income = fetch_statement_pivot(conn, cid, latest, "income")
    balance = fetch_statement_pivot(conn, cid, latest, "balance")
    cashflow = fetch_statement_pivot(conn, cid, latest, "cashflow")
    balance_prior = (
        fetch_statement_pivot(conn, cid, prior, "balance") if prior else {}
    )

    # publish_date：取任意一行
    cur = conn.execute(
        """
        SELECT publish_date FROM financial_statement
        WHERE company_id=? AND report_period=? AND publish_date IS NOT NULL
        LIMIT 1
        """,
        (cid, latest),
    )
    pub_row = cur.fetchone()
    publish_date = pub_row[0] if pub_row else None

    annual_history = _annual_history(conn, cid, periods, latest, publish_date)

    master = conn.execute(
        "SELECT * FROM company_master WHERE company_id=?", (cid,)
    ).fetchone()
    name = master["company_name"] if master else None

    delta_nwc = _delta_nwc(balance, balance_prior)

    return {
        "company_id": cid,
        "report_date": latest,
        "publish_date": publish_date,
        "name": name,
        "np_parent": income.get("np_parent"),
        "np_adj": income.get("np_adj"),
        "revenue": income.get("revenue"),
        "total_assets": balance.get("total_assets"),
        "cfo": cashflow.get("cfo"),
        "capex": cashflow.get("capex"),
        "da": cashflow.get("da"),
        "cash": balance.get("cash"),
        "total_debt": balance.get("total_debt"),
        "delta_nwc": delta_nwc,
        "balance_latest": dict(balance),
        "balance_prior": dict(balance_prior) if balance_prior else {},
        "annual_history": annual_history,
        "core_periods": periods,
        "source": "core_db",
        "pit_status": "PIT_OK" if publish_date else "PIT_INCOMPLETE",
    }


def try_load_core_snapshot(
    security_code: str,
    *,
    cutoff: str | None = None,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """库不存在或无该公司 → None；异常吞掉并返回 None（不阻断主链路）。"""
    path = Path(db_path) if db_path else default_db_path()
    if not path.is_file():
        return None
    try:
        conn = connect(path)
        try:
            init_schema(conn)
            return load_core_snapshot(conn, security_code, cutoff=cutoff)
        finally:
            conn.close()
    except Exception:
        return None


_DEMO_SERIES = {
    "2022-12-31": {
        "income": {"revenue": 3.0e10, "np_parent": 1.5e10, "np_adj": 1.4e10},
        "balance": {
            "total_assets": 8.0e10,
            "total_equity": 5.0e10,
            "total_liab": 3.0e10,
            "cash": 8.0e9,
            "total_debt": 1.2e10,
            "ar": 3.0e9,
            "inventory": 4.0e9,
            "ap": 2.0e9,
        },
        "cashflow": {"cfo": 1.2e10, "capex": -2.0e9, "da": 1.5e9},
    },
    "2023-12-31": {
        "income": {"revenue": 2.2e10, "np_parent": 6.0e9, "np_adj": 5.5e9},
        "balance": {
            "total_assets": 7.5e10,
            "total_equity": 4.8e10,
            "total_liab": 2.7e10,
            "cash": 7.0e9,
            "total_debt": 1.1e10,
            "ar": 2.8e9,
            "inventory": 3.5e9,
            "ap": 1.9e9,
        },
        "cashflow": {"cfo": 5.0e9, "capex": -1.8e9, "da": 1.4e9},
    },
    "2024-12-31": {
        "income": {"revenue": 1.8e10, "np_parent": 3.0e9, "np_adj": 2.8e9},
        "balance": {
            "total_assets": 7.2e10,
            "total_equity": 4.6e10,
            "total_liab": 2.6e10,
            "cash": 6.5e9,
            "total_debt": 1.0e10,
            "ar": 2.5e9,
            "inventory": 3.2e9,
            "ap": 1.8e9,
        },
        "cashflow": {"cfo": 3.5e9, "capex": -1.5e9, "da": 1.3e9},
    },
}

_DEMO_METRIC_NAMES = {
    "revenue": "营业收入",
    "np_parent": "归母净利润",
    "np_adj": "扣非归母净利润",
    "total_assets": "总资产",
    "total_equity": "股东权益合计",
    "total_liab": "负债合计",
    "cash": "货币资金",
    "total_debt": "有息负债",
    "ar": "应收账款",
    "inventory": "存货",
    "ap": "应付账款",
    "cfo": "经营活动现金流量净额",
    "capex": "购建固定资产等支付的现金",
    "da": "折旧摊销",
}


def seed_demo_chemical_3y(conn: sqlite3.Connection) -> dict[str, Any]:
    """样例：1 家化工票，3 年三表最小指标集（验收 C3-4）。"""
    init_schema(conn)
    cid = upsert_company(
        conn,
        {
            "company_id": "cn_000792",
            "security_code": "000792",
            "exchange": "SZ",
            "company_name": "盐湖股份(样例)",
            "industry_l1": "原材料",
            "industry_l2": "化学原料",
            "business_type": "周期制造",
            "listing_date": "1997-09-04",
            "currency": "CNY",
        },
    )
    years = ("2022-12-31", "2023-12-31", "2024-12-31")
    publish = {
        "2022-12-31": "2023-03-31",
        "2023-12-31": "2024-03-30",
        "2024-12-31": "2025-03-29",
    }
    rows: list[dict[str, Any]] = []
    for period in years:
        for stype, metrics in _DEMO_SERIES[period].items():
            for code, val in metrics.items():
                rows.append(
                    {
                        "company_id": cid,
                        "report_period": period,
                        "publish_date": publish[period],
                        "statement_type": stype,
                        "metric_code": code,
                        "metric_name": _DEMO_METRIC_NAMES.get(code, code),
                        "value": val,
                        "unit": "CNY",
                        "currency": "CNY",
                        "source_id": "demo_seed",
                        "data_version": "demo_v1",
                    }
                )
    insert_financial_rows(conn, rows)
    return {
        "company_id": cid,
        "periods": list(years),
        "statements": ("income", "balance", "cashflow"),
        "row_count": len(rows),
    }
