-- CORE 事实层 DDL（方案 3.2 / C3-4）
-- 与 quant.valuation.core_db.DDL 保持同步；供人工建库参考。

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
  statement_type TEXT NOT NULL,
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
