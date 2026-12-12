"""题材主数据 SQLite 连接与 schema（P0）。"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_DEFAULT_DB = _REPO / "deploy" / "data" / "theme_master.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS theme_master (
  theme_id TEXT PRIMARY KEY,
  theme_name TEXT NOT NULL UNIQUE,
  theme_level TEXT NOT NULL DEFAULT 'L3',
  parent_theme_id TEXT,
  theme_type TEXT DEFAULT 'market',
  theme_aliases TEXT DEFAULT '[]',
  description TEXT DEFAULT '',
  status TEXT NOT NULL DEFAULT 'active',
  source TEXT DEFAULT 'seed',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  version TEXT NOT NULL DEFAULT '1'
);

CREATE TABLE IF NOT EXISTS theme_alias_index (
  alias TEXT PRIMARY KEY,
  theme_id TEXT NOT NULL REFERENCES theme_master(theme_id)
);

CREATE TABLE IF NOT EXISTS theme_relation (
  relation_id TEXT PRIMARY KEY,
  source_theme_id TEXT NOT NULL,
  target_theme_id TEXT NOT NULL,
  relation_type TEXT NOT NULL,
  relation_confidence REAL DEFAULT 1.0,
  source TEXT DEFAULT '',
  evidence TEXT DEFAULT '',
  valid_from TEXT,
  valid_to TEXT,
  known_from TEXT,
  known_to TEXT,
  version TEXT DEFAULT '1'
);

CREATE TABLE IF NOT EXISTS theme_stock_relation (
  relation_id TEXT PRIMARY KEY,
  theme_id TEXT NOT NULL,
  stock_code TEXT NOT NULL,
  relation_type TEXT NOT NULL,
  business_relevance REAL,
  market_relevance REAL,
  relation_confidence REAL DEFAULT 0.5,
  evidence_type TEXT DEFAULT '',
  evidence_source TEXT DEFAULT '',
  evidence_text TEXT DEFAULT '',
  valid_from TEXT,
  valid_to TEXT,
  known_from TEXT,
  known_to TEXT,
  review_status TEXT NOT NULL DEFAULT 'DRAFT',
  version TEXT DEFAULT '1'
);

CREATE TABLE IF NOT EXISTS theme_run (
  run_id TEXT PRIMARY KEY,
  asof TEXT NOT NULL,
  started_at TEXT NOT NULL,
  finished_at TEXT,
  status TEXT NOT NULL DEFAULT 'RUNNING',
  data_snapshot_id TEXT,
  theme_master_version TEXT,
  score_version TEXT,
  state_rule_version TEXT,
  code_version TEXT,
  integrity_status TEXT,
  artifact_path TEXT,
  error_summary TEXT,
  quality_json TEXT,
  manifest_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_theme_name ON theme_master(theme_name);
CREATE INDEX IF NOT EXISTS idx_stock_theme ON theme_stock_relation(theme_id, stock_code);
CREATE INDEX IF NOT EXISTS idx_run_asof ON theme_run(asof);
"""


def db_path(path: str | Path | None = None) -> Path:
    if path:
        return Path(path)
    env = os.environ.get("VIBE_THEME_MASTER_DB", "").strip()
    return Path(env) if env else _DEFAULT_DB


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    fp = db_path(path)
    fp.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(fp))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn
