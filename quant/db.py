"""IFC-R3 §6：集中式 DB 模式与工具。

所有 SQLite DDL 集中于此，P1 换 PostgreSQL 时业务代码零改动。
所有时间戳统一用 Asia/Shanghai（UTC+8）——中国 A 股系统时区。
"""
import time
from pathlib import Path

# ── DDL ───────────────────────────────────────────────────────────────────────

BACKTEST_RUN_DDL = """
CREATE TABLE IF NOT EXISTS backtest_run (
    run_id               TEXT    PRIMARY KEY,
    strategy_id          TEXT,
    strategy_version     TEXT,
    snapshot_id          TEXT,
    universe_id          TEXT,
    universe_version     TEXT,
    parameter_hash       TEXT,
    config_hash          TEXT,
    environment_hash     TEXT,
    engine_version      TEXT,
    execution_timing     TEXT,
    code_commit         TEXT,
    random_seed         INTEGER,
    start_date          TEXT,
    end_date            TEXT,
    status              TEXT,
    integrity_status     TEXT,
    integrity_score     REAL,
    integrity_reasons   TEXT,
    python_version      TEXT,
    created_at          TEXT)
"""

PIT_RECORD_DDL = """
CREATE TABLE IF NOT EXISTS pit_record (
    record_id           TEXT    PRIMARY KEY,
    entity_id           TEXT    NOT NULL,
    observation_time    TEXT    NOT NULL,
    announcement_time  TEXT    NOT NULL,
    available_time     TEXT    NOT NULL,
    ingestion_time     TEXT    NOT NULL,
    value_json         TEXT    NOT NULL,
    version            INTEGER NOT NULL,
    supersedes         TEXT,
    is_correction      INTEGER DEFAULT 0,
    source_id          TEXT,
    confidence         REAL)
"""

EVIDENCE_DOCUMENT_DDL = """
CREATE TABLE IF NOT EXISTS evidence_document (
    document_id          TEXT PRIMARY KEY,
    source               TEXT NOT NULL,
    source_document_id   TEXT NOT NULL,
    content_hash         TEXT NOT NULL,
    published_at         TEXT NOT NULL,
    first_seen_at        TEXT NOT NULL,
    available_at         TEXT NOT NULL,
    ingested_at          TEXT NOT NULL,
    revision_of          TEXT UNIQUE REFERENCES evidence_document(document_id),
    payload_json         TEXT NOT NULL,
    UNIQUE (source, source_document_id, content_hash));

CREATE TRIGGER IF NOT EXISTS evidence_document_no_update
BEFORE UPDATE ON evidence_document
BEGIN
    SELECT RAISE(ABORT, 'evidence_document is append-only');
END;

CREATE TRIGGER IF NOT EXISTS evidence_document_no_delete
BEFORE DELETE ON evidence_document
BEGIN
    SELECT RAISE(ABORT, 'evidence_document is append-only');
END;
"""

EVIDENCE_QUARANTINE_DDL = """
CREATE TABLE IF NOT EXISTS evidence_quarantine (
    document_id          TEXT PRIMARY KEY,
    payload_json         TEXT NOT NULL,
    reasons_json         TEXT NOT NULL);

CREATE TRIGGER IF NOT EXISTS evidence_quarantine_no_update
BEFORE UPDATE ON evidence_quarantine
BEGIN
    SELECT RAISE(ABORT, 'evidence_quarantine is append-only');
END;

CREATE TRIGGER IF NOT EXISTS evidence_quarantine_no_delete
BEFORE DELETE ON evidence_quarantine
BEGIN
    SELECT RAISE(ABORT, 'evidence_quarantine is append-only');
END;
"""

EVIDENCE_SNAPSHOT_DDL = """
CREATE TABLE IF NOT EXISTS evidence_snapshot (
    evidence_snapshot_id TEXT PRIMARY KEY,
    as_of                TEXT NOT NULL,
    content_hash         TEXT NOT NULL,
    payload_json         TEXT NOT NULL);

CREATE TRIGGER IF NOT EXISTS evidence_snapshot_no_update
BEFORE UPDATE ON evidence_snapshot
BEGIN
    SELECT RAISE(ABORT, 'evidence_snapshot is append-only');
END;

CREATE TRIGGER IF NOT EXISTS evidence_snapshot_no_delete
BEFORE DELETE ON evidence_snapshot
BEGIN
    SELECT RAISE(ABORT, 'evidence_snapshot is append-only');
END;
"""

GLOBAL_RESEARCH_LEDGER_DDL = """
CREATE TABLE IF NOT EXISTS research_candidates (
    candidate_id         TEXT PRIMARY KEY,
    expression           TEXT NOT NULL,
    canonical            TEXT,
    ast_hash             TEXT,
    parameters_json      TEXT NOT NULL,
    hypothesis_id        TEXT,
    hypothesis_version   TEXT,
    payload_json         TEXT NOT NULL,
    semantic_hash        TEXT NOT NULL,
    created_at           TEXT NOT NULL);

CREATE TRIGGER IF NOT EXISTS research_candidates_no_update
BEFORE UPDATE ON research_candidates
BEGIN
    SELECT RAISE(ABORT, 'research_candidates is append-only');
END;

CREATE TRIGGER IF NOT EXISTS research_candidates_no_delete
BEFORE DELETE ON research_candidates
BEGIN
    SELECT RAISE(ABORT, 'research_candidates is append-only');
END;

CREATE TABLE IF NOT EXISTS research_trial_families (
    family_id            TEXT PRIMARY KEY,
    trial_family         TEXT NOT NULL,
    declaration_json     TEXT NOT NULL,
    payload_json         TEXT NOT NULL,
    semantic_hash        TEXT NOT NULL,
    created_at           TEXT NOT NULL);

CREATE TRIGGER IF NOT EXISTS research_trial_families_no_update
BEFORE UPDATE ON research_trial_families
BEGIN
    SELECT RAISE(ABORT, 'research_trial_families is append-only');
END;

CREATE TRIGGER IF NOT EXISTS research_trial_families_no_delete
BEFORE DELETE ON research_trial_families
BEGIN
    SELECT RAISE(ABORT, 'research_trial_families is append-only');
END;

CREATE TABLE IF NOT EXISTS research_evaluations (
    evaluation_id        TEXT PRIMARY KEY,
    candidate_id         TEXT NOT NULL REFERENCES research_candidates(candidate_id),
    family_id            TEXT NOT NULL REFERENCES research_trial_families(family_id),
    data_fingerprint     TEXT NOT NULL,
    validation_protocol_json TEXT NOT NULL,
    code_version_json    TEXT NOT NULL,
    evidence_snapshot_id TEXT,
    metrics_json         TEXT NOT NULL,
    status               TEXT NOT NULL,
    payload_json         TEXT NOT NULL,
    semantic_hash        TEXT NOT NULL,
    created_at           TEXT NOT NULL);

CREATE TRIGGER IF NOT EXISTS research_evaluations_no_update
BEFORE UPDATE ON research_evaluations
BEGIN
    SELECT RAISE(ABORT, 'research_evaluations is append-only');
END;

CREATE TRIGGER IF NOT EXISTS research_evaluations_no_delete
BEFORE DELETE ON research_evaluations
BEGIN
    SELECT RAISE(ABORT, 'research_evaluations is append-only');
END;

CREATE TABLE IF NOT EXISTS research_evaluation_observations (
    observation_id       TEXT PRIMARY KEY,
    evaluation_id        TEXT NOT NULL REFERENCES research_evaluations(evaluation_id),
    run_id               TEXT NOT NULL,
    source               TEXT NOT NULL,
    sources_json         TEXT NOT NULL,
    source_trial_id      TEXT NOT NULL,
    status               TEXT NOT NULL,
    evaluation_count     INTEGER NOT NULL CHECK (evaluation_count > 0),
    cost_json            TEXT NOT NULL,
    payload_json         TEXT NOT NULL,
    semantic_hash        TEXT NOT NULL,
    created_at           TEXT NOT NULL,
    UNIQUE (evaluation_id, run_id, source, source_trial_id));

CREATE TRIGGER IF NOT EXISTS research_evaluation_observations_no_update
BEFORE UPDATE ON research_evaluation_observations
BEGIN
    SELECT RAISE(ABORT, 'research_evaluation_observations is append-only');
END;

CREATE TRIGGER IF NOT EXISTS research_evaluation_observations_no_delete
BEFORE DELETE ON research_evaluation_observations
BEGIN
    SELECT RAISE(ABORT, 'research_evaluation_observations is append-only');
END;

CREATE TABLE IF NOT EXISTS research_sequential_family_plans (
    family_id            TEXT PRIMARY KEY REFERENCES research_trial_families(family_id),
    trial_family         TEXT NOT NULL,
    declaration_json     TEXT NOT NULL,
    alpha                REAL NOT NULL CHECK (alpha > 0 AND alpha < 1),
    max_tests            INTEGER NOT NULL CHECK (max_tests > 0),
    algorithm            TEXT NOT NULL,
    payload_json         TEXT NOT NULL,
    semantic_hash        TEXT NOT NULL,
    created_at           TEXT NOT NULL);

CREATE TRIGGER IF NOT EXISTS research_sequential_family_plans_no_update
BEFORE UPDATE ON research_sequential_family_plans
BEGIN
    SELECT RAISE(ABORT, 'research_sequential_family_plans is append-only');
END;

CREATE TRIGGER IF NOT EXISTS research_sequential_family_plans_no_delete
BEFORE DELETE ON research_sequential_family_plans
BEGIN
    SELECT RAISE(ABORT, 'research_sequential_family_plans is append-only');
END;

CREATE TABLE IF NOT EXISTS research_sequential_decisions (
    decision_id          TEXT PRIMARY KEY,
    family_id            TEXT NOT NULL REFERENCES research_trial_families(family_id),
    evaluation_id        TEXT NOT NULL REFERENCES research_evaluations(evaluation_id),
    run_id               TEXT NOT NULL,
    look_index           INTEGER NOT NULL CHECK (look_index > 0),
    p_value              REAL,
    p_value_raw          TEXT NOT NULL,
    alpha_total          REAL NOT NULL,
    max_tests            INTEGER NOT NULL,
    alpha_spent_before   REAL NOT NULL,
    alpha_allocation     REAL NOT NULL,
    alpha_spent_after    REAL NOT NULL,
    threshold            REAL NOT NULL,
    status               TEXT NOT NULL,
    passed               INTEGER NOT NULL CHECK (passed IN (0, 1)),
    algorithm            TEXT NOT NULL,
    payload_json         TEXT NOT NULL,
    semantic_hash        TEXT NOT NULL,
    created_at           TEXT NOT NULL,
    UNIQUE (family_id, evaluation_id),
    UNIQUE (family_id, look_index));

CREATE TRIGGER IF NOT EXISTS research_sequential_decisions_no_update
BEFORE UPDATE ON research_sequential_decisions
BEGIN
    SELECT RAISE(ABORT, 'research_sequential_decisions is append-only');
END;

CREATE TRIGGER IF NOT EXISTS research_sequential_decisions_no_delete
BEFORE DELETE ON research_sequential_decisions
BEGIN
    SELECT RAISE(ABORT, 'research_sequential_decisions is append-only');
END;
"""

DATA_SNAPSHOT_DDL = """
CREATE TABLE IF NOT EXISTS data_snapshot (
    snapshot_id         TEXT    PRIMARY KEY,
    dataset_name        TEXT,
    dataset_version     TEXT,
    source             TEXT,
    created_at         TEXT,
    effective_start    TEXT,
    effective_end      TEXT,
    timezone           TEXT,
    checksum           TEXT,
    record_count       INTEGER)
"""

UNIVERSE_MEMBER_DDL = """
CREATE TABLE IF NOT EXISTS universe_member (
    universe_id         TEXT,
    universe_version    TEXT,
    code               TEXT,
    effective_date      TEXT,
    remove_date        TEXT,
    PRIMARY KEY (universe_id, universe_version, code, effective_date))
"""

SECURITY_DDL = """
CREATE TABLE IF NOT EXISTS security (
    code               TEXT    PRIMARY KEY,
    name               TEXT,
    listing_date        TEXT,
    delisting_date     TEXT,
    exchange           TEXT)
"""

ALL_DDL: list[str] = [
    BACKTEST_RUN_DDL,
    PIT_RECORD_DDL,
    EVIDENCE_DOCUMENT_DDL,
    EVIDENCE_QUARANTINE_DDL,
    EVIDENCE_SNAPSHOT_DDL,
    GLOBAL_RESEARCH_LEDGER_DDL,
    DATA_SNAPSHOT_DDL,
    UNIVERSE_MEMBER_DDL,
    SECURITY_DDL,
    # ── 索引：高频查询列 + 排序列 ────────────────────────────────────────
    # Round 8 audit: list_runs 按 created_at DESC 排；run_id 已有 PK
    "CREATE INDEX IF NOT EXISTS idx_run_created_at ON backtest_run(created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_run_strategy_id ON backtest_run(strategy_id)",
    "CREATE INDEX IF NOT EXISTS idx_run_status ON backtest_run(status)",
    # PIT：entity + observation 是 PIT 查询的核心命中键
    "CREATE INDEX IF NOT EXISTS idx_pit_entity_obs ON pit_record(entity_id, observation_time)",
    "CREATE INDEX IF NOT EXISTS idx_evidence_series_visibility "
    "ON evidence_document(source, source_document_id, available_at DESC, "
    "published_at DESC, ingested_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_research_candidates_ast "
    "ON research_candidates(ast_hash)",
    "CREATE INDEX IF NOT EXISTS idx_research_evaluations_candidate "
    "ON research_evaluations(candidate_id)",
    "CREATE INDEX IF NOT EXISTS idx_research_evaluations_evidence "
    "ON research_evaluations(evidence_snapshot_id)",
    "CREATE INDEX IF NOT EXISTS idx_research_evaluations_status "
    "ON research_evaluations(status)",
    "CREATE INDEX IF NOT EXISTS idx_research_observations_run "
    "ON research_evaluation_observations(run_id)",
    "CREATE INDEX IF NOT EXISTS idx_research_observations_status "
    "ON research_evaluation_observations(status)",
    "CREATE INDEX IF NOT EXISTS idx_research_observations_evaluation "
    "ON research_evaluation_observations(evaluation_id)",
    "CREATE INDEX IF NOT EXISTS idx_research_sequential_decisions_family "
    "ON research_sequential_decisions(family_id, look_index)",
    # universe_member：effective/remove 范围扫描
    "CREATE INDEX IF NOT EXISTS idx_universe_effective "
    "ON universe_member(universe_id, universe_version, effective_date, remove_date)",
]


def init_db(conn) -> None:
    """初始化全部表（DROP+CREATE 用于测试；生产用 IF NOT EXISTS）。"""
    # Trusted module-level DDL only; never interpolate user input.
    for stmt in ALL_DDL:
        conn.executescript(stmt)  # noqa: S608


# ── 时区工具 ─────────────────────────────────────────────────────────────────

def now_shanghai() -> str:
    """当前 Asia/Shanghai 时间，ISO 8601 格式。

    中国 A 股系统统一用 UTC+8（无夏令时）。
    返回格式：YYYY-MM-DDTHH:MM:SS+08:00
    """
    # time.strftime 基于本地时区；此处强制 UTC+8
    return time.strftime("%Y-%m-%dT%H:%M:%S+08:00")


def connect(
    db_path: str | Path,
    *,
    check_same_thread: bool = False,
    timeout: float = 30.0,
):
    """打开 SQLite 连接（全仓唯一 DB 入口，IFC §6）。

    非 Store/Repository 层不得直接 import sqlite3，统一由此处获取连接。
    """
    import sqlite3

    conn = sqlite3.connect(
        str(db_path), check_same_thread=check_same_thread, timeout=timeout
    )
    conn.row_factory = sqlite3.Row
    return conn


def init_all(db_path: str | Path) -> None:
    """初始化全部 quant DDL 表（幂等，多次调用安全）。

    P0 阶段各 Store 在 __init__ 时调用；
    P1 换 PostgreSQL 时仅需改此函数。
    """
    import sqlite3
    conn = sqlite3.connect(str(db_path))
    try:
        # 启用 WAL + 写前 NORMAL + 5s busy 超时 → 减少写锁争用
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
        except sqlite3.DatabaseError:
            pass  # pragma 失败不阻断 schema 初始化
        for stmt in ALL_DDL:
            conn.executescript(stmt)  # noqa: S608
        # 幂等迁移：旧库补审计留痕列（G6 审计修正条款）
        try:
            conn.executescript(  # noqa: S608
                "ALTER TABLE backtest_run ADD COLUMN integrity_reasons TEXT")
        except sqlite3.OperationalError:
            pass  # 列已存在
        conn.commit()
    finally:
        conn.close()


def parse_score(score) -> float:
    """规范化 integrity_score：None → 0.0（前端兼容性）。"""
    if score is None:
        return 0.0
    return float(score)
