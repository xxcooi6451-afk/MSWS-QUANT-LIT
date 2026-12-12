"Factor Library Storage - SQLite based persistent storage"
import hashlib
import json
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from quant.db import connect

from .models import (
    FactorCategory,
    FactorFormula,
    FactorLifecycleState,
    FactorLineage,
    FactorMetrics,
    FactorParams,
    FactorRecord,
    FactorStatus,
)


class FactorStorage:
    def __init__(self, db_path: str = "./data/factor_library.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_db()

    def _get_conn(self) -> Any:
        if not hasattr(self._local, 'conn') or self._local.conn is None:
            self._local.conn = connect(self.db_path)
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA synchronous=NORMAL")
        return self._local.conn

    @contextmanager
    def transaction(self) -> Any:
        conn = self._get_conn()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def _init_db(self) -> None:
        with self.transaction() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS factors (
                    factor_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL DEFAULT '',
                    expression TEXT NOT NULL,
                    latex TEXT DEFAULT '',
                    code TEXT DEFAULT '',
                    dsl_ast TEXT DEFAULT '{}',
                    template_name TEXT DEFAULT '',
                    template_params TEXT DEFAULT '{}',
                    raw_params TEXT DEFAULT '{}',
                    source TEXT DEFAULT 'manual',
                    parent_ids TEXT DEFAULT '[]',
                    generation INTEGER DEFAULT 0,
                    search_id TEXT DEFAULT '',
                    mutation_type TEXT DEFAULT '',
                    crossover_parents TEXT DEFAULT '[]',
                    discovery_time TEXT NOT NULL,
                    category TEXT DEFAULT 'other',
                    status TEXT DEFAULT 'pending',
                    lifecycle_state TEXT DEFAULT 'research',
                    lifecycle_version INTEGER DEFAULT 0,
                    lifecycle_group TEXT DEFAULT '',
                    tags TEXT DEFAULT '[]',
                    ic_mean REAL DEFAULT 0.0,
                    ic_std REAL DEFAULT 0.0,
                    icir REAL DEFAULT 0.0,
                    t_stat REAL DEFAULT 0.0,
                    p_value REAL DEFAULT 1.0,
                    stability REAL DEFAULT 0.0,
                    sign_consistency REAL DEFAULT 0.0,
                    autocorr REAL DEFAULT 0.0,
                    decay_auc REAL DEFAULT 0.0,
                    half_life INTEGER DEFAULT 0,
                    turnover REAL DEFAULT 1.0,
                    turnover_capacity REAL DEFAULT 0.0,
                    tiered_returns TEXT DEFAULT '{}',
                    long_short_return REAL DEFAULT 0.0,
                    var_95 REAL DEFAULT 0.0,
                    cvar_95 REAL DEFAULT 0.0,
                    max_drawdown REAL DEFAULT 0.0,
                    beta_neutral_ic REAL DEFAULT 0.0,
                    beta REAL DEFAULT 0.0,
                    crowding_score REAL DEFAULT 0.0,
                    composite_score REAL DEFAULT 0.0,
                    grade TEXT DEFAULT 'F',
                    n_samples INTEGER DEFAULT 0,
                    n_assets INTEGER DEFAULT 0,
                    date_range_start TEXT,
                    date_range_end TEXT,
                    validation_history TEXT DEFAULT '[]',
                    last_validated TEXT,
                    validation_count INTEGER DEFAULT 0,
                    usage_count INTEGER DEFAULT 0,
                    last_used TEXT,
                    portfolio_weights TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    created_by TEXT DEFAULT 'system',
                    notes TEXT DEFAULT ''
                )
            """)
            lifecycle_columns = {
                "lifecycle_state": "TEXT DEFAULT 'research'",
                "lifecycle_version": "INTEGER DEFAULT 0",
                "lifecycle_group": "TEXT DEFAULT ''",
            }
            existing_columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(factors)").fetchall()
            }
            for name, declaration in lifecycle_columns.items():
                if name not in existing_columns:
                    conn.execute(
                        f"ALTER TABLE factors ADD COLUMN {name} {declaration}"
                    )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_factors_status ON factors(status)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_factors_lifecycle ON factors(lifecycle_state, lifecycle_group)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_factors_category ON factors(category)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_factors_icir ON factors(icir DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_factors_stability ON factors(stability DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_factors_composite ON factors(composite_score DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_factors_created ON factors(created_at DESC)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_factors_source ON factors(source)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS factor_metric_history (
                    factor_id TEXT NOT NULL,
                    metric_version INTEGER NOT NULL,
                    validated_at TEXT NOT NULL,
                    context TEXT NOT NULL DEFAULT '',
                    data_fingerprint TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    provenance_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (factor_id, metric_version),
                    FOREIGN KEY (factor_id) REFERENCES factors(factor_id)
                )
            """)
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS factor_metric_history_no_update
                BEFORE UPDATE ON factor_metric_history
                BEGIN
                    SELECT RAISE(ABORT, 'factor_metric_history is append-only');
                END
            """)
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS factor_metric_history_no_delete
                BEFORE DELETE ON factor_metric_history
                BEGIN
                    SELECT RAISE(ABORT, 'factor_metric_history is append-only');
                END
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS factor_lifecycle_history (
                    event_id TEXT PRIMARY KEY,
                    factor_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    from_state TEXT,
                    to_state TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    approval_id TEXT,
                    approved_by TEXT,
                    approval_scope TEXT,
                    approved_at TEXT,
                    occurred_at TEXT NOT NULL,
                    evidence_json TEXT NOT NULL DEFAULT '{}',
                    UNIQUE(factor_id, version),
                    FOREIGN KEY (factor_id) REFERENCES factors(factor_id)
                )
            """)
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS factor_lifecycle_history_no_update
                BEFORE UPDATE ON factor_lifecycle_history
                BEGIN
                    SELECT RAISE(ABORT, 'factor_lifecycle_history is append-only');
                END
            """)
            conn.execute("""
                CREATE TRIGGER IF NOT EXISTS factor_lifecycle_history_no_delete
                BEFORE DELETE ON factor_lifecycle_history
                BEGIN
                    SELECT RAISE(ABORT, 'factor_lifecycle_history is append-only');
                END
            """)

    def _record_to_row(self, record: FactorRecord) -> dict[str, Any]:
        dr = record.metrics.date_range
        return {
            'factor_id': record.factor_id, 'name': record.name, 'expression': record.formula.expression,
            'latex': record.formula.latex, 'code': record.formula.code, 'dsl_ast': json.dumps(record.formula.dsl_ast),
            'template_name': record.params.template_name, 'template_params': json.dumps(record.params.template_params),
            'raw_params': json.dumps(record.params.raw_params), 'source': record.lineage.source,
            'parent_ids': json.dumps(record.lineage.parent_ids), 'generation': record.lineage.generation,
            'search_id': record.lineage.search_id, 'mutation_type': record.lineage.mutation_type,
            'crossover_parents': json.dumps(record.lineage.crossover_parents), 'discovery_time': record.lineage.discovery_time.isoformat(),
            'category': record.category.value, 'status': record.status.value,
            'lifecycle_state': record.lifecycle_state.value,
            'lifecycle_version': record.lifecycle_version,
            'lifecycle_group': record.lifecycle_group,
            'tags': json.dumps(record.tags),
            'ic_mean': record.metrics.ic_mean, 'ic_std': record.metrics.ic_std, 'icir': record.metrics.icir,
            't_stat': record.metrics.t_stat, 'p_value': record.metrics.p_value, 'stability': record.metrics.stability,
            'sign_consistency': record.metrics.sign_consistency, 'autocorr': record.metrics.autocorr,
            'decay_auc': record.metrics.decay_auc, 'half_life': record.metrics.half_life, 'turnover': record.metrics.turnover,
            'turnover_capacity': record.metrics.turnover_capacity, 'tiered_returns': json.dumps(record.metrics.tiered_returns),
            'long_short_return': record.metrics.long_short_return, 'var_95': record.metrics.var_95,
            'cvar_95': record.metrics.cvar_95, 'max_drawdown': record.metrics.max_drawdown,
            'beta_neutral_ic': record.metrics.beta_neutral_ic, 'beta': record.metrics.beta,
            'crowding_score': record.metrics.crowding_score, 'composite_score': record.metrics.composite_score,
            'grade': record.metrics.grade, 'n_samples': record.metrics.n_samples, 'n_assets': record.metrics.n_assets,
            'date_range_start': dr[0].isoformat() if dr[0] else None, 'date_range_end': dr[1].isoformat() if dr[1] else None,
            'validation_history': json.dumps(record.validation_history), 'last_validated': record.last_validated.isoformat() if record.last_validated else None,
            'validation_count': record.validation_count, 'usage_count': record.usage_count,
            'last_used': record.last_used.isoformat() if record.last_used else None,
            'portfolio_weights': json.dumps(record.portfolio_weights), 'created_at': record.created_at.isoformat(),
            'updated_at': record.updated_at.isoformat(), 'created_by': record.created_by, 'notes': record.notes,
        }

    def _row_to_record(self, row: dict[str, Any]) -> FactorRecord:
        dr_start = row['date_range_start']
        dr_end = row['date_range_end']
        date_range = (datetime.fromisoformat(dr_start) if dr_start else None, datetime.fromisoformat(dr_end) if dr_end else None)
        return FactorRecord(
            factor_id=row['factor_id'], name=row['name'],
            formula=FactorFormula(expression=row['expression'], latex=row['latex'], code=row['code'], dsl_ast=json.loads(row['dsl_ast']) if row['dsl_ast'] else {}),
            params=FactorParams(template_name=row['template_name'], template_params=json.loads(row['template_params']) if row['template_params'] else {}, raw_params=json.loads(row['raw_params']) if row['raw_params'] else {}),
            lineage=FactorLineage(source=row['source'], parent_ids=json.loads(row['parent_ids']) if row['parent_ids'] else [], generation=row['generation'], search_id=row['search_id'], mutation_type=row['mutation_type'], crossover_parents=json.loads(row['crossover_parents']) if row['crossover_parents'] else [], discovery_time=datetime.fromisoformat(row['discovery_time'])),
            category=FactorCategory(row['category']), status=FactorStatus(row['status']),
            lifecycle_state=FactorLifecycleState(row['lifecycle_state']),
            lifecycle_version=row['lifecycle_version'],
            lifecycle_group=row['lifecycle_group'],
            tags=json.loads(row['tags']) if row['tags'] else [],
            metrics=FactorMetrics(ic_mean=row['ic_mean'], ic_std=row['ic_std'], icir=row['icir'], t_stat=row['t_stat'], p_value=row['p_value'], stability=row['stability'], sign_consistency=row['sign_consistency'], autocorr=row['autocorr'], decay_auc=row['decay_auc'], half_life=row['half_life'], turnover=row['turnover'], turnover_capacity=row['turnover_capacity'], tiered_returns=json.loads(row['tiered_returns']) if row['tiered_returns'] else {}, long_short_return=row['long_short_return'], var_95=row['var_95'], cvar_95=row['cvar_95'], max_drawdown=row['max_drawdown'], beta_neutral_ic=row['beta_neutral_ic'], beta=row['beta'], crowding_score=row['crowding_score'], composite_score=row['composite_score'], grade=row['grade'], n_samples=row['n_samples'], n_assets=row['n_assets'], date_range=date_range),
            validation_history=json.loads(row['validation_history']) if row['validation_history'] else [], last_validated=datetime.fromisoformat(row['last_validated']) if row['last_validated'] else None, validation_count=row['validation_count'], usage_count=row['usage_count'], last_used=datetime.fromisoformat(row['last_used']) if row['last_used'] else None, portfolio_weights=json.loads(row['portfolio_weights']) if row['portfolio_weights'] else {}, created_at=datetime.fromisoformat(row['created_at']), updated_at=datetime.fromisoformat(row['updated_at']), created_by=row['created_by'], notes=row['notes'],
        )

    @staticmethod
    def _ensure_lifecycle_registration(conn: Any, record: FactorRecord) -> None:
        registered = conn.execute(
            "SELECT 1 FROM factor_lifecycle_history WHERE factor_id = ? "
            "AND version = 0",
            (record.factor_id,),
        ).fetchone()
        if registered:
            return
        occurred_at = datetime.now().isoformat()
        event_id = hashlib.sha256(
            f"{record.factor_id}|0|{occurred_at}|registered".encode()
        ).hexdigest()
        conn.execute(
            "INSERT INTO factor_lifecycle_history ("
            "event_id, factor_id, version, from_state, to_state, reason_code, "
            "reason, actor, occurred_at, evidence_json"
            ") VALUES (?, ?, 0, NULL, ?, 'registered', ?, ?, ?, ?)",
            (
                event_id,
                record.factor_id,
                record.lifecycle_state.value,
                "Initial lifecycle registration",
                record.created_by or "system",
                occurred_at,
                json.dumps({"source": record.lineage.source}),
            ),
        )

    @staticmethod
    def _persist_row(conn: Any, record: FactorRecord, row: dict[str, Any], include_lifecycle: bool = False) -> None:
        existing = conn.execute(
            "SELECT factor_id FROM factors WHERE factor_id = ?",
            (record.factor_id,),
        ).fetchone()
        if existing:
            if not include_lifecycle:
                row = {
                    key: value for key, value in row.items()
                    if key not in {
                        "lifecycle_state", "lifecycle_version", "lifecycle_group",
                    }
                }
            columns = [k for k in row if k != 'factor_id']
            placeholders = ', '.join([f"{c} = ?" for c in columns])
            values = [row[c] for c in columns] + [record.factor_id]
            conn.execute(f"UPDATE factors SET {placeholders} WHERE factor_id = ?", values)
        else:
            col_names = ', '.join(row.keys())
            placeholders = ', '.join(['?'] * len(row))
            values = list(row.values())
            conn.execute(f"INSERT INTO factors ({col_names}) VALUES ({placeholders})", values)
        FactorStorage._ensure_lifecycle_registration(conn, record)

    def save(self, record: FactorRecord) -> bool:
        row = self._record_to_row(record)
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT lifecycle_state, lifecycle_version, lifecycle_group "
                "FROM factors WHERE factor_id = ?",
                (record.factor_id,),
            ).fetchone()
            if existing is None:
                if (
                    record.lifecycle_state != FactorLifecycleState.RESEARCH
                    or record.lifecycle_version != 0
                ):
                    raise ValueError(
                        "New factors must enter through the research lifecycle"
                    )
            elif (
                existing["lifecycle_state"] != record.lifecycle_state.value
                or existing["lifecycle_version"] != record.lifecycle_version
                or existing["lifecycle_group"] != record.lifecycle_group
            ):
                raise ValueError(
                    "Lifecycle fields are managed by FactorLifecycleManager"
                )
            self._persist_row(conn, record, row)
        return True

    def append_validation(
        self,
        record: FactorRecord,
        metrics: FactorMetrics,
        *,
        context: str,
        data_fingerprint: str,
        provenance: dict[str, Any] | None = None,
        forced_status: FactorStatus | None = None,
        auto_archive_failed: bool = False,
    ) -> FactorRecord:
        """Atomically append one metric version and update the latest summary."""
        if not data_fingerprint:
            raise ValueError("data_fingerprint is required for metric history")
        validated_at = datetime.now()
        with self.transaction() as conn:
            exists = conn.execute(
                "SELECT 1 FROM factors WHERE factor_id = ?",
                (record.factor_id,),
            ).fetchone()
            if not exists:
                raise KeyError(f"Unknown factor: {record.factor_id}")
            persisted_version = conn.execute(
                "SELECT COALESCE(MAX(metric_version), 0) FROM factor_metric_history "
                "WHERE factor_id = ?",
                (record.factor_id,),
            ).fetchone()[0]
            version = max(int(persisted_version), int(record.validation_count)) + 1
            metrics_payload = metrics.to_dict()
            metrics_payload["date_range"] = [
                value.isoformat() if hasattr(value, "isoformat") else value
                for value in metrics_payload.get("date_range", (None, None))
            ]
            entry = {
                "time": validated_at.isoformat(),
                "metrics": metrics_payload,
                "context": context,
                "data_fingerprint": str(data_fingerprint),
                "metric_version": version,
                "provenance": dict(provenance or {}),
            }
            conn.execute(
                "INSERT INTO factor_metric_history ("
                "factor_id, metric_version, validated_at, context, "
                "data_fingerprint, metrics_json, provenance_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    record.factor_id,
                    version,
                    validated_at.isoformat(),
                    context,
                    str(data_fingerprint),
                    json.dumps(entry["metrics"]),
                    json.dumps(entry["provenance"]),
                ),
            )

            record.validation_history.append(entry)
            record.metrics = metrics
            record.last_validated = validated_at
            record.validation_count += 1
            record.update_status()
            if forced_status is not None:
                record.status = forced_status
            if auto_archive_failed and record.status == FactorStatus.FAILED:
                record.status = FactorStatus.ARCHIVED
            record.updated_at = validated_at
            self._persist_row(conn, record, self._record_to_row(record))
        return record

    def list_metric_history(self, factor_id: str) -> list[dict[str, Any]]:
        """Return immutable metric versions in insertion order."""
        rows = self._get_conn().execute(
            "SELECT * FROM factor_metric_history WHERE factor_id = ? "
            "ORDER BY metric_version",
            (factor_id,),
        ).fetchall()
        return [
            {
                "factor_id": row["factor_id"],
                "metric_version": row["metric_version"],
                "time": row["validated_at"],
                "context": row["context"],
                "data_fingerprint": row["data_fingerprint"],
                "metrics": json.loads(row["metrics_json"]),
                "provenance": json.loads(row["provenance_json"]),
            }
            for row in rows
        ]

    def list_lifecycle_history(self, factor_id: str) -> list[dict[str, Any]]:
        """Return immutable deployment transitions in version order."""
        rows = self._get_conn().execute(
            "SELECT * FROM factor_lifecycle_history WHERE factor_id = ? "
            "ORDER BY version",
            (factor_id,),
        ).fetchall()
        return [
            {
                "event_id": row["event_id"],
                "factor_id": row["factor_id"],
                "version": row["version"],
                "from_state": row["from_state"],
                "to_state": row["to_state"],
                "reason_code": row["reason_code"],
                "reason": row["reason"],
                "actor": row["actor"],
                "approval_id": row["approval_id"],
                "approved_by": row["approved_by"],
                "approval_scope": row["approval_scope"],
                "approved_at": row["approved_at"],
                "occurred_at": row["occurred_at"],
                "evidence": json.loads(row["evidence_json"]),
            }
            for row in rows
        ]

    def get(self, factor_id: str) -> FactorRecord | None:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM factors WHERE factor_id = ?", (factor_id,)).fetchone()
        if row:
            return self._row_to_record(row)
        return None

    def exists(self, factor_id: str) -> bool:
        conn = self._get_conn()
        row = conn.execute("SELECT 1 FROM factors WHERE factor_id = ?", (factor_id,)).fetchone()
        return row is not None

    def list_factors(self, status: FactorStatus | None = None, category: FactorCategory | None = None, min_icir: float = -1e9, max_icir: float = 1e9, min_stability: float = -1e9, source: str | None = None, tags: list[str] | None = None, limit: int = 100, offset: int = 0, order_by: str = "composite_score", order_desc: bool = True) -> list[FactorRecord]:
        conn = self._get_conn()
        conditions = []
        params: list[Any] = []
        if status:
            conditions.append("status = ?")
            params.append(status.value)
        if category:
            conditions.append("category = ?")
            params.append(category.value)
        conditions.append("icir >= ?")
        params.append(min_icir)
        conditions.append("icir <= ?")
        params.append(max_icir)
        conditions.append("stability >= ?")
        params.append(min_stability)
        if source:
            conditions.append("source = ?")
            params.append(source)
        if tags:
            for tag in tags:
                conditions.append("tags LIKE ?")
                params.append(f"%{tag}%")
        where_clause = " WHERE " + " AND ".join(conditions) if conditions else ""
        valid_order_cols = ['icir', 'stability', 'composite_score', 'created_at', 'updated_at', 'turnover', 'decay_auc']
        if order_by not in valid_order_cols:
            order_by = "composite_score"
        order_dir = "DESC" if order_desc else "ASC"
        query = f"SELECT * FROM factors {where_clause} ORDER BY {order_by} {order_dir} LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        rows = conn.execute(query, params).fetchall()
        return [self._row_to_record(row) for row in rows]

    def get_strong_factors(self, limit: int = 20) -> list[FactorRecord]:
        return self.list_factors(status=FactorStatus.STRONG, limit=limit, order_by="composite_score", order_desc=True)

    def get_failed_factors(self, limit: int = 20) -> list[FactorRecord]:
        return self.list_factors(status=FactorStatus.FAILED, limit=limit, order_by="icir", order_desc=False)

    def get_decayed_factors(self, limit: int = 20) -> list[FactorRecord]:
        return self.list_factors(status=FactorStatus.DECAYED, limit=limit, order_by="decay_auc", order_desc=True)

    def get_statistics(self) -> dict[str, Any]:
        conn = self._get_conn()
        stats: dict[str, Any] = {}
        stats['total'] = conn.execute("SELECT COUNT(*) FROM factors").fetchone()[0]
        status_counts = conn.execute("SELECT status, COUNT(*) FROM factors GROUP BY status").fetchall()
        stats['by_status'] = {row[0]: row[1] for row in status_counts}
        cat_counts = conn.execute("SELECT category, COUNT(*) FROM factors GROUP BY category").fetchall()
        stats['by_category'] = {row[0]: row[1] for row in cat_counts}
        source_counts = conn.execute("SELECT source, COUNT(*) FROM factors GROUP BY source").fetchall()
        stats['by_source'] = {row[0]: row[1] for row in source_counts}
        avg_metrics = conn.execute("SELECT AVG(icir), AVG(stability), AVG(decay_auc), AVG(turnover), AVG(composite_score) FROM factors").fetchone()
        stats['avg_metrics'] = {'icir': avg_metrics[0] or 0, 'stability': avg_metrics[1] or 0, 'decay_auc': avg_metrics[2] or 0, 'turnover': avg_metrics[3] or 0, 'composite_score': avg_metrics[4] or 0}
        top_factors = conn.execute("SELECT factor_id, name, expression, icir, stability, composite_score, status FROM factors ORDER BY composite_score DESC LIMIT 10").fetchall()
        stats['top_factors'] = [{'factor_id': str(r[0]), 'name': str(r[1]), 'expression': str(r[2]), 'icir': float(r[3]), 'stability': float(r[4]), 'composite_score': float(r[5]), 'status': str(r[6])} for r in top_factors]
        return stats

    def close(self) -> None:
        if hasattr(self._local, 'conn') and self._local.conn:
            self._local.conn.close()
            self._local.conn = None

    def __enter__(self) -> 'FactorStorage':
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def export_to_dataframe(self, filters: dict[str, Any] | None = None) -> Any:
        import pandas as pd
        factors = self.list_factors(limit=10000, **(filters or {}))
        data = [f.get_summary() for f in factors]
        return pd.DataFrame(data)
