"""通达信本地个股↔概念映射库（SQLite）。

从下列文件挖掘成分：
  - ``T0002/hq_cache/infoharbor_block.dat``  → GN/FG/ZS
  - ``T0002/hq_cache/spblock.dat``           → 扩展板块
  - ``T0002/hq_cache/tdxhy.cfg``             → 行业代码（HY）
  - ``T0002/hq_cache/infoharbor_ex.code``    → 名称

并可选写入历史涨停事件，供「按概念/个股」涨停概率分析。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS stock (
  code TEXT PRIMARY KEY,          -- 6 位代码
  market TEXT,                    -- sh/sz/bj
  name TEXT,
  board TEXT,
  updated_at TEXT
);

CREATE TABLE IF NOT EXISTS concept (
  concept_id TEXT PRIMARY KEY,    -- kind:name
  name TEXT NOT NULL,
  kind TEXT NOT NULL,             -- GN/FG/ZS/SP/HY
  source TEXT NOT NULL,
  member_count INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT
);

CREATE TABLE IF NOT EXISTS stock_concept (
  code TEXT NOT NULL,
  concept_id TEXT NOT NULL,
  PRIMARY KEY (code, concept_id)
);

CREATE INDEX IF NOT EXISTS idx_sc_concept ON stock_concept(concept_id);
CREATE INDEX IF NOT EXISTS idx_sc_code ON stock_concept(code);

-- 全量、内容寻址的时点成分快照；stock_concept 仍表示当前视图。
CREATE TABLE IF NOT EXISTS concept_snapshot (
  snapshot_id TEXT PRIMARY KEY,
  content_hash TEXT NOT NULL UNIQUE,
  recorded_at TEXT NOT NULL,
  source_snapshot_at TEXT NOT NULL,
  source TEXT NOT NULL,
  membership_count INTEGER NOT NULL
);

-- 同一内容可在多个非连续时段生效；观测有效期与内容快照分开保存。
CREATE TABLE IF NOT EXISTS concept_snapshot_observation (
  snapshot_id TEXT NOT NULL,
  source_snapshot_at TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  source TEXT NOT NULL,
  PRIMARY KEY (snapshot_id, source_snapshot_at)
);

CREATE TABLE IF NOT EXISTS concept_snapshot_concept (
  snapshot_id TEXT NOT NULL,
  concept_id TEXT NOT NULL,
  name TEXT NOT NULL,
  kind TEXT NOT NULL,
  source TEXT NOT NULL,
  member_count INTEGER NOT NULL,
  PRIMARY KEY (snapshot_id, concept_id)
);

CREATE TABLE IF NOT EXISTS concept_snapshot_member (
  snapshot_id TEXT NOT NULL,
  code TEXT NOT NULL,
  concept_id TEXT NOT NULL,
  PRIMARY KEY (snapshot_id, code, concept_id)
);

CREATE INDEX IF NOT EXISTS idx_cs_source_time
  ON concept_snapshot(source_snapshot_at);
CREATE INDEX IF NOT EXISTS idx_cso_source_time
  ON concept_snapshot_observation(source_snapshot_at, recorded_at);
CREATE INDEX IF NOT EXISTS idx_csm_code
  ON concept_snapshot_member(snapshot_id, code);
CREATE INDEX IF NOT EXISTS idx_csm_concept
  ON concept_snapshot_member(snapshot_id, concept_id);

CREATE TABLE IF NOT EXISTS zt_event (
  date TEXT NOT NULL,             -- YYYY-MM-DD
  code TEXT NOT NULL,
  name TEXT,
  market TEXT,
  lbts INTEGER,
  source TEXT,
  PRIMARY KEY (date, code)
);

CREATE INDEX IF NOT EXISTS idx_zt_date ON zt_event(date);
CREATE INDEX IF NOT EXISTS idx_zt_code ON zt_event(code);

-- 涨停原因旁路表（幂等；不破坏旧 zt_event）
CREATE TABLE IF NOT EXISTS zt_reason (
  date TEXT NOT NULL,             -- YYYY-MM-DD
  code TEXT NOT NULL,
  reason TEXT,                    -- 原始涨停原因文本
  theme TEXT,                     -- 归一题材标签（可与 reason 相同）
  source TEXT,                    -- file|tdx_cache|manual|em|...
  updated_at TEXT,
  PRIMARY KEY (date, code)
);

CREATE INDEX IF NOT EXISTS idx_zt_reason_date ON zt_reason(date);
CREATE INDEX IF NOT EXISTS idx_zt_reason_theme ON zt_reason(theme);
"""


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_timestamp(value: Any, *, end_of_day: bool = False) -> str:
    raw = str(value or "").strip()
    try:
        if len(raw) == 10:
            time_part = (
                "T23:59:59.999999+00:00" if end_of_day else "T00:00:00+00:00"
            )
            parsed = datetime.fromisoformat(raw + time_part)
        else:
            parsed = datetime.fromisoformat(raw)
            if parsed.tzinfo is None:
                parsed = datetime.fromisoformat(raw + "+00:00")
            else:
                parsed = parsed.astimezone(UTC)
    except ValueError as exc:
        raise ValueError(f"invalid snapshot timestamp: {value!r}") from exc
    return parsed.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _market_from_sc(sc: str) -> str:
    sc = str(sc).strip()
    if sc in ("0", "sz"):
        return "sz"
    if sc in ("1", "sh"):
        return "sh"
    if sc in ("2", "bj"):
        return "bj"
    return ""


def _market_from_code(code: str) -> str:
    if code.startswith(("5", "6", "9")):
        return "sh"
    if code.startswith(("0", "1", "2", "3")):
        return "sz"
    if code.startswith(("4", "8")):
        return "bj"
    return ""


@dataclass
class ConceptHit:
    concept_id: str
    name: str
    kind: str
    zt_days: int
    trade_days: int
    zt_rate: float
    member_count: int
    membership_mode: str = "current"
    snapshot_ids: tuple[str, ...] = ()


class ConceptSnapshotNotFound(LookupError):
    """请求日期之前没有可用的 TDX 全量成分快照。"""


class TdxConceptStore:
    """SQLite-backed stock↔concept membership + zt probability helpers."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.execute(
            "INSERT OR IGNORE INTO concept_snapshot_observation"
            "(snapshot_id, source_snapshot_at, recorded_at, source) "
            "SELECT snapshot_id, source_snapshot_at, recorded_at, source "
            "FROM concept_snapshot"
        )
        self.ensure_zt_reason_schema()

    def ensure_zt_reason_schema(self) -> None:
        """幂等确保 zt_reason 存在（旧库仅跑过部分 SCHEMA 时补齐）。"""
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS zt_reason ("
            "  date TEXT NOT NULL,"
            "  code TEXT NOT NULL,"
            "  reason TEXT,"
            "  theme TEXT,"
            "  source TEXT,"
            "  updated_at TEXT,"
            "  PRIMARY KEY (date, code)"
            ")"
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_zt_reason_date ON zt_reason(date)"
        )
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_zt_reason_theme ON zt_reason(theme)"
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> TdxConceptStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ── loaders ──────────────────────────────────────────────────────────

    def rebuild_from_tdx(self, tdx: str | Path) -> dict[str, Any]:
        """Full rebuild of stock/concept/membership from local TDX files."""
        tdx = Path(tdx)
        names = self._read_names(tdx)
        blocks = []
        blocks.extend(self._parse_infoharbor(tdx))
        blocks.extend(self._parse_spblock(tdx))
        blocks.extend(self._parse_tdxhy(tdx))

        ts = _now()
        self.conn.execute("DELETE FROM stock_concept")
        self.conn.execute("DELETE FROM concept")
        self.conn.execute("DELETE FROM stock")

        # stocks from names + memberships
        code_market: dict[str, str] = {}
        for code, name in names.items():
            code_market[code] = _market_from_code(code)
            self.conn.execute(
                "INSERT OR REPLACE INTO stock(code, market, name, board, updated_at) "
                "VALUES (?,?,?,?,?)",
                (code, code_market[code], name, "", ts),
            )

        n_members = 0
        for kind, name, members, source in blocks:
            concept_id = f"{kind}:{name}"
            uniq = sorted({m for m in members if len(m) == 6 and m.isdigit()})
            self.conn.execute(
                "INSERT OR REPLACE INTO concept"
                "(concept_id, name, kind, source, member_count, updated_at) "
                "VALUES (?,?,?,?,?,?)",
                (concept_id, name, kind, source, len(uniq), ts),
            )
            for code in uniq:
                if code not in code_market:
                    code_market[code] = _market_from_code(code)
                    self.conn.execute(
                        "INSERT OR IGNORE INTO stock"
                        "(code, market, name, board, updated_at) "
                        "VALUES (?,?,?,?,?)",
                        (code, code_market[code], names.get(code, ""), "", ts),
                    )
                self.conn.execute(
                    "INSERT OR IGNORE INTO stock_concept(code, concept_id) "
                    "VALUES (?,?)",
                    (code, concept_id),
                )
                n_members += 1

        self._set_meta("tdx_root", str(tdx))
        self._set_meta("built_at", ts)
        self._set_meta("concept_count", str(self.count_concepts()))
        self._set_meta("stock_count", str(self.count_stocks()))
        self.conn.commit()
        source_files = (
            "infoharbor_block.dat",
            "spblock.dat",
            "tdxhy.cfg",
            "infoharbor_ex.code",
        )
        mtimes = [
            (tdx / "T0002" / "hq_cache" / filename).stat().st_mtime
            for filename in source_files
            if (tdx / "T0002" / "hq_cache" / filename).is_file()
        ]
        source_snapshot_at = (
            datetime.fromtimestamp(max(mtimes), UTC).isoformat()
            if mtimes else _now()
        )
        snapshot = self.capture_current_snapshot(
            source_snapshot_at=source_snapshot_at,
            source="tdx_rebuild",
        )
        return {
            "stocks": self.count_stocks(),
            "concepts": self.count_concepts(),
            "memberships": n_members,
            "snapshot_id": snapshot["snapshot_id"],
            "snapshot_created": snapshot["created"],
        }

    def capture_current_snapshot(
        self,
        *,
        source_snapshot_at: str,
        source: str = "tdx_current",
    ) -> dict[str, Any]:
        """以当前视图创建不可变全量快照；相同内容重复构建保持幂等。"""
        concepts = [dict(row) for row in self.conn.execute(
            "SELECT concept_id, name, kind, source, member_count "
            "FROM concept ORDER BY concept_id"
        )]
        memberships = [dict(row) for row in self.conn.execute(
            "SELECT code, concept_id FROM stock_concept "
            "ORDER BY concept_id, code"
        )]
        digest = hashlib.sha256()
        digest.update(b"tdx-concept-snapshot-v1\0")
        for row in [*concepts, *memberships]:
            encoded = json.dumps(
                row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            digest.update(len(encoded).to_bytes(4, "big"))
            digest.update(encoded)
        content_hash = digest.hexdigest()
        snapshot_id = f"tdx-{content_hash[:32]}"
        observed_at = _canonical_timestamp(_now())
        source_time = _canonical_timestamp(source_snapshot_at)

        with self.conn:
            existing = self.conn.execute(
                "SELECT snapshot_id FROM concept_snapshot WHERE content_hash=?",
                (content_hash,),
            ).fetchone()
            created = existing is None
            if created:
                self.conn.execute(
                    "INSERT INTO concept_snapshot"
                    "(snapshot_id, content_hash, recorded_at, source_snapshot_at, "
                    "source, membership_count) VALUES (?,?,?,?,?,?)",
                    (
                        snapshot_id, content_hash, observed_at, source_time,
                        source, len(memberships),
                    ),
                )
                self.conn.executemany(
                    "INSERT INTO concept_snapshot_concept"
                    "(snapshot_id, concept_id, name, kind, source, member_count) "
                    "VALUES (?,?,?,?,?,?)",
                    [
                        (
                            snapshot_id, row["concept_id"], row["name"],
                            row["kind"], row["source"], row["member_count"],
                        )
                        for row in concepts
                    ],
                )
                self.conn.executemany(
                    "INSERT INTO concept_snapshot_member"
                    "(snapshot_id, code, concept_id) VALUES (?,?,?)",
                    [
                        (snapshot_id, row["code"], row["concept_id"])
                        for row in memberships
                    ],
                )
            else:
                snapshot_id = existing["snapshot_id"]
            self.conn.execute(
                "INSERT OR IGNORE INTO concept_snapshot_observation"
                "(snapshot_id, source_snapshot_at, recorded_at, source) "
                "VALUES (?,?,?,?)",
                (snapshot_id, source_time, observed_at, source),
            )
            observation = self.conn.execute(
                "SELECT recorded_at, source_snapshot_at, source "
                "FROM concept_snapshot_observation "
                "WHERE snapshot_id=? AND source_snapshot_at=?",
                (snapshot_id, source_time),
            ).fetchone()
            self._set_meta("latest_snapshot_id", snapshot_id)

        return {
            "snapshot_id": snapshot_id,
            "content_hash": content_hash,
            "recorded_at": observation["recorded_at"],
            "source_snapshot_at": observation["source_snapshot_at"],
            "source": observation["source"],
            "membership_count": len(memberships),
            "created": created,
        }

    def _snapshot_at(self, as_of: str) -> dict[str, Any]:
        display_as_of = str(as_of or "")[:10]
        timestamp = _canonical_timestamp(as_of, end_of_day=True)
        row = self.conn.execute(
            "SELECT s.snapshot_id, s.content_hash, o.recorded_at, "
            "o.source_snapshot_at, o.source, s.membership_count "
            "FROM concept_snapshot_observation o "
            "JOIN concept_snapshot s ON s.snapshot_id=o.snapshot_id "
            "WHERE o.source_snapshot_at<=? "
            "AND o.recorded_at<=? AND s.recorded_at<=? "
            "ORDER BY o.source_snapshot_at DESC, o.recorded_at DESC, "
            "o.snapshot_id DESC LIMIT 1",
            (timestamp, timestamp, timestamp),
        ).fetchone()
        if row is None:
            raise ConceptSnapshotNotFound(
                f"no TDX concept snapshot available at {display_as_of}; "
                "historical membership is unknown"
            )
        return dict(row)

    def snapshot_at(self, as_of: str) -> dict[str, Any]:
        """返回 as_of 当时最近一份已记录快照及其来源元数据。"""
        return dict(self._snapshot_at(as_of))

    def concept_membership_rows(
        self, *, kind: str = "GN", as_of: str | None = None
    ) -> list[dict[str, Any]]:
        """返回当前或时点全量概念成分，集中封装聚合查询 SQL。"""
        if as_of is None:
            query = (
                "SELECT c.concept_id, c.name, c.kind, "
                "c.member_count AS declared_count, sc.code FROM concept c "
                "LEFT JOIN stock_concept sc ON sc.concept_id=c.concept_id "
                "WHERE c.kind=? ORDER BY c.concept_id, sc.code"
            )
            params: tuple[Any, ...] = (kind,)
        else:
            snapshot = self._snapshot_at(as_of)
            query = (
                "SELECT c.concept_id, c.name, c.kind, "
                "c.member_count AS declared_count, sc.code "
                "FROM concept_snapshot_concept c "
                "LEFT JOIN concept_snapshot_member sc "
                "ON sc.snapshot_id=c.snapshot_id AND sc.concept_id=c.concept_id "
                "WHERE c.snapshot_id=? AND c.kind=? "
                "ORDER BY c.concept_id, sc.code"
            )
            params = (snapshot["snapshot_id"], kind)
        return [dict(row) for row in self.conn.execute(query, params)]

    def ingest_zt_csv(self, csv_path: str | Path, *, source: str = "lday") -> int:
        """Load limit-up events from lianban_ladder_*.csv / range csv."""
        import csv

        path = Path(csv_path)
        n = 0
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                code = (row.get("code") or "").strip()
                date = (row.get("date") or "").strip()[:10]
                if not code or not date:
                    continue
                self.conn.execute(
                    "INSERT OR REPLACE INTO zt_event"
                    "(date, code, name, market, lbts, source) VALUES (?,?,?,?,?,?)",
                    (
                        date,
                        code,
                        row.get("name") or "",
                        row.get("market") or _market_from_code(code),
                        int(row.get("lbts") or 0) or None,
                        row.get("source") or source,
                    ),
                )
                n += 1
        self.conn.commit()
        return n

    def upsert_zt_reason(
        self,
        date: str,
        code: str,
        *,
        reason: str = "",
        theme: str = "",
        source: str = "manual",
    ) -> None:
        """写入/覆盖单条涨停原因（幂等）。"""
        date = (date or "").strip()[:10]
        code = "".join(ch for ch in str(code or "") if ch.isdigit())[-6:]
        if not date or len(code) != 6:
            return
        theme = (theme or reason or "").strip()
        reason = (reason or theme or "").strip()
        self.conn.execute(
            "INSERT OR REPLACE INTO zt_reason"
            "(date, code, reason, theme, source, updated_at) VALUES (?,?,?,?,?,?)",
            (date, code, reason, theme, source or "manual", _now()),
        )

    def ingest_zt_reason_rows(
        self,
        rows: Iterable[dict[str, Any]],
        *,
        default_source: str = "file",
    ) -> int:
        """批量写入涨停原因。rows 需含 date/code，可选 reason/theme/source。"""
        n = 0
        for row in rows:
            date = str(row.get("date") or "").strip()[:10]
            code = "".join(ch for ch in str(row.get("code") or "") if ch.isdigit())[-6:]
            if not date or len(code) != 6:
                continue
            reason = str(row.get("reason") or row.get("theme") or "").strip()
            theme = str(row.get("theme") or reason).strip()
            if not reason and not theme:
                continue
            self.upsert_zt_reason(
                date,
                code,
                reason=reason,
                theme=theme,
                source=str(row.get("source") or default_source),
            )
            n += 1
        self.conn.commit()
        return n

    def ingest_zt_reason_csv(
        self, csv_path: str | Path, *, default_source: str = "file"
    ) -> int:
        """从 zt_reason_*.csv / 含 theme 列的天梯 CSV 入库。"""
        import csv

        path = Path(csv_path)
        if not path.is_file():
            return 0
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        return self.ingest_zt_reason_rows(rows, default_source=default_source)

    def reasons_on(self, date: str) -> list[dict[str, Any]]:
        """某日全部涨停原因。"""
        date = (date or "").strip()[:10]
        rows = self.conn.execute(
            "SELECT date, code, reason, theme, source, updated_at "
            "FROM zt_reason WHERE date=? ORDER BY code",
            (date,),
        ).fetchall()
        return [dict(r) for r in rows]

    def reason_of(self, date: str, code: str) -> dict[str, Any] | None:
        date = (date or "").strip()[:10]
        code = "".join(ch for ch in str(code or "") if ch.isdigit())[-6:]
        row = self.conn.execute(
            "SELECT date, code, reason, theme, source, updated_at "
            "FROM zt_reason WHERE date=? AND code=?",
            (date, code),
        ).fetchone()
        return dict(row) if row else None

    def count_zt_reasons(self, date: str | None = None) -> int:
        if date:
            return int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM zt_reason WHERE date=?",
                    (date.strip()[:10],),
                ).fetchone()[0]
            )
        return int(self.conn.execute("SELECT COUNT(*) FROM zt_reason").fetchone()[0])

    # ── queries ──────────────────────────────────────────────────────────

    def concepts_of(
        self, code: str, *, kinds: Iterable[str] | None = None
    ) -> list[dict[str, Any]]:
        code = "".join(ch for ch in code if ch.isdigit())[-6:]
        sql = (
            "SELECT c.concept_id, c.name, c.kind, c.member_count, c.source "
            "FROM stock_concept sc JOIN concept c ON c.concept_id = sc.concept_id "
            "WHERE sc.code = ?"
        )
        kind_values = list(kinds or ())
        params: list[Any] = [code]
        if kind_values:
            placeholders = ",".join("?" for _ in kind_values)
            sql += f" AND c.kind IN ({placeholders})"
            params.extend(kind_values)
        sql += " ORDER BY c.kind, c.name"
        return [dict(r) for r in self.conn.execute(sql, params)]

    def concepts_of_at(
        self,
        code: str,
        as_of: str,
        *,
        kinds: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        """查询时点成分；缺快照时显式报错，不回退当前成分。"""
        snapshot = self._snapshot_at(as_of)
        code = "".join(ch for ch in code if ch.isdigit())[-6:]
        sql = (
            "SELECT c.concept_id, c.name, c.kind, c.member_count, c.source, "
            "c.snapshot_id "
            "FROM concept_snapshot_member sc "
            "JOIN concept_snapshot_concept c "
            "ON c.snapshot_id=sc.snapshot_id AND c.concept_id=sc.concept_id "
            "WHERE sc.snapshot_id=? AND sc.code=?"
        )
        kind_values = list(kinds or ())
        params: list[Any] = [snapshot["snapshot_id"], code]
        if kind_values:
            placeholders = ",".join("?" for _ in kind_values)
            sql += f" AND c.kind IN ({placeholders})"
            params.extend(kind_values)
        sql += " ORDER BY c.kind, c.name"
        return [
            {
                **dict(row),
                "recorded_at": snapshot["recorded_at"],
                "source_snapshot_at": snapshot["source_snapshot_at"],
            }
            for row in self.conn.execute(sql, params)
        ]

    def members_of_at(self, concept_id: str, as_of: str) -> list[dict[str, Any]]:
        snapshot = self._snapshot_at(as_of)
        rows = self.conn.execute(
            "SELECT sc.code, sc.concept_id, sc.snapshot_id "
            "FROM concept_snapshot_member sc "
            "WHERE sc.snapshot_id=? AND sc.concept_id=? ORDER BY sc.code",
            (snapshot["snapshot_id"], concept_id),
        )
        return [
            {
                **dict(row),
                "recorded_at": snapshot["recorded_at"],
                "source_snapshot_at": snapshot["source_snapshot_at"],
            }
            for row in rows
        ]

    def members_of(self, concept_id: str) -> list[dict[str, Any]]:
        sql = (
            "SELECT s.code, s.market, s.name FROM stock_concept sc "
            "JOIN stock s ON s.code = sc.code "
            "WHERE sc.concept_id = ? ORDER BY s.code"
        )
        return [dict(r) for r in self.conn.execute(sql, (concept_id,))]

    def zt_codes_on(self, date: str) -> list[str]:
        """Limit-up stock codes on ``date`` (YYYY-MM-DD)."""
        rows = self.conn.execute(
            "SELECT code FROM zt_event WHERE date = ? ORDER BY code", (date[:10],)
        ).fetchall()
        return [r["code"] for r in rows]

    @staticmethod
    def _validate_membership_mode(membership_mode: str) -> str:
        if membership_mode not in ("point_in_time", "current"):
            raise ValueError(
                "membership_mode must be 'point_in_time' or 'current'"
            )
        return membership_mode

    def _zt_event_dates(self, start: str, end: str) -> list[str]:
        return [
            row["date"]
            for row in self.conn.execute(
                "SELECT DISTINCT date FROM zt_event "
                "WHERE date BETWEEN ? AND ? ORDER BY date",
                (start[:10], end[:10]),
            )
        ]

    def _window_snapshots(
        self, dates: Iterable[str], membership_mode: str
    ) -> list[dict[str, Any]]:
        if membership_mode == "current":
            return []
        return [
            {"date": date, **dict(self._snapshot_at(date))}
            for date in dates
        ]

    def zt_concept_overlap(
        self,
        date: str,
        *,
        kind: str = "GN",
        min_members: int = 5,
        max_members: int = 350,
        exclude_names: Iterable[str] | None = None,
        membership_mode: str = "point_in_time",
    ) -> list[dict[str, Any]]:
        """Rank concepts by overlap among that day's limit-up stocks.

        一只涨停股可挂多个概念。对当日涨停集合 S：
          overlap_count = |{s ∈ S : s ∈ concept}|
          overlap_ratio = overlap_count / |S|   ← 重合度
        按 overlap_count、overlap_ratio 降序，重合最高者即当日热门概念。
        默认使用当日最近快照；current 仅用于明确兼容当前视图。
        """
        membership_mode = self._validate_membership_mode(membership_mode)
        date = date[:10]
        codes = self.zt_codes_on(date)
        n_zt = len(codes)
        if n_zt == 0:
            return []

        exclude = set(exclude_names or ())
        placeholders = ",".join("?" for _ in codes)
        snapshot = (
            self._snapshot_at(date)
            if membership_mode == "point_in_time"
            else None
        )
        if snapshot is not None:
            rows = self.conn.execute(
                f"""
                SELECT c.concept_id, c.name, c.kind, c.member_count,
                       COUNT(DISTINCT sc.code) AS overlap_count
                FROM concept_snapshot_member sc
                JOIN concept_snapshot_concept c
                  ON c.concept_id=sc.concept_id AND c.snapshot_id=sc.snapshot_id
                WHERE sc.snapshot_id = ?
                  AND sc.code IN ({placeholders})
                  AND c.kind = ?
                  AND c.member_count BETWEEN ? AND ?
                GROUP BY c.concept_id
                ORDER BY overlap_count DESC, c.member_count ASC, c.name
                """,
                [snapshot["snapshot_id"], *codes, kind, min_members, max_members],
            ).fetchall()
        else:
            rows = self.conn.execute(
                f"""
                SELECT c.concept_id, c.name, c.kind, c.member_count,
                       COUNT(DISTINCT sc.code) AS overlap_count
                FROM stock_concept sc
                JOIN concept c ON c.concept_id = sc.concept_id
                WHERE sc.code IN ({placeholders})
                  AND c.kind = ?
                  AND c.member_count BETWEEN ? AND ?
                GROUP BY c.concept_id
                ORDER BY overlap_count DESC, c.member_count ASC, c.name
                """,
                [*codes, kind, min_members, max_members],
            ).fetchall()

        out: list[dict[str, Any]] = []
        for rank, r in enumerate(rows, 1):
            if r["name"] in exclude:
                continue
            oc = int(r["overlap_count"])
            out.append({
                "date": date,
                "rank": rank,
                "concept_id": r["concept_id"],
                "name": r["name"],
                "kind": r["kind"],
                "overlap_count": oc,
                "zt_total": n_zt,
                "overlap_ratio": round(oc / n_zt, 4),
                "member_count": int(r["member_count"]),
                "membership_mode": membership_mode,
                "snapshot_id": snapshot["snapshot_id"] if snapshot else None,
                "source_snapshot_at": (
                    snapshot["source_snapshot_at"] if snapshot else None
                ),
            })
        # re-rank after excludes
        for i, row in enumerate(out, 1):
            row["rank"] = i
        return out

    def zt_concept_overlap_range(
        self,
        start: str,
        end: str,
        *,
        kind: str = "GN",
        min_members: int = 5,
        max_members: int = 350,
        exclude_names: Iterable[str] | None = None,
        daily_top: int = 10,
        membership_mode: str = "point_in_time",
    ) -> dict[str, Any]:
        """Daily overlap leaders + period aggregate (sum of daily overlap_count)."""
        membership_mode = self._validate_membership_mode(membership_mode)
        dates = self._zt_event_dates(start, end)
        snapshots = self._window_snapshots(dates, membership_mode)
        daily_rows: list[dict[str, Any]] = []
        leaders: list[dict[str, Any]] = []
        agg: dict[str, dict[str, Any]] = {}

        for d in dates:
            ranked = self.zt_concept_overlap(
                d, kind=kind, min_members=min_members,
                max_members=max_members, exclude_names=exclude_names,
                membership_mode=membership_mode,
            )
            daily_rows.extend(ranked[:daily_top])
            if ranked:
                top = ranked[0]
                leaders.append({
                    "date": d,
                    "hot_concept": top["name"],
                    "concept_id": top["concept_id"],
                    "overlap_count": top["overlap_count"],
                    "zt_total": top["zt_total"],
                    "overlap_ratio": top["overlap_ratio"],
                    "snapshot_id": top["snapshot_id"],
                    "source_snapshot_at": top["source_snapshot_at"],
                })
            for row in ranked:
                key = row["concept_id"]
                slot = agg.setdefault(key, {
                    "concept_id": key,
                    "name": row["name"],
                    "kind": row["kind"],
                    "member_count": row["member_count"],
                    "overlap_sum": 0,
                    "days_as_top1": 0,
                    "days_in_top": 0,
                    "peak_overlap": 0,
                    "peak_ratio": 0.0,
                })
                slot["overlap_sum"] += row["overlap_count"]
                slot["member_count"] = row["member_count"]
                slot["peak_overlap"] = max(slot["peak_overlap"], row["overlap_count"])
                slot["peak_ratio"] = max(slot["peak_ratio"], row["overlap_ratio"])
                if row["rank"] == 1:
                    slot["days_as_top1"] += 1
                if row["rank"] <= daily_top:
                    slot["days_in_top"] += 1

        period = sorted(
            agg.values(),
            key=lambda x: (-x["overlap_sum"], -x["days_as_top1"], -x["peak_overlap"]),
        )
        for i, row in enumerate(period, 1):
            row["rank"] = i
        return {
            "start": start[:10],
            "end": end[:10],
            "trade_days": len(dates),
            "membership_mode": membership_mode,
            "membership_snapshots": snapshots,
            "daily_leaders": leaders,
            "daily_top": daily_rows,
            "period_rank": period,
        }

    def concept_zt_rates(
        self,
        *,
        start: str,
        end: str,
        kind: str = "GN",
        min_members: int = 5,
        max_members: int = 350,
        membership_mode: str = "point_in_time",
    ) -> list[ConceptHit]:
        """Estimate P(day has >=1 zt) as zt_member_days / member_days.

        plus a simpler hit-rate: days_concept_had_zt / trade_days.
        """
        membership_mode = self._validate_membership_mode(membership_mode)
        dates = self._zt_event_dates(start, end)
        trade_days = len(dates)
        if not dates:
            return []
        snapshots = self._window_snapshots(dates, membership_mode)
        snapshot_ids = tuple(dict.fromkeys(
            snapshot["snapshot_id"] for snapshot in snapshots
        ))

        aggregated: dict[str, dict[str, Any]] = {}
        for date in dates:
            rows = self.zt_concept_overlap(
                date,
                kind=kind,
                min_members=min_members,
                max_members=max_members,
                membership_mode=membership_mode,
            )
            for row in rows:
                slot = aggregated.setdefault(row["concept_id"], {
                    "concept_id": row["concept_id"],
                    "name": row["name"],
                    "kind": row["kind"],
                    "member_count": row["member_count"],
                    "zt_days": 0,
                    "zt_member_events": 0,
                })
                slot["name"] = row["name"]
                slot["member_count"] = row["member_count"]
                slot["zt_days"] += 1
                slot["zt_member_events"] += row["overlap_count"]

        rows = sorted(
            aggregated.values(),
            key=lambda row: (
                -row["zt_days"], -row["zt_member_events"], row["name"]
            ),
        )

        out: list[ConceptHit] = []
        for r in rows:
            zt_days = int(r["zt_days"])
            out.append(
                ConceptHit(
                    concept_id=r["concept_id"],
                    name=r["name"],
                    kind=r["kind"],
                    zt_days=zt_days,
                    trade_days=int(trade_days),
                    zt_rate=round(zt_days / trade_days, 4),
                    member_count=int(r["member_count"]),
                    membership_mode=membership_mode,
                    snapshot_ids=snapshot_ids,
                )
            )
        return out

    def stock_zt_probability(
        self,
        code: str,
        *,
        start: str,
        end: str,
        kind: str = "GN",
        membership_mode: str = "point_in_time",
    ) -> dict[str, Any]:
        """Estimate stock limit-up odds via its concept peers' historical zt rates.

        Returns stock's own zt frequency + concept-level rates for its GN tags.
        个股标签取 end 时点，概念历史命中率逐事件日使用当时成分。
        """
        membership_mode = self._validate_membership_mode(membership_mode)
        start, end = start[:10], end[:10]
        code = "".join(ch for ch in code if ch.isdigit())[-6:]
        dates = self._zt_event_dates(start, end)
        trade_days = len(dates)
        snapshots = self._window_snapshots(dates, membership_mode)
        own = self.conn.execute(
            "SELECT COUNT(*) FROM zt_event WHERE code=? AND date BETWEEN ? AND ?",
            (code, start, end),
        ).fetchone()[0]
        if membership_mode == "point_in_time":
            membership_snapshot = self.snapshot_at(end)
            concepts = self.concepts_of_at(
                code, end, kinds=[kind] if kind else None
            )
        else:
            membership_snapshot = None
            concepts = self.concepts_of(code, kinds=[kind] if kind else None)

        rates_by_id: dict[str, ConceptHit] = {}
        for concept_kind in sorted({c["kind"] for c in concepts}):
            hits = self.concept_zt_rates(
                start=start,
                end=end,
                kind=concept_kind,
                min_members=1,
                max_members=10_000,
                membership_mode=membership_mode,
            )
            rates_by_id.update({hit.concept_id: hit for hit in hits})

        concept_rates = []
        for c in concepts:
            hit = rates_by_id.get(c["concept_id"])
            if hit:
                concept_rates.append({
                    "concept_id": hit.concept_id,
                    "name": c["name"],
                    "zt_rate": hit.zt_rate,
                    "zt_days": hit.zt_days,
                    "trade_days": hit.trade_days,
                    "member_count": c["member_count"],
                    "rate_member_count": hit.member_count,
                    "membership_mode": hit.membership_mode,
                    "snapshot_ids": list(hit.snapshot_ids),
                })
        concept_rates.sort(key=lambda x: -x["zt_rate"])
        peer_avg = (
            round(sum(x["zt_rate"] for x in concept_rates) / len(concept_rates), 4)
            if concept_rates else None
        )
        return {
            "code": code,
            "start": start,
            "end": end,
            "trade_days": trade_days,
            "own_zt_days": own,
            "own_zt_rate": round(own / trade_days, 4) if trade_days else None,
            "concept_peer_avg_zt_rate": peer_avg,
            "concepts": concept_rates,
            "membership_mode": membership_mode,
            "membership_snapshot": membership_snapshot,
            "window_snapshots": snapshots,
        }

    def count_stocks(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM stock").fetchone()[0])

    def count_concepts(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM concept").fetchone()[0])

    def count_memberships(self) -> int:
        return int(
            self.conn.execute("SELECT COUNT(*) FROM stock_concept").fetchone()[0]
        )

    def count_zt_events(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM zt_event").fetchone()[0])

    # ── parsers ──────────────────────────────────────────────────────────

    @staticmethod
    def _read_names(tdx: Path) -> dict[str, str]:
        p = tdx / "T0002" / "hq_cache" / "infoharbor_ex.code"
        out: dict[str, str] = {}
        if not p.is_file():
            return out
        for line in p.read_bytes().decode("gbk", "ignore").splitlines():
            parts = line.split("|")
            if len(parts) >= 2 and parts[0].strip():
                out[parts[0].strip()] = parts[1].strip()
        return out

    @staticmethod
    def _parse_infoharbor(tdx: Path) -> list[tuple[str, str, list[str], str]]:
        p = tdx / "T0002" / "hq_cache" / "infoharbor_block.dat"
        if not p.is_file():
            return []
        text = p.read_bytes().decode("gbk", "ignore")
        out: list[tuple[str, str, list[str], str]] = []
        kind = name = None
        members: list[str] = []

        def flush() -> None:
            nonlocal kind, name, members
            if kind and name is not None:
                out.append((kind, name, members, "infoharbor_block.dat"))
            kind = name = None
            members = []

        for ln in text.splitlines():
            if ln.startswith("#"):
                flush()
                head = ln[1:].split(",")[0]
                if "_" in head[:4]:
                    kind, name = head.split("_", 1)
                else:
                    kind, name = "?", head
                members = []
                continue
            if kind is None:
                continue
            for token in ln.split(","):
                token = token.strip()
                if "#" not in token:
                    continue
                code = token.split("#", 1)[1].strip()
                if len(code) == 6 and code.isdigit():
                    members.append(code)
        flush()
        return out

    @staticmethod
    def _parse_spblock(tdx: Path) -> list[tuple[str, str, list[str], str]]:
        p = tdx / "T0002" / "hq_cache" / "spblock.dat"
        if not p.is_file():
            return []
        text = p.read_bytes().decode("gbk", "ignore")
        out: list[tuple[str, str, list[str], str]] = []
        name = None
        members: list[str] = []

        def flush() -> None:
            nonlocal name, members
            if name is not None:
                out.append(("SP", name, members, "spblock.dat"))
            name = None
            members = []

        for ln in text.splitlines():
            if ln.startswith("#"):
                flush()
                name = ln[1:].strip()
                members = []
                continue
            if name is None:
                continue
            token = ln.strip()
            if len(token) == 7 and token.isdigit():
                # leading market digit + 6 code
                members.append(token[1:])
            elif len(token) == 6 and token.isdigit():
                members.append(token)
        flush()
        return out

    @staticmethod
    def _parse_tdxhy(tdx: Path) -> list[tuple[str, str, list[str], str]]:
        """Industry membership: code → industry code (name = industry code for now)."""
        p = tdx / "T0002" / "hq_cache" / "tdxhy.cfg"
        if not p.is_file():
            return []
        by_hy: dict[str, list[str]] = defaultdict(list)
        for ln in p.read_bytes().decode("gbk", "ignore").splitlines():
            parts = ln.split("|")
            if len(parts) < 3:
                continue
            # 0|000001|T1001|||X500102
            code = parts[1].strip()
            hy = parts[2].strip()
            if len(code) == 6 and code.isdigit() and hy:
                by_hy[hy].append(code)
        return [
            ("HY", hy, codes, "tdxhy.cfg")
            for hy, codes in sorted(by_hy.items())
        ]

    def _set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?,?)", (key, value)
        )


__all__ = ["TdxConceptStore", "ConceptHit", "ConceptSnapshotNotFound"]
