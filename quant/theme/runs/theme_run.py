"""题材运行快照元数据（append-only run_id）。"""
from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quant.theme.master.db import connect, db_path

RULE_VERSION = "theme-p0-2026.12"
SCORE_VERSION = "legacy-5d"  # P1 前仍标记 Legacy 评分
CODE_VERSION = "2.0.0-p0"


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id(asof: str | None = None) -> str:
    day = (asof or _now()[:10]).replace("-", "")[:8]
    return f"TR-{day}-{uuid.uuid4().hex[:8].upper()}"


class ThemeRunStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = db_path(path)

    def start(
        self,
        asof: str,
        *,
        quality: dict[str, Any] | None = None,
        manifest: dict[str, Any] | None = None,
        theme_master_version: str = "1",
    ) -> dict[str, Any]:
        rid = new_run_id(asof)
        started = _now()
        with connect(self.path) as conn:
            # 同 asof 允许新 run_id（幂等=不覆盖旧行）
            conn.execute(
                """
                INSERT INTO theme_run (
                  run_id, asof, started_at, status,
                  theme_master_version, score_version, state_rule_version,
                  code_version, quality_json, manifest_json
                ) VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    rid,
                    asof[:10],
                    started,
                    "RUNNING",
                    theme_master_version,
                    SCORE_VERSION,
                    RULE_VERSION,
                    CODE_VERSION,
                    json.dumps(quality or {}, ensure_ascii=False),
                    json.dumps(manifest or {}, ensure_ascii=False),
                ),
            )
            conn.commit()
        return self.get(rid) or {"run_id": rid}

    def finish(
        self,
        run_id: str,
        *,
        status: str = "SUCCESS",
        integrity_status: str = "OK",
        artifact_path: str = "",
        error_summary: str = "",
        quality: dict[str, Any] | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with connect(self.path) as conn:
            row = conn.execute(
                "SELECT * FROM theme_run WHERE run_id=?", (run_id,)
            ).fetchone()
            if not row:
                raise FileNotFoundError(run_id)
            q = (
                json.dumps(quality, ensure_ascii=False)
                if quality is not None
                else row["quality_json"]
            )
            m = (
                json.dumps(manifest, ensure_ascii=False)
                if manifest is not None
                else row["manifest_json"]
            )
            conn.execute(
                """
                UPDATE theme_run SET
                  finished_at=?, status=?, integrity_status=?,
                  artifact_path=?, error_summary=?,
                  quality_json=?, manifest_json=?
                WHERE run_id=?
                """,
                (
                    _now(),
                    status,
                    integrity_status,
                    artifact_path,
                    error_summary,
                    q,
                    m,
                    run_id,
                ),
            )
            conn.commit()
        return self.get(run_id) or {}

    def get(self, run_id: str) -> dict[str, Any] | None:
        with connect(self.path) as conn:
            row = conn.execute(
                "SELECT * FROM theme_run WHERE run_id=?", (run_id,)
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            for key in ("quality_json", "manifest_json"):
                try:
                    d[key.replace("_json", "")] = json.loads(d.get(key) or "{}")
                except Exception:
                    d[key.replace("_json", "")] = {}
            return d

    def list_runs(self, *, limit: int = 30) -> list[dict[str, Any]]:
        limit = max(1, min(200, int(limit)))
        with connect(self.path) as conn:
            rows = conn.execute(
                "SELECT * FROM theme_run ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            try:
                d["quality"] = json.loads(d.get("quality_json") or "{}")
            except Exception:
                d["quality"] = {}
            try:
                d["manifest"] = json.loads(d.get("manifest_json") or "{}")
            except Exception:
                d["manifest"] = {}
            out.append(d)
        return out
