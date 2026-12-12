"""题材主数据：稳定 theme_id + 别名解析。"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quant.analysis.theme_alias import (
    clear_alias_map_cache,
    load_alias_map,
    normalize_theme_label,
)
from quant.theme.master.db import connect, db_path

_ALIAS_PERSIST_CONFIRM = "ALIAS"

_REPO = Path(__file__).resolve().parents[3]
_ALIAS_JSON = _REPO / "deploy" / "data" / "theme_alias.json"


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def stable_theme_id(canonical_name: str) -> str:
    """名称哈希生成稳定 ID；同一规范名恒定。"""
    name = str(canonical_name or "").strip()
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:10].upper()
    slug = re.sub(r"[^A-Za-z0-9]+", "", name)[:12].upper() or "X"
    return f"THM_{slug}_{digest}"


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    raw = d.get("theme_aliases") or "[]"
    try:
        d["theme_aliases"] = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        d["theme_aliases"] = []
    return d


class ThemeMasterStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = db_path(path)

    def _conn(self) -> sqlite3.Connection:
        return connect(self.path)

    @staticmethod
    def _write_theme_record(
        conn: sqlite3.Connection,
        theme_id: str,
        name: str,
        alias_list: list[str],
        now: str,
        **fields: Any,
    ) -> str:
        existing = conn.execute(
            "SELECT theme_id, created_at FROM theme_master WHERE theme_id=? OR theme_name=?",
            (theme_id, name),
        ).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE theme_master SET
                  theme_name=?, theme_level=?, parent_theme_id=?, theme_type=?,
                  theme_aliases=?, description=?, status=?, source=?, updated_at=?
                WHERE theme_id=?
                """,
                (
                    name, fields["theme_level"], fields["parent_theme_id"],
                    fields["theme_type"], json.dumps(alias_list, ensure_ascii=False),
                    fields["description"], fields["status"], fields["source"],
                    now, existing["theme_id"],
                ),
            )
            return str(existing["theme_id"])
        conn.execute(
            """
            INSERT INTO theme_master (
              theme_id, theme_name, theme_level, parent_theme_id, theme_type,
              theme_aliases, description, status, source, created_at, updated_at, version
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                theme_id, name, fields["theme_level"], fields["parent_theme_id"],
                fields["theme_type"], json.dumps(alias_list, ensure_ascii=False),
                fields["description"], fields["status"], fields["source"],
                now, now, "1",
            ),
        )
        return theme_id

    @staticmethod
    def _write_alias_index(
        conn: sqlite3.Connection, alias_list: list[str], theme_id: str
    ) -> None:
        for alias in alias_list:
            value = str(alias).strip()
            if not value:
                continue
            conn.execute(
                """
                INSERT INTO theme_alias_index(alias, theme_id) VALUES(?,?)
                ON CONFLICT(alias) DO UPDATE SET theme_id=excluded.theme_id
                """,
                (value, theme_id),
            )
            bare = value.removesuffix("概念")
            if bare and bare != value:
                conn.execute(
                    """
                    INSERT INTO theme_alias_index(alias, theme_id) VALUES(?,?)
                    ON CONFLICT(alias) DO UPDATE SET theme_id=excluded.theme_id
                    """,
                    (bare, theme_id),
                )

    def upsert_theme(
        self,
        theme_name: str,
        *,
        theme_level: str = "L3",
        parent_theme_id: str | None = None,
        theme_type: str = "market",
        aliases: list[str] | None = None,
        source: str = "manual",
        status: str = "active",
        description: str = "",
        theme_id: str | None = None,
    ) -> dict[str, Any]:
        name = normalize_theme_label(theme_name)
        if not name:
            raise ValueError("empty theme_name")
        tid = theme_id or self.resolve_id(name) or stable_theme_id(name)
        now = _now()
        alias_list = list(aliases or [])
        if name not in alias_list:
            alias_list = [name, *alias_list]
        with self._conn() as conn:
            tid = self._write_theme_record(
                conn,
                tid,
                name,
                alias_list,
                now,
                theme_level=theme_level,
                parent_theme_id=parent_theme_id,
                theme_type=theme_type,
                description=description,
                status=status,
                source=source,
            )
            self._write_alias_index(conn, alias_list, tid)
            conn.commit()
        out = self.get(tid)
        assert out is not None
        return out

    def resolve_id(self, name: str) -> str | None:
        lab = normalize_theme_label(name)
        if not lab:
            return None
        with self._conn() as conn:
            row = conn.execute(
                "SELECT theme_id FROM theme_alias_index WHERE alias=?",
                (lab,),
            ).fetchone()
            if row:
                return str(row["theme_id"])
            row = conn.execute(
                "SELECT theme_id FROM theme_master WHERE theme_name=?",
                (lab,),
            ).fetchone()
            return str(row["theme_id"]) if row else None

    def resolve(self, name: str) -> dict[str, Any] | None:
        tid = self.resolve_id(name)
        return self.get(tid) if tid else None

    def get(self, theme_id: str) -> dict[str, Any] | None:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM theme_master WHERE theme_id=?",
                (theme_id,),
            ).fetchone()
            return _row_to_dict(row)

    def list_themes(
        self, *, status: str | None = "active", limit: int = 500
    ) -> list[dict[str, Any]]:
        limit = max(1, min(2000, int(limit)))
        with self._conn() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM theme_master WHERE status=? ORDER BY theme_name LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM theme_master ORDER BY theme_name LIMIT ?",
                    (limit,),
                ).fetchall()
        return [_row_to_dict(r) for r in rows if r]

    def seed_from_alias_json(self, path: str | Path | None = None) -> dict[str, Any]:
        """用 theme_alias.json 规范名播种；已存在则只补别名索引。"""
        amap = load_alias_map(str(path) if path else None)
        # 规范名集合 = alias map 的 values + keys 归一
        names: set[str] = set()
        for k, v in amap.items():
            names.add(normalize_theme_label(v))
            names.add(normalize_theme_label(k))
        # 也读 JSON 原始 values
        fp = Path(path) if path else _ALIAS_JSON
        if fp.is_file():
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
                for v in (raw.get("aliases") or {}).values():
                    names.add(normalize_theme_label(str(v)))
            except Exception:
                pass
        names.discard("")
        created = 0
        updated = 0
        for name in sorted(names):
            before = self.resolve_id(name)
            aliases = [
                k for k, v in amap.items() if normalize_theme_label(v) == name
            ]
            self.upsert_theme(
                name,
                theme_level="L3",
                aliases=aliases,
                source="theme_alias.json",
            )
            if before is None:
                created += 1
            else:
                updated += 1
        cov = self.alias_coverage_report(path=path)
        return {
            "ok": True,
            "canonical_n": len(names),
            "created": created,
            "updated": updated,
            "db": str(self.path),
            "coverage": cov,
        }

    def alias_coverage_report(
        self, path: str | Path | None = None
    ) -> dict[str, Any]:
        """别名表 → theme_id 覆盖率（KEEP_AND_EXTEND 验收）。"""
        amap = load_alias_map(str(path) if path else None)
        resolved: list[dict[str, str]] = []
        unresolved: list[dict[str, str]] = []
        seen_alias: set[str] = set()
        for alias, canonical in sorted(amap.items(), key=lambda x: x[0]):
            a = str(alias).strip()
            if not a or a in seen_alias:
                continue
            seen_alias.add(a)
            tid = self.resolve_id(a) or self.resolve_id(str(canonical))
            row = {
                "alias": a,
                "canonical": str(canonical),
                "theme_id": tid or "",
            }
            if tid:
                resolved.append(row)
            else:
                unresolved.append(row)
        # 规范名本身也要能解析
        canon_missing = [
            canon
            for canon in sorted({str(v).strip() for v in amap.values() if v})
            if not self.resolve_id(canon)
        ]
        master_n = len(self.list_themes(status=None, limit=2000))
        alias_n = len(seen_alias)
        resolved_n = len(resolved)
        coverage_pct = round(100.0 * resolved_n / alias_n, 2) if alias_n else 100.0
        return {
            "ok": len(unresolved) == 0 and len(canon_missing) == 0,
            "alias_n": alias_n,
            "resolved_n": resolved_n,
            "unresolved_n": len(unresolved),
            "coverage_pct": coverage_pct,
            "canonical_missing_n": len(canon_missing),
            "canonical_missing": canon_missing[:30],
            "unresolved": unresolved[:50],
            "master_n": master_n,
            "rule_version": "alias-theme-id-coverage-2026.12",
        }

    @staticmethod
    def _normalize_alias_mappings(
        mappings: dict[str, str] | list[dict[str, str]],
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        pairs = []
        if isinstance(mappings, dict):
            pairs = [(str(k).strip(), str(v).strip()) for k, v in mappings.items()]
        else:
            for row in mappings or []:
                if not isinstance(row, dict):
                    continue
                alias = str(row.get("alias") or row.get("from") or "").strip()
                canonical = str(
                    row.get("canonical") or row.get("to") or row.get("theme_name") or ""
                ).strip()
                pairs.append((alias, canonical))
        accepted = []
        rejected = []
        for alias, canonical in pairs:
            if not alias or not canonical or alias.startswith("_"):
                rejected.append({"alias": alias, "canonical": canonical, "reason": "invalid"})
                continue
            accepted.append(
                {
                    "alias": alias,
                    "canonical": normalize_theme_label(canonical) or canonical,
                }
            )
        return accepted, rejected

    def _persist_aliases_if_needed(
        self,
        accepted: list[dict[str, str]],
        path: Path,
        persist: bool,
        confirm: str | None,
    ) -> tuple[bool, str, dict[str, Any] | None]:
        if not persist:
            return False, "", None
        if str(confirm or "").strip() != _ALIAS_PERSIST_CONFIRM:
            return False, "", {
                "ok": False,
                "error": "confirm_required",
                "hint": '落盘请传 confirm="ALIAS"；仅更新索引可 persist=false',
                "accepted": accepted,
                "persisted": False,
            }
        backup = self._persist_alias_json(accepted, path)
        clear_alias_map_cache()
        return True, backup, None

    def _upsert_canonical_aliases(
        self, accepted: list[dict[str, str]]
    ) -> list[dict[str, Any]]:
        by_canon: dict[str, list[str]] = {}
        for row in accepted:
            by_canon.setdefault(row["canonical"], []).append(row["alias"])
        upserted = []
        for canonical, aliases in sorted(by_canon.items()):
            existing = self.resolve(canonical)
            previous = list((existing or {}).get("theme_aliases") or [])
            merged = list(dict.fromkeys([*previous, canonical, *aliases]))
            hit = self.upsert_theme(
                canonical,
                aliases=merged,
                source="alias_ops",
                theme_level=(existing or {}).get("theme_level") or "L3",
            )
            upserted.append(
                {
                    "theme_id": hit.get("theme_id"),
                    "theme_name": hit.get("theme_name"),
                    "aliases_added": aliases,
                }
            )
        return upserted


    def register_aliases(
        self,
        mappings: dict[str, str] | list[dict[str, str]],
        *,
        persist: bool = False,
        confirm: str | None = None,
        path: str | Path | None = None,
        reseed: bool = True,
    ) -> dict[str, Any]:
        """运营扩容：登记别名→规范名，更新主数据索引；可选落盘 theme_alias.json。

        persist=True 时须 confirm=ALIAS，并先写 .bak 备份。
        """
        accepted, rejected = self._normalize_alias_mappings(mappings)

        if not accepted:
            return {
                "ok": False,
                "error": "no_valid_mappings",
                "accepted": [],
                "rejected": rejected,
            }

        fp = Path(path) if path else _ALIAS_JSON
        persisted, backup_path, error = self._persist_aliases_if_needed(
            accepted, fp, persist, confirm
        )
        if error:
            return {**error, "rejected": rejected}

        # 主数据：按规范名 upsert，挂上全部别名
        upserted = self._upsert_canonical_aliases(accepted)

        seed_out = None
        if reseed and persisted:
            seed_out = self.seed_from_alias_json(path=fp)
        coverage = self.alias_coverage_report(path=fp if fp.is_file() else None)
        return {
            "ok": True,
            "accepted_n": len(accepted),
            "rejected_n": len(rejected),
            "accepted": accepted,
            "rejected": rejected,
            "upserted": upserted,
            "persisted": persisted,
            "backup_path": backup_path,
            "alias_json": str(fp) if persisted else "",
            "seed": seed_out,
            "coverage": coverage,
            "rule_version": "alias-ops-expand-2026.12",
        }

    def _persist_alias_json(
        self, accepted: list[dict[str, str]], fp: Path
    ) -> str:
        """合并写入 theme_alias.json，返回备份路径。"""
        fp.parent.mkdir(parents=True, exist_ok=True)
        raw: dict[str, Any] = {"_comment": "别名 → 规范题材名（ThemeNode）。", "aliases": {}}
        if fp.is_file():
            try:
                loaded = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw = loaded
                    raw.setdefault("aliases", {})
            except Exception:
                pass
        aliases = dict(raw.get("aliases") or {})
        for row in accepted:
            aliases[row["alias"]] = row["canonical"]
        raw["aliases"] = dict(sorted(aliases.items(), key=lambda x: x[0]))
        bak = ""
        if fp.is_file():
            bak = str(fp) + ".bak"
            Path(bak).write_text(fp.read_text(encoding="utf-8"), encoding="utf-8")
        fp.write_text(
            json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return bak


def get_default_store() -> ThemeMasterStore:
    return ThemeMasterStore()
