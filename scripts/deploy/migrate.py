#!/usr/bin/env python3
"""Apply pending database migrations for a deployment.

Resolution order:

1. ``alembic.ini`` exists -> ``alembic upgrade head``.
2. ``--database-url`` **and** ``--allow-sql-init`` -> apply
   ``database/init-multi-tenant.sql`` through ``psql`` (the file uses
   ``CREATE TABLE IF NOT EXISTS`` but plain ``CREATE INDEX``, so it is opt-in).
3. Otherwise -> no-op with guidance (exit 0).

Exit code 0 means "schema is current or there is nothing to apply", which is
what the deploy chain relies on.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SQL_INIT = "database/init-multi-tenant.sql"


def plan_migration(
    *,
    database_url: str | None = None,
    allow_sql_init: bool = False,
) -> dict:
    """Return ``{"action": ..., "cmd": [...], "reason": ...}``."""
    if (ROOT / "alembic.ini").exists():
        return {
            "action": "alembic",
            "cmd": ["alembic", "upgrade", "head"],
            "reason": "alembic.ini found",
        }

    sql_path = ROOT / SQL_INIT
    if database_url and allow_sql_init and sql_path.exists():
        return {
            "action": "sql-init",
            "cmd": ["psql", database_url, "-v", "ON_ERROR_STOP=1", "-f", SQL_INIT],
            "reason": "opt-in SQL bootstrap",
        }

    reason = "no migration tooling configured"
    if database_url and not allow_sql_init and sql_path.exists():
        reason = (
            f"{SQL_INIT} exists but is not idempotent for indexes; "
            "pass --allow-sql-init to apply it"
        )
    return {"action": "none", "cmd": [], "reason": reason}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply deployment migrations")
    parser.add_argument("--env", default="staging")
    parser.add_argument("--database-url", default=os.environ.get("DATABASE_URL"))
    parser.add_argument("--allow-sql-init", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    plan = plan_migration(
        database_url=args.database_url,
        allow_sql_init=args.allow_sql_init,
    )
    print(f"[migrate] env={args.env} action={plan['action']} ({plan['reason']})")

    if plan["action"] == "none" or args.dry_run:
        if plan["cmd"]:
            print("[migrate] would run: " + " ".join(plan["cmd"]))
        return 0

    try:
        return subprocess.call(plan["cmd"], cwd=str(ROOT))
    except FileNotFoundError as exc:
        print(f"[migrate] tool missing: {exc}", file=sys.stderr)
        return 127


if __name__ == "__main__":
    raise SystemExit(main())
