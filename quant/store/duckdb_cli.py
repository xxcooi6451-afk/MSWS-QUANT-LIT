"""M6 CLI：legacy runs JSON 目录导入 DuckDB。

用法:
    python -m quant.store.duckdb_cli <runs_dir> [--db runs.duckdb]
"""
from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m quant.store.duckdb_cli",
        description="M6: 将 legacy runs JSON 目录导入 DuckDB",
    )
    parser.add_argument("runs_dir", help="legacy runs JSON 目录（deploy/runs）")
    parser.add_argument("--db", default="runs.duckdb",
                        help="DuckDB 文件路径（默认 runs.duckdb）")
    args = parser.parse_args(argv)

    from quant.store.duckdb_store import DuckRunStore
    store = DuckRunStore(args.db)
    n, skipped = store.ingest_legacy_dir(args.runs_dir)
    print(f"imported={n} skipped={skipped} -> {args.db}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
