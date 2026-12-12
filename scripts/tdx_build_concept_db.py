#!/usr/bin/env python3
"""从通达信本地挖掘个股↔概念映射，写入 SQLite，并可选导入涨停事件。

用法：
  python scripts/tdx_build_concept_db.py --tdx D:/tdx --db data/tdx_concept.db
  python scripts/tdx_build_concept_db.py --ingest-zt <lianban_ladder_range.csv>
  python scripts/tdx_build_concept_db.py --query-code 002685 \
    --from-date 2026-10-19 --to-date 2026-11-17
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quant.data.tdx_concept_store import (  # noqa: E402
    ConceptSnapshotNotFound,
    TdxConceptStore,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="通达信个股-概念数据库")
    ap.add_argument("--tdx", default=r"D:\tdx")
    ap.add_argument("--db", default=str(ROOT / "data" / "tdx_concept.db"))
    ap.add_argument("--rebuild", action="store_true", help="从 TDX 全量重建映射")
    ap.add_argument("--ingest-zt", default="", help="导入涨停 CSV（可多次）")
    ap.add_argument("--query-code", default="", help="查询个股概念 + 涨停概率")
    ap.add_argument("--from-date", default="2026-10-19")
    ap.add_argument("--to-date", default="2026-11-17")
    ap.add_argument("--top-concepts", type=int, default=20)
    ap.add_argument(
        "--skip-top-concepts",
        action="store_true",
        help="重建/导入后不计算附加历史 Top 榜",
    )
    ap.add_argument(
        "--membership-mode",
        choices=("point_in_time", "current"),
        default="point_in_time",
        help="历史成分模式；current 仅用于明确兼容当前视图",
    )
    args = ap.parse_args(argv)

    # 默认：未指定动作则 rebuild
    do_rebuild = args.rebuild or (
        not args.ingest_zt and not args.query_code
    )

    with TdxConceptStore(args.db) as store:
        if do_rebuild:
            print(f"[rebuild] tdx={args.tdx} -> {args.db}")
            stats = store.rebuild_from_tdx(args.tdx)
            print(
                f"  stocks={stats['stocks']} concepts={stats['concepts']} "
                f"memberships={stats['memberships']}"
            )
            print(
                f"  snapshot={stats['snapshot_id']} "
                f"created={stats['snapshot_created']}"
            )
            # 按 kind 汇总
            rows = store.conn.execute(
                "SELECT kind, COUNT(*) n, SUM(member_count) m "
                "FROM concept GROUP BY kind ORDER BY kind"
            ).fetchall()
            for r in rows:
                print(f"  kind={r['kind']}: concepts={r['n']} member_slots={r['m']}")

        if args.ingest_zt:
            n = store.ingest_zt_csv(args.ingest_zt)
            print(
                f"[ingest-zt] {args.ingest_zt} -> {n} rows; "
                f"total={store.count_zt_events()}"
            )

        if args.query_code:
            code = args.query_code
            try:
                if args.membership_mode == "point_in_time":
                    concepts = store.concepts_of_at(
                        code, args.to_date, kinds=["GN"]
                    )
                else:
                    concepts = store.concepts_of(code, kinds=["GN"])
                print(
                    f"\n[concepts] {code} GN={len(concepts)} "
                    f"membership={args.membership_mode} as_of={args.to_date}"
                )
                for c in concepts[:30]:
                    print(
                        f"  {c['concept_id']}  {c['name']} "
                        f"members={c['member_count']}"
                    )
                if store.count_zt_events() == 0:
                    print("(无涨停事件；请先 --ingest-zt)")
                else:
                    prob = store.stock_zt_probability(
                        code,
                        start=args.from_date,
                        end=args.to_date,
                        kind="GN",
                        membership_mode=args.membership_mode,
                    )
                    print(json.dumps(prob, ensure_ascii=False, indent=2))
            except ConceptSnapshotNotFound as exc:
                print(f"FAIL: {exc}")
                return 2

        if (
            not args.skip_top_concepts
            and not args.query_code
            and store.count_zt_events() > 0
        ):
            try:
                hits = store.concept_zt_rates(
                    start=args.from_date,
                    end=args.to_date,
                    kind="GN",
                    membership_mode=args.membership_mode,
                )[: args.top_concepts]
            except ConceptSnapshotNotFound as exc:
                print(f"FAIL: {exc}")
                return 2
            print(
                f"\n[top concepts by zt_rate] {args.from_date}~{args.to_date} "
                f"membership={args.membership_mode}"
            )
            for h in hits:
                print(
                    f"  {h.zt_rate:6.2%}  days={h.zt_days}/{h.trade_days}  "
                    f"n={h.member_count:<4}  {h.name}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
