"""StockDB 个股资金 -> 通达信概念聚合 -> 东财对账。

示例：
  python scripts/stockdb_theme_fund.py --date 20261119 \
    --stockdb-home "D:/path/to/stockdb"

仅重放已缓存原始数据：
  python scripts/stockdb_theme_fund.py --date 20261119 \
    --input outputs/theme_fund/stockdb_moneyflow_raw_20261119.json \
    --membership-mode current

退出码：0=质量门禁通过；2=报表已生成但门禁未通过；1=执行失败。
无论退出码如何，本脚本都不会修改题材评分或排名。
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from quant.analysis.stockdb_fund_flow import (  # noqa: E402
    SOURCE_STOCKDB,
    StockDBFundFlowError,
    aggregate_tdx_concepts,
    compare_with_em,
    fetch_stockdb_moneyflow,
    load_em_concept_snapshot,
    narrow_concept_slice,
    normalize_stockdb_rows,
    write_json_atomic,
)


def _concept_codes(db_path: Path, kinds: tuple[str, ...] = ("GN", "HY")) -> list[str]:
    """取 GN+HY 成分并集，保证 L1/L2 聚合都有个股资金覆盖。"""
    if not db_path.is_file():
        raise StockDBFundFlowError(f"concept database not found: {db_path}")
    want = tuple(str(k).upper() for k in kinds if k)
    if not want:
        want = ("GN", "HY")
    placeholders = ",".join("?" for _ in want)
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT DISTINCT sc.code FROM stock_concept sc "
            "JOIN concept c ON c.concept_id = sc.concept_id "
            f"WHERE c.kind IN ({placeholders}) ORDER BY sc.code",
            want,
        ).fetchall()
    finally:
        conn.close()
    return [str(row[0]) for row in rows if str(row[0] or "").isdigit()]


def _load_local_rd(home: Path, host: str, port: int) -> Any:
    pybao = home / "pybao"
    if not (pybao / "stockdb.pyd").is_file():
        raise StockDBFundFlowError(f"StockDB SDK not found: {pybao / 'stockdb.pyd'}")
    # 不复制二进制依赖，直接复用用户现有 StockDB 安装。
    sys.path.insert(0, str(pybao))
    try:
        sdk = importlib.import_module("stockdb")
        rd = sdk.init(host=host, port=port, socket_timeout=3)
    except Exception as exc:
        raise StockDBFundFlowError(f"cannot initialize StockDB SDK: {exc}") from exc
    return rd if rd is not None else sdk.rd


def _read_raw_cache(path: Path, trade_date: str) -> tuple[list[dict], dict]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StockDBFundFlowError(f"cannot read raw cache {path}: {exc}") from exc
    if str(payload.get("trade_date") or "")[:10] != trade_date:
        raise StockDBFundFlowError(
            f"raw cache date {payload.get('trade_date')!r} does not match {trade_date}"
        )
    items = payload.get("items")
    if not isinstance(items, list):
        raise StockDBFundFlowError(f"raw cache has no items list: {path}")
    meta = dict(payload.get("fetch_meta") or {})
    meta["replay_from"] = str(path)
    return items, meta


def _stock_quality(rows: list[dict[str, Any]], fetch_meta: dict[str, Any]) -> dict:
    mismatches = 0
    for row in rows:
        tolerance = max(1.0, abs(float(row["net_inflow"])) * 1e-6)
        if abs(float(row["main_force_diff"])) > tolerance:
            mismatches += 1
    requested = int(fetch_meta.get("requested_stocks") or 0)
    return {
        "normalized_stocks": len(rows),
        "requested_stocks": requested,
        "stock_coverage_rate": len(rows) / requested if requested else None,
        "main_not_equal_xl_plus_l_count": mismatches,
        "main_not_equal_xl_plus_l_rate": mismatches / len(rows) if rows else None,
        "note": (
            "StockDB原始主力净额与超大+大分别保留；"
            "不一致不是自动错误，需先确认供应商口径。"
        ),
    }


def _limit_codes(codes: list[str], limit: int | None) -> list[str]:
    if limit is None:
        return codes
    if limit <= 0:
        raise StockDBFundFlowError("max-stocks must be positive")
    return codes[:limit]


def _fetch_live(args: argparse.Namespace, codes: list[str], d8: str) -> tuple:
    if not args.stockdb_home:
        raise StockDBFundFlowError("stockdb-home is required unless --input is used")
    rd = _load_local_rd(Path(args.stockdb_home), args.host, args.port)
    return fetch_stockdb_moneyflow(
        rd,
        codes,
        d8,
        chunk_size=args.chunk_size,
        retries=args.retries,
        request_interval=args.request_interval,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, help="交易日 YYYYMMDD 或 YYYY-MM-DD")
    parser.add_argument("--stockdb-home", default=os.getenv("STOCKDB_HOME", ""))
    parser.add_argument("--host", default=os.getenv("STOCKDB_HOST", "127.0.0.1"))
    parser.add_argument(
        "--port", type=int, default=int(os.getenv("STOCKDB_PORT", "7899"))
    )
    parser.add_argument("--input", help="已缓存的 StockDB 原始 JSON；设置后不请求网络")
    parser.add_argument("--concept-db", default=str(_REPO / "data" / "tdx_concept.db"))
    parser.add_argument(
        "--membership-mode",
        choices=("point_in_time", "current"),
        default="point_in_time",
        help=(
            "TDX 成分口径；默认使用当日快照，current 仅供明确标记的旧研究重放"
        ),
    )
    parser.add_argument("--em-file", help="同日东财 concept_YYYYMMDD.json")
    parser.add_argument("--out-dir", default=str(_REPO / "outputs" / "theme_fund"))
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--request-interval", type=float, default=0.0)
    parser.add_argument(
        "--max-stocks", type=int, help="仅小样本试跑；质量门禁通常会失败"
    )
    parser.add_argument("--min-coverage", type=float, default=0.8)
    parser.add_argument("--min-matches", type=int, default=20)
    parser.add_argument("--min-name-match", type=float, default=0.6)
    parser.add_argument("--min-sign-agree", type=float, default=0.65)
    parser.add_argument("--min-pearson", type=float, default=0.3)
    parser.add_argument("--max-median-log10-ratio", type=float, default=0.7)
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = _parser().parse_args(argv)
    try:
        from quant.analysis.stockdb_fund_flow import _d8, _ymd

        d8 = _d8(args.date)
        trade_date = _ymd(d8)
        out_dir = Path(args.out_dir)
        concept_db = Path(args.concept_db)
        em_file = Path(args.em_file) if args.em_file else (
            _REPO / "home" / "data" / "sectors" / f"concept_{d8}.json"
        )
        codes = _concept_codes(concept_db)
        codes = _limit_codes(codes, args.max_stocks)

        if args.input:
            raw_rows, fetch_meta = _read_raw_cache(Path(args.input), trade_date)
            fetch_meta.setdefault("requested_stocks", len(codes))
        else:
            raw_rows, fetch_meta = _fetch_live(args, codes, d8)

        raw_path = write_json_atomic(
            out_dir / f"stockdb_moneyflow_raw_{d8}.json",
            {
                "trade_date": trade_date,
                "source": SOURCE_STOCKDB,
                "amount_unit": "CNY",
                "fetch_meta": fetch_meta,
                "items": raw_rows,
            },
        )
        stocks = normalize_stockdb_rows(raw_rows, d8)
        stock_quality = _stock_quality(stocks, fetch_meta)
        stock_path = write_json_atomic(
            out_dir / f"stockdb_moneyflow_{d8}.json",
            {
                "trade_date": trade_date,
                "source": SOURCE_STOCKDB,
                "unit": "CNY",
                "fetch_meta": fetch_meta,
                "quality": stock_quality,
                "items": stocks,
            },
        )
        point_in_time = args.membership_mode == "point_in_time"
        membership_condition = (
            "point_in_time_snapshot"
            if point_in_time
            else "conditional_current_membership"
        )

        def _agg_kind(kind: str):
            from quant.data.tdx_concept_store import ConceptSnapshotNotFound

            try:
                items, meta = aggregate_tdx_concepts(
                    stocks,
                    concept_db,
                    d8,
                    kind=kind,
                    point_in_time=point_in_time,
                )
            except ConceptSnapshotNotFound as exc:
                # 无 PIT 快照时降级 current，并显式标记（研究层允许）
                if not point_in_time:
                    raise
                items, meta = aggregate_tdx_concepts(
                    stocks,
                    concept_db,
                    d8,
                    kind=kind,
                    point_in_time=False,
                )
                meta["membership_mode"] = "current"
                meta["membership_degraded_from"] = "point_in_time"
                meta["membership_degrade_reason"] = str(exc)
            meta["research_only"] = True
            meta["membership_condition"] = (
                "point_in_time_snapshot"
                if meta.get("membership_mode") == "point_in_time"
                else "conditional_current_membership"
            )
            return items, meta

        concepts, aggregate_meta = _agg_kind("GN")
        industries, industry_meta = _agg_kind("HY")
        narrow_items = narrow_concept_slice(concepts)

        concept_path = write_json_atomic(
            out_dir / f"stockdb_tdx_concept_{d8}.json",
            {
                "trade_date": trade_date,
                "meta": aggregate_meta,
                "research_only": True,
                "membership_condition": aggregate_meta["membership_condition"],
                "ranking_integration": "disabled",
                "layer": "L2",
                "items": concepts,
            },
        )
        industry_path = write_json_atomic(
            out_dir / f"stockdb_tdx_industry_{d8}.json",
            {
                "trade_date": trade_date,
                "meta": industry_meta,
                "research_only": True,
                "membership_condition": industry_meta["membership_condition"],
                "ranking_integration": "disabled",
                "layer": "L1",
                "items": industries,
            },
        )
        narrow_path = write_json_atomic(
            out_dir / f"stockdb_tdx_concept_narrow_{d8}.json",
            {
                "trade_date": trade_date,
                "meta": {
                    **{k: aggregate_meta.get(k) for k in (
                        "source", "kind", "membership_mode",
                        "direction_schema_version", "multi_membership_overlap",
                    )},
                    "slice": "member_count_5_400",
                    "concept_count": len(narrow_items),
                    "parent_concept_count": len(concepts),
                },
                "research_only": True,
                "membership_condition": aggregate_meta["membership_condition"],
                "ranking_integration": "disabled",
                "layer": "L2_narrow",
                "items": narrow_items,
            },
        )
        from quant.analysis.hotspot_evidence import build_hotspot_evidence
        from quant.data.tdx_concept_store import ConceptSnapshotNotFound

        try:
            evidence = build_hotspot_evidence(stocks, concept_db, d8)
        except ConceptSnapshotNotFound as exc:
            evidence = {
                "trade_date": trade_date,
                "status": "unavailable",
                "view": "tdx_full_membership_evidence",
                "concepts": [],
                "concept_count": 0,
                "warnings": [str(exc)],
                "warning_count": 1,
                "lifecycle": "not_evaluated",
                "tradeability": "not_evaluated",
                "ranking_integration": "disabled",
                "research_only": True,
                "legacy_top20_used": False,
            }
        evidence["ranking_integration"] = "disabled"
        evidence_path = write_json_atomic(
            out_dir / f"stockdb_hotspot_evidence_{d8}.json", evidence
        )

        em_error = None
        if em_file.is_file():
            em_rows = load_em_concept_snapshot(em_file, d8)
        else:
            em_rows = []
            em_error = f"EM snapshot not found: {em_file}"
        report = compare_with_em(
            concepts,
            em_rows,
            d8,
            min_coverage=args.min_coverage,
            min_matches=args.min_matches,
            min_name_match=args.min_name_match,
            min_sign_agree=args.min_sign_agree,
            min_pearson=args.min_pearson,
            max_median_log10_ratio=args.max_median_log10_ratio,
        )
        report["em_file"] = str(em_file)
        report["em_error"] = em_error
        if em_error:
            report["gate_reasons"].append("em_snapshot_missing")
            report["metrics"]["gate_passed"] = False
        report["stock_quality"] = stock_quality
        report["research_only"] = True
        report["membership_mode"] = aggregate_meta.get("membership_mode") or args.membership_mode
        report["membership_condition"] = aggregate_meta["membership_condition"]
        reconcile_path = write_json_atomic(
            out_dir / f"stockdb_em_reconcile_{d8}.json", report
        )
        summary = {
            "ok": True,
            "trade_date": trade_date,
            "stock_quality": stock_quality,
            "aggregate": aggregate_meta,
            "aggregate_industry": industry_meta,
            "metrics": report["metrics"],
            "gate_reasons": report["gate_reasons"],
            "research_only": True,
            "membership_condition": aggregate_meta["membership_condition"],
            "ranking_integration": "disabled",
            "outputs": {
                "raw": str(raw_path),
                "stocks": str(stock_path),
                "concepts": str(concept_path),
                "industries": str(industry_path),
                "concepts_narrow": str(narrow_path),
                "hotspot_evidence": str(evidence_path),
                "reconcile": str(reconcile_path),
            },
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if report["metrics"]["gate_passed"] else 2
    except Exception as exc:
        print(json.dumps({
            "ok": False,
            "error": str(exc),
            "ranking_integration": "disabled",
        }, ensure_ascii=False, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
