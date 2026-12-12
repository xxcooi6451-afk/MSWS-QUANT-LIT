"""P1 一次性回填脚本：存量 pit_record.available_time 派生补齐（审计 Finding-1 遗留）。

回填范围（严格收敛，绝不触碰不该动的行）：
  announcement_time 非空  AND  (available_time IS NULL OR available_time = '')
即"有公告但缺 available"。REALTIME（双空）行跳过；已有显式 available 的行跳过。

派生规则复用 PR-05b 的 derive_available_time + TradeCalendar（A 股日历）：
  时段内公告 → 当日 15:00；收盘后/非交易日 → 次一交易日 09:00。
与 append 路径完全一致——先回填，后新旧数据同规则。

用法：
  python scripts/backfill_pit_available_time.py --db deploy/backtest.db --dry-run
  python scripts/backfill_pit_available_time.py --db deploy/backtest.db
  python scripts/backfill_pit_available_time.py --db X --calendar-json holidays.json
退出码：0 成功（含 dry-run）；1 参数/文件错误；2 有条目派生失败（绝不半写入）。
"""
import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from quant.store.pit_store import derive_available_time  # noqa: E402
from quant.store.trade_calendar import DEFAULT_CN_CALENDAR, TradeCalendar  # noqa: E402

DEFAULT_DB = ROOT / "deploy" / "backtest.db"

_SELECT_SQL = (
    "SELECT record_id, entity_id, observation_time, announcement_time "
    "FROM pit_record "
    "WHERE announcement_time IS NOT NULL AND announcement_time != '' "
    "  AND (available_time IS NULL OR available_time = '')"
)
_UPDATE_SQL = "UPDATE pit_record SET available_time = ? WHERE record_id = ?"


def backfill(db_path, calendar=None, dry_run=False):
    """回填主逻辑。返回统计 dict：scanned / updated / failed（dry-run 时 updated 为应改数）。"""
    calendar = calendar or DEFAULT_CN_CALENDAR
    conn = sqlite3.connect(str(db_path))
    try:
        has_table = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pit_record'"
        ).fetchone()
        if not has_table:
            return {"scanned": 0, "updated": 0, "failed": 0, "failures": [],
                    "dry_run": dry_run, "no_table": True}
        rows = conn.execute(_SELECT_SQL).fetchall()
        plan = []
        failed = []
        for record_id, entity_id, observation_time, announcement in rows:
            try:
                derived = derive_available_time(announcement, calendar)
            except (ValueError, TypeError) as exc:
                failed.append((record_id, entity_id, str(exc)))
                continue
            plan.append((derived.isoformat(sep=" "), record_id,
                         entity_id, observation_time, announcement))
        stats = {"scanned": len(rows), "updated": 0, "failed": len(failed),
                 "failures": failed, "dry_run": dry_run}
        if dry_run or failed or not plan:
            return stats
        with conn:  # 单事务提交，失败自动回滚
            for available, record_id, *_ in plan:
                conn.execute(_UPDATE_SQL, (available, record_id))
        stats["updated"] = len(plan)
        return stats
    finally:
        conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="回填 pit_record.available_time（PR-05b 后续）")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite 库路径（默认 deploy/backtest.db）")
    parser.add_argument("--calendar-json", default=None,
                        help="自定义节假日 JSON：{\"holidays\": [\"YYYY-MM-DD\", ...]}")
    parser.add_argument("--dry-run", action="store_true", help="只扫描报告，不写库")
    args = parser.parse_args(argv)

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"[ALERT] 数据库不存在: {db_path}")
        return 1
    calendar = TradeCalendar.from_json(args.calendar_json) if args.calendar_json \
        else DEFAULT_CN_CALENDAR
    stats = backfill(db_path, calendar, dry_run=args.dry_run)

    mode = "DRY-RUN" if args.dry_run else "EXECUTE"
    if stats.pop("no_table", False):
        print(f"[OK] {db_path} 无 pit_record 表，无需回填")
        return 0
    print(f"[{mode}] 扫描出待回填 {stats['scanned']} 条")
    for record_id, entity_id, err in stats["failures"]:
        print(f"[ALERT] 派生失败 record_id={record_id} entity={entity_id}: {err}")
    if stats["failed"]:
        print(f"[ALERT] {stats['failed']} 条派生失败，未写入任何数据（拒绝半回填）")
        return 2
    verb = "将回填" if args.dry_run else "已回填"
    print(f"[OK] {verb} {stats['scanned'] if args.dry_run else stats['updated']} 条")
    return 0


if __name__ == "__main__":
    sys.exit(main())
