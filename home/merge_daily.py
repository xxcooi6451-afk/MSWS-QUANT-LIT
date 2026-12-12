"""每日增量合并器 (P0-1) —— 把 17:00 下载的当日板块数据自动并入主链路

解决评审 C-1 增量缺口: 每日下载只落盘 data/sectors/*.json,
主 CSV(sector_history_all.csv) 与 history/daily 快照无法自动吃到新交易日。

用法:
  python merge_daily.py              # 预览(dry-run): 只打印合并计划, 不写任何文件
  python merge_daily.py --apply      # 实际写入 (自动备份主 CSV)
  python merge_daily.py --apply --no-backup   # 跳过备份
  python merge_daily.py --apply --force      # 越过全零护栏(接口降级日)

设计契约 (对齐 rebuild_history.py 与 2026-09 评审报告):
  1. 幂等自愈: 主 CSV 自身即账本, 按 (trade_date, code) 差集补缺;
     重复运行无副作用, append 中断后重跑自动补齐 (pending 账本留痕审计)
  2. 对齐按内容 trade_date 而非文件名 (周末运行的文件内含上一交易日数据 → 归并到真实日期)
  3. 精确正则匹配 industry_/concept_ 文件, 排除 concept_top_* (L3 个股) 与 boards_* (映射)
  4. 板块 name/type 继承主 CSV; 新板块按文件来源推导 (行业/概念)
  5. 全零护栏: 当日 amount 与资金流全部为 0 视为接口降级 → 拒绝合并 (--force 可越过)
  6. 原子写: daily 快照 tmp+os.replace; 主 CSV 纯 append, 不重写全文件
  7. 下线板块: DELISTED 集合中 trade_date > DELIST_CUT 的记录视为接口残留, 拒绝并入
"""
import argparse
import csv
import datetime
import json
import re
import shutil
from pathlib import Path

# 单一权威目录：home/data/sectors（与 update_sectors 输出、n_pattern 读取一致）
BASE = str(Path(__file__).resolve().parent.parent / 'home' / 'data' / 'sectors')
HIST = str(Path(BASE) / 'history')
DAILY = str(Path(HIST) / 'daily')
MAIN_CSV = str(Path(HIST) / 'sector_history_all.csv')
STATUS_FP = str(Path(BASE) / 'status.json')
PENDING_FP = str(Path(HIST) / '_merge_daily_pending.json')

# 与 rebuild_history.py 保持一致的时间敏感常量 (P2 计划外置到 boards_meta.json)
DELISTED = {'BK0427','BK0433','BK0436','BK0437','BK0438','BK0456','BK0458',
            'BK0464','BK0478','BK0479','BK0486','BK0728','BK1035'}
DELIST_CUT = '2026-09-14'

FIELDS = ['date', 'code', 'name', 'type', 'pct', 'amount', 'turnover',
          'up_count', 'down_count', 'net_inflow', 'inflow_ratio',
          'super_inflow', 'super_ratio', 'big_inflow', 'big_ratio',
          'mid_inflow', 'mid_ratio', 'small_inflow', 'small_ratio',
          'lead_stock', 'lead_pct']

FILE_RE = re.compile(r'^(industry|concept)_(\d{8})\.json$')
DATE_RE = re.compile(r'^\d{4}-\d{2}-\d{2}$')


def fnum(x):
    try:
        v = float(x)
    except Exception:
        return 0.0
    else:
        return 0.0 if v != v else v  # NaN → 0


def fcount(x):
    """涨跌家数列在主 CSV 中为整数字面量"""
    try:
        return int(fnum(x))
    except Exception:
        return 0


def load_csv_state():
    """一次全扫主 CSV → ({date: set(code)}, {code: (name, type)}, 总行数, 坏行数)"""
    have, meta = {}, {}
    n = bad = 0
    with Path(MAIN_CSV).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.reader(f):
            if not row or row[0] == 'date':
                continue
            n += 1
            if len(row) != len(FIELDS):
                bad += 1
                continue
            have.setdefault(row[0], set()).add(row[1])
            if row[1].startswith('BK'):
                meta[row[1]] = (row[2], row[3])
    return have, meta, n, bad


def scan_downloads():
    """扫描每日下载 → {trade_date: {'industry': {code: item}, 'concept': {...}, 'files': {src: 文件名}}}
    按 (来源, 文件名日期) 升序处理, 同一 trade_date 的重复文件以最新一份为准"""
    out = {}
    for path in sorted(Path(BASE).iterdir(), key=lambda item: item.name):
        name = path.name
        m = FILE_RE.match(name)
        if not m:
            continue
        try:
            with path.open(encoding='utf-8') as f:
                d = json.load(f)
        except Exception as e:
            print(f'  [跳过] {name} 读取失败: {e}', flush=True)
            continue
        dt, items = d.get('trade_date'), d.get('items') or []
        if not dt or not DATE_RE.match(str(dt)) or not items:
            continue
        slot = out.setdefault(dt, {'industry': {}, 'concept': {}, 'files': {}})
        slot[m.group(1)] = {it.get('code'): it for it in items if it.get('code')}
        slot['files'][m.group(1)] = name
    return out


def build_row(dt, code, item, src, meta):
    """下载 item(22 字段, 无 date/type) → 主 CSV 21 字段行; 无源字段按主链路默认填 0"""
    if code in meta:
        name, btype = meta[code]
    else:
        name, btype = str(item.get('name') or code), ('行业' if src == 'industry' else '概念')
    return [dt, code, name, btype,
            fnum(item.get('pct')), fnum(item.get('amount')), fnum(item.get('turnover')),
            fcount(item.get('up_count')), fcount(item.get('down_count')),
            fnum(item.get('net_inflow')), fnum(item.get('inflow_ratio')),
            fnum(item.get('super_inflow')), fnum(item.get('super_ratio')),
            fnum(item.get('big_inflow')), fnum(item.get('big_ratio')),
            fnum(item.get('mid_inflow')), fnum(item.get('mid_ratio')),
            fnum(item.get('small_inflow')), fnum(item.get('small_ratio')),
            str(item.get('lead_stock') or ''), fnum(item.get('lead_pct'))]


def all_zero_guard(items):
    """全零护栏: 当日所有板块 amount 与 net_inflow 同时为 0 → 判为接口降级"""
    for it in items:
        if fnum(it.get('amount')) != 0.0 or fnum(it.get('net_inflow')) != 0.0:
            return False
    return True


def write_daily(dt, items_by_code, merge_existing):
    """原子写 daily/YYYYMMDD.json; merge_existing=True 时与既有快照按 code 合并去重"""
    fp = Path(DAILY) / (dt.replace('-', '') + '.json')
    if merge_existing and fp.exists():
        try:
            with fp.open(encoding='utf-8') as f:
                old = json.load(f)
            if isinstance(old, dict) and old.get('trade_date') == dt:
                for it in (old.get('items') or []):
                    c = it.get('code')
                    if c and c not in items_by_code:
                        items_by_code[c] = it
        except Exception as e:
            print(f'  [警告] {fp} 读取失败({e}), 将整体重写', flush=True)
    lst = sorted(items_by_code.values(), key=lambda x: -fnum(x.get('pct')))
    tmp = fp.with_name(fp.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump({'trade_date': dt, 'items': lst}, f, ensure_ascii=False)
    tmp.replace(fp)
    return str(fp), len(lst)


def check_pending():
    """上次 --apply 的留痕账本: 存在则说明曾中断, 差集机制可自愈, 这里仅审计提示"""
    if not Path(PENDING_FP).exists():
        return
    try:
        with Path(PENDING_FP).open(encoding='utf-8') as f:
            pend = json.load(f)
        print(
            f'[账本] 检测到上次运行留痕: {PENDING_FP} '
            f'({len(pend.get("dates") or [])} 天, 时间 {pend.get("time")}) —— '
            '差集机制会自动补齐缺失行'
        )
    except Exception:
        print(f'[账本] {PENDING_FP} 存在但不可读, 建议人工检查')


def parse_args():
    parser = argparse.ArgumentParser(
        description='每日增量合并: data/sectors 下载 → 主CSV + daily 快照')
    parser.add_argument('--apply', action='store_true', help='实际写入 (默认仅预览)')
    parser.add_argument('--force', action='store_true', help='越过全零护栏')
    parser.add_argument('--no-backup', action='store_true', help='跳过主 CSV 备份')
    return parser.parse_args()


def print_download_status():
    try:
        with Path(STATUS_FP).open(encoding='utf-8') as handle:
            status = json.load(handle)
        print(
            f'下载侧 status: ok={status.get("ok")}, '
            f'trade_date={status.get("trade_date")}, '
            f'l1/l2/l3={status.get("l1_count")}/'
            f'{status.get("l2_count")}/{status.get("l3_count")}'
        )
    except Exception:
        pass


def expected_items(slot, trade_date):
    expected = {}
    delisted_count = 0
    for source in ('industry', 'concept'):
        for code, item in slot[source].items():
            if code in DELISTED and trade_date > DELIST_CUT:
                delisted_count += 1
                continue
            if code not in expected:
                expected[code] = (source, item)
    return expected, delisted_count


def plan_trade_date(trade_date, slot, have, meta, force):
    expected, delisted_count = expected_items(slot, trade_date)
    existing = have.get(trade_date, set())
    missing = sorted(set(expected) - existing)
    if expected.keys() <= existing and not missing:
        state = '完整'
    else:
        state = f'CSV缺 {len(missing)}/{len(expected)} 行'
    new_boards = [code for code in missing if code not in meta]
    zero = all_zero_guard([item for _, item in expected.values()])
    daily_path = Path(DAILY) / (trade_date.replace('-', '') + '.json')
    daily_missing = not daily_path.exists()
    print(
        f'{trade_date}  预期 {len(expected)} 板块 | 主CSV: {state} | '
        f'新板块 {len(new_boards)} | 下线拦截 {delisted_count} | '
        f'daily {"缺" if daily_missing else "在"}'
        f'{"  ← 全零护栏触发!" if zero else ""}'
    )
    if new_boards:
        suffix = ' ...' if len(new_boards) > 8 else ''
        print(f'    新板块: {", ".join(new_boards[:8])}{suffix}')
    if zero and not force:
        print('    [拒绝] 当日 amount/资金流全 0, 判为接口降级 (--force 可越过)')
        return None
    if not missing and not daily_missing:
        return None
    return trade_date, expected, missing, daily_missing


def build_plans(scans, have, meta, force):
    plans = []
    for trade_date in sorted(scans):
        plan = plan_trade_date(
            trade_date, scans[trade_date], have, meta, force
        )
        if plan is not None:
            plans.append(plan)
    return plans


def backup_main_csv():
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    backup = MAIN_CSV.replace('.csv', f'_backup_{stamp}.csv')
    shutil.copy2(MAIN_CSV, backup)
    print(f'\n备份主CSV -> {backup}')


def write_pending_ledger(plans):
    payload = {
        'time': datetime.datetime.now().isoformat(timespec='seconds'),
        'dates': [plan[0] for plan in plans],
    }
    with Path(PENDING_FP).open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False)


def append_missing_rows(trade_date, expected, missing, meta):
    rows = [
        build_row(trade_date, code, expected[code][1], expected[code][0], meta)
        for code in sorted(missing)
    ]
    with Path(MAIN_CSV).open('a', encoding='utf-8', newline='') as handle:
        csv.writer(handle).writerows(rows)
    return len(rows)


def write_daily_snapshot(trade_date, expected, missing, daily_missing, meta):
    items_by_code = {
        code: dict(zip(FIELDS, build_row(trade_date, code, item, source, meta), strict=False))
        for code, (source, item) in expected.items()
    }
    merge_existing = bool(missing) and not daily_missing
    path, count = write_daily(
        trade_date, items_by_code, merge_existing=merge_existing
    )
    print(f'  {trade_date}: append {len(missing)} 行, daily 快照 {count} 条 -> {path}')


def apply_plans(plans, meta):
    appended = snapshots = 0
    for trade_date, expected, missing, daily_missing in plans:
        if missing:
            appended += append_missing_rows(trade_date, expected, missing, meta)
        if missing or daily_missing:
            write_daily_snapshot(
                trade_date, expected, missing, daily_missing, meta
            )
            snapshots += 1
    return appended, snapshots


def main():
    args = parse_args()
    if not Path(MAIN_CSV).exists():
        raise SystemExit(f'主CSV不存在: {MAIN_CSV}')
    check_pending()

    have, meta, row_count, bad_rows = load_csv_state()
    print(f'主CSV: {row_count} 行数据, {len(have)} 个日期, {len(meta)} 个板块')
    if bad_rows:
        print(
            f'[严重] 主CSV存在 {bad_rows} 行字段数异常'
            '(可能上次写入中断), apply 模式将拒绝写入'
        )
        if args.apply:
            raise SystemExit(1)
    print_download_status()

    scans = scan_downloads()
    if not scans:
        print('下载目录无待处理文件, 结束')
        return
    print(f'下载目录: {len(scans)} 个交易日待核对 (按内容 trade_date 归并)\n')

    plans = build_plans(scans, have, meta, args.force)
    if not plans:
        print('\n无需合并: 主CSV与daily快照均已是最新')
        return
    if not args.apply:
        print(f'\n[dry-run] 预览完成, 共 {len(plans)} 个交易日待写入; 加 --apply 执行')
        return

    if not args.no_backup:
        backup_main_csv()
    write_pending_ledger(plans)

    appended, snapshots = apply_plans(plans, meta)
    Path(PENDING_FP).unlink()
    print(
        f'\n完成: append {appended} 行, 写 daily 快照 {snapshots} 个; '
        '重跑一次可验证幂等(应无操作)'
    )


if __name__ == '__main__':
    main()
