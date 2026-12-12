#!/usr/bin/env python3
"""板块/概念历史数据回采 (2020-01-01 起) —— P0-2 安全改造版
数据源:
  A. push2his 板块指数日K线: 涨跌幅/成交额/换手率 (行业+概念全历史)
  B. RPT_INDUSTRY_FUNDFLOW 行业资金流全历史 (2021-11-01 起, 超大/大/中/小单 金额+占比)
缺失板块/缺失字段一律 0 填充。
输出 (--rebuild-csv 模式):
  data/sectors/history/sector_history_all.csv   汇总CSV (date, code, name, type, ...)
  data/sectors/history/daily/YYYYMMDD.json      每日快照 {trade_date, items:[...]}
运行模式 (默认拒绝运行, 防止误触全量重建覆盖主 CSV):
  --kline-only            安全增量: 仅刷新 THS K线缓存 (_cache_kline/, hotspot/n_pattern 依赖)
  --rebuild-csv [--yes]    显式全量重建 (交互确认 + 自动备份原 CSV + 规模护栏)
  日常增量合并请改用 home/merge_daily.py --apply (daily_scheduler step2 已改接)。
"""
import csv
import difflib
import json
import re as _re
import shutil
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

BASE_DIR = str(Path(__file__).resolve().parent)
DEPLOY_DIR = str(Path(BASE_DIR).parent)
# 单一权威目录：home/data/sectors（与 update_sectors 输出、n_pattern 读取一致）
OUT_DIR = str(Path(DEPLOY_DIR) / 'home' / 'data' / 'sectors' / 'history')
DAILY_DIR = str(Path(OUT_DIR) / 'daily')
SECTOR_DIR = str(Path(DEPLOY_DIR) / 'home' / 'data' / 'sectors')
Path(DAILY_DIR).mkdir(parents=True, exist_ok=True)

BEG = '20200101'
HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
           'Accept': 'application/json', 'Referer': 'https://quote.eastmoney.com'}
EM_BASE = 'https://datacenter-web.eastmoney.com/api/data/v1/get'
THS_LINE = 'https://d.10jqka.com.cn/v6/line/48_%s/01/%s.js'

CACHE_FLOW = str(Path(OUT_DIR) / '_cache_industry_flow.json')
CACHE_THSCAT = str(Path(OUT_DIR) / '_cache_ths_catalog.json')

FIELDS = ['date', 'code', 'name', 'type', 'pct', 'amount', 'turnover',
          'up_count', 'down_count', 'net_inflow', 'inflow_ratio',
          'super_inflow', 'super_ratio', 'big_inflow', 'big_ratio',
          'mid_inflow', 'mid_ratio', 'small_inflow', 'small_ratio',
          'lead_stock', 'lead_pct']
ZERO = {'pct': 0.0, 'amount': 0.0, 'turnover': 0.0, 'up_count': 0, 'down_count': 0,
        'net_inflow': 0.0, 'inflow_ratio': 0.0, 'super_inflow': 0.0, 'super_ratio': 0.0,
        'big_inflow': 0.0, 'big_ratio': 0.0, 'mid_inflow': 0.0, 'mid_ratio': 0.0,
        'small_inflow': 0.0, 'small_ratio': 0.0, 'lead_stock': '', 'lead_pct': 0.0}


def to_f(v, d=0.0):
    try:
        return float(v) if v not in (None, '', '-') else d
    except (ValueError, TypeError):
        return d


def http_json(url, timeout=20, retries=3):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception:
            if i == retries - 1:
                return None
            time.sleep(0.8 * (i + 1))
    return None


def _latest_snapshot(prefix):
    """读最新 industry_/concept_ 快照 (排除 concept_top,)"""
    best = None
    for path in Path(SECTOR_DIR).iterdir():
        f = path.name
        if f.startswith(prefix + '_') and f.endswith('.json') and not f.startswith('concept_top'):
            best = path
    if not best:
        return []
    with best.open(encoding='utf-8') as f:
        return json.load(f).get('items', [])


def _flow_board_name(code):
    """按 BOARD_CODE 查一条资金流记录取板块名"""
    p = {'reportName': 'RPT_INDUSTRY_FUNDFLOW', 'columns': 'ALL', 'pageNumber': 1,
         'pageSize': 1, 'source': 'WEB', 'client': 'WEB',
         'filter': f'(BOARD_CODE="{code}")'}
    d = http_json(EM_BASE + '?' + urllib.parse.urlencode(p))
    if d and d.get('result') and d['result'].get('data'):
        return d['result']['data'][0].get('BOARD_NAME', '')
    return ''


def board_list(flow_codes=None):
    """板块全集:
    - 行业: 今日快照 + 资金流历史缓存中出现过的(含退市/改名行业)
    - 概念: 今日快照; 历史仅在THS存在的概念在主流程里以 THS 代码身份补入
    """
    boards, seen = [], set()
    for it in _latest_snapshot('industry'):
        boards.append({'code': it['code'], 'name': it.get('name', ''), 'type': '行业'})
        seen.add(it['code'])
    for it in _latest_snapshot('concept'):
        boards.append({'code': it['code'], 'name': it.get('name', ''), 'type': '概念'})
        seen.add(it['code'])
    for c in sorted(flow_codes or []):
        if c in seen:
            continue
        name = _flow_board_name(c)
        boards.append({'code': c, 'name': name or c, 'type': '行业'})
        seen.add(c)
        time.sleep(0.1)
    return boards


def ths_get(code, part, timeout=15):
    """拉 THS d.10jqka v6 线文件, part: 'last' 或 年份"""
    url = THS_LINE % (code, part)
    req = urllib.request.Request(url, headers={
        'User-Agent': 'Mozilla/5.0', 'Referer': 'http://q.10jqka.com.cn/'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            s = r.read().decode('utf-8', 'ignore')
        m = _re.search(r'\((\{.*\})\)', s, _re.DOTALL)
        return json.loads(m.group(1)) if m else None
    except Exception:
        return None


def ths_catalog():
    """枚举 THS 板块指数代码->名称 {ths_code: name}; 带磁盘缓存"""
    if Path(CACHE_THSCAT).is_file():
        with Path(CACHE_THSCAT).open(encoding='utf-8') as f:
            return json.load(f)
    cat = {}
    ranges = list(range(881100, 881300)) + list(range(885000, 886600))
    for i, c in enumerate(ranges, 1):
        d = ths_get(c, 'last', timeout=8)
        if d and d.get('name'):
            cat[str(c)] = d['name']
        if i % 200 == 0:
            print(f'  THS目录枚举 {i}/{len(ranges)} 已发现{len(cat)}', flush=True)
        time.sleep(0.05)
    with Path(CACHE_THSCAT).open('w', encoding='utf-8') as f:
        json.dump(cat, f, ensure_ascii=False)
    return cat


def norm_name(s):
    s = (s or '').replace(' ', '').replace('　', '').replace('板块', '').strip()
    for suf in ('行业', 'Ⅱ', 'II'):
        if s.endswith(suf) and len(s) > len(suf):
            s = s[:-len(suf)]
    return s


ALIAS = {
    '焦炭Ⅱ': '884015', '旅游及景区': '881160', '铁路公路': '881149',
    '航空机场': '881151', '装修装饰Ⅱ': '884065', '航运港口': '881148',
    '房地产开发': '881153', '商用车': '884100', '塑料': '881265',
    '一般零售': '881158', '炼化及贸易': '881180', '非白酒': '884119',
    '油服工程': '881107', '橡胶': '881266', '饮料乳品': '881133',
    '饲料': '884278', '渔业': '884006', '煤炭行业': '881105',
    '食品饮料': '881134', '家电行业': '881131', '石油行业': '884016',
    '有色金属': '881168', '环保行业': '881181',
    '汽车一体化压铸': '886000', '车联网(车路云)': '885662', '阿里概念': '885611',
    '被动元件概念': '884093', '短剧互动游戏': '886060', '燃料电池概念': '885775',
    '智谱AI概念': '886090', '医废处理': '885883', '化债(AMC)概念': '885740',
    '体外诊断概念': '884243', '中芯概念': '885897', '预制菜概念': '885951',
    '国资云概念': '885977', '化妆品概念': '884272', '元宇宙概念': '885934',
    '供销社概念': '886016', 'TOPCon电池': '886007', '电子纸概念': '885953',
    '蚂蚁金服概念': '885749', '猪肉概念': '885573', '熔盐储能': '885921',
    '混合现实': '886046', '水利建设': '885572', '核能核电': '885571',
    '抗菌面料': '886024', '安防概念': '885423', '包装材料': '884236',
    '农药兽药': '884028', '储能概念': '885921', '中药概念': '881141',
    '零售概念': '881158', '造纸印刷': '881137', '电池技术': '881281',
    '工程机械概念': '881268', '创新医疗服务': '881175', '免税概念': '885898',
    '谷子经济': '886095', '腾讯云': '885779', '冰雪经济': '885825',
    '户外露营': '885990', '影视概念': '881274', '国产芯片': '885756',
    '参股期货': '885570', '券商概念': '881157', '船舶制造': '884183',
    '铁路基建': '884067',
}


def _catalog_name_index(cat):
    names = {code: norm_name(name) for code, name in cat.items()}
    name_to_code = {}
    for code, name in names.items():
        name_to_code.setdefault(name, code)
    return names, name_to_code


def _closest_boundary_match(board_name, names):
    if not board_name or len(board_name) < 3:
        return None
    candidates = [
        code for code, name in names.items()
        if name.startswith(board_name) or name.endswith(board_name)
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda code: difflib.SequenceMatcher(None, board_name, names[code]).ratio(),
    )


def _closest_fuzzy_match(board_name, names):
    if len(board_name) < 4:
        return None
    best_code = None
    best_ratio = 0.0
    for code, name in names.items():
        if len(name) < 4:
            continue
        ratio = difflib.SequenceMatcher(None, board_name, name).ratio()
        if ratio > best_ratio:
            best_code, best_ratio = code, ratio
    return best_code if best_ratio >= 0.85 else None


def _alias_match(board_name, cat):
    code = ALIAS.get(board_name)
    return code if code in cat else None


def _match_board_name(board_name, names, name_to_code, cat):
    normalized = norm_name(board_name)
    hit = name_to_code.get(normalized)
    if hit:
        return hit
    hit = _closest_boundary_match(normalized, names)
    if hit:
        return hit
    hit = _closest_fuzzy_match(normalized, names)
    if hit:
        return hit
    return _alias_match(board_name, cat)


def build_mapping(boards, cat):
    """EM板块 -> THS代码 名称匹配; 返回 {em_code: ths_code}, 及未匹配名单"""
    names, name_to_code = _catalog_name_index(cat)
    mapping, unmatched = {}, []
    for board in boards:
        hit = _match_board_name(board['name'], names, name_to_code, cat)
        if hit:
            mapping[board['code']] = hit
        else:
            unmatched.append(board['code'])
    return mapping, unmatched

CUR_YEAR = datetime.now().year
KLINE_CACHE = str(Path(OUT_DIR) / '_cache_kline')
Path(KLINE_CACHE).mkdir(parents=True, exist_ok=True)

def _save_json(path, obj, retries=5):
    target = Path(path)
    tf = target.with_name(target.name + '.tmp')
    for i in range(retries):
        try:
            with tf.open('w', encoding='utf-8') as f:
                json.dump(obj, f, ensure_ascii=False)
            tf.replace(target)
        except OSError:
            time.sleep(1 + i)
        else:
            return
    print(f'  ! 缓存写失败 {path}')

def _parse_year_file(d):
    rows = []
    for line in (d.get('data') or '').strip(';').split(';'):
        a = line.split(',')
        if len(a) < 7:
            continue
        try:
            rows.append((a[0], float(a[1]), float(a[4]),
                         float(a[6]) if len(a) > 6 and a[6] else 0.0))
        except ValueError:
            continue
    return rows

def _load_kline_cache(cache_path):
    with Path(cache_path).open(encoding='utf-8') as f:
        return {date: tuple(values) for date, values in json.load(f).items()}

def _kline_cache_is_current(cached):
    return max(cached) >= datetime.now().strftime('%Y-%m-%d')

def _previous_year_close(ths_code):
    payload = ths_get(ths_code, str(CUR_YEAR - 1))
    if not payload or not payload.get('data'):
        return None
    rows = _parse_year_file(payload)
    return rows[-1][2] if rows else None

def _merge_current_year_kline(cached, rows, previous_close):
    result = {
        date: values for date, values in cached.items()
        if date[:4] != str(CUR_YEAR)
    }
    prev = previous_close
    for dt, _open, close, amount in rows:
        if prev is None:
            pct = 0.0
        elif not prev:
            pct = None
        else:
            pct = round((close / prev - 1) * 100, 2)
        prev = close
        if pct is None:
            continue
        ds = f'{dt[:4]}-{dt[4:6]}-{dt[6:]}'
        result[ds] = (pct, amount, 0.0)
    return result

def _refresh_cached_kline(ths_code, cache_path, cached):
    payload = ths_get(ths_code, str(CUR_YEAR))
    if not payload or not payload.get('data'):
        return cached
    rows = _parse_year_file(payload)
    previous_close = _previous_year_close(ths_code) if rows else None
    updated = _merge_current_year_kline(cached, rows, previous_close)
    _save_json(cache_path, updated)
    return updated

def _fetch_year_history_rows(ths_code, year):
    d = None
    for attempt in range(5):
        d = ths_get(ths_code, str(year))
        if d and d.get('data'):
            break
        time.sleep(1.5 * (attempt + 1))
    if not d or not d.get('data'):
        return []
    time.sleep(0.15)
    rows = []
    for line in d['data'].strip(';').split(';'):
        a = line.split(',')
        if len(a) >= 7 and a[0]:
            rows.append((a[0], to_f(a[4]), to_f(a[6])))
    return rows

def _build_kline_history(rows):
    result = {}
    prev = None
    for dt, close, amount in sorted(rows):
        if dt < BEG:
            prev = close
            continue
        pct = round((close / prev - 1) * 100, 4) if prev else 0.0
        ds = f'{dt[:4]}-{dt[4:6]}-{dt[6:]}'
        result[ds] = (pct, amount, 0.0)
        prev = close
    return result

def _fetch_full_kline_history(ths_code, cache_path):
    rows = []
    for year in range(2019, CUR_YEAR + 1):
        rows.extend(_fetch_year_history_rows(ths_code, year))
    result = _build_kline_history(rows)
    _save_json(cache_path, result)
    return result

def fetch_kline_ths(ths_code):
    """THS年度日K线明文: 返回 {date: (pct, amount, turnover)}; 带逐板块磁盘缓存, 当年增量刷新"""
    cache_path = str(Path(KLINE_CACHE) / (ths_code + '.json'))
    if not Path(cache_path).is_file():
        return _fetch_full_kline_history(ths_code, cache_path)
    cached = _load_kline_cache(cache_path)
    if not cached:
        return _fetch_full_kline_history(ths_code, cache_path)
    if _kline_cache_is_current(cached):
        return cached
    return _refresh_cached_kline(ths_code, cache_path, cached)

def fetch_industry_flow_all():
    """行业资金流全历史 -> {code: {date: dict}}; 带磁盘缓存"""
    if Path(CACHE_FLOW).is_file():
        with Path(CACHE_FLOW).open(encoding='utf-8') as f:
            return json.load(f)
    result = {}
    page = 1
    while True:
        p = {'reportName': 'RPT_INDUSTRY_FUNDFLOW', 'columns': 'ALL',
             'pageNumber': page, 'pageSize': 500, 'source': 'WEB', 'client': 'WEB',
             'filter': f"(TRADE_DATE>='{BEG[:4]}-{BEG[4:6]}-{BEG[6:]}')",
             'sortColumns': 'TRADE_DATE', 'sortTypes': 1}
        d = http_json(EM_BASE + '?' + urllib.parse.urlencode(p))
        if not d or not d.get('result') or not d['result'].get('data'):
            break
        for r in d['result']['data']:
            date = (r.get('TRADE_DATE') or '')[:10]
            if date:
                result.setdefault(r.get('BOARD_CODE', ''), {})[date] = {
                    'net_inflow': to_f(r.get('NET_INFLOW')),
                    'inflow_ratio': to_f(r.get('NET_INFLOW_RATIO')),
                    'super_inflow': to_f(r.get('SUPERDEAL_NET')),
                    'super_ratio': to_f(r.get('SUPERDEAL_NET_RATIO')),
                    'big_inflow': to_f(r.get('BIGDEAL_NET')),
                    'big_ratio': to_f(r.get('BIGDEAL_NET_RATIO')),
                    'mid_inflow': to_f(r.get('MIDDEAL_NET')),
                    'mid_ratio': to_f(r.get('MIDDEAL_NET_RATIO')),
                    'small_inflow': to_f(r.get('SMALLDEAL_NET')),
                    'small_ratio': to_f(r.get('SMALLDEAL_NET_RATIO')),
                    'lead_stock': r.get('MAX_NETINFLOW_SEC') or '',
                }
        print(f'  行业资金流 第{page}页 累计{len(result)}板块', flush=True)
        if len(d['result']['data']) < 500 and page >= d['result'].get('pages', 0):
            break
        if page >= d['result'].get('pages', 0):
            break
        page += 1
    with Path(CACHE_FLOW).open('w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False)
    return result

def _confirm_rebuild(assume_yes):
    """交互确认 --rebuild-csv; 非交互环境(无TTY)必须附 --yes"""
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        print('拒绝: 非交互环境运行 --rebuild-csv 需附加 --yes', flush=True)
        return False
    try:
        ans = input('!!! 即将全量重建 sector_history_all.csv (原文件会自动备份, 耗时数分钟)\n'
                    '    确认继续? 输入 yes: ')
    except (EOFError, KeyboardInterrupt):
        ans = ''
    return ans.strip().lower() == 'yes'

def _count_csv_rows(path):
    """统计主 CSV 数据行数 (二进制分块计数, 编码无关)"""
    if not Path(path).is_file():
        return 0
    n = 0
    with Path(path).open('rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            n += b.count(b'\n')
    return max(0, n - 1)

def kline_only_refresh():
    """安全增量: 仅刷新 THS 板块 K 线缓存 (_cache_kline/), 不触碰主 CSV 与 daily 快照。
    缓存消费方: deploy/hotspot_analyzer.py, quant/sector/n_pattern_analyzer.py。
    刷新代码来源: _mapping_em_ths.json 的 THS 代码集; 无 mapping 时回退到现有缓存文件名。
    """
    t0 = time.time()
    mapping_fp = Path(OUT_DIR) / '_mapping_em_ths.json'
    codes, src = [], ''
    if mapping_fp.is_file():
        with mapping_fp.open(encoding='utf-8') as f:
            mapping = json.load(f).get('mapping') or {}
        codes = sorted(set(mapping.values()))
        src = '_mapping_em_ths.json'
    if not codes and Path(KLINE_CACHE).is_dir():
        codes = sorted(
            path.name[:-5]
            for path in Path(KLINE_CACHE).iterdir()
            if path.name.endswith('.json')
        )
        src = '现有缓存文件'
    if not codes:
        print('没有可刷新的 K 线代码 (无 mapping 也无缓存), 放弃', flush=True)
        return 2
    print(f'=== K 线缓存增量刷新 === 来源: {src} ({len(codes)} 个 THS 代码)', flush=True)
    n_updated = 0
    for i, tc in enumerate(codes, 1):
        cf = Path(KLINE_CACHE) / (tc + '.json')
        before = cf.stat().st_mtime if cf.is_file() else 0.0
        fetch_kline_ths(tc)
        if cf.is_file() and cf.stat().st_mtime > before:
            n_updated += 1
        if i % 100 == 0 or i == len(codes):
            print(
                f'  进度 {i}/{len(codes)}  实际更新 {n_updated}  '
                f'用时 {time.time() - t0:.0f}s',
                flush=True,
            )
        time.sleep(0.08)
    print(
        f'K 线缓存刷新完成: {len(codes)} 个代码, 实际更新 {n_updated}, '
        f'用时 {time.time() - t0:.0f}s',
        flush=True,
    )
    return 0

def _load_rebuild_flow():
    print('=== 1. 行业资金流全历史 ===', flush=True)
    flow = fetch_industry_flow_all()
    print(f'  {len(flow)}个行业板块有资金流历史', flush=True)
    return flow

def _prepare_rebuild_boards(flow):
    print('=== 2. 板块清单 (今日快照+资金流历史板块) ===', flush=True)
    boards = board_list(set(flow.keys()))
    print(f'  {len(boards)}个板块', flush=True)
    if len(boards) < 50:
        print(f'护栏拦截: 板块数 {len(boards)} < 50, 疑似接口异常, 拒绝重建', flush=True)
        return None
    return boards

def _append_ths_only_boards(boards, em2ths, cat):
    """THS独有板块补入全集 (代码用THS代码, 类型按前缀)。"""
    matched_ths = set(em2ths.values())
    for tc, tname in sorted(cat.items()):
        if tc in matched_ths:
            continue
        if tc.startswith(('881', '884')):
            board_type = '行业'
        elif tc.startswith(('885', '886')):
            board_type = '概念'
        else:
            continue
        boards.append({'code': tc, 'name': tname, 'type': board_type})
        em2ths[tc] = tc

def _prepare_rebuild_mapping(boards):
    print('=== 3a. THS板块目录 ===', flush=True)
    cat = ths_catalog()
    print(f'  THS板块 {len(cat)} 个', flush=True)

    print('=== 3b. 板块名 -> THS代码匹配 ===', flush=True)
    em2ths, unmatched = build_mapping(boards, cat)
    _append_ths_only_boards(boards, em2ths, cat)
    print(
        f'  匹配+补入后共 {len(boards)} 个板块, 未匹配 {len(unmatched)} '
        '(行情按0填充)',
        flush=True,
    )
    mapping_path = Path(OUT_DIR) / '_mapping_em_ths.json'
    with mapping_path.open('w', encoding='utf-8') as handle:
        json.dump({'mapping': em2ths, 'unmatched': unmatched}, handle, ensure_ascii=False, indent=1)
    return em2ths

def _fetch_rebuild_klines(boards, em2ths, started_at):
    print('=== 3c. THS板块指数日K线逐板块抓取 ===', flush=True)
    klines = {}
    for index, board in enumerate(boards, 1):
        ths_code = em2ths.get(board['code'])
        klines[board['code']] = fetch_kline_ths(ths_code) if ths_code else {}
        if index % 50 == 0 or index == len(boards):
            print(
                f'  进度 {index}/{len(boards)}  用时{time.time() - started_at:.0f}s',
                flush=True,
            )
        time.sleep(0.08)
    n_empty = sum(1 for board in boards
                  if em2ths.get(board['code']) and not klines.get(board['code']))
    print(f'  已映射但K线为空: {n_empty} (失败可重跑, 有断点缓存)', flush=True)
    return klines

def _rebuild_dates(klines, flow):
    all_dates = sorted({date for values in klines.values() for date in values} |
                       {date for values in flow.values() for date in values})
    first = all_dates[0] if all_dates else '-'
    last = all_dates[-1] if all_dates else '-'
    print(f'  共{len(all_dates)}个交易日 ({first} ~ {last})', flush=True)
    return all_dates

def _rebuild_scale_is_valid(all_dates, boards, csv_path):
    """接口异常或口径收缩时拒绝覆盖主 CSV。"""
    if len(all_dates) < 50:
        print(f'护栏拦截: 交易日 {len(all_dates)} < 50, 疑似接口异常, 拒绝重建', flush=True)
        return False
    n_new = len(all_dates) * len(boards)
    n_old = _count_csv_rows(csv_path)
    if n_old and n_new < n_old * 0.9:
        print(
            f'护栏拦截: 重建行数 {n_new} 不足现有 {n_old} 的 90% '
            '(疑似数据源口径收缩), 拒绝覆盖; 排查后重试',
            flush=True,
        )
        return False
    return True

def _backup_rebuild_csv(csv_path):
    if not Path(csv_path).is_file():
        return
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup = str(Path(OUT_DIR) / f'sector_history_all_backup_{stamp}.csv')
    shutil.copy2(csv_path, backup)
    print(f'已备份原 CSV -> {Path(backup).name}', flush=True)

def _build_rebuild_row(date, board, klines, flow):
    code = board['code']
    row = {'date': date, 'code': code, 'name': board['name'], 'type': board['type']}
    row.update(ZERO)
    kline = klines.get(code, {}).get(date)
    if kline:
        row['pct'], row['amount'], row['turnover'] = kline
    flow_row = flow.get(code, {}).get(date)
    if flow_row:
        row.update(flow_row)
    return {field: row[field] for field in FIELDS}

def _write_rebuild_outputs(csv_path, daily_dir, all_dates, boards, klines, flow):
    print('=== 4. 生成每日JSON + 汇总CSV ===', flush=True)
    daily = {date: [] for date in all_dates}
    row_count = 0
    target = Path(csv_path)
    temp_path = target.with_name(target.name + '.tmp')
    with temp_path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        for date in all_dates:
            for board in boards:
                row = _build_rebuild_row(date, board, klines, flow)
                daily[date].append({field: row[field] for field in FIELDS[1:]})
                writer.writerow([row[field] for field in FIELDS])
                row_count += 1
    temp_path.replace(target)

    for date, items in daily.items():
        snapshot_path = str(Path(daily_dir) / (date.replace('-', '') + '.json'))
        _save_json(snapshot_path, {'trade_date': date, 'items': items})
    return row_count, daily

def rebuild_csv(assume_yes=False):
    """全量重建主 CSV + daily 快照 (显式确认 + 备份 + 规模护栏)。"""
    if not _confirm_rebuild(assume_yes):
        print('已取消, 未做任何修改', flush=True)
        return 2

    csv_path = str(Path(OUT_DIR) / 'sector_history_all.csv')
    started_at = time.time()
    flow = _load_rebuild_flow()
    boards = _prepare_rebuild_boards(flow)
    if boards is None:
        return 2

    em2ths = _prepare_rebuild_mapping(boards)
    klines = _fetch_rebuild_klines(boards, em2ths, started_at)
    all_dates = _rebuild_dates(klines, flow)
    if not _rebuild_scale_is_valid(all_dates, boards, csv_path):
        return 2

    _backup_rebuild_csv(csv_path)
    row_count, daily = _write_rebuild_outputs(
        csv_path, DAILY_DIR, all_dates, boards, klines, flow
    )
    print(
        f'完成: {row_count} 行, {len(daily)} 个日快照, '
        f'用时 {time.time() - started_at:.0f}s',
        flush=True,
    )
    print(f'CSV: {csv_path}', flush=True)
    return 0


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description='板块/概念历史数据回采 (P0-2 安全改造: 默认拒绝运行, 防止误触全量重建覆盖主 CSV)')
    g = parser.add_mutually_exclusive_group()
    g.add_argument('--kline-only', action='store_true',
                   help='安全增量: 仅刷新 THS 板块 K 线缓存 (_cache_kline/), 不写主 CSV')
    g.add_argument('--rebuild-csv', action='store_true',
                   help='显式全量重建主 CSV + daily 快照 (交互确认 + 自动备份 + 规模护栏)')
    parser.add_argument('--yes', action='store_true',
                        help='--rebuild-csv 的非交互确认 (跳过交互提示)')
    args = parser.parse_args()
    if args.kline_only:
        sys.exit(kline_only_refresh())
    if args.rebuild_csv:
        sys.exit(rebuild_csv(assume_yes=args.yes))
    print('拒绝运行: 全量重建通道已由 home/merge_daily.py 增量合并取代 '
          '(旧版会静默忽略参数并全量覆盖主 CSV, 属 P0 已拆地雷)。\n'
          '  - 日常增量合并:  python home/merge_daily.py --apply\n'
          '  - 仅刷新K线缓存: python home/backfill_history.py --kline-only\n'
          '  - 显式全量重建: python home/backfill_history.py --rebuild-csv [--yes]',
          flush=True)
    sys.exit(2)


if __name__ == '__main__':
    main()
