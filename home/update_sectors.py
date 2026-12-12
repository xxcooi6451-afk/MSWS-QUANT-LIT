#!/usr/bin/env python3
"""每日板块数据采集 - 行业/概念/热门概念个股 三层数据落盘
L1: RPT_INDUSTRY_FUNDFLOW 行业板块行情
L2: RPT_CONCEPT_FUNDFLOW 概念板块行情
L3: push2 clist 前20热门概念 x TOP20个股主力净流入
输出目录: home/data/sectors/   （与 quant.sector.n_pattern_analyzer 读取目录一致）
"""
import argparse
import contextlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE_DIR = str(Path(__file__).resolve().parent)
PROJECT_ROOT = str(Path(BASE_DIR).parent)
# 单一权威目录：home/data/sectors（git 跟踪、dashboard/n_pattern 读取处）
OUT_DIR = str(Path(PROJECT_ROOT) / 'home' / 'data' / 'sectors')
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

EM_BASE = 'https://datacenter-web.eastmoney.com/api/data/v1/get'
PUSH2_ENDPOINTS = [
    'https://push2delay.eastmoney.com/api/qt/clist/get',
    'https://82.push2.eastmoney.com/api/qt/clist/get',
    'https://push2.eastmoney.com/api/qt/clist/get',
]
HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
           'Accept': 'application/json', 'Referer': 'https://quote.eastmoney.com'}

# ---------------------------------------------------------------------------
# FFD HTTP API 降级源（当 push2 被风控断连时启用）
# 参考 ffd_mcp_server.py 的 native_index /templates/sector-concept-fund-flow-rank endpoint
# ---------------------------------------------------------------------------
FFD_API_BASE = os.environ.get('FFD_API_BASE', 'https://ffd.findesk.cn/api').rstrip('/')
FFD_API_KEY = os.environ.get('FFD_API_KEY', '').strip()
# 默认 key 来自 mcp-config.json；用户可通过环境变量覆盖或留空
if not FFD_API_KEY and os.name == 'nt':
    _default_key_path = Path.home() / '.ffd' / 'mcp-config.json'
    if _default_key_path.exists():
        try:
            with _default_key_path.open(encoding='utf-8') as handle:
                _cfg = json.load(handle)
            _sv = (_cfg.get('mcpServers') or {}).get('ffd') or {}
            _env = _sv.get('env') or {}
            FFD_API_KEY = (_env.get('FFD_API_KEY') or '').strip()
        except Exception:
            pass
FFD_FALLBACK_AVAILABLE = bool(FFD_API_KEY)


def _to_float(v, d=0.0):
    try:
        return float(v) if v not in (None, '', '-') else d
    except (ValueError, TypeError):
        return d


def fetch_report_pages(report_name, page_size=200, sort_col=None, sort_type=-1, max_pages=99):
    items, page = [], 1
    while page <= max_pages:
        params = {'reportName': report_name, 'columns': 'ALL', 'pageNumber': page,
                  'pageSize': page_size, 'source': 'WEB', 'client': 'WEB'}
        if sort_col:
            params['sortColumns'] = sort_col
            params['sortTypes'] = sort_type
        url = EM_BASE + '?' + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read())
        except Exception as e:
            print(f'  第{page}页失败: {e}')
            break
        if not data.get('success') or not data.get('result'):
            break
        rows = data['result'].get('data', [])
        total = data['result'].get('count', 0)
        if not rows:
            break
        items.extend(rows)
        if len(items) >= total:
            break
        page += 1
    return items


def fetch_latest_report(report_name, page_size=500):
    """按 TRADE_DATE 降序只取第1页，涵盖最新交易日的全部板块"""
    return fetch_report_pages(report_name, page_size=page_size,
                              sort_col='TRADE_DATE', sort_type=-1, max_pages=1)


def fetch_push2(params, retries=2, idx=0, with_total=False):
    """push2 多 endpoint fallback；with_total=True 时返回 (diff, total)，否则返回 diff 或 None"""
    if idx >= len(PUSH2_ENDPOINTS):
        return (None, 0) if with_total else None
    url = PUSH2_ENDPOINTS[idx] + '?' + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = json.loads(resp.read())
            if raw.get('rc') == 0 and raw.get('data') and raw['data'].get('diff'):
                if with_total:
                    return raw['data']['diff'], raw['data'].get('total', 0)
                return raw['data']['diff']
            break
        except Exception:
            if attempt < retries - 1:
                time.sleep(0.5 + attempt * 0.5)
                continue
    return fetch_push2(params, retries, idx + 1, with_total)


def push2_boards(fs_filter, fields, fid, pages=20, pz=100):
    """分页拉取板块列表 push2 数据，返回 {code: {field: value}}；页数不足时按 total 自动补足"""
    out = {}
    page = 1
    while page <= pages:
        params = {'pn': str(page), 'pz': str(pz), 'po': '1', 'np': '1',
                  'fltt': '2', 'invt': '2', 'fs': fs_filter,
                  'fields': fields, 'fid': fid}
        data, total = fetch_push2(params, with_total=True)
        if not data:
            break
        for item in data:
            code = item.get('f12', '')
            if code:
                out[code] = item
        if len(out) >= (total or 0):
            break
        page += 1
    return out


# ---------------------------------------------------------------------------
# FFD HTTP API 降级客户端 —— 当 push2 全断连时启用
# 路由: POST /templates/sector-concept-fund-flow-rank (native_index 轻量模式)
# ---------------------------------------------------------------------------
_ffd_last_error = None   # 最近一次 FFD 调用的分层错误信息


def _ffd_fetch_sector_flow(category, scope, direction='净流入', limit=80, retries=1):
    """FFD native_index 行业/概念板块资金流 + 涨跌家数（轻量 HTTP 客户端）
    :param category: '行业' 或 '概念'
    :param scope:    '今日' 或 ISO 日期 '2026-09-22' 或 compact '20260922'
    :param direction: '净流入' 或 '净流出'（双向遍历可覆盖更多板块）
    :param limit:    单次返回条数（≈200-500 data_point）
    :param retries:  重试次数（额度耗尽时重试也没用，设 1 即可）
    :return: list[dict]  失败返回 []；错误详情在 _ffd_last_error
    """
    global _ffd_last_error
    if not FFD_FALLBACK_AVAILABLE:
        _ffd_last_error = 'FFD_API_KEY 未配置'
        return []

    url = FFD_API_BASE + '/templates/sector-concept-fund-flow-rank'
    body = {
        'category': category,
        'scope': scope or '今日',
        'direction': direction,
        'keyword': '',
        'limit': limit,
        'response_format': 'json',
    }
    headers = {
        'Content-Type': 'application/json',
        'Authorization': 'Bearer ' + FFD_API_KEY,
        'User-Agent': 'sectors-updater/' + FALLBACK_VERSION,
    }
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode('utf-8'),
                                         headers=headers, method='POST')
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload = json.loads(resp.read())
            # 200 + data.list
            data = payload.get('data') or payload.get('raw_rows') or payload
            if isinstance(data, list):
                _ffd_last_error = None
            _ffd_last_error = 'resp_ok_but_data_not_list: ' + str(list(payload.keys())[:5])
            return []
        except urllib.error.HTTPError as e:
            raw = b''
            with contextlib.suppress(Exception):
                raw = e.read()
            err_text = raw.decode('utf-8', errors='replace')[:400]
            # 错误分层：额度耗尽/鉴权/服务端
            if e.code == 402:
                # QUOTA_EXCEEDED —— 通道额度耗尽，主套餐到 2026-10-08
                _ffd_last_error = 'FFD_QUOTA_EXCEEDED: ' + err_text[:200]
            elif e.code in (401, 403):
                _ffd_last_error = f'FFD_AUTH_FAIL({e.code}): ' + err_text[:200]
            elif 500 <= e.code < 600:
                _ffd_last_error = f'FFD_SERVER_ERROR({e.code}): ' + err_text[:200]
            else:
                _ffd_last_error = f'FFD_HTTP({e.code}): ' + err_text[:200]
            return []
        except Exception as e:
            _ffd_last_error = 'FFD_NET_ERR: ' + type(e).__name__ + ': ' + str(e)
            if attempt < retries - 1:
                time.sleep(0.5 + attempt)
                continue
            return []
        else:
            return data
    return []


def _ffd_build_aliases(name):
    """从板块名称生成匹配候选（FFD 标准行业 vs 东财 BK 分类体系的名称差异很大）"""
    aliases = set()
    n = (name or '').strip()
    if not n:
        return aliases
    aliases.add(n)
    # FFD 格式 "A-B-C" → 取后段
    parts = [p.strip() for p in re.split(r'[-_/\\]', n) if p.strip()]
    if len(parts) >= 2:
        aliases.add(parts[-1])                       # 最末段（最具体的行业名）
        aliases.add(parts[-2] + '-' + parts[-1])     # 后两段组合
    if len(parts) >= 3:
        aliases.add(parts[-3] + '-' + parts[-2] + '-' + parts[-1])
    # 去掉罗马数字后缀（如 "其他家电Ⅱ" → "其他家电"）
    clean = re.sub(r'[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]+$', '', n)
    if clean != n:
        aliases.add(clean)
    # 去掉尾部罗马数字 + Ⅱ/Ⅲ/Ⅳ/Ⅴ 等
    clean2 = re.sub(r'(Ⅱ|Ⅲ|Ⅳ|Ⅴ|Ⅵ|Ⅶ|Ⅷ|Ⅸ|Ⅹ)$', '', n)
    if clean2 != n:
        aliases.add(clean2)
    # 去掉尾部 / Ⅱ / Ⅲ / Ⅳ / Ⅴ / 其他中文后缀
    clean3 = re.sub(r'(Ⅱ|Ⅲ|Ⅳ|Ⅴ|Ⅵ|Ⅶ|Ⅷ|Ⅸ|Ⅹ|[一二三四五六七八九十ⅡⅢⅣⅤ]+)$', '', n)
    clean3 = re.sub(r'(Ⅰ|Ⅱ|Ⅲ|Ⅳ|Ⅴ|Ⅵ|Ⅶ|Ⅷ|Ⅸ|Ⅹ|ⅠⅡ|ⅡⅢ)$', '', clean3)
    if clean3 and clean3 != n and len(clean3) >= 2:
        aliases.add(clean3)
    return aliases


def _ffd_match_one(em_name, ffd_rows):
    """东财板块名 → FFD 数据行，返回 (row, score) 或 (None, 0)"""
    candidates = _ffd_build_aliases(em_name)
    if not candidates:
        return None, 0
    best, best_score = None, 0.0
    for row in ffd_rows:
        ffd_name = str(row.get('board_name') or '')
        if not ffd_name:
            continue
        ffd_aliases = _ffd_build_aliases(ffd_name)
        score = 0.0
        for c in candidates:
            if not c:
                continue
            # 精确相等 = 100 分
            if c == ffd_name or c == ffd_name.split('-')[-1]:
                score = max(score, 100.0)
            # 东财名是 FFD 的子串 = 高权重
            elif c in ffd_name:
                score = max(score, 50.0 + len(c) * 2.0)
            # FFD alias 出现在东财名里
            for fa in ffd_aliases:
                if fa and fa in em_name:
                    score = max(score, 40.0 + len(fa) * 2.0)
        if score > best_score:
            best_score = score
            best = row
    # 阈值: >= 30 分认为可信（避免低质量匹配）
    return (best, best_score) if best_score >= 30 else (None, 0)


def build_vol_map_from_ffd(em_items, ffd_rows):
    """FFD 返回 → normalize_board() 可消费的 vol_map {bk_code: {f104, f105, f106, ...}}
    同时用 _ffd_match_one 把 FFD board_name 匹配回东财 BK code"""
    vol_map, stats = {}, {'total': len(em_items), 'matched': 0, 'unmatched': 0,
                          'detail': '', 'unmatched_names': []}
    for it in em_items:
        code = it.get('BOARD_CODE') or it.get('code', '')
        em_name = it.get('BOARD_NAME') or it.get('name', '')
        row, score = _ffd_match_one(em_name, ffd_rows)
        if row and score >= 30:
            cc = row.get('constituent_count') or 0
            up = row.get('up_count') or 0
            dn = row.get('down_count') or 0
            flat = cc - up - dn if cc and cc > 0 else None
            vol_map[code] = {
                'f6': it.get('amount'),                 # FFD 没有成交额，保留 RPT 值
                'f8': None,                              # 换手率无，保持 null
                'f104': up,                              # 上涨家数
                'f105': dn,                              # 下跌家数
                'f106': flat if flat is not None else None,  # 平盘家数 = constituent - up - dn
                'f128': row.get('leading_stock') or '',  # 领涨股
                'f136': _to_float(row.get('pct_chg'), None),  # 领涨股涨幅（用板块涨幅近似）
            }
            stats['matched'] += 1
        else:
            stats['unmatched'] += 1
            stats['unmatched_names'].append(em_name)
    stats['detail'] = '%.0f%% 匹配率' % (stats['matched'] / stats['total'] * 100) if stats['total'] else 'N/A'
    return vol_map, stats


# ---------------------------------------------------------------------------
# FFD 方案 B：全量成分股拉取 → 本地聚合涨跌家数（不耗 money_flow 额度）
# 当 money_flow 通道额度耗尽时启用。一次拉全 A 股(含 industry_l2/concept_names/pct_chg)，
# 本地按行业二级 / 概念分组统计 up/down/flat。
# ---------------------------------------------------------------------------
_ffd_screen_error = None


def _ffd_screen_all_stocks(trade_date=None, max_pages=6, page_size=1000):
    """分页拉取全 A 股（含 industry_l2 / concept_names / pct_chg）
    :return: list[dict]  每只股票一个 dict；失败返回 []，错误在 _ffd_screen_error
    """
    global _ffd_screen_error
    if not FFD_FALLBACK_AVAILABLE:
        _ffd_screen_error = 'FFD_API_KEY 未配置'
        return []
    url = FFD_API_BASE + '/query'
    # 只取必要字段以控制 data_point 消耗（4 字段 × 5500 股 ≈ 22000 点）
    fields = ['ts_code', 'pct_chg', 'industry_l2', 'concept_names']
    all_rows = []
    for page in range(max_pages):
        offset = page * page_size
        body = {
            'function': 'ffd_screen_stocks',
            'query': '',
            'market': 'stock',
            'filters': [],
            'fields': fields,
            'sort': [{'field': 'float_market_cap', 'direction': 'desc'}],
            'limit': page_size,
            'offset': offset,
            'format': 'json',
        }
        if trade_date:
            body['trade_date'] = trade_date
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode('utf-8'),
                                         headers={'Content-Type': 'application/json',
                                                  'Authorization': 'Bearer ' + FFD_API_KEY},
                                         method='POST')
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raw = ''
            with contextlib.suppress(Exception):
                raw = e.read().decode('utf-8', errors='replace')
            _ffd_screen_error = f'SCREEN_HTTP({e.code}): {raw[:200]}'
            return all_rows  # 返回已拉到的部分
        except Exception as e:
            _ffd_screen_error = 'SCREEN_NET_ERR: ' + type(e).__name__ + ': ' + str(e)
            return all_rows
        data = payload.get('data') if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            _ffd_screen_error = 'SCREEN_BAD_RESP: ' + str(list(payload.keys()) if isinstance(payload, dict) else type(payload))
            return all_rows
        codes = data.get('ts_code') or []
        if not codes:
            break
        for i in range(len(codes)):
            row = {}
            for k in fields:
                row[k] = data.get(k, [None] * len(codes))[i]
            all_rows.append(row)
        if len(codes) < page_size:
            break
        time.sleep(0.15)
    _ffd_screen_error = None if all_rows else (_ffd_screen_error or 'SCREEN_EMPTY')
    return all_rows

def _record_ffd_screen_result(status, stocks):
    """记录 FFD screen 结果，部分成功也必须显式降级。"""
    if not _ffd_screen_error:
        return
    if stocks:
        status['partial'] = True
        status['errors'].append('FFD screen 降级部分成功: ' + _ffd_screen_error[:150])
    else:
        status['errors'].append('FFD screen 降级失败: ' + _ffd_screen_error[:150])

def _ffd_aggregate_breadth(stocks):
    """从全 A 股列表聚合出 {industry_l2: {up,down,flat,total}} 和 {concept: {up,down,flat,total}}"""
    from collections import defaultdict
    ind = defaultdict(lambda: {'up': 0, 'down': 0, 'flat': 0, 'total': 0})
    con = defaultdict(lambda: {'up': 0, 'down': 0, 'flat': 0, 'total': 0})
    for s in stocks:
        pct = s.get('pct_chg')
        if pct is None:
            continue
        l2 = (s.get('industry_l2') or '').strip()
        if l2:
            ind[l2]['total'] += 1
            if pct > 0:
                ind[l2]['up'] += 1
            elif pct < 0:
                ind[l2]['down'] += 1
            else:
                ind[l2]['flat'] += 1
        for c in (s.get('concept_names') or '').split(','):
            c = c.strip()
            if not c:
                continue
            con[c]['total'] += 1
            if pct > 0:
                con[c]['up'] += 1
            elif pct < 0:
                con[c]['down'] += 1
            else:
                con[c]['flat'] += 1
    return dict(ind), dict(con)


def _ffd_match_sector_to_count(em_name, breadth_map):
    """东财板块名 → breadth_map 中的 key，返回 (key, counts) 或 (None, None)
    优先精确匹配，其次子串匹配（双向）。
    """
    if not em_name:
        return None, None
    # 精确匹配
    if em_name in breadth_map:
        return em_name, breadth_map[em_name]
    # 子串匹配（东财名 ⊂ FFD名 或 FFD名 ⊂ 东财名）
    best_key, best_len = None, 0
    for ffd_name in breadth_map:
        if not ffd_name:
            continue
        if ffd_name in em_name or em_name in ffd_name:
            # 取更长的公共匹配（更精确）
            common = min(len(ffd_name), len(em_name))
            if common > best_len:
                best_len = common
                best_key = ffd_name
    if best_key:
        return best_key, breadth_map[best_key]
    return None, None


def build_vol_map_from_screen(em_items, breadth_map):
    """从聚合的 breadth_map 构建 vol_map（供 normalize_board 消费）
    :param em_items: 东财板块行（需 BOARD_CODE / BOARD_NAME）
    :param breadth_map: {ffd_sector_name: {up,down,flat,total}}
    """
    vol_map, stats = {}, {'total': len(em_items), 'matched': 0, 'unmatched': 0,
                          'detail': '', 'unmatched_names': []}
    for it in em_items:
        code = it.get('BOARD_CODE') or it.get('code', '')
        em_name = it.get('BOARD_NAME') or it.get('name', '')
        _, counts = _ffd_match_sector_to_count(em_name, breadth_map)
        if counts and counts.get('total', 0) > 0:
            vol_map[code] = {
                'f6': it.get('amount'),
                'f8': None,
                'f104': counts.get('up'),
                'f105': counts.get('down'),
                'f106': counts.get('flat'),
                'f128': '',
                'f136': None,
            }
            stats['matched'] += 1
        else:
            stats['unmatched'] += 1
            stats['unmatched_names'].append(em_name)
    stats['detail'] = '%.0f%% 匹配率' % (stats['matched'] / stats['total'] * 100) if stats['total'] else 'N/A'
    return vol_map, stats


FALLBACK_VERSION = '0.4'  # FFD 降级链版本号（v0.4: 新增 RPT 成分股+market_daily 精确聚合方案）


# ---------------------------------------------------------------------------
# FFD 方案 C：RPT_BOARD_CONSTITUENT + market_daily 精确聚合（不耗 money_flow/screen 额度）
# 1) 从东方财富 datacenter-web 拉板块成分股映射（BK code → 股票集合）
# 2) 从 FFD market_daily 拉全 A 股 pct_chg（market 池，仅 2 字段 ≈ 11000 点）
# 3) 按 BK code 精确匹配东财板块，本地统计 up/down/flat
# ---------------------------------------------------------------------------
def _em_fetch_board_constituents(timeout=30):
    """从 RPT_BOARD_CONSTITUENT 拉取行业(type=2)+概念(type=3)板块成分股
    :return: dict {BK_code: set(secucode)}  失败返回 {}
    """
    base = 'https://datacenter-web.eastmoney.com/api/data/v1/get'
    board_stocks = {}
    for btype in ('2', '3'):
        page = 1
        while True:
            params = {'reportName': 'RPT_BOARD_CONSTITUENT',
                      'columns': 'BOARD_CODE_BK,SECUCODE',
                      'filter': f'(BOARD_TYPE_NEW="{btype}")',
                      'pageSize': 5000, 'pageNumber': page}
            try:
                req = urllib.request.Request(base + '?' + urllib.parse.urlencode(params),
                                             headers=HEADERS)
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    j = json.loads(r.read())
            except Exception:
                break
            if not j.get('success'):
                break
            data = (j.get('result') or {}).get('data') or []
            if not data:
                break
            for d in data:
                bk = d.get('BOARD_CODE_BK')
                sec = d.get('SECUCODE')
                if bk and sec:
                    board_stocks.setdefault(bk, set()).add(sec)
            if len(data) < 5000:
                break
            page += 1
    return board_stocks


def _ffd_market_daily_pct(trade_date=None, timeout=60):
    """从 FFD market_daily 拉全 A 股 pct_chg + close（3 字段，消耗约 16000 data_point）
    :return: dict {secucode: {pct, close}}  失败返回 {}
    """
    if not FFD_FALLBACK_AVAILABLE:
        return {}
    body = {'function': 'market_daily', 'fields': 'ts_code,pct_chg,close',
            'page_size': 6000, 'profile': 'core', 'format': 'json'}
    if trade_date:
        body['trade_date'] = trade_date
    try:
        req = urllib.request.Request(FFD_API_BASE + '/query',
                                     data=json.dumps(body).encode('utf-8'),
                                     headers={'Content-Type': 'application/json',
                                              'Authorization': 'Bearer ' + FFD_API_KEY},
                                     method='POST')
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read())
    except Exception:
        return {}
    data = (payload.get('data') or {}) if isinstance(payload, dict) else {}
    codes = data.get('ts_code') or []
    pcts = data.get('pct_chg') or []
    closes = data.get('close') or []
    out = {}
    for i in range(len(codes)):
        out[codes[i]] = {'pct': pcts[i] if i < len(pcts) else None,
                         'close': closes[i] if i < len(closes) else None}
    return out


def _normalize_secucode(code):
    """6 位代码 → 带交易所后缀的 SECUCODE（RPT_BOARD_CONSTITUENT 口径）。"""
    c = str(code).strip().upper()
    if '.' in c:
        return c
    digits = c.zfill(6)
    if digits.startswith(('6', '9')):
        return digits + '.SH'
    if digits.startswith(('4', '8')):
        return digits + '.BJ'
    return digits + '.SZ'


def _index_pct_row(out, raw_code, pct, close, name):
    """同时写带后缀与裸 6 位两个键，兼容两种成分股代码口径。"""
    if pct is None:
        return
    entry = {'pct': pct, 'close': close, 'name': name}
    out[_normalize_secucode(raw_code)] = entry
    out.setdefault(str(raw_code).strip().zfill(6), entry)


def _stock_pct_map_akshare():
    """akshare 全 A 股实时快照 → {secucode: {pct, close, name}}（免密钥）。

    走 akshare 的 stock_zh_a_spot_em（东财源，但走独立接口），
    在 FFD 无 key / push2 被限流时仍可拿到逐股涨跌幅。
    """
    try:
        import akshare as ak  # 延迟导入：akshare 首次导入较慢
    except Exception:
        return {}
    try:
        df = ak.stock_zh_a_spot_em()
    except Exception:
        return {}
    try:
        codes = df['代码'].astype(str).tolist()
        names = df['名称'].astype(str).tolist()
        prices = df['最新价'].tolist()
        pcts = df['涨跌幅'].tolist()
    except Exception:
        return {}
    out = {}
    for i, raw in enumerate(codes):
        _index_pct_row(out, raw, _to_float(pcts[i], None),
                       _to_float(prices[i], None),
                       names[i] if i < len(names) else '')
    return out


def _stock_pct_map_push2():
    """东财 push2 全 A 股 clist（沪深主板/科创/创业/北交所）→ 逐股涨跌幅。"""
    fs = ('m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23,m:0+t:81+s:2048')
    rows = push2_boards(fs, 'f12,f14,f2,f3', 'f3', pages=60, pz=100)
    out = {}
    for code, item in rows.items():
        _index_pct_row(out, code, _to_float(item.get('f3'), None),
                       _to_float(item.get('f2'), None), item.get('f14', ''))
    return out


def _stock_pct_map(trade_date=None):
    """逐股涨跌幅三级降级链：FFD → akshare → push2。

    返回 ``(mapping, source)``；全部失败时 source 为 None。
    """
    pct_map = _ffd_market_daily_pct(trade_date=trade_date)
    if pct_map:
        return pct_map, 'ffd'
    pct_map = _stock_pct_map_akshare()
    if pct_map:
        return pct_map, 'akshare'
    pct_map = _stock_pct_map_push2()
    if pct_map:
        return pct_map, 'push2'
    return {}, None


def build_vol_map_from_constituents(em_items, board_stocks, pct_map):
    """从板块成分股 + 个股 pct_chg 构建 vol_map（按 BK code 精确匹配）
    :param em_items: 东财板块行（需 BOARD_CODE）
    :param board_stocks: {BK_code: set(secucode)}
    :param pct_map: {secucode: {pct, close}} or {secucode: pct_chg}
    """
    vol_map, stats = {}, {'total': len(em_items), 'matched': 0, 'unmatched': 0,
                          'detail': '', 'unmatched_names': []}
    for it in em_items:
        code = it.get('BOARD_CODE') or it.get('code', '')
        em_name = it.get('BOARD_NAME') or it.get('name', '')
        stocks = board_stocks.get(code, set())
        if not stocks:
            stats['unmatched'] += 1
            stats['unmatched_names'].append(em_name)
            continue
        up = down = flat = 0
        for sec in stocks:
            entry = pct_map.get(sec)
            # 兼容新旧格式
            pct = entry['pct'] if isinstance(entry, dict) else entry
            if pct is None:
                continue
            if pct > 0:
                up += 1
            elif pct < 0:
                down += 1
            else:
                flat += 1
        total = up + down + flat
        if total == 0:
            stats['unmatched'] += 1
            stats['unmatched_names'].append(em_name)
            continue
        vol_map[code] = {'f6': it.get('amount'), 'f8': None,
                         'f104': up, 'f105': down, 'f106': flat,
                         'f128': '', 'f136': None}
        stats['matched'] += 1
    stats['detail'] = '%.0f%% 匹配率' % (stats['matched'] / stats['total'] * 100) if stats['total'] else 'N/A'
    return vol_map, stats


def normalize_board(item, name_map, vol_map):
    """东财 fundflow 原始记录 -> 统一结构"""
    code = item.get('BOARD_CODE', '')
    change = item.get('CHANGE_RATE')
    vol_info = vol_map.get(code, {})
    return {
        'code': code,
        'name': item.get('BOARD_NAME') or name_map.get(code, code),
        'pct': _to_float(change, None) if change is not None else None,
        'amount': vol_info.get('f6', 0.0),
        'turnover': _to_float(vol_info.get('f8'), None),
        'turnover_rate': _to_float(vol_info.get('f8'), None),
        'up_count': vol_info.get('f104'),
        'down_count': vol_info.get('f105'),
        'flat_count': vol_info.get('f106'),
        'net_inflow': _to_float(item.get('NET_INFLOW'), 0.0),
        'inflow_ratio': _to_float(item.get('NET_INFLOW_RATIO'), 0.0),
        'super_inflow': _to_float(item.get('SUPERDEAL_NET'), 0.0),
        'super_ratio': _to_float(item.get('SUPERDEAL_NET_RATIO'), None),
        'big_inflow': _to_float(item.get('BIGDEAL_NET'), 0.0),
        'big_ratio': _to_float(item.get('BIGDEAL_NET_RATIO'), None),
        'mid_inflow': _to_float(item.get('MIDDEAL_NET'), 0.0),
        'mid_ratio': _to_float(item.get('MIDDEAL_NET_RATIO'), None),
        'small_inflow': _to_float(item.get('SMALLDEAL_NET'), 0.0),
        'small_ratio': _to_float(item.get('SMALLDEAL_NET_RATIO'), None),
        'lead_stock': vol_info.get('f128') or item.get('MAX_NETINFLOW_SEC') or item.get('SECURITY_NAME') or '',
        'lead_pct': _to_float(vol_info.get('f136'), None),
    }


def latest_common_date(ind_rows, con_rows):
    by_date_i, by_date_c = {}, {}
    for r in ind_rows:
        by_date_i.setdefault(r.get('TRADE_DATE', ''), []).append(r)
    for r in con_rows:
        by_date_c.setdefault(r.get('TRADE_DATE', ''), []).append(r)
    for d in sorted(by_date_i.keys(), reverse=True):
        if d in by_date_c:
            return d, by_date_i[d], by_date_c[d]
    di = max(by_date_i) if by_date_i else ''
    dc = max(by_date_c) if by_date_c else ''
    return (di or dc), by_date_i.get(di, []), by_date_c.get(dc, [])


def run_l3(top_n=20, concept_list=None, board_stocks=None, pct_map=None):
    """前N概念板块 x TOP20个股（push2 降级版：用已聚合数据替代 push2）

    push2 被封锁时，用已拉取的概念列表 + 板块成分股 + market_daily 聚合：
    - 概念排序: 按 pct 降序取前 N
    - 个股来源: board_stocks[BK_code] → 成分股集合
    - 个股行情: pct_map[secucode] → {pct, close}
    - 排序: 按 pct_chg 降序（替代 net_inflow 排序）
    - net_inflow/inflow_ratio: 不可用，设为 None
    """
    # 确保数据可用
    if concept_list is None or board_stocks is None or pct_map is None:
        return []
    concepts = []
    for item in concept_list[:top_n]:
        bcode = item.get('code', '')
        bname = item.get('name', '')
        bpct = item.get('pct')
        stocks = []
        sec_set = board_stocks.get(bcode, set())
        for sec in sec_set:
            entry = pct_map.get(sec)
            if entry is None:
                continue
            pct = entry['pct'] if isinstance(entry, dict) else entry
            close = entry.get('close') if isinstance(entry, dict) else None
            name = entry.get('name', '') if isinstance(entry, dict) else ''
            if pct is None:
                continue
            stocks.append({
                'code': sec, 'name': name,
                'price': _to_float(close, None),
                'pct': _to_float(pct, None),
                'net_inflow': None,
                'inflow_ratio': None,
            })
        # 按 pct 降序取前 20
        stocks.sort(key=lambda s: s['pct'] or -999, reverse=True)
        stocks = stocks[:20]
        concepts.append({
            'code': bcode, 'name': bname,
            'pct': bpct,
            'net_inflow': item.get('net_inflow'),
            'inflow_ratio': item.get('inflow_ratio'),
            'stocks': stocks,
        })
    return concepts


def _initial_status(today, cn_now):
    return {
        'date': today,
        'trade_date': None,
        'updated_at': cn_now.isoformat(timespec='seconds'),
        'ok': False,
        'l1_count': 0,
        'l2_count': 0,
        'l3_count': 0,
        'errors': [],
    }


# L3 健康度门禁：热门概念个股明细应抓到不少于该数量的概念
L3_MIN_CONCEPTS = 20


def _finalize_status(status, *, skip_l3=False):
    """汇总三层健康度；任一层不达标即整体判失败（ok=False）。

    旧版只看 L1/L2，L3 抓不到个股时只在 errors 里记一行，下游
    （n_pattern_analyzer / 最热概念）照样读到 48 字节空壳却无人报警。
    这里把 L3 提升为显式门禁，并输出 degraded 便于调度器区分层次。
    """
    l3_ok = bool(skip_l3) or status.get('l3_count', 0) >= L3_MIN_CONCEPTS
    status['l3_ok'] = l3_ok
    degraded = []
    if status.get('l1_count', 0) <= 0:
        degraded.append('L1')
    if status.get('l2_count', 0) <= 0:
        degraded.append('L2')
    if not l3_ok:
        degraded.append('L3')
    status['degraded'] = degraded
    status['ok'] = not degraded
    return status


def _fetch_sector_inputs(status):
    print('=== 1. 板块代码映射 (RPT_INDEX_BOARD) ===')
    board_map = fetch_report_pages('RPT_INDEX_BOARD', page_size=200)
    print(f'  {len(board_map)}条')
    name_map = {b.get('BOARD_CODE'): b.get('BOARD_NAME') for b in board_map}

    print('=== 2. 行业板块 (RPT_INDUSTRY_FUNDFLOW) ===')
    ind_raw = fetch_latest_report('RPT_INDUSTRY_FUNDFLOW')
    print(f'  {len(ind_raw)}条')
    if not ind_raw:
        status['errors'].append('行业板块获取失败')

    print('=== 3. 概念板块 (RPT_CONCEPT_FUNDFLOW) ===')
    con_raw = fetch_latest_report('RPT_CONCEPT_FUNDFLOW')
    print(f'  {len(con_raw)}条')
    if not con_raw:
        status['errors'].append('概念板块获取失败')

    trade_date, ind_rows, con_rows = latest_common_date(ind_raw, con_raw)
    status['trade_date'] = (trade_date or '')[:10]
    print(f'  最新交易日: {trade_date} 行业{len(ind_rows)}条 概念{len(con_rows)}条')
    return board_map, name_map, ind_rows, con_rows, trade_date


def _ffd_money_flow_maps(status, trade_date_scope, ind_rows, con_rows,
                         need_ind, need_con):
    ind_map, con_map = {}, {}
    if need_ind:
        rows = []
        for direction in ('净流入', '净流出'):
            rows.extend(_ffd_fetch_sector_flow(
                '行业', trade_date_scope, direction=direction, limit=80))
            time.sleep(0.15)
        if _ffd_last_error:
            status['errors'].append(
                'FFD 行业 money_flow 降级失败: ' + _ffd_last_error[:150])
        if rows:
            ind_map, stats = build_vol_map_from_ffd(ind_rows, rows)
            print(
                f'  [money_flow] 行业匹配 {stats["matched"]}/{stats["total"]} '
                f'({stats["detail"]})'
            )
            if stats['unmatched']:
                status['errors'].append(
                    f'FFD 行业板块未匹配 {stats["unmatched"]}/{stats["total"]}'
                )
    if need_con:
        rows = []
        for direction in ('净流入', '净流出'):
            rows.extend(_ffd_fetch_sector_flow(
                '概念', trade_date_scope, direction=direction, limit=80))
            time.sleep(0.15)
        if _ffd_last_error:
            status['errors'].append(
                'FFD 概念 money_flow 降级失败: ' + _ffd_last_error[:150])
        if rows:
            con_map, stats = build_vol_map_from_ffd(con_rows, rows)
            print(
                f'  [money_flow] 概念匹配 {stats["matched"]}/{stats["total"]} '
                f'({stats["detail"]})'
            )
            if stats['unmatched']:
                status['errors'].append(
                    f'FFD 概念板块未匹配 {stats["unmatched"]}/{stats["total"]}'
                )
    return ind_map, con_map


def _ffd_screen_maps(status, trade_date_compact, ind_rows, con_rows,
                     need_ind, need_con):
    ind_map, con_map = {}, {}
    print('  money_flow 未补齐，启用 screen 全量成分股聚合方案...')
    stocks = _ffd_screen_all_stocks(trade_date=trade_date_compact)
    print(f'  screen 拉取 A 股 {len(stocks)} 只')
    _record_ffd_screen_result(status, stocks)
    if not stocks:
        return ind_map, con_map, {}, {}
    ind_breadth, con_breadth = _ffd_aggregate_breadth(stocks)
    if need_ind:
        ind_map, stats = build_vol_map_from_screen(ind_rows, ind_breadth)
        print(
            f'  [screen] 行业匹配 {stats["matched"]}/{stats["total"]} '
            f'({stats["detail"]})'
        )
    if need_con:
        con_map, stats = build_vol_map_from_screen(con_rows, con_breadth)
        print(
            f'  [screen] 概念匹配 {stats["matched"]}/{stats["total"]} '
            f'({stats["detail"]})'
        )
    return ind_map, con_map, ind_breadth, con_breadth


def _ffd_constituent_maps(status, trade_date_compact, ind_rows, con_rows,
                           need_ind, need_con):
    ind_map, con_map = {}, {}
    print('  screen 未补齐，启用 RPT 成分股 + market_daily 精确聚合方案...')
    board_stocks = _em_fetch_board_constituents()
    pct_map, source = _stock_pct_map(trade_date=trade_date_compact)
    status['pct_source'] = source
    print(
        f'  成分股映射 {len(board_stocks)} 个板块, '
        f'逐股涨跌幅 {len(pct_map)} 只（来源 {source or "无"}）'
    )
    if not board_stocks:
        status['errors'].append('RPT_BOARD_CONSTITUENT 拉取失败')
    if not pct_map:
        status['errors'].append('逐股涨跌幅三级降级链全部失败（FFD/akshare/push2）')
    if not (board_stocks and pct_map):
        return ind_map, con_map, board_stocks, pct_map
    if need_ind:
        ind_map, stats = build_vol_map_from_constituents(
            ind_rows, board_stocks, pct_map)
        print(
            f'  [constituents] 行业匹配 {stats["matched"]}/{stats["total"]} '
            f'({stats["detail"]})'
        )
    if need_con:
        con_map, stats = build_vol_map_from_constituents(
            con_rows, board_stocks, pct_map)
        print(
            f'  [constituents] 概念匹配 {stats["matched"]}/{stats["total"]} '
            f'({stats["detail"]})'
        )
    return ind_map, con_map, board_stocks, pct_map


def _resolve_volume_maps(status, trade_date, ind_rows, con_rows):
    del trade_date  # Retained for the existing pipeline call signature.
    print(f'=== 3.5 板块行情补充 (push2 → FFD 降级链 v{FALLBACK_VERSION}) ===')
    fields = 'f12,f6,f8,f104,f105,f106,f128,f136'
    trade_date_compact = (status.get('trade_date') or '').replace('-', '')[:8]
    trade_date_scope = trade_date_compact if trade_date_compact != '今日' else '今日'
    ind_vol = push2_boards('m:90+t:2+f:!50', fields, 'f62')
    con_vol = push2_boards('m:90+t:3+f:!50', fields, 'f62')
    print(f'  push2 行业成交额{len(ind_vol)}条 概念成交额{len(con_vol)}条')
    need_ind, need_con = not ind_vol, not con_vol
    board_stocks, pct_map = {}, {}
    if not (need_ind or need_con):
        return ind_vol, con_vol, board_stocks, pct_map
    if need_ind:
        status['errors'].append('push2 行业 clist 全 endpoint 断连（涨跌家数补数据）')
    if need_con:
        status['errors'].append('push2 概念 clist 全 endpoint 断连（涨跌家数补数据）')
    if not FFD_FALLBACK_AVAILABLE:
        print('  ⚠️  FFD 降级不可用（FFD_API_KEY 未配置），涨跌家数保持 null')
        return ind_vol, con_vol, board_stocks, pct_map
    print(f'  push2 未返回全量板块，启用 FFD 降级源... (scope={trade_date_scope})')
    ffd_ind, ffd_con = _ffd_money_flow_maps(
        status, trade_date_scope, ind_rows, con_rows, need_ind, need_con)
    ind_vol.update(ffd_ind)
    con_vol.update(ffd_con)
    if need_ind and not ind_vol or need_con and not con_vol:
        screen_ind, screen_con, _, _ = _ffd_screen_maps(
            status, trade_date_compact, ind_rows, con_rows,
            need_ind and not ind_vol, need_con and not con_vol)
        ind_vol.update(screen_ind)
        con_vol.update(screen_con)
    if need_ind and not ind_vol or need_con and not con_vol:
        constituent_ind, constituent_con, board_stocks, pct_map = \
            _ffd_constituent_maps(
                status, trade_date_compact, ind_rows, con_rows,
                need_ind and not ind_vol, need_con and not con_vol)
        ind_vol.update(constituent_ind)
        con_vol.update(constituent_con)
    return ind_vol, con_vol, board_stocks, pct_map


def _normalize_sector_items(status, name_map, ind_rows, con_rows,
                            ind_vol, con_vol):
    def probe(row):
        return (
            (row.get('f104') is None)
            + (row.get('f105') is None)
            + (row.get('f106') is None)
        )

    ind_missing_codes = {it.get('BOARD_CODE') for it in ind_rows} - set(ind_vol)
    con_missing_codes = {it.get('BOARD_CODE') for it in con_rows} - set(con_vol)
    industry_missing = len(ind_missing_codes) + sum(
        1 for value in ind_vol.values() if probe(value) > 0)
    concept_missing = len(con_missing_codes) + sum(
        1 for value in con_vol.values() if probe(value) > 0)
    if industry_missing or concept_missing:
        status['errors'].append(
            f'涨跌家数仍有缺失: 行业 {industry_missing}/{len(ind_rows)} '
            f'概念 {concept_missing}/{len(con_rows)}'
        )
        print(
            f'  ⚠️ 涨跌家数仍缺失: 行业 {industry_missing}/{len(ind_rows)} '
            f'概念 {concept_missing}/{len(con_rows)}'
        )
    industry = sorted(
        [normalize_board(row, name_map, ind_vol) for row in ind_rows],
        key=lambda item: (item['pct'] is None, -(item['pct'] or 0)))
    concept = sorted(
        [normalize_board(row, name_map, con_vol) for row in con_rows],
        key=lambda item: (item['pct'] is None, -(item['pct'] or 0)))
    return industry, concept


def _persist_l3_outputs(status, today, concept, board_stocks, pct_map,
                        trade_date_compact):
    print('=== 4. L3 热门概念 x TOP20 个股 ===')
    if not board_stocks:
        print('  按需拉取 RPT_BOARD_CONSTITUENT...')
        board_stocks = _em_fetch_board_constituents()
        print(f'  成分股映射 {len(board_stocks)} 个板块')
    if not pct_map:
        print('  按需拉取逐股涨跌幅（FFD → akshare → push2）...')
        pct_map, source = _stock_pct_map(trade_date=trade_date_compact)
        status['l3_pct_source'] = source
        print(f'  逐股涨跌幅 {len(pct_map)} 只（来源 {source or "无"}）')
    if not (board_stocks and pct_map):
        status['l3_pct_source'] = None
        status['errors'].append(
            'L3 降级数据获取失败（'
            f'board_stocks={len(board_stocks or {})} pct_map={len(pct_map or {})}）'
        )
        items = []
    else:
        items = run_l3(20, concept_list=concept, board_stocks=board_stocks,
                       pct_map=pct_map)
        print(f'  [constituents] L3 聚合 {len(items)} 个概念')
    _save(f'concept_top_{today}.json',
          {'trade_date': status['trade_date'], 'items': items})
    status['l3_count'] = len(items)
    if len(items) < 20:
        status['errors'].append(f'L3 仅获取{len(items)}/20个概念')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-l3', action='store_true', help='跳过 L3 个股明细')
    args = parser.parse_args()
    cn_now = datetime.now(timezone(timedelta(hours=8)))
    today = cn_now.strftime('%Y%m%d')
    status = _initial_status(today, cn_now)

    board_map, name_map, ind_rows, con_rows, trade_date = _fetch_sector_inputs(status)
    ind_vol, con_vol, board_stocks, pct_map = _resolve_volume_maps(
        status, trade_date, ind_rows, con_rows)
    industry, concept = _normalize_sector_items(
        status, name_map, ind_rows, con_rows, ind_vol, con_vol)

    _save(f'industry_{today}.json',
          {'trade_date': status['trade_date'], 'items': industry})
    _save(f'concept_{today}.json',
          {'trade_date': status['trade_date'], 'items': concept})
    status['l1_count'], status['l2_count'] = len(industry), len(concept)

    if not args.no_l3:
        _persist_l3_outputs(status, today, concept, board_stocks, pct_map,
                            (status.get('trade_date') or '').replace('-', '')[:8])
    _save(f'boards_{today}.json', {'items': board_map})
    _finalize_status(status, skip_l3=args.no_l3)
    _save('status.json', status)
    print(
        f'完成: ok={status["ok"]} 行业{status["l1_count"]} '
        f'概念{status["l2_count"]} L3={status["l3_count"]} '
        f'降级={",".join(status["degraded"]) or "无"}'
    )
    if not status['ok']:
        sys.exit(1)


def _save(name, obj):
    p = Path(OUT_DIR) / name
    with p.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    print(f'  已保存 {p}')


if __name__ == '__main__':
    main()
