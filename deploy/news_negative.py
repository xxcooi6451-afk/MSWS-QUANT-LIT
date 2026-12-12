"""负面公告/舆情筛查：拉取个股近期公告标题，命中负面关键词计数评分。

数据源：东方财富公告公开接口。纯 stdlib（urllib），与 deploy/core.py 同一风格。
结果带文件缓存（默认 6 小时），网络异常时返回空表，绝不抛出。
"""
import json
import os
import re
import time
import urllib.parse
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
CACHE_P = os.path.join(BASE, 'news_negative_cache.json')
CACHE_TTL = 6 * 3600

NEGATIVE_KEYWORDS = [
    '处罚', '警示', '问询', '违规', '减持', '亏损', '退市', '诉讼', '仲裁',
    '立案', '调查', '冻结', '违约', '终止', '风险提示', '保留意见',
    '无法表示意见', '否定意见', 'ST', '被执行', '失信', '破产', '重整',
]

POSITIVE_KEYWORDS = [
    '增持', '回购', '中标', '签订', '合同', '预增', '扭亏', '分红', '派息',
    '送转', '获批', '通过审核', '上市', '战略合作', '股权激励', '解除质押',
    '业绩预增', '重大突破', '专利', '许可', '补贴', '社保增持',
]

CACHE_POS_P = os.path.join(BASE, 'news_positive_cache.json')

_URL = ('https://np-anotice-stock.eastmoney.com/api/security/ann?'
        'sr=-1&page_size={page_size}&page_index=1&ann_type=A&'
        'client_source=web&stock_list={code}')


def _pure(code):
    return re.sub(r'^(sh|sz|bj|hk)', '', str(code).lower())


def _fetch_titles(code, days=90, page_size=30):
    """返回近 days 天内的公告标题列表；失败返回 []。"""
    url = _URL.format(page_size=page_size, code=_pure(code))
    req = urllib.request.Request(url, headers={
        'User-Agent': 'Mozilla/5.0',
        'Referer': 'https://data.eastmoney.com/',
    })
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            payload = json.loads(r.read().decode('utf-8', errors='replace'))
    except Exception:
        return []
    items = ((payload or {}).get('data') or {}).get('list') or []
    cutoff = time.time() - days * 86400
    titles = []
    for it in items:
        if not isinstance(it, dict):
            continue
        t = it.get('notice_date') or it.get('eiTime') or ''
        try:
            ts = time.mktime(time.strptime(str(t)[:10], '%Y-%m-%d'))
        except (ValueError, TypeError):
            ts = cutoff + 1
        if ts < cutoff:
            continue
        title = it.get('title') or ''
        if title:
            titles.append(str(title))
    return titles


def score_titles(titles, keywords=None):
    """按关键词命中次数计分（每条公告至多计 1 分）。"""
    kws = keywords or NEGATIVE_KEYWORDS
    score = 0
    hits = []
    for t in titles:
        if any(k in t for k in kws):
            score += 1
            hits.append(t)
    return score, hits


def _load_cache(cache_path=CACHE_P):
    try:
        with open(cache_path, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}


def _save_cache(cache, cache_path=CACHE_P):
    try:
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(cache, f, ensure_ascii=False)
    except Exception:
        pass


def _scores(codes, keywords, cache_path, days=90, use_cache=True):
    """通用公告情绪评分：返回 {标准代码: 命中分}。异常不向上抛。"""
    out = {}
    cache = _load_cache(cache_path) if use_cache else {}
    changed = False
    now = time.time()
    kws = keywords
    for code in codes or []:
        c_key = str(code).lower()
        ent = cache.get(c_key)
        if ent and now - ent.get('ts', 0) < CACHE_TTL:
            out[c_key] = ent.get('score', 0)
            continue
        titles = _fetch_titles(c_key, days=days)
        score, _hits = score_titles(titles, kws)
        out[c_key] = score
        cache[c_key] = {'ts': now, 'score': score, 'hits': _hits[:10]}
        changed = True
        time.sleep(0.15)
    if changed and use_cache:
        _save_cache(cache, cache_path)
    return out


def negative_scores(codes, days=90, keywords=None, use_cache=True):
    """返回 {标准代码: 负面分}。仅供池子过滤器使用，异常不向上抛。"""
    return _scores(codes, keywords or NEGATIVE_KEYWORDS, CACHE_P,
                   days=days, use_cache=use_cache)


def positive_scores(codes, days=90, keywords=None, use_cache=True):
    """返回 {标准代码: 利好分}。仅供池子过滤器使用，异常不向上抛。"""
    return _scores(codes, keywords or POSITIVE_KEYWORDS, CACHE_POS_P,
                   days=days, use_cache=use_cache)
