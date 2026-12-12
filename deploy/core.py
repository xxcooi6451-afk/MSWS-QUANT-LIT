#!/usr/bin/env python3
# Vibe-Trading Backend - Part 1: core utils
import contextlib
import json
import logging
import math
import os
import re
from urllib.parse import quote
from urllib.request import Request, urlopen

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = BASE

def jload(p, default):
    """Load JSON from file with specific exception handling."""
    try:
        with open(p, encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        return default
    except (json.JSONDecodeError, UnicodeDecodeError):
        logging.warning("jload parse error (corrupt JSON or encoding): %s", p)
        return default
    except OSError as e:
        logging.warning("jload IO error %s: %s", p, e)
        return default
    except Exception:
        return default


def jsave(p, obj):
    """Save object to JSON file with proper error handling."""
    try:
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
    except OSError as e:
        logging.exception("jsave write error %s: %s", p, e)
        raise

def norm_code(c):
    c = c.strip().lower()
    if re.match(r'^(sh|sz|hk|bj)', c): return c
    if c.isdigit():
        if len(c) == 6:
            if c[0] in '48' or c.startswith('92'): return 'bj' + c
            # 深交所: 000xxx / 001xxx / 002xxx / 300xxx / 301xxx / 399xxx
            if (c[:3] in ('000', '001', '002', '399') or c.startswith(('300', '301', '302'))):
                return 'sz' + c
            # 沪市: 600/601/603/605/688/689
            if c[0] in '569' or c[:3] in ('688', '689'):
                return 'sh' + c
            return 'sz' + c
        return 'hk' + c.zfill(5)
    return c

def tencent_klines(code, start, end, *, strict=False):
    code = norm_code(code)
    params = ','.join((quote(code, safe=''), 'day', quote(start, safe=''),
                       quote(end, safe=''), '640', 'qfq'))
    url = 'https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=' + params
    req = Request(url, headers={'Referer': 'https://gu.qq.com/', 'User-Agent': 'Mozilla/5.0'})
    try:
        with urlopen(req, timeout=25) as resp:
            raw = resp.read()
    except Exception as e:
        logging.warning("tencent_klines request failed for %s: %s", code, e)
        if strict:
            raise
        return []
    try:
        d = json.loads(raw.decode('utf-8', errors='replace'))
    except Exception as e:
        logging.warning("tencent_klines JSON parse failed for %s: %s", code, e)
        if strict:
            raise
        return []
    if not isinstance(d, dict):
        if strict:
            raise ValueError("tencent kline response is not an object")
        return []
    node = d.get('data', {})
    if not isinstance(node, dict):
        if strict:
            raise ValueError("tencent kline data is not an object")
        return []
    node = node.get(code, {})
    if strict and not isinstance(node, dict):
        raise ValueError("tencent kline symbol data is not an object")
    rows = node.get('qfqday') or node.get('day') or []
    out = []
    for r in rows:
        with contextlib.suppress(IndexError, ValueError):
            out.append({'date': r[0], 'open': float(r[1]), 'close': float(r[2]),
                        'high': float(r[3]), 'low': float(r[4]), 'volume': float(r[5]) if len(r) > 5 else 0})
    return out

def tencent_quotes(codes):
    codes = [norm_code(c) for c in codes]
    url = 'https://qt.gtimg.cn/q=' + ','.join(codes)
    req = Request(url, headers={'Referer': 'https://gu.qq.com/', 'User-Agent': 'Mozilla/5.0'})
    try:
        with urlopen(req, timeout=15) as resp:
            raw = resp.read().decode('gbk')
    except UnicodeDecodeError as e:
        logging.warning("tencent_quotes GBK decode error for codes %s: %s", codes, e)
        return {}
    res = {}
    for line in raw.split(';'):
        m = re.search(r'v_(\w+)="([^"]*)"', line)
        if not m: continue
        f = m.group(2).split('~')
        if len(f) > 45:
            try:
                price = float(f[3])
            except (TypeError, ValueError):
                continue
            try:
                prev = float(f[4]) if f[4] else 0.0
            except (TypeError, ValueError):
                prev = 0.0
            try:
                open_px = float(f[5]) if f[5] else 0.0
            except (TypeError, ValueError):
                open_px = 0.0
            pct = round((price / prev - 1) * 100, 2) if prev and prev > 0 else 0.0
            ts = f[30] if len(f) > 30 else ''
            # f[30] 常见 YYYYMMDDHHmmss；取前 8 位作交易日
            trade_date = ''
            digits = ''.join(ch for ch in str(ts) if ch.isdigit())
            if len(digits) >= 8:
                trade_date = f'{digits[:4]}-{digits[4:6]}-{digits[6:8]}'
            res[m.group(1).lower()] = {
                'name': f[1], 'price': price, 'pct': pct,
                'prev_close': prev, 'open': open_px,
                'time': ts, 'trade_date': trade_date}
    return res

def ma(vals, n, i):
    if i + 1 < n: return None
    return sum(vals[i - n + 1:i + 1]) / n

def ema_series(vals, n):
    k = 2.0 / (n + 1)
    out, prev = [], None
    for v in vals:
        prev = v if prev is None else prev + (v - prev) * k
        out.append(prev)
    return out

def signals_ma(closes, short, long_):
    sig = []
    for i in range(len(closes)):
        a, b = ma(closes, short, i), ma(closes, long_, i)
        pa, pb = ma(closes, short, i - 1) if i > 0 else None, ma(closes, long_, i - 1) if i > 0 else None
        if None in (a, b, pa, pb): sig.append(0)
        elif pa <= pb and a > b: sig.append(1)
        elif pa >= pb and a < b: sig.append(-1)
        else: sig.append(0)
    return sig

def signals_macd(closes, fast=12, slow=26, sig_n=9):
    ef, es = ema_series(closes, fast), ema_series(closes, slow)
    dif = [a - b for a, b in zip(ef, es, strict=False)]
    dea = ema_series(dif, sig_n)
    sig = []
    for i in range(len(closes)):
        if i == 0: sig.append(0); continue
        if dif[i-1] <= dea[i-1] and dif[i] > dea[i]: sig.append(1)
        elif dif[i-1] >= dea[i-1] and dif[i] < dea[i]: sig.append(-1)
        else: sig.append(0)
    return sig

def signals_rsi(closes, n=14, low=30, high=70):
    # RSI 超买超卖反转: 跌破 low 买，涨破 high 卖
    if len(closes) < n + 1: return [0] * len(closes)
    sig = [0]
    gains, losses = [], []
    for i in range(1, len(closes)):
        d = closes[i] - closes[i - 1]
        gains.append(max(d, 0)); losses.append(max(-d, 0))
    rsis = [None] * n
    for i in range(n, len(closes)):
        ag = sum(gains[i - n:i]) / n; al = sum(losses[i - n:i]) / n
        rsis.append(100.0 if al == 0 else 100 - 100 / (1 + ag / al))
    for r in rsis:
        if r is None: sig.append(0)
        elif r <= low: sig.append(1)
        elif r >= high: sig.append(-1)
        else: sig.append(0)
    return sig[:len(closes)]

def signals_kdj(bars, n=9, m1=3, m2=3):
    # KDJ 金叉死叉: K 上穿 D 买, K 下穿 D 卖
    # P0 修复: 移除 numpy 双路径（>100 根时曾与纯 Python 路径产生信号分叉）
    # sig 长度恒等于 bars 数；K/D 自 i=0 起用截断窗口演化
    k, d_ = 50.0, 50.0
    ks, ds = [], []
    for i, b in enumerate(bars):
        lo = min(x['low'] for x in bars[max(0, i-n+1):i+1])
        hi = max(x['high'] for x in bars[max(0, i-n+1):i+1])
        c = b['close']
        rsv = 0 if hi == lo else (c - lo) / (hi - lo) * 100
        k = k * (m1 - 1) / m1 + rsv / m1
        d_ = d_ * (m2 - 1) / m2 + k / m2
        ks.append(k); ds.append(d_)
    sig = [0] * min(len(bars), n + 1)
    for i in range(n + 1, len(bars)):
        if ks[i-1] <= ds[i-1] and ks[i] > ds[i]: sig.append(1)
        elif ks[i-1] >= ds[i-1] and ks[i] < ds[i]: sig.append(-1)
        else: sig.append(0)
    return sig

def signals_boll(closes, n=20, k=2):
    # 布林带均值回归: 收盘跌破下轨买, 突破上轨卖
    sig = []
    for i in range(len(closes)):
        if i + 1 < n: sig.append(0); continue
        w = closes[i - n + 1:i + 1]
        mid = sum(w) / n
        var = sum((x - mid) ** 2 for x in w) / n
        sd = math.sqrt(var)
        c = closes[i]
        if c < mid - k * sd: sig.append(1)
        elif c > mid + k * sd: sig.append(-1)
        else: sig.append(0)
    return sig

def run_engine(bars, signals, cash0, fee, slip):
    cash, shares = cash0, 0
    nav, trades = [], []
    for i, b in enumerate(bars):
        s = signals[i]
        px = b['close'] * (1 + slip if s == 1 else 1 - slip if s == -1 else 1)
        if px <= 0:
            nav.append({'date': b['date'], 'value': cash + shares * b['close']})
            continue
        if s == 1 and shares == 0 and cash > 0:
            lots = int(cash / (px * 100))
            if lots >= 1:
                cost = lots * 100 * px; f = cost * fee
                cash -= cost + f; shares = lots * 100
                trades.append({'date': b['date'], 'side': 'buy', 'price': round(px, 3), 'shares': shares, 'fee': round(f, 2)})
        elif s == -1 and shares > 0:
            amt = shares * px; f = amt * fee
            cash += amt - f
            trades.append({'date': b['date'], 'side': 'sell', 'price': round(px, 3), 'shares': shares, 'fee': round(f, 2)})
            shares = 0
        nav.append({'date': b['date'], 'value': cash + shares * b['close']})
    return nav, trades

def metrics(nav, bench_nav):
    vals = [n['value'] for n in nav]
    if len(vals) < 2:
        raise ValueError(f"nav has only {len(vals)} bar(s), need ≥2 for metrics")
    rets = [vals[i]/vals[i-1]-1 for i in range(1, len(vals))]
    total = vals[-1]/vals[0]-1
    years = len(vals)/244.0
    ann = (1+total)**(1/years)-1 if years > 0 and total > -1 else -1
    mean = sum(rets)/len(rets)
    sd = math.sqrt(sum((r-mean)**2 for r in rets)/len(rets)) if rets else 0
    sharpe = (mean*244 - 0.02)/(sd*math.sqrt(244)) if sd > 0 else 0
    peak, mdd = vals[0], 0.0
    for v in vals:
        peak = max(peak, v); mdd = max(mdd, (peak-v)/peak)
    wins = sum(1 for r in rets if r > 0)
    out = {'total_return': round(total*100, 2), 'annual_return': round(ann*100, 2),
           'max_drawdown': round(mdd*100, 2), 'sharpe': round(sharpe, 2),
           'win_rate': round(wins/len(rets)*100, 1), 'days': len(vals),
           'final_value': round(vals[-1], 2)}
    if bench_nav:
        b = [n['value'] for n in bench_nav]
        out['benchmark_return'] = round((b[-1]/b[0]-1)*100, 2)
    return out
