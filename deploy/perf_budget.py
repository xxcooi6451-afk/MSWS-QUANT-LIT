"""P4-4 性能预算报表：聚合审计日志(P4-1)按路由统计延迟与错误率。

用法：
    python -m deploy.perf_budget                # 近 7 天，默认预算
    python -m deploy.perf_budget --days 1 --budget /api/backtest:15000

输出 logs/perf/YYYYmmdd.json；任一路由 p95 超预算或 5xx 错误率>5% → exit 1。
4xx 属客户端域响应，单列 err4xx_rate 供观察、不参与判定。
只读审计目录，只写报表目录，不触碰业务文件。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

_AUDIT_DIR = os.path.join(_REPO, 'logs', 'audit')
_OUT_DIR = os.path.join(_REPO, 'logs', 'perf')

DEFAULT_BUDGET_MS = 2000          # 无专属预算时的默认 p95 上限
BUDGET_MS = {                     # 已知重路径的专属 p95 预算
    '/api/backtest/run': 15000,
    '/api/backtest': 15000,
    '/api/agent': 60000,
    '/api/chat': 60000,
    '/api/hotspot': 8000,
    '/api/theme': 12000,
    '/api/theme/event_tree': 12000,
    '/api/theme/event_tree/verify': 60000,
    '/api/theme/lianban/refresh': 180000,
    '/api/theme/fund/refresh': 180000,
    '/api/theme/refresh': 360000,
    '/api/theme/rotation': 15000,
    '/api/theme/persistence': 20000,
    '/api/theme/persistence/page': 45000,
    '/api/theme/verify': 8000,
    '/api/theme/verify/run': 20000,
    '/api/theme/path_vote': 30000,
    '/api/theme/path_vote/verify': 35000,
    '/api/theme/mainline/verify': 20000,
    '/api/research': 45000,
    '/api/research/task': 5000,
    '/api/research/export': 45000,
    '/api/research/hypotheses': 5000,
    '/api/stocks/': 90000,
    '/api/valuation/run': 90000,
    '/api/valuation/runs': 5000,
    '/api/research/dailyboard': 5000,
    '/api/research/dailyboard/universe': 25000,
    '/api/research/dailyboard/run': 600000,
    '/api/theme/mine': 90000,
    '/api/pools': 8000,
    '/api/portfolio': 5000,
    '/api/sector': 8000,
    '/api/radar': 8000,
}
ERR_RATE_BUDGET = 0.05            # 错误率预算
UPSTREAM_MARKERS = (
    'net down', 'ConnectionError', 'Timeout', 'timeout', 'upstream',
    'RemoteDisconnected', 'NewConnectionError',
)


def _pct(vals: list[float], q: float) -> float:
    """线性插值分位数；空列表 0。"""
    if not vals:
        return 0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return int(round(s[lo] + (s[hi] - s[lo]) * frac))


def _day_name(ts: float) -> str:
    return time.strftime('%Y%m%d', time.localtime(ts))


def load_rows(audit_dir: str, days: int = 7,
              now: float | None = None) -> list[dict]:
    """读近 days 天审计行；坏行跳过；只保留带 ms 的 /api/ 行。只读。"""
    now = time.time() if now is None else now
    out = []
    for i in range(days):
        fp = os.path.join(audit_dir, f'audit-{_day_name(now - i * 86400)}.jsonl')
        try:
            with open(fp, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    p = e.get('path') or ''
                    if p.startswith('/api/') and isinstance(e.get('ms'), (int, float)):
                        out.append(e)
        except OSError:
            continue
    return out


def _group_rows_by_path(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row['path'], []).append(row)
    return grouped


def _is_upstream_error(row: dict) -> bool:
    if (row.get('status') or 0) < 500:
        return False
    detail = row.get('detail') or {}
    error = (detail.get('error') or '') if isinstance(detail, dict) else ''
    return any(marker in str(error) for marker in UPSTREAM_MARKERS)


def _route_error_totals(rows: list[dict]) -> tuple[int, int, int]:
    statuses = [row.get('status') or 0 for row in rows]
    upstream_count = sum(1 for row in rows if _is_upstream_error(row))
    server_errors = sum(1 for status in statuses if status >= 500)
    client_errors = sum(1 for status in statuses if 400 <= status < 500)
    return server_errors - upstream_count, upstream_count, client_errors


def _route_metrics(rows: list[dict]) -> dict:
    ms = [row['ms'] for row in rows]
    count = len(rows)
    errors, upstream_count, client_errors = _route_error_totals(rows)
    return {
        'count': count,
        'err_count': errors,
        'err_upstream_count': upstream_count,
        'err_rate': errors / count,
        'err4xx_count': client_errors,
        'err4xx_rate': client_errors / count,
        'p50_ms': _pct(ms, 50),
        'p95_ms': _pct(ms, 95),
        'max_ms': max(ms),
        'mean_ms': int(round(sum(ms) / count)),
    }


def summarize(rows: list[dict]) -> dict[str, dict]:
    """按 path 聚合路由延迟与 4xx/5xx/上游错误指标。"""
    grouped = _group_rows_by_path(rows)
    return {
        path: _route_metrics(route_rows)
        for path, route_rows in grouped.items()
    }


def _get_budget(path: str, base: dict[str, int]) -> int:
    """M-Q2: 预算路径前缀继承。

    1. 精确匹配 base 中的 key
    2. 按最长前缀匹配（支持 /api/backtest:15000 继承到 /api/backtest/run）
    3. 无匹配 → DEFAULT_BUDGET_MS
    """
    if path in base:
        return base[path]
    # 找最长前缀匹配
    best_len = 0
    best_key = ''
    for key in base:
        if path.startswith(key + '/') and len(key) > best_len:
            best_len = len(key)
            best_key = key
    if best_key:
        return base[best_key]
    return DEFAULT_BUDGET_MS


def evaluate(stats: dict[str, dict],
             budget: dict[str, int] | None = None
             ) -> tuple[dict[str, dict], str]:
    """对照预算判定：p95 超专属/默认预算或 err_rate>5% → OVER。

    M-Q2: 预算路径前缀继承，_get_budget 优先精确 → 最长前缀 → 默认值。
    """
    budget = BUDGET_MS if budget is None else budget
    res = {}
    worst = 'OK'
    for path, s in stats.items():
        b = _get_budget(path, budget)
        over = s['p95_ms'] > b or s['err_rate'] > ERR_RATE_BUDGET
        res[path] = {**s, 'budget_ms': b,
                     'status': 'OVER' if over else 'OK'}
        if over:
            worst = 'OVER'
    return res, worst


def run_report(audit_dir: str = _AUDIT_DIR, out_dir: str = _OUT_DIR,
               days: int = 7, budget: dict[str, int] | None = None,
               rows: list[dict] | None = None,
               now: float | None = None) -> tuple[int, dict]:
    """跑一份报表，返回 (退出码, 报告doc)。rows 可注入（测试用）。"""
    now = time.time() if now is None else now
    if rows is None:
        rows = load_rows(audit_dir, days=days, now=now)
    stats = summarize(rows)
    paths, worst = evaluate(stats, budget)
    doc = {
        'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(now)),
        'window_days': days,
        'rows': len(rows),
        'worst': worst,
        'paths': paths,
    }
    os.makedirs(out_dir, exist_ok=True)
    fp = os.path.join(out_dir, _day_name(now) + '.json')
    with open(fp, 'w', encoding='utf-8') as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
    return (1 if worst == 'OVER' else 0), doc


def _parse_budget(items: list[str]) -> dict[str, int] | None:
    if not items:
        return None
    out = {}
    for it in items:
        k, _, v = it.partition(':')
        out[k.strip()] = int(v)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='P4-4 性能预算报表')
    p.add_argument('--days', type=int, default=7, help='回看天数，默认 7')
    p.add_argument('--budget', action='append', default=[],
                   help='覆盖预算，形如 /api/backtest:15000，可多次')
    p.add_argument('--audit-dir', default=_AUDIT_DIR)
    p.add_argument('--out', default=_OUT_DIR)
    args = p.parse_args(argv)

    # M-Q2: --budget 覆盖/新增单条，而非整体替换 BUDGET_MS
    parsed = _parse_budget(args.budget)
    budget_override = {**BUDGET_MS, **parsed} if parsed else None
    code, doc = run_report(audit_dir=args.audit_dir, out_dir=args.out,
                           days=args.days, budget=budget_override)
    print('[perf] 近 %d 天 %d 行 | worst=%s' % (doc['window_days'], doc['rows'], doc['worst']))
    for path in sorted(doc['paths'], key=lambda k: -doc['paths'][k]['p95_ms']):
        s = doc['paths'][path]
        print('  %-4s %-28s n=%-4d p50=%-6d p95=%-6d max=%-6d 5xx=%.1f%% 4xx=%.1f%% budget=%d'
              % (s['status'], path, s['count'], s['p50_ms'], s['p95_ms'],
                 s['max_ms'], s['err_rate'] * 100, s['err4xx_rate'] * 100,
                 s['budget_ms']))
    return code


if __name__ == '__main__':
    sys.exit(main())
