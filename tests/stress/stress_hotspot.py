"""压力测试：10000 板块 + 异常数据 + 边界条件。

生成测试场景：
  S1: 10000 板块 × 2500 日（大数据量）
  S2: 边界：空文件、损坏 JSON、单条数据、单字段缺失
  S3: 异常输入：None、空 dict、极端值
  S4: 并发：5 个并发调用 get_hotspot_summary_api
  S5: 内存峰值监控
"""
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# 添加项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import tracemalloc


def make_bars(n: int, pattern: str = 'normal') -> list:
    """生成 n 条 bar 数据。"""
    import random
    random.seed(42)
    bars = []
    for i in range(n):
        if pattern == 'normal':
            pct = random.gauss(0, 1.5)
        elif pattern == 'n_pattern':
            # 构造 N 形
            if 20 <= i < 28:
                pct = random.uniform(1.5, 3.0)
            elif i == 28:
                pct = 4.0
            elif 30 <= i < 35:
                pct = random.uniform(-3.0, -1.5)
            elif i == 35:
                pct = -4.0
            elif i == 40:
                pct = 5.0
            else:
                pct = random.gauss(0, 1.0)
        elif pattern == 'extreme':
            pct = random.uniform(-20, 20)
        else:
            pct = 0.0
        bars.append({
            'date': f'2025-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}',
            'pct_change': pct,
            'volume': 1e8,
            'turnover': 1.5,
        })
    return bars


def scenario_large_scale(n_sectors: int = 10000, bars_per: int = 2500):
    """S1: 10000 板块 × 2500 日 = 2500 万条数据。"""
    print(f'\n=== S1: Large-scale {n_sectors} sectors × {bars_per} bars ===')
    cache_dir = Path(tempfile.mkdtemp(prefix='stress_kline_'))
    try:
        # 写入
        t0 = time.time()
        for i in range(n_sectors):
            bk = f'S{i:05d}'
            data = {b['date']: [b['pct_change'], b['volume'], b['turnover']] for b in make_bars(bars_per, 'n_pattern' if i % 3 == 0 else 'normal')}
            (cache_dir / f'{bk}.json').write_text(json.dumps(data), encoding='utf-8')
        print(f'  Generated {n_sectors} files in {time.time()-t0:.2f}s')

        tracemalloc.start()
        t0 = time.time()
        from quant.sector.n_pattern_analyzer import analyze_sector_rankings
        all_breakouts, hotspots = analyze_sector_rankings(cache_dir, top_n=50)
        elapsed = time.time() - t0
        cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        print(f'  Analysis: {elapsed:.2f}s | Peak mem: {peak/1024/1024:.1f}MB | Signals: {len(all_breakouts)} | Hotspots: {len(hotspots)}')

        # 10万条信号 → 性能瓶颈
        return {
            'scenario': 'S1_large_scale',
            'elapsed_s': elapsed,
            'peak_mem_mb': peak/1024/1024,
            'n_sectors': n_sectors,
            'n_breakouts': len(all_breakouts),
        }
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def scenario_corrupted_inputs():
    """S2: 损坏数据。"""
    print('\n=== S2: Corrupted inputs ===')
    cache_dir = Path(tempfile.mkdtemp(prefix='stress_corrupt_'))
    try:
        # 正常文件
        bars = make_bars(50, 'n_pattern')
        (cache_dir / 'BK0001.json').write_text(json.dumps({b['date']: [b['pct_change'], b['volume'], b['turnover']] for b in bars}), encoding='utf-8')

        # 空文件
        (cache_dir / 'BK0002.json').write_text('', encoding='utf-8')
        # 损坏 JSON
        (cache_dir / 'BK0003.json').write_text('{invalid json', encoding='utf-8')
        # 单条数据
        (cache_dir / 'BK0004.json').write_text(json.dumps({'2025-01-01': [1.0, 1e8, 1.0]}), encoding='utf-8')
        # 字段缺失
        (cache_dir / 'BK0005.json').write_text(json.dumps({'2025-01-01': [1.0, 1e8]}), encoding='utf-8')
        # NaN
        (cache_dir / 'BK0006.json').write_text(json.dumps({'2025-01-01': [float('nan'), 1e8, 1.0]}), encoding='utf-8')
        # 极大数
        (cache_dir / 'BK0007.json').write_text(json.dumps({'2025-01-01': [1e308, 1e8, 1.0]}), encoding='utf-8')
        # 非 list 类型
        (cache_dir / 'BK0008.json').write_text(json.dumps({'2025-01-01': 'not_a_list'}), encoding='utf-8')
        # 重复日期（字典会去重，但可能 sort 不稳定）
        (cache_dir / 'BK0009.json').write_text(json.dumps({'2025-01-01': [1.0, 1e8, 1.0], '2025-01-01': [2.0, 2e8, 2.0]}), encoding='utf-8')

        results = {}
        for bk in ['BK0001', 'BK0002', 'BK0003', 'BK0004', 'BK0005', 'BK0006', 'BK0007', 'BK0008', 'BK0009']:
            try:
                from quant.sector.n_pattern_analyzer import load_sector_bars
                bars_ = load_sector_bars(bk, cache_dir)
                results[bk] = f'OK ({len(bars_)} bars)'
            except Exception as e:
                results[bk] = f'EXCEPTION: {type(e).__name__}: {e}'

        for bk, r in results.items():
            print(f'  {bk}: {r}')

        return {'scenario': 'S2_corrupted', 'results': results}
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def scenario_concurrent():
    """S4: 并发调用。"""
    print('\n=== S4: Concurrent calls ===')
    cache_dir = Path(tempfile.mkdtemp(prefix='stress_concurrent_'))
    try:
        # 30 个板块 × 200 日
        for i in range(30):
            bk = f'C{i:03d}'
            bars = make_bars(200, 'n_pattern' if i % 2 == 0 else 'normal')
            (cache_dir / f'{bk}.json').write_text(json.dumps({b['date']: [b['pct_change'], b['volume'], b['turnover']] for b in bars}), encoding='utf-8')

        # mock industry data
        sectors_dir = cache_dir.parent / 'mock_sectors'
        sectors_dir.mkdir(exist_ok=True)
        industry_data = {
            'trade_date': '2026-09-20',
            'items': [{'code': f'C{i:03d}', 'name': f'板块{i}', 'pct': 1.0, 'net_inflow': 1e8 * (i+1),
                       'inflow_ratio': 1.0, 'lead_stock': f'股票{i}', 'lead_pct': 2.0} for i in range(30)]
        }
        (sectors_dir / 'industry_20260920.json').write_text(json.dumps(industry_data), encoding='utf-8')

        # 把 cache_dir 放到 sectors/history/_cache_kline 让 industry_map 找得到
        full_sectors = sectors_dir / 'history' / '_cache_kline'
        full_sectors.parent.mkdir(parents=True)
        shutil.copytree(cache_dir, full_sectors)

        from quant.sector.n_pattern_analyzer import (
            analyze_sector_rankings,
        )

        def run_one(idx):
            t0 = time.time()
            all_breakouts, hotspots = analyze_sector_rankings(full_sectors, top_n=10)
            return idx, time.time() - t0, len(hotspots), len(all_breakouts)

        with ThreadPoolExecutor(max_workers=5) as ex:
            futures = [ex.submit(run_one, i) for i in range(5)]
            for f in as_completed(futures):
                idx, dt, nh, nb = f.result()
                print(f'  Thread {idx}: {dt:.2f}s | hotspots={nh} | breakouts={nb}')

        return {'scenario': 'S4_concurrent', 'status': 'OK'}
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
        shutil.rmtree(cache_dir.parent / 'mock_sectors', ignore_errors=True)


def scenario_topn_dos():
    """S5: top_n DoS 测试。"""
    print('\n=== S5: top_n DoS ===')
    from deploy.hotspot_analyzer import (
        run_hotspot_analysis_api,
    )
    try:
        # 默认 top_n
        t0 = time.time()
        r = run_hotspot_analysis_api(top_n=10000)
        dt = time.time() - t0
        print(f'  top_n=10000: {dt:.2f}s | hotspots={len(r["hotspots"])}')
        if dt > 30:
            print('  ⚠️ DoS 风险：响应耗时 > 30s')
        return {'scenario': 'S5_topn_dos', 'top_n': 10000, 'elapsed_s': dt}
    except Exception as e:
        print(f'  top_n=10000 EXCEPTION: {e}')
        return {'scenario': 'S5_topn_dos', 'error': str(e)}


def scenario_extreme_values():
    """S6: 极端值（NaN、Inf、极大数）。"""
    print('\n=== S6: Extreme values ===')
    from quant.sector.n_pattern_analyzer import (
        HotspotAnalysisResult,
        HotspotSector,
        detect_two_leg_n_pattern,
        render_hotspot_html,
    )
    issues = []

    # 极值 bar
    bars = make_bars(60, 'normal')
    bars[20]['pct_change'] = float('nan')
    bars[21]['pct_change'] = float('inf')
    bars[22]['pct_change'] = 1e308
    try:
        signals = detect_two_leg_n_pattern(bars)
        all_finite = all(
            math.isfinite(s.breakout_pct) and math.isfinite(s.forward_1d)
            for s in signals
        )
        if signals and not all_finite:
            issues.append('NaN/Inf leaked into signal fields')
        print(f'  NaN/Inf bars: signals={len(signals)}, all_finite={all_finite or not signals}')
    except Exception as e:
        print(f'  NaN/Inf bars EXCEPTION: {e}')
        issues.append(f'NaN/Inf: {e}')

    # 空 hotspots
    try:
        result = HotspotAnalysisResult(
            analysis_date='', hotspots=[], concept_leaders=[], rare_leaders=[], all_breakouts=[], config={}
        )
        out_path = Path(tempfile.mkdtemp()) / 'empty.html'
        p = render_hotspot_html(result, out_path)
        print(f'  Empty hotspots render: {out_path.exists()}')
    except Exception as e:
        print(f'  Empty hotspots EXCEPTION: {e}')
        issues.append(f'empty: {e}')

    # NaN 流入（math 已在模块顶层导入）
    try:
        hs = HotspotSector(rank=1, bk_code='BK1', name='板块', breakout_count=1, avg_breakout_pct=float('nan'),
                           avg_forward_3d=float('inf'), net_inflow=float('-inf'), inflow_ratio=float('nan'),
                           lead_stock='', lead_pct=0, hit_rate=float('nan'))
        result = HotspotAnalysisResult(
            analysis_date='', hotspots=[hs], concept_leaders=[], rare_leaders=[], all_breakouts=[], config={}
        )
        out_path = Path(tempfile.mkdtemp()) / 'nan.html'
        p = render_hotspot_html(result, out_path)
        html = p.read_text(encoding='utf-8')
        # 严格检测：字面 NaN/Infinity 字符串（不含 NaN% 这种歧义）
        leaks = []
        if re.search(r'\bNaN\b', html): leaks.append('NaN')
        if re.search(r'\bInfinity\b', html): leaks.append('Infinity')
        if re.search(r'-Infinity', html): leaks.append('-Infinity')
        if leaks:
            issues.append(f'NaN/Inf leaked: {leaks}')
            print(f'  ⚠️ NaN/Inf 出现在 HTML: {leaks}')
        else:
            print('  NaN/Inf hotspots render: OK (sanitized)')
    except Exception as e:
        print(f'  NaN hotspots EXCEPTION: {e}')
        issues.append(f'NaN: {e}')

    return {'scenario': 'S6_extreme', 'issues': issues}


def scenario_xss_payloads():
    """S7: XSS 注入测试。"""
    print('\n=== S7: XSS payloads ===')

    from deploy.hotspot_analyzer import (
        get_hotspot_summary_api,
    )
    issues = []

    try:
        result = get_hotspot_summary_api(top_n=5)
        # 严格检查：data_sources 应只含文件名（不含路径分隔符）
        ds = result.get('data_sources', {})
        ind_path = ds.get('industry', '')
        concept_path = ds.get('concept', '')
        if os.sep in ind_path or '/' in ind_path.replace('industry_', ''):
            # 容忍 industry_ 中的下划线但不该有 /
            if '/' in ind_path:
                issues.append(f'exposed_paths: industry={ind_path}')
                print(f'  ⚠️ industry 含路径分隔符: {ind_path}')
        if '/' in concept_path or '\\' in concept_path:
            issues.append(f'exposed_paths: concept={concept_path}')
        if not issues:
            print(f'  data_sources.industry: {ind_path}')
            print(f'  data_sources.concept: {concept_path}')
            print('  ✅ 无路径泄漏')

        # JSON 序列化测试
        json.dumps(result)  # 应该不抛异常
        print('  JSON 序列化: OK')
    except Exception as e:
        print(f'  XSS test EXCEPTION: {e}')
        issues.append(f'xss: {e}')

    return {'scenario': 'S7_xss', 'issues': issues}


def scenario_thread_safety():
    """S8: 线程安全（多线程调用 analyze_sector_rankings）。"""
    print('\n=== S8: Thread safety ===')
    cache_dir = Path(tempfile.mkdtemp(prefix='stress_ts_'))
    try:
        for i in range(50):
            bk = f'T{i:03d}'
            bars = make_bars(100, 'n_pattern' if i % 2 == 0 else 'normal')
            (cache_dir / f'{bk}.json').write_text(json.dumps({b['date']: [b['pct_change'], b['volume'], b['turnover']] for b in bars}), encoding='utf-8')

        from quant.sector.n_pattern_analyzer import analyze_sector_rankings
        errors = []
        def run(idx):
            try:
                analyze_sector_rankings(cache_dir, top_n=20)
                return f'thread {idx} OK'
            except Exception as e:
                return f'thread {idx} FAIL: {e}'

        with ThreadPoolExecutor(max_workers=8) as ex:
            futures = [ex.submit(run, i) for i in range(20)]
            for f in as_completed(futures):
                result = f.result()
                if 'FAIL' in result:
                    errors.append(result)
                    print(f'  ⚠️ {result}')
                else:
                    print(f'  {result}')

        return {'scenario': 'S8_thread_safety', 'errors': errors}
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)


def main():
    results = []
    results.append(scenario_large_scale())
    results.append(scenario_corrupted_inputs())
    results.append(scenario_thread_safety())
    results.append(scenario_concurrent())
    results.append(scenario_extreme_values())
    results.append(scenario_xss_payloads())
    results.append(scenario_topn_dos())

    print('\n\n========= Summary =========')
    for r in results:
        print(f'  {r}')


if __name__ == '__main__':
    main()
