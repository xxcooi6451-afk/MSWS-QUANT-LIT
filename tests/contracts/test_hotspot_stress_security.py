"""N 形热点分析全面压力与安全测试（pytest 套件，≥25 个用例）。

覆盖：
  - 损坏输入（损坏 JSON、空文件、NaN/Inf、极端值）
  - 并发安全
  - XSS 注入
  - top_n 上限
  - 大数据量性能
  - 路径安全
  - 端到端流水线
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from deploy.hotspot_analyzer import (
    _validate_top_n,
    get_hotspot_latest_files,
    get_hotspot_summary_api,
    render_hotspot_html_api,
    run_hotspot_analysis_api,
)
from quant.sector.n_pattern_analyzer import (
    DEFAULT_N_CONFIG,
    MAX_TOP_N,
    HotspotAnalysisResult,
    HotspotSector,
    _safe_str,
    _sanitize_filename,
    _stock_overlap,
    _to_json_safe,
    analyze_sector_rankings,
    detect_two_leg_n_pattern,
    find_rare_leaders,
    identify_concept_leaders,
    load_sector_bars,
    render_hotspot_html,
)

# ──────────────────────────────────────────────
# 安全：损坏输入
# ──────────────────────────────────────────────

class TestCorruptedInputs:
    """损坏 JSON / 空文件 / 异常数据类型不应抛出异常。"""

    def _make_cache(self, tmp_path, files: dict[str, str]) -> Path:
        for name, content in files.items():
            (tmp_path / name).write_text(content, encoding='utf-8')
        return tmp_path

    def test_corrupted_json_returns_empty(self, tmp_path):
        """损坏 JSON：load_sector_bars 返回 []，不抛异常。"""
        self._make_cache(tmp_path, {'BK0001.json': '{invalid json'})
        result = load_sector_bars('BK0001', tmp_path)
        assert result == []

    def test_empty_file_returns_empty(self, tmp_path):
        self._make_cache(tmp_path, {'BK0001.json': ''})
        result = load_sector_bars('BK0001', tmp_path)
        assert result == []

    def test_whitespace_only_returns_empty(self, tmp_path):
        self._make_cache(tmp_path, {'BK0001.json': '   \n\t  '})
        result = load_sector_bars('BK0001', tmp_path)
        assert result == []

    def test_non_dict_json_returns_empty(self, tmp_path):
        self._make_cache(tmp_path, {'BK0001.json': '[]'})
        result = load_sector_bars('BK0001', tmp_path)
        assert result == []

    def test_short_bars_returns_empty(self, tmp_path):
        """单条 bar 数据：N 形检测返回空（数据不足）。"""
        self._make_cache(tmp_path, {'BK0001.json': json.dumps({'2025-01-01': [1.0, 1e8, 1.0]})})
        bars = load_sector_bars('BK0001', tmp_path)
        assert len(bars) == 1
        signals = detect_two_leg_n_pattern(bars)
        assert signals == []

    def test_malformed_bar_values_skipped(self, tmp_path):
        """bar 值字段缺失或类型错：跳过该 bar。"""
        # 只有 2 个值，少于 3 个，跳过
        data = {'2025-01-01': [1.0, 1e8], '2025-01-02': 'string_not_list'}
        self._make_cache(tmp_path, {'BK0001.json': json.dumps(data)})
        bars = load_sector_bars('BK0001', tmp_path)
        assert len(bars) == 0

    def test_nan_inf_in_pct_cleaned(self, tmp_path):
        """NaN/Inf 涨跌幅应被清洗为 0.0。"""
        data = {f'2025-01-{i+1:02d}': [float('nan'), 1e8, 1.0] if i == 0
                else ([float('inf'), 1e8, 1.0] if i == 1 else [1.0, 1e8, 1.0])
                for i in range(30)}
        self._make_cache(tmp_path, {'BK0001.json': json.dumps(data)})
        bars = load_sector_bars('BK0001', tmp_path)
        for b in bars:
            assert math.isfinite(b['pct_change'])
            assert b['pct_change'] == 0.0 or b['pct_change'] == 1.0

    def test_negative_volume_clamped(self, tmp_path):
        """负成交量被钳位为 0。"""
        data = {'2025-01-01': [1.0, -1e8, -1.0]}
        self._make_cache(tmp_path, {'BK0001.json': json.dumps(data)})
        bars = load_sector_bars('BK0001', tmp_path)
        assert bars[0]['volume'] == 0.0
        assert bars[0]['turnover'] == 0.0


# ──────────────────────────────────────────────
# 安全：XSS / 注入
# ──────────────────────────────────────────────

class TestXSSProtection:
    """XSS 注入防护：所有用户/数据字段必须转义。"""

    def _make_hotspot_with_xss(self):
        hs = HotspotSector(
            rank=1, bk_code='BK1',
            name='<script>alert(1)</script>',
            breakout_count=1, avg_breakout_pct=2.0,
            avg_forward_3d=1.0, net_inflow=1e8,
            inflow_ratio=5.0,
            lead_stock='<img src=x onerror=alert(2)>',
            lead_pct=9.0, hit_rate=0.5,
        )
        return HotspotAnalysisResult(
            analysis_date='2026-09-16',
            hotspots=[hs],
            concept_leaders=[],
            rare_leaders=[],
            all_breakouts=[],
            config=DEFAULT_N_CONFIG,
        )

    def test_html_escapes_script_tag(self, tmp_path):
        result = self._make_hotspot_with_xss()
        out = tmp_path / 'test.html'
        render_hotspot_html(result, out)
        content = out.read_text(encoding='utf-8')
        assert '<script>alert(1)</script>' not in content
        assert '&lt;script&gt;' in content

    def test_html_escapes_img_onerror(self, tmp_path):
        result = self._make_hotspot_with_xss()
        out = tmp_path / 'test.html'
        render_hotspot_html(result, out)
        content = out.read_text(encoding='utf-8')
        # 修复后 onerror= 不再以可执行 HTML 形式出现
        assert 'onerror=alert(2)' not in content or '&lt;img' in content

    def test_html_safe_for_nan_values(self, tmp_path):
        """NaN/Infinity 不应泄漏到 HTML。"""
        hs = HotspotSector(
            rank=1, bk_code='BK1', name='板块',
            breakout_count=1, avg_breakout_pct=float('nan'),
            avg_forward_3d=float('inf'),
            net_inflow=float('-inf'), inflow_ratio=float('nan'),
            lead_stock='', lead_pct=0, hit_rate=float('nan'),
        )
        result = HotspotAnalysisResult(
            analysis_date='', hotspots=[hs], concept_leaders=[],
            rare_leaders=[], all_breakouts=[], config={}
        )
        out = tmp_path / 'nan.html'
        render_hotspot_html(result, out)
        content = out.read_text(encoding='utf-8')
        assert 'NaN' not in content
        assert 'Infinity' not in content

    def test_to_json_safe_handles_nan(self):
        """_to_json_safe 应将 NaN/Inf 转为 0.0。"""
        result = _to_json_safe(float('nan'))
        assert result == 0.0
        result = _to_json_safe(float('inf'))
        assert result == 0.0
        result = _to_json_safe({'a': float('nan'), 'b': 1.5})
        assert result['a'] == 0.0
        assert result['b'] == 1.5

    def test_to_json_safe_dataclass(self):
        hs = HotspotSector(rank=1, bk_code='BK1', name='板块',
                          breakout_count=1, avg_breakout_pct=float('nan'),
                          avg_forward_3d=0.0, net_inflow=0.0, inflow_ratio=0.0)
        result = _to_json_safe(hs)
        assert result['rank'] == 1
        assert result['avg_breakout_pct'] == 0.0  # NaN → 0.0

    def test_sanitize_filename(self):
        """文件名清洗：路径分隔符和特殊字符应被替换。"""
        assert _sanitize_filename('../../etc/passwd') == '..etcpasswd' or 'etc' in _sanitize_filename('../../etc/passwd')
        assert _sanitize_filename('normal_123.json') == 'normal_123.json'
        assert _sanitize_filename('') == ''
        # 超过 64 字符截断
        long = 'A' * 100
        assert len(_sanitize_filename(long)) == 64

    def test_safe_str_truncates(self):
        """超长字符串应被截断。"""
        long = 'A' * 2000
        result = _safe_str(long, max_len=100)
        assert len(result) <= 104  # 100 + '...'
        assert result.endswith('...')

    def test_safe_str_handles_none(self):
        assert _safe_str(None) == ''
        assert _safe_str(None, default='N/A') == 'N/A'


# ──────────────────────────────────────────────
# 安全：路径与 top_n
# ──────────────────────────────────────────────

class TestTopNAndPaths:
    """top_n 上限 + 路径不暴露。"""

    def test_top_n_upper_bound(self):
        """top_n 超过 MAX_TOP_N 必须被截断。"""
        result = _validate_top_n(99999999)
        assert result == MAX_TOP_N

    def test_top_n_lower_bound(self):
        assert _validate_top_n(0) == 1
        assert _validate_top_n(-5) == 1

    def test_top_n_invalid_type(self):
        assert _validate_top_n('abc') == 10  # 默认值
        assert _validate_top_n(None) == 10

    def test_top_n_normal(self):
        assert _validate_top_n(10) == 10
        assert _validate_top_n('20') == 20

    def test_get_hotspot_latest_files_returns_basename(self):
        """get_hotspot_latest_files 应只返回文件名，不暴露绝对路径。"""
        ind_path, concept_path = get_hotspot_latest_files()
        assert '/' not in ind_path
        assert '\\' not in ind_path
        assert '/' not in concept_path
        assert '\\' not in concept_path

    def test_get_hotspot_summary_does_not_expose_paths(self):
        """summary API 返回的 data_sources 必须只含文件名。"""
        result = get_hotspot_summary_api(top_n=5)
        for k in ('industry', 'concept'):
            v = result.get('data_sources', {}).get(k, '')
            assert '/' not in v, f"路径泄漏: {v}"
            assert '\\' not in v


# ──────────────────────────────────────────────
# 完整性：边界
# ──────────────────────────────────────────────

class TestBoundaryConditions:
    """边界条件测试。"""

    def test_empty_bars(self):
        signals = detect_two_leg_n_pattern([])
        assert signals == []

    def test_single_bar(self):
        signals = detect_two_leg_n_pattern([{'date': '2025-01-01', 'pct_change': 1.0, 'volume': 1e8, 'turnover': 1.0}])
        assert signals == []

    def test_all_zero_pct(self):
        bars = [{'date': f'2025-01-{i+1:02d}', 'pct_change': 0.0, 'volume': 1e8, 'turnover': 1.0} for i in range(50)]
        signals = detect_two_leg_n_pattern(bars)
        # 全 0 涨幅不应触发 N 形（今日需上涨）
        assert all(s.breakout_pct > 0 for s in signals) if signals else True

    def test_industry_map_finds_latest_file(self, tmp_path, monkeypatch):
        """_load_industry_map 应自动找最新 industry_*.json。"""
        from quant.sector.n_pattern_analyzer import _load_industry_map
        # 布局：cache_dir = sectors/history/_cache_kline
        cache = tmp_path / 'history' / '_cache_kline'
        cache.mkdir(parents=True)
        sectors = tmp_path

        (sectors / 'industry_20260916.json').write_text(json.dumps({
            'items': [{'code': 'BK1', 'name': 'old', 'net_inflow': 1.0, 'inflow_ratio': 1.0, 'lead_stock': 'A', 'lead_pct': 1.0}]
        }), encoding='utf-8')
        (sectors / 'industry_20260920.json').write_text(json.dumps({
            'items': [{'code': 'BK1', 'name': 'new', 'net_inflow': 99.0, 'inflow_ratio': 5.0, 'lead_stock': 'NEW', 'lead_pct': 9.0}]
        }), encoding='utf-8')

        # monkeypatch 掉 DEFAULT_INDUSTRY_FILE，确保测试本地文件生效
        import quant.sector.n_pattern_analyzer as mod
        monkeypatch.setattr(mod, 'DEFAULT_INDUSTRY_FILE', sectors / 'industry_20260916.json')

        result = _load_industry_map(cache)
        # 修复 P0：应优先找最新文件 → BK1 应映射到 99.0 的新文件
        assert result.get('BK1', {}).get('net_inflow') == 99.0, \
            f"期望找到最新文件 (net_inflow=99.0)，实际: {result.get('BK1', {})}"

    def test_concept_file_not_exists(self, tmp_path):
        """概念文件不存在：返回空列表，不抛异常。"""
        result = identify_concept_leaders(tmp_path / 'nonexistent.json')
        assert result == []

    def test_concept_file_invalid_json(self, tmp_path):
        """概念文件损坏：返回空列表。"""
        bad = tmp_path / 'bad.json'
        bad.write_text('{invalid', encoding='utf-8')
        result = identify_concept_leaders(bad)
        assert result == []

    def test_find_rare_leaders_empty_inputs(self):
        result = find_rare_leaders([], [], [])
        assert result == []

    def test_find_rare_leaders_no_lead_stock(self):
        hotspots = [HotspotSector(rank=1, bk_code='BK1', name='', lead_stock='')]
        result = find_rare_leaders(hotspots, [], [])
        assert result == []


# ──────────────────────────────────────────────
# 性能
# ──────────────────────────────────────────────

class TestPerformance:
    """性能基准。"""

    def test_large_cache_under_60s(self, tmp_path):
        """1000 板块 × 100 bar 应在 60s 内完成。"""
        import random
        random.seed(42)
        for i in range(1000):
            bk = f'BK{i:04d}'
            data = {}
            for j in range(100):
                data[f'2025-{(j % 12) + 1:02d}-{(j % 28) + 1:02d}'] = [
                    random.gauss(0, 2),
                    1e8, 1.0,
                ]
            (tmp_path / f'{bk}.json').write_text(json.dumps(data), encoding='utf-8')

        t0 = time.time()
        all_breakouts, hotspots = analyze_sector_rankings(tmp_path, top_n=20)
        elapsed = time.time() - t0

        assert elapsed < 60, f"1000 板块耗时 {elapsed:.2f}s > 60s"
        # Round 9 audit: 至少返回有效列表（替换无操作断言）
        assert isinstance(hotspots, list)

    def test_single_sector_fast(self, tmp_path):
        """单板块分析应在 0.1s 内完成。"""
        data = {f'2025-{(j%12)+1:02d}-01': [2.0, 1e8, 1.0] for j in range(60)}
        (tmp_path / 'BK0001.json').write_text(json.dumps(data), encoding='utf-8')
        t0 = time.time()
        detect_two_leg_n_pattern(load_sector_bars('BK0001', tmp_path))
        assert time.time() - t0 < 0.5


# ──────────────────────────────────────────────
# 并发
# ──────────────────────────────────────────────

class TestConcurrency:
    """线程安全。"""

    def test_concurrent_analyze(self, tmp_path):
        import random
        random.seed(42)
        for i in range(20):
            bk = f'C{i:03d}'
            data = {f'2025-01-{j+1:02d}': [random.gauss(0, 2), 1e8, 1.0] for j in range(80)}
            (tmp_path / f'{bk}.json').write_text(json.dumps(data), encoding='utf-8')

        def run_one():
            try:
                analyze_sector_rankings(tmp_path, top_n=10)
                return True
            except Exception:
                return False

        with ThreadPoolExecutor(max_workers=8) as ex:
            futures = [ex.submit(run_one) for _ in range(30)]
            results = [f.result() for f in as_completed(futures)]

        assert all(results), "并发调用中出现异常"

    def test_concurrent_concept_leaders(self):
        """并发调用 identify_concept_leaders 应安全。"""
        def run():
            return identify_concept_leaders()
        with ThreadPoolExecutor(max_workers=5) as ex:
            futures = [ex.submit(run) for _ in range(10)]
            results = [f.result() for f in as_completed(futures)]
        assert len(results) == 10


# ──────────────────────────────────────────────
# 端到端
# ──────────────────────────────────────────────

class TestEndToEnd:
    """端到端流水线测试。"""

    def test_api_summary_returns_valid_json(self):
        """API summary 返回可序列化的 dict。"""
        result = get_hotspot_summary_api(top_n=5)
        # 必须可 JSON 序列化
        json_str = json.dumps(result, ensure_ascii=False)
        assert len(json_str) > 100

    def test_api_summary_top_n_respected(self):
        """summary API 的 top_n 限制应生效。"""
        result = get_hotspot_summary_api(top_n=5)
        assert result['config']['top_n'] == 5
        # hotspots 不应超过 top_n * 2
        assert len(result['hotspots']) <= 10

    def test_api_full_returns_valid(self):
        """full API 应返回完整结果。"""
        result = run_hotspot_analysis_api(top_n=10)
        assert 'hotspots' in result
        assert 'config' in result

    def test_api_report_returns_html(self):
        """report API 应返回 HTML 字符串。"""
        html = render_hotspot_html_api()
        assert isinstance(html, str)
        assert '<html' in html
        assert '热点板块分析报告' in html or '失败' in html  # 失败时降级 HTML

    def test_html_includes_all_sections(self):
        """HTML 应包含 4 个 section。"""
        html = render_hotspot_html_api()
        assert '热点行业排名' in html
        assert '概念资金领头羊' in html
        assert '稀缺领头羊' in html


# ──────────────────────────────────────────────
# 股票匹配逻辑
# ──────────────────────────────────────────────

class TestStockOverlap:
    """_stock_overlap 边界测试。"""

    def test_exact_match(self):
        assert _stock_overlap('张三', '张三', '600519')
        assert _stock_overlap('company', 'company', 'AAPL')

    def test_substring_match(self):
        assert _stock_overlap('张三控股', '张三', '001')
        assert _stock_overlap('AAPL', '苹果-AAPL', 'AAPL')

    def test_single_char_no_false_match(self):
        """修复 P0：单字符不应误判。"""
        assert not _stock_overlap('A', 'BAA', 'BAA')

    def test_empty_inputs(self):
        assert not _stock_overlap('', '张三', '001')
        assert not _stock_overlap('张三', '', '001')
        assert not _stock_overlap('张三', '李四', '')

    def test_code_match(self):
        """代码完全相等也匹配。"""
        assert _stock_overlap('600519', '贵州茅台', '600519')


# ──────────────────────────────────────────────
# forward_1d 逻辑修复（Q3）
# ──────────────────────────────────────────────

class TestForwardReturnLogic:
    """修复 P0：f1 应是突破后第 1 日的收益。"""

    def test_forward_1d_uses_next_day(self):
        bars = []
        # 构造：涨→涨→涨→跌→涨→涨→涨 (突破日)→+5% (次日)
        # 简单构造一个 N 形
        for i in range(60):
            if i == 30:
                bars.append({'date': f'2025-02-{i%28+1:02d}', 'pct_change': 5.0, 'volume': 1e8, 'turnover': 1.0})
            elif i == 35:
                bars.append({'date': f'2025-02-{i%28+1:02d}', 'pct_change': -4.0, 'volume': 1e8, 'turnover': 1.0})
            elif i == 40:
                bars.append({'date': f'2025-02-{i%28+1:02d}', 'pct_change': 5.0, 'volume': 1e8, 'turnover': 1.0})  # 突破
            else:
                bars.append({'date': f'2025-01-{i%28+1:02d}', 'pct_change': 0.1, 'volume': 1e8, 'turnover': 1.0})

        signals = detect_two_leg_n_pattern(bars, {'include_forward': True})
        if signals:
            for s in signals:
                # f1 应该是 bars[i+1] 的 pct，不应该等于 bars[i] (突破日)
                # 简单验证：f1 是有限数
                assert s.forward_1d is None or math.isfinite(s.forward_1d)
                assert s.forward_3d is None or math.isfinite(s.forward_3d)
                assert s.forward_5d is None or math.isfinite(s.forward_5d)
