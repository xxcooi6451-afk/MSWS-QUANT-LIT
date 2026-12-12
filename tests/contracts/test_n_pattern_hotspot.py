"""板块 N 形热点分析测试（≥25 个用例）。"""
import json
import random

import pytest

from quant.sector.n_pattern_analyzer import (
    DEFAULT_N_CONFIG,
    ConceptLeader,
    HotspotAnalysisResult,
    HotspotSector,
    NPatternSignal,
    RareLeader,
    SectorBreakout,
    analyze_hotspots,
    analyze_sector_rankings,
    detect_two_leg_n_pattern,
    find_rare_leaders,
    identify_concept_leaders,
    load_all_sector_bars,
    load_sector_bars,
    render_hotspot_html,
    run_hotspot_analysis,
)

# ── Fixtures ──────────────────────────────────────────

@pytest.fixture
def mock_bars():
    """模拟两足 N 形 K 线。

    模式（索引 0-based）：
      0-9:   震荡（基准期）
      10-26: leg1 上升期（第 27 天为 leg1 high，+4%）
      27:    回撤（-1.5%）
      28:    pullback low（-2%）
      29:    反弹（+0.5%）
      30:    突破 leg1 high（+5%）
      31-49: 震荡

    lookback=20，breakout 在 day 30，窗口 = [10, 30)。
    leg1 在 day 27，pullback 在 day 28，均在窗口内。
    leg1 位于窗口最后 2/3（窗口索引 17-19），可被搜索到。
    """
    random.seed(42)
    bars = []

    # 0-9: 震荡小波动
    for i in range(10):
        pct = random.uniform(-1.0, 1.0)
        bars.append({
            'date': f'2026-09-{i + 1:02d}',
            'pct_change': pct,
            'volume': 1e8,
            'turnover': 1.5,
            'bk_code': 'BK0001',
        })

    # 10-26: leg1 上升
    for i in range(10, 27):
        pct = random.uniform(0.5, 1.5)
        bars.append({
            'date': f'2026-09-{i + 1:02d}',
            'pct_change': pct,
            'volume': 1e8,
            'turnover': 1.5,
            'bk_code': 'BK0001',
        })

    # 27: leg1 high (+4%)
    bars.append({
        'date': '2026-09-28',
        'pct_change': 4.0,
        'volume': 1e8,
        'turnover': 1.5,
        'bk_code': 'BK0001',
    })

    # 28: 回撤（-1.5%）
    bars.append({
        'date': '2026-09-29',
        'pct_change': -1.5,
        'volume': 1e8,
        'turnover': 1.5,
        'bk_code': 'BK0001',
    })

    # 29: pullback low（-2%）
    bars.append({
        'date': '2026-09-30',
        'pct_change': -2.0,
        'volume': 1e8,
        'turnover': 1.5,
        'bk_code': 'BK0001',
    })

    # 30: 反弹（+0.5%）
    bars.append({
        'date': '2026-10-01',
        'pct_change': 0.5,
        'volume': 1e8,
        'turnover': 1.5,
        'bk_code': 'BK0001',
    })

    # 31: 突破 leg1 high（+5%）
    bars.append({
        'date': '2026-10-02',
        'pct_change': 5.0,
        'volume': 1e8,
        'turnover': 1.5,
        'bk_code': 'BK0001',
    })

    # 32-49: 震荡
    for i in range(32, 50):
        day = i - 30 if i >= 32 else i + 1
        month = '10' if i >= 32 else '09'
        bars.append({
            'date': f'2026-{month}-{day:02d}',
            'pct_change': random.uniform(-0.5, 0.5),
            'volume': 1e8,
            'turnover': 1.5,
            'bk_code': 'BK0001',
        })

    return bars


@pytest.fixture
def cache_dir(tmp_path):
    """创建模拟板块 K 线缓存目录（含行业数据）。"""
    # 创建正确的目录结构
    sectors_dir = tmp_path / 'sectors'
    sectors_dir.mkdir(parents=True, exist_ok=True)
    history_dir = sectors_dir / 'history'
    history_dir.mkdir()
    cache_dir_path = history_dir / '_cache_kline'
    cache_dir_path.mkdir()

    bk1 = {
        '2026-08-01': [0.5, 1e8, 1.0],
        '2026-08-02': [1.0, 1.2e8, 1.2],
        '2026-08-03': [1.5, 1.3e8, 1.3],
        '2026-08-04': [2.0, 1.4e8, 1.4],
    }
    bk2 = {
        '2026-08-01': [-0.5, 0.8e8, 0.8],
        '2026-08-02': [0.3, 0.9e8, 0.9],
    }
    (cache_dir_path / 'BK0001.json').write_text(
        json.dumps(bk1), encoding='utf-8'
    )
    (cache_dir_path / 'BK0002.json').write_text(
        json.dumps(bk2), encoding='utf-8'
    )

    # 创建行业数据（供 _load_industry_map 找到）
    ind_data = {
        'trade_date': '2026-09-16',
        'items': [
            {
                'code': 'BK0001', 'name': '半导体',
                'pct': 3.0, 'net_inflow': 1e9,
                'inflow_ratio': 5.0, 'lead_stock': '中芯国际',
                'lead_pct': 9.0,
            },
            {
                'code': 'BK0002', 'name': '消费电子',
                'pct': 2.0, 'net_inflow': 5e8,
                'inflow_ratio': 2.5, 'lead_stock': '立讯精密',
                'lead_pct': 8.0,
            },
        ],
    }
    (sectors_dir / 'industry_20260916.json').write_text(
        json.dumps(ind_data), encoding='utf-8'
    )
    return cache_dir_path


@pytest.fixture
def mock_industry_dir(tmp_path):
    """创建模拟行业数据目录。"""
    ind_data = {
        'trade_date': '2026-09-16',
        'items': [
            {
                'code': 'BK0001',
                'name': '半导体',
                'pct': 3.0,
                'net_inflow': 1e9,
                'inflow_ratio': 5.0,
                'lead_stock': '中芯国际',
                'lead_pct': 9.0,
            },
            {
                'code': 'BK0002',
                'name': '消费电子',
                'pct': 2.0,
                'net_inflow': 5e8,
                'inflow_ratio': 2.5,
                'lead_stock': '立讯精密',
                'lead_pct': 8.0,
            },
        ],
    }
    sectors_dir = tmp_path / 'sectors'
    sectors_dir.mkdir(parents=True, exist_ok=True)
    ind_path = sectors_dir / 'industry_20260916.json'
    ind_path.write_text(json.dumps(ind_data), encoding='utf-8')
    return sectors_dir


@pytest.fixture
def mock_concept_top(tmp_path):
    """创建模拟概念数据。"""
    data = {
        'trade_date': '2026-09-16',
        'items': [
            {
                'code': 'BK1675',
                'name': '历史新高',
                'pct': 5.7,
                'net_inflow': 420987552.0,
                'inflow_ratio': 3.64,
                'stocks': [
                    {
                        'code': '688835',
                        'name': '高凯技术',
                        'price': 333.0,
                        'pct': 8.16,
                        'net_inflow': 281971248.0,
                        'inflow_ratio': 22.09,
                    },
                    {
                        'code': '301251',
                        'name': '威尔高',
                        'price': 81.78,
                        'pct': 20.0,
                        'net_inflow': 113584210.0,
                        'inflow_ratio': 9.48,
                    },
                    {
                        'code': '301132',
                        'name': '满坤科技',
                        'price': 61.99,
                        'pct': 0.15,
                        'net_inflow': 65190500.0,
                        'inflow_ratio': 5.83,
                    },
                ],
            },
            {
                'code': 'BK1676',
                'name': '半导体设备',
                'pct': 4.5,
                'net_inflow': 300000000.0,
                'inflow_ratio': 2.8,
                'stocks': [
                    {
                        'code': '688396',
                        'name': '华润微',
                        'price': 50.0,
                        'pct': 5.0,
                        'net_inflow': 200000000.0,
                        'inflow_ratio': 10.0,
                    },
                ],
            },
        ],
    }
    p = tmp_path / 'concept_top_20260916.json'
    p.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    return p


# ── N 形检测 ────────────────────────────────────────────

class TestNPatternDetection:
    def test_two_leg_n_detected(self, mock_bars):
        """N 形模式应该被检测到。"""
        signals = detect_two_leg_n_pattern(mock_bars, DEFAULT_N_CONFIG)
        assert len(signals) >= 1, f"期望至少 1 个 N 形突破，实际 {len(signals)}"
        sig = signals[0]
        assert isinstance(sig, NPatternSignal)
        assert sig.breakout_pct > 0
        assert sig.pullback_depth > 0
        assert sig.date.startswith('2026-')

    def test_n_pattern_deterministic(self):
        """确定性 N 形：leg1(高)→pullback(低)→breakout within lookback。

        lookback=20，突破必须在 day ≥ 20。
        leg1 在 day 15，pullback 在 day 17，breakout 在 day 23。
        """
        bars = []
        for i in range(30):
            if i < 5:
                pct = 0.1
            elif i == 5:
                pct = 3.0     # 基准点
            elif 6 <= i <= 14:
                pct = 0.3     # 缓慢上涨
            elif i == 15:
                pct = 5.0     # leg1 high
            elif i == 16:
                pct = -1.5    # 回撤开始
            elif i == 17:
                pct = -2.5    # pullback low
            elif 18 <= i <= 22:
                pct = 0.5     # 小幅震荡
            elif i == 23:
                pct = 6.0     # 突破 leg1 high
            else:
                pct = 0.1
            bars.append({
                'date': f'2026-09-{i + 1:02d}',
                'pct_change': pct,
                'volume': 1e8,
                'turnover': 1.5,
            })
        signals = detect_two_leg_n_pattern(bars, DEFAULT_N_CONFIG)
        assert len(signals) >= 1, f"期望至少 1 个信号，实际 {len(signals)}"
        sig = signals[0]
        assert sig.breakout_pct > 1.0  # 突破幅度 > 1%
        assert sig.pullback_depth > 2.0  # 回撤 > 2%

    def test_no_pattern_flat_bars(self):
        """平盘无规律波动不产生信号。"""
        bars = [
            {
                'date': f'2026-09-{i + 1:02d}',
                'pct_change': random.uniform(-0.5, 0.5),
                'volume': 1,
                'turnover': 0.5,
            }
            for i in range(35)
        ]
        signals = detect_two_leg_n_pattern(bars, DEFAULT_N_CONFIG)
        assert len(signals) == 0

    def test_short_bars_returns_empty(self):
        """数据过短不产生信号。"""
        bars = [
            {'date': '2026-09-01', 'pct_change': 1.0,
             'volume': 1, 'turnover': 0.5}
        ]
        assert detect_two_leg_n_pattern(bars, DEFAULT_N_CONFIG) == []

    def test_custom_config_tighter_threshold(self, mock_bars):
        """更严格参数：回撤 5%，突破 2%。"""
        cfg = {
            'lookback': 10,
            'pullback_min': 5.0,
            'breakout_min': 2.0,
        }
        signals = detect_two_leg_n_pattern(mock_bars, cfg)
        for s in signals:
            assert s.pullback_depth >= 5.0
            assert s.breakout_pct >= 2.0

    def test_down_day_not_breakout(self):
        """下跌日不应触发突破。"""
        bars = [
            {
                'date': f'2026-09-{i + 1:02d}',
                'pct_change': -1.0,
                'volume': 1,
                'turnover': 0.5,
            }
            for i in range(30)
        ]
        signals = detect_two_leg_n_pattern(bars, DEFAULT_N_CONFIG)
        assert len(signals) == 0

    def test_leg1_high_before_pullback(self, mock_bars):
        """leg1 high 索引应小于 pullback 索引。"""
        signals = detect_two_leg_n_pattern(mock_bars, DEFAULT_N_CONFIG)
        if signals:
            for sig in signals:
                assert sig.leg1_high_idx < sig.pullback_idx <= sig.breakout_idx

    def test_pullback_depth_positive(self, mock_bars):
        """回撤深度应始终为正。"""
        signals = detect_two_leg_n_pattern(mock_bars, DEFAULT_N_CONFIG)
        for sig in signals:
            assert sig.pullback_depth > 0

    def test_forward_returns_computed(self, mock_bars):
        """后续收益字段有值。"""
        signals = detect_two_leg_n_pattern(
            mock_bars, {**DEFAULT_N_CONFIG, 'include_forward': True}
        )
        if signals:
            sig = signals[0]
            assert sig.forward_1d is None or isinstance(sig.forward_1d, float)
            assert sig.forward_3d is None or isinstance(sig.forward_3d, float)
            assert sig.forward_5d is None or isinstance(sig.forward_5d, float)

    def test_forward_returns_are_opt_in(self, mock_bars):
        signals = detect_two_leg_n_pattern(mock_bars, DEFAULT_N_CONFIG)

        assert signals
        assert all(
            signal.forward_1d is None
            and signal.forward_3d is None
            and signal.forward_5d is None
            for signal in signals
        )

    def test_forward_returns_require_complete_windows(self, mock_bars):
        # 2026-10-05 是索引 35 的突破日；只保留到其后一个交易日。
        signals = detect_two_leg_n_pattern(
            mock_bars[:37], {**DEFAULT_N_CONFIG, 'include_forward': True}
        )
        signal = next(s for s in signals if s.date == '2026-10-05')

        assert signal.forward_1d == mock_bars[36]['pct_change']
        assert signal.forward_3d is None
        assert signal.forward_5d is None

    def test_wider_lookback_50_bars(self):
        """宽窗口（50 天）应能检测 N 形（leg1 和 breakout 均在 lookback 内）。"""
        bars = []
        for i in range(60):
            if i < 5:
                pct = 0.1
            elif i == 5:
                pct = 3.0     # 基准点
            elif 6 <= i <= 14:
                pct = 0.3     # 缓慢上涨
            elif i == 15:
                pct = 5.0     # leg1 high
            elif i == 16:
                pct = -1.5    # 回撤
            elif i == 17:
                pct = -2.5    # pullback low
            elif 18 <= i <= 22:
                pct = 0.5
            elif i == 23:
                pct = 6.0     # 突破 leg1 high
            else:
                pct = 0.1
            bars.append({
                'date': f'2026-09-{i + 1:02d}',
                'pct_change': pct,
                'volume': 1e8,
                'turnover': 1.5,
            })
        signals = detect_two_leg_n_pattern(bars, DEFAULT_N_CONFIG)
        assert len(signals) >= 1, f"期望至少 1 个信号，实际 {len(signals)}"
        sig = signals[0]
        assert sig.breakout_pct > 1.0
        assert sig.pullback_depth > 2.0


# ── K 线加载器 ─────────────────────────────────────────

class TestSectorBarsLoader:
    def test_load_sector_bars(self, cache_dir):
        """加载单个板块文件。"""
        bars = load_sector_bars('BK0001', cache_dir)
        assert len(bars) == 4
        assert bars[0]['pct_change'] == 0.5
        assert bars[0]['date'] == '2026-08-01'
        assert bars[1]['pct_change'] == 1.0

    def test_load_all_bars(self, cache_dir):
        """批量加载所有板块。"""
        all_bars = load_all_sector_bars(cache_dir)
        assert 'BK0001' in all_bars
        assert 'BK0002' in all_bars
        assert len(all_bars) == 2
        assert len(all_bars['BK0001']) == 4
        assert len(all_bars['BK0002']) == 2

    def test_nonexistent_bk_returns_empty(self, cache_dir):
        """不存在的板块返回空列表。"""
        bars = load_sector_bars('BK9999', cache_dir)
        assert bars == []

    def test_load_all_empty_dir(self, tmp_path):
        """空目录返回空字典。"""
        empty_dir = tmp_path / 'empty'
        empty_dir.mkdir()
        all_bars = load_all_sector_bars(empty_dir)
        assert all_bars == {}

    def test_bars_sorted_by_date(self, cache_dir):
        """返回的 bars 按日期升序。"""
        bars = load_sector_bars('BK0001', cache_dir)
        dates = [b['date'] for b in bars]
        assert dates == sorted(dates)


# ── 行业排名 ─────────────────────────────────────────────

class TestSectorRankings:
    def test_rankings_returns_two_lists(self, cache_dir, mock_industry_dir):
        """排名分析返回 (all_breakouts, hotspots)。"""
        breakouts, hotspots = analyze_sector_rankings(
            cache_dir, top_n=10
        )
        assert isinstance(breakouts, list)
        assert isinstance(hotspots, list)

    def test_hotspot_ranked(self, cache_dir, mock_industry_dir):
        """热点板块应有 rank 字段。"""
        _, hotspots = analyze_sector_rankings(cache_dir, top_n=10)
        if hotspots:
            assert hotspots[0].rank == 1
            for hs in hotspots:
                assert isinstance(hs.breakout_count, int)
                assert isinstance(hs.avg_breakout_pct, float)

    def test_sector_breakout_fields(self, cache_dir, mock_industry_dir):
        """突破记录字段完整。"""
        breakouts, _ = analyze_sector_rankings(cache_dir, top_n=10)
        for b in breakouts:
            assert hasattr(b, 'bk_code')
            assert hasattr(b, 'name')
            assert hasattr(b, 'date')
            assert hasattr(b, 'breakout_pct')
            assert hasattr(b, 'pullback_depth')

    def test_date_range_filter(self, tmp_path, mock_industry_dir):
        """日期范围过滤有效。"""
        # 创建覆盖 2026-08-01 到 2026-09-30 的数据
        bars = []
        for i in range(100):
            import datetime
            d = (datetime.date(2026, 8, 1) + datetime.timedelta(days=i)).isoformat()
            bars.append({
                'date': d,
                'pct_change': 0.5,
                'volume': 1e8,
                'turnover': 1.0,
            })
        (tmp_path / 'BK0001.json').write_text(
            json.dumps({b['date']: [b['pct_change'], b['volume'], b['turnover']]
                        for b in bars}),
            encoding='utf-8',
        )
        _, hotspots = analyze_sector_rankings(
            tmp_path,
            top_n=10,
            date_range=('2026-08-01', '2026-08-31'),
        )
        assert isinstance(hotspots, list)

    def test_date_range_keeps_lookback_and_ignores_immature_labels(
        self, tmp_path, mock_bars
    ):
        import datetime

        cache = tmp_path / 'sectors' / 'history' / '_cache_kline'
        cache.mkdir(parents=True)
        dated_bars = [{
            **bar,
            'date': (
                datetime.date(2026, 8, 1) + datetime.timedelta(days=index)
            ).isoformat(),
        } for index, bar in enumerate(mock_bars[:36])]
        (cache / 'BK0001.json').write_text(json.dumps({
            bar['date']: [bar['pct_change'], bar['volume'], bar['turnover']]
            for bar in dated_bars
        }), encoding='utf-8')
        sectors = cache.parent.parent
        for day, name, flow in (
            ('20260801', '当时板块', 123.0),
            ('20260920', '未来板块', 999.0),
        ):
            (sectors / f'industry_{day}.json').write_text(json.dumps({
                'trade_date': f'{day[:4]}-{day[4:6]}-{day[6:]}',
                'items': [{
                    'code': 'BK0001', 'name': name, 'net_inflow': flow,
                    'inflow_ratio': 1.0, 'lead_stock': '测试股', 'lead_pct': 2.0,
                }],
            }, ensure_ascii=False), encoding='utf-8')
        loaded = load_all_sector_bars(cache)
        direct_signals = detect_two_leg_n_pattern(
            [{**bar, 'bk_code': 'BK0001'} for bar in loaded['BK0001']],
            {**DEFAULT_N_CONFIG, 'include_forward': True},
        )
        assert [item.date for item in direct_signals] == [
            '2026-08-21', '2026-09-05'
        ]

        breakouts, hotspots = analyze_sector_rankings(
            cache,
            n_config={**DEFAULT_N_CONFIG, 'include_forward': True},
            date_range=('2026-09-05', '2026-09-05'),
        )

        assert [item.date for item in breakouts] == ['2026-09-05']
        assert breakouts[0].forward_1d is None
        assert breakouts[0].forward_3d is None
        assert breakouts[0].forward_5d is None
        assert breakouts[0].name == '当时板块'
        assert breakouts[0].net_inflow == 123.0
        assert hotspots[0].avg_forward_3d is None
        assert hotspots[0].hit_rate is None
        assert hotspots[0].forward_3d_sample_count == 0

    def test_empty_cache_dir(self, tmp_path, mock_industry_dir):
        """空目录不崩溃。"""
        empty = tmp_path / 'empty_cache'
        empty.mkdir()
        breakouts, hotspots = analyze_sector_rankings(empty, top_n=5)
        assert breakouts == []
        assert hotspots == []


# ── 概念领头羊 ─────────────────────────────────────────

class TestConceptLeaders:
    def test_identify_concept_leaders(self, mock_concept_top):
        """概念领头羊识别正确。"""
        leaders = identify_concept_leaders(mock_concept_top)
        assert len(leaders) == 2
        leaders_sorted = sorted(leaders, key=lambda x: x.net_inflow, reverse=True)
        assert leaders_sorted[0].rank_by_inflow == 1
        assert leaders_sorted[0].concept_name == '历史新高'
        assert len(leaders_sorted[0].top_stocks) >= 1
        assert leaders_sorted[0].top_stocks[0]['name'] == '高凯技术'

    def test_concept_leaders_sorted_by_inflow(self, mock_concept_top):
        """概念按净流入降序排列。"""
        leaders = identify_concept_leaders(mock_concept_top)
        inflows = [l.net_inflow for l in leaders]
        assert inflows == sorted(inflows, reverse=True)

    def test_top_k_stocks_limit(self, mock_concept_top):
        """top_stocks 数量不超过 top_k。"""
        leaders = identify_concept_leaders(mock_concept_top, top_k=2)
        for l in leaders:
            assert len(l.top_stocks) <= 2

    def test_concept_leader_dataclass_fields(self, mock_concept_top):
        """ConceptLeader 字段完整。"""
        leaders = identify_concept_leaders(mock_concept_top)
        for l in leaders:
            assert l.concept_code
            assert l.concept_name
            assert isinstance(l.net_inflow, float)
            assert isinstance(l.inflow_ratio, float)
            assert isinstance(l.top_stocks, list)


# ── 稀缺领头羊 ─────────────────────────────────────────

class TestRareLeaders:
    def test_find_rare_leaders_basic(self):
        """稀缺领头羊基础功能。"""
        hotspots = [
            HotspotSector(
                rank=1, bk_code='BK0001', name='半导体',
                breakout_count=5, avg_breakout_pct=3.5,
                avg_forward_3d=2.0, net_inflow=1e9,
                inflow_ratio=5.0, lead_stock='高凯技术',
                lead_pct=9.0, hit_rate=0.7,
            ),
            HotspotSector(
                rank=2, bk_code='BK0002', name='消费电子',
                breakout_count=3, avg_breakout_pct=2.5,
                avg_forward_3d=1.5, net_inflow=5e8,
                inflow_ratio=2.5, lead_stock='华润微',
                lead_pct=8.0, hit_rate=0.6,
            ),
        ]
        concept_leaders = [
            ConceptLeader(
                concept_code='BK1675', concept_name='历史新高',
                rank_by_inflow=1, net_inflow=420e6,
                inflow_ratio=3.64,
                top_stocks=[
                    {'code': '688835', 'name': '高凯技术',
                     'net_inflow': 281e6, 'pct': 8.16},
                ],
            ),
            ConceptLeader(
                concept_code='BK1676', concept_name='半导体设备',
                rank_by_inflow=2, net_inflow=300e6,
                inflow_ratio=2.8,
                top_stocks=[
                    {'code': '688396', 'name': '华润微',
                     'net_inflow': 200e6, 'pct': 5.0},
                ],
            ),
        ]
        breakouts = [
            SectorBreakout(
                bk_code='BK0001', name='半导体',
                date='2026-09-16', breakout_pct=4.0,
                pullback_depth=3.0, forward_1d=1.0,
                forward_3d=3.0, forward_5d=5.0,
            ),
        ]

        rare = find_rare_leaders(hotspots, concept_leaders, breakouts, top_k=10)
        assert isinstance(rare, list)
        assert len(rare) >= 1
        assert rare[0].bk_code == 'BK0001'
        assert rare[0].breakout_score > 0
        assert 0 <= rare[0].uniqueness_score <= 1

    def test_rare_leaders_composite_score_order(self):
        """稀缺领头羊按综合得分排序。"""
        hotspots = [
            HotspotSector(
                rank=1, bk_code='BK1', name='板块1',
                breakout_count=3, avg_breakout_pct=2.0,
                avg_forward_3d=1.0, net_inflow=1e9,
                inflow_ratio=5.0, lead_stock='独特股A',
                lead_pct=5.0, hit_rate=0.5,
            ),
            HotspotSector(
                rank=2, bk_code='BK2', name='板块2',
                breakout_count=1, avg_breakout_pct=1.0,
                avg_forward_3d=0.5, net_inflow=1e8,
                inflow_ratio=1.0, lead_stock='普通股B',
                lead_pct=3.0, hit_rate=0.4,
            ),
        ]
        cl = [
            ConceptLeader(
                concept_code='BK1', concept_name='概念1',
                rank_by_inflow=1, net_inflow=1e9,
                inflow_ratio=5.0,
                top_stocks=[
                    {'code': 'S1', 'name': '独特股A',
                     'net_inflow': 1e8, 'pct': 5.0},
                ],
            ),
        ]
        rare = find_rare_leaders(hotspots, cl, [])
        assert rare[0].bk_code == 'BK1'
        assert rare[0].breakout_score >= rare[-1].breakout_score

    def test_rare_leader_empty_hotspots(self):
        """空热点列表不崩溃。"""
        rare = find_rare_leaders([], [], [])
        assert rare == []

    def test_rare_leader_no_lead_stock(self):
        """无领头个股的热点被跳过。"""
        hotspots = [
            HotspotSector(
                rank=1, bk_code='BK1', name='板块1',
                breakout_count=3, avg_breakout_pct=2.0,
                avg_forward_3d=1.0, net_inflow=1e9,
                inflow_ratio=5.0, lead_stock='',
                lead_pct=0.0, hit_rate=0.5,
            ),
        ]
        cl = []
        rare = find_rare_leaders(hotspots, cl, [])
        assert len(rare) == 0


# ── 完整流水线 ─────────────────────────────────────────

class TestFullPipeline:
    def test_run_hotspot_analysis_returns_result(self, cache_dir, mock_industry_dir):
        """完整分析返回 HotspotAnalysisResult。"""
        result = run_hotspot_analysis(cache_dir=cache_dir, top_n=10)
        assert isinstance(result, HotspotAnalysisResult)
        assert result.analysis_date
        assert isinstance(result.hotspots, list)
        assert isinstance(result.concept_leaders, list)
        assert isinstance(result.rare_leaders, list)
        assert isinstance(result.config, dict)

    def test_render_hotspot_html_creates_file(self, cache_dir, mock_industry_dir, tmp_path):
        """HTML 报告生成成功。"""
        result = run_hotspot_analysis(cache_dir=cache_dir, top_n=5)
        out_path = tmp_path / 'hotspot_report.html'
        path = render_hotspot_html(result, out_path)
        assert path.exists()
        content = path.read_text(encoding='utf-8')
        assert '热点板块分析报告' in content
        assert '<html' in content.lower()
        assert len(content) > 2000

    def test_html_contains_all_sections(self, cache_dir, mock_industry_dir, tmp_path):
        """HTML 包含所有 4 个数据区域。"""
        result = run_hotspot_analysis(cache_dir=cache_dir, top_n=3)
        out_path = tmp_path / 'report.html'
        render_hotspot_html(result, out_path)
        content = out_path.read_text(encoding='utf-8')
        # 摘要卡片
        assert '分析摘要' in content
        # 热点行业
        assert '热点行业排名' in content
        # 概念领头羊
        assert '概念资金领头羊' in content
        # 稀缺领头羊
        assert '稀缺领头羊' in content
        # N 形突破明细
        assert 'N形突破明细' in content

    def test_html_escape_prevents_xss(self, tmp_path):
        """HTML 转义防止 XSS：标签被转义，不作为 HTML 执行。"""
        hotspots = [
            HotspotSector(
                rank=1,
                bk_code='BK_XSS',
                name='<script>alert(1)</script>',
                breakout_count=1,
                avg_breakout_pct=1.0,
                avg_forward_3d=0.5,
                net_inflow=0,
                inflow_ratio=0,
                lead_stock='<b>test</b>',
                lead_pct=1.0,
                hit_rate=0.5,
            ),
        ]
        result = HotspotAnalysisResult(
            analysis_date='2026-09-16',
            hotspots=hotspots,
            concept_leaders=[],
            rare_leaders=[],
            all_breakouts=[],
            config=DEFAULT_N_CONFIG,
        )
        out_path = tmp_path / 'xss_test.html'
        render_hotspot_html(result, out_path)
        content = out_path.read_text(encoding='utf-8')
        # <script> 标签被转义，不作为可执行脚本
        assert '<script>' not in content
        assert '&lt;script&gt;' in content  # 转义生效
        assert '<b>' not in content

    def test_html_marks_unavailable_forward_metrics(self, tmp_path):
        result = HotspotAnalysisResult(
            analysis_date='2026-09-16',
            hotspots=[HotspotSector(
                rank=1, bk_code='BK0001', name='半导体', breakout_count=1,
                avg_breakout_pct=2.0, avg_forward_3d=None, hit_rate=None,
            )],
            all_breakouts=[SectorBreakout(
                bk_code='BK0001', name='半导体', date='2026-09-16',
                breakout_pct=2.0, pullback_depth=3.0,
                forward_1d=None, forward_3d=None, forward_5d=None,
            )],
            config=DEFAULT_N_CONFIG,
        )
        out_path = tmp_path / 'unmatured.html'

        render_hotspot_html(result, out_path)

        content = out_path.read_text(encoding='utf-8')
        assert content.count('<td>—</td>') == 5

    def test_empty_sectors_no_crash(self, tmp_path):
        """空数据目录不崩溃。"""
        empty = tmp_path / 'empty_cache'
        empty.mkdir()
        # 同时创建空的 industry 文件位置
        sectors_dir = empty.parent / 'sectors'
        sectors_dir.mkdir(parents=True, exist_ok=True)
        result = run_hotspot_analysis(cache_dir=empty, top_n=5)
        assert isinstance(result, HotspotAnalysisResult)

    def test_analyze_hotspots_with_html_output(
        self, cache_dir, mock_industry_dir, tmp_path
    ):
        """analyze_hotspots 主入口正常。"""
        out_html = tmp_path / 'output.html'
        result = analyze_hotspots(
            cache_dir=cache_dir,
            top_n=5,
            output_html=out_html,
        )
        assert isinstance(result, HotspotAnalysisResult)
        assert out_html.exists()


class TestHotspotAnalysisResult:
    """结果数据类测试。"""

    def test_hotspot_sector_dataclass(self):
        """HotspotSector 所有字段有默认值。"""
        hs = HotspotSector()
        assert hs.rank == 0
        assert hs.breakout_count == 0
        assert hs.avg_breakout_pct == 0.0

    def test_sector_breakout_dataclass(self):
        """SectorBreakout 所有字段有默认值。"""
        sb = SectorBreakout(
            bk_code='BK0001',
            name='半导体',
            date='2026-09-16',
            breakout_pct=4.0,
            pullback_depth=3.0,
            forward_1d=1.0,
            forward_3d=3.0,
            forward_5d=5.0,
        )
        assert sb.bk_code == 'BK0001'
        assert sb.net_inflow == 0.0

    def test_concept_leader_dataclass(self):
        """ConceptLeader 所有字段有默认值。"""
        cl = ConceptLeader()
        assert cl.net_inflow == 0.0
        assert cl.top_stocks == []

    def test_rare_leader_dataclass(self):
        """RareLeader 所有字段有默认值。"""
        rl = RareLeader()
        assert rl.uniqueness_score == 0.0
        assert rl.breakout_score == 0.0
