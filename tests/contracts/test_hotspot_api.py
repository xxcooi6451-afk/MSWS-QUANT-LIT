"""N 形热点 API 集成测试（≥15 个用例）。"""
import json
from pathlib import Path

import pytest

from deploy.hotspot_analyzer import (
    get_full_hotspot_evidence_api,
    get_hotspot_latest_files,
    get_hotspot_summary_api,
)
from quant.analysis.stockdb_fund_flow import normalize_stockdb_rows
from quant.data.tdx_concept_store import TdxConceptStore


class TestHotspotAPISummary:
    """API 摘要接口测试。"""

    def test_summary_returns_dict(self):
        """返回类型必须为 dict。"""
        result = get_hotspot_summary_api(top_n=5)
        assert isinstance(result, dict)

    def test_summary_has_required_keys(self):
        """必须包含 analysis_date、hotspots、concept_leaders、rare_leaders。"""
        result = get_hotspot_summary_api(top_n=5)
        assert 'analysis_date' in result
        assert 'hotspots' in result
        assert 'concept_leaders' in result
        assert 'rare_leaders' in result

    def test_summary_has_data_sources(self):
        """必须包含 data_sources 字段。"""
        result = get_hotspot_summary_api()
        assert 'data_sources' in result
        assert 'industry' in result['data_sources']
        assert 'concept' in result['data_sources']

    def test_summary_config(self):
        """config 必须包含 top_n 参数。"""
        result = get_hotspot_summary_api(top_n=10)
        assert result['config']['top_n'] == 10
        assert 'lookback' in result['config']
        assert 'pullback_min' in result['config']
        assert 'breakout_min' in result['config']
        assert result['config']['include_forward'] is False

    def test_hotspots_serialized(self):
        """hotspots 列表项必须包含必要字段。"""
        result = get_hotspot_summary_api(top_n=3)
        hotspots = result['hotspots']
        if hotspots:
            h = hotspots[0]
            assert 'rank' in h
            assert 'bk_code' in h
            assert 'name' in h
            assert 'breakout_count' in h
            assert 'avg_breakout_pct' in h
            assert 'net_inflow' in h

    def test_rare_leaders_serialized(self):
        """rare_leaders 列表项必须包含必要字段。"""
        result = get_hotspot_summary_api(top_n=3)
        rare = result['rare_leaders']
        if rare:
            r = rare[0]
            assert 'bk_code' in r
            assert 'breakout_score' in r
            assert 'uniqueness_score' in r
            assert 0 <= r['uniqueness_score'] <= 1

    def test_concept_leaders_serialized(self):
        """concept_leaders 列表项必须包含必要字段。"""
        result = get_hotspot_summary_api(top_n=3)
        cl = result['concept_leaders']
        if cl:
            assert 'concept_name' in cl[0]
            assert 'top_stocks' in cl[0]
            assert isinstance(cl[0]['top_stocks'], list)


class TestFileDiscovery:
    """文件发现测试。"""

    def test_get_latest_files_returns_tuple(self):
        """返回类型必须是 tuple。"""
        result = get_hotspot_latest_files()
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_get_latest_files_paths(self):
        """返回的路径字符串必须包含预期前缀。"""
        ind_path, concept_path = get_hotspot_latest_files()
        assert isinstance(ind_path, str)
        assert isinstance(concept_path, str)
        assert 'industry_' in ind_path
        assert 'concept_top_' in concept_path

    def test_handles_missing_files(self, tmp_path):
        """空目录时返回默认 fallback 路径。"""
        # 模拟 SECTORS_DIR 为空目录
        import deploy.hotspot_analyzer as ha
        old_dir = ha.SECTORS_DIR
        ha.SECTORS_DIR = str(tmp_path)
        try:
            ind_path, concept_path = ha.get_hotspot_latest_files()
            assert 'industry_' in ind_path
            assert 'concept_top_' in concept_path
        finally:
            ha.SECTORS_DIR = old_dir


class TestAppServerRouting:
    """app_server.py 路由注册测试。"""

    def test_routes_registered(self):
        """源代码必须包含三个 hotspot 路由路径。"""
        metadata_path = Path('deploy/http_metadata.py')
        if not metadata_path.exists():
            pytest.skip('http_metadata.py not found')

        source = metadata_path.read_text(encoding='utf-8')
        assert '/api/hotspot/summary' in source
        assert '/api/hotspot/full' in source
        assert '/api/hotspot/report' in source

    def test_full_route_uses_the_existing_evidence_entry(self):
        source = Path('deploy/http_get_routes.py').read_text(encoding='utf-8')
        branch = source.split('def _handle_hotspot_get', 1)[1].split(
            'def _handle_misc_get', 1
        )[0]

        full = branch.split('if p == "/api/hotspot/full":', 1)[1].split(
            'if p == "/api/hotspot/summary":', 1
        )[0]
        normalized = ''.join(full.split())
        assert 'get_full_hotspot_evidence_api(top_n=top_n)' in normalized
        assert 'get_hotspot_summary_api' not in full

    def test_hotspot_module_loaded(self):
        """源代码必须包含 hotspot_analyzer 模块加载代码。"""
        app_server_path = Path('deploy/app_server.py')
        if not app_server_path.exists():
            pytest.skip('app_server.py not found')

        source = app_server_path.read_text(encoding='utf-8')
        assert 'hotspot_analyzer' in source
        assert "importlib.util.spec_from_file_location" in source
        assert "'hotspot_analyzer'" in source


class TestFrontendIntegration:
    """前端集成测试。"""

    def test_app_html_has_hotspot_nav(self):
        """app.html 必须包含 hotspot 导航链接。"""
        app_html = Path('deploy/frontend/views/app.html')
        if not app_html.exists():
            pytest.skip('app.html not found')

        content = app_html.read_text(encoding='utf-8')
        assert 'data-view="hotspot"' in content
        assert '热点板块' in content

    def test_app_html_has_hotspot_section(self):
        """app.html 必须包含 view-hotspot section。"""
        app_html = Path('deploy/frontend/views/app.html')
        if not app_html.exists():
            pytest.skip('app.html not found')

        content = app_html.read_text(encoding='utf-8')
        assert 'id="view-hotspot"' in content
        assert 'hotspot-tab-rare' in content
        assert 'hotspot-tab-hotspots' in content
        assert 'hotspot-tab-concepts' in content

    def test_app_html_loads_hotspot_js(self):
        """app.html 必须加载 hotspot.js。"""
        app_html = Path('deploy/frontend/views/app.html')
        if not app_html.exists():
            pytest.skip('app.html not found')

        content = app_html.read_text(encoding='utf-8')
        assert '/js/hotspot.js' in content

    def test_hotspot_js_exists(self):
        """hotspot.js 必须存在。"""
        js_path = Path('deploy/frontend/js/hotspot.js')
        assert js_path.exists()

    def test_hotspot_js_has_summary_loader(self):
        """hotspot.js 必须包含摘要加载逻辑。"""
        js_path = Path('deploy/frontend/js/hotspot.js')
        if not js_path.exists():
            pytest.skip('hotspot.js not found')

        content = js_path.read_text(encoding='utf-8')
        assert '/api/hotspot/summary' in content
        assert 'renderRareTable' in content or 'rare' in content

    def test_hotspot_js_has_xss_protection(self):
        """hotspot.js 必须包含 XSS 防护（esc 函数）。"""
        js_path = Path('deploy/frontend/js/hotspot.js')
        if not js_path.exists():
            pytest.skip('hotspot.js not found')

        content = js_path.read_text(encoding='utf-8')
        assert 'esc(' in content


class TestEndToEnd:
    """端到端流程测试。"""

    def test_full_workflow(self):
        """完整工作流：调用 summary → 验证结构 → 检查数据流。"""
        result = get_hotspot_summary_api(top_n=10)

        # 1. 必须有元数据
        assert result['analysis_date']
        assert result['config']

        # 2. 数据类型正确
        assert isinstance(result['hotspots'], list)
        assert isinstance(result['concept_leaders'], list)
        assert isinstance(result['rare_leaders'], list)

        # 3. 排名连续
        for i, h in enumerate(result['hotspots'], 1):
            if 'rank' in h:
                assert h['rank'] == i, f"排名不连续: 期望 {i}，实际 {h.get('rank')}"

        # 4. 流入流出数值合理（不强制为正）
        for h in result['hotspots']:
            assert isinstance(h['net_inflow'], (int, float))
            assert isinstance(h['avg_breakout_pct'], (int, float))

    def test_summary_top_n_parameter(self):
        """top_n 参数必须正确传递。"""
        result = get_hotspot_summary_api(top_n=5)
        assert result['config']['top_n'] == 5
        # hotspots 可能少于 top_n（当数据不足时），但不应超过 top_n * 2
        assert len(result['hotspots']) <= 10


def test_full_hotspot_evidence_api_uses_cached_stockdb_and_disables_ranking(
    tmp_path, monkeypatch
):
    import deploy.hotspot_analyzer as api

    db = tmp_path / 'concept.db'
    with TdxConceptStore(db) as store:
        store.conn.execute(
            "INSERT INTO concept(concept_id, name, kind, source, member_count, "
            "updated_at) VALUES ('GN:银行', '银行', 'GN', 'test', 1, 't')"
        )
        store.conn.execute(
            "INSERT INTO stock_concept VALUES ('000001', 'GN:银行')"
        )
        store.conn.execute(
            "INSERT INTO zt_event(date, code, name, market, lbts, source) "
            "VALUES ('2026-11-19', '000001', '平安银行', 'sz', 1, 'test')"
        )
        store.conn.commit()
        monkeypatch.setattr(
            'quant.data.tdx_concept_store._now',
            lambda: '2026-11-19T15:00:00Z',
        )
        store.capture_current_snapshot(
            source_snapshot_at='2026-11-19T15:00:00Z'
        )
    stocks = normalize_stockdb_rows([{
        'code': '000001', 'date': 20261119, 'main_net': 150.0,
        'jumbo_net': 100.0, 'big_net': 50.0,
        'mid_net': -20.0, 'small_net': -30.0,
    }], '20261119')
    (tmp_path / 'stockdb_moneyflow_20261119.json').write_text(
        json.dumps({
            'trade_date': '2026-11-19', 'unit': 'CNY', 'items': stocks,
        }), encoding='utf-8'
    )
    monkeypatch.setattr(api, 'CONCEPT_DB', str(db))
    monkeypatch.setattr(api, 'STOCKDB_FUND_DIR', str(tmp_path))

    result = get_full_hotspot_evidence_api(top_n=5)

    assert result['status'] == 'ok'
    assert result['view'] == 'tdx_full_membership_evidence'
    assert result['hot_concepts'][0]['limit_up_count'] == 1
    assert result['hot_concepts'][0]['main_force_inflow'] == 150.0
    assert result['hot_concepts'][0]['retail_inflow'] == -50.0
    assert result['ranking_integration'] == 'disabled'
    assert result['tradeability'] == 'not_evaluated'


def test_full_hotspot_evidence_api_is_explicit_when_snapshot_is_unavailable(
    tmp_path, monkeypatch
):
    import deploy.hotspot_analyzer as api

    db = tmp_path / 'empty.db'
    with TdxConceptStore(db):
        pass
    monkeypatch.setattr(api, 'CONCEPT_DB', str(db))
    monkeypatch.setattr(api, 'STOCKDB_FUND_DIR', str(tmp_path))

    result = get_full_hotspot_evidence_api(trade_date='2026-11-19')

    assert result['status'] == 'unavailable'
    assert result['hot_concepts'] == []
    assert result['ranking_integration'] == 'disabled'
    assert result['legacy_top20_used'] is False
