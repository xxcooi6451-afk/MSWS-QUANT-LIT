"""P0 缺陷收敛契约：板块资金雷达 V2.0（sector_radar + 路由）。

审查发现缺陷的行为契约：
- cumulative sort_by=cum_main_flow 必须真实排序并截断 TopN（非任意序）
- cumulative board_name 必须是板块名称（取自快照），不得退化为代码
- sort_by=cum_mrs 按曲线末端 cum_mrs 排序
- 单板块 mrs_trend：历史为新→老序，最新 > 最老+0.5 → 加速（方向不可颠倒）
- continuity：正 MRS 占比 ≥0.7 → 持续流入；≤0.3 → 持续流出
- tab 白名单：stats/radar 非法 tab → ValueError（路由层转 400）
- refresh 单飞：互斥锁占用期间返回 busy
- 路由层：limit 非整数 → 400 而非 500
"""
import importlib.util
import json
import os
import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

ROOT = Path(__file__).resolve().parents[2]
_UUT = {}


def _radar():
    if 'm' not in _UUT:
        spec = importlib.util.spec_from_file_location(
            'sector_radar_contract', str(ROOT / 'deploy' / 'sector_radar.py'))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _UUT['m'] = mod
    return _UUT['m']


def _mk_item(code, name, flow, amount, pct=0.0, itype='行业'):
    return {
        'code': code, 'name': name, 'type': itype, 'pct': pct,
        'amount': amount, 'super_inflow': flow, 'big_inflow': 0.0,
        'small_inflow': 0.0, 'mid_inflow': 0.0, 'net_inflow': flow,
    }


def _install(monkeypatch, tmp_path, boards, days):
    """boards: {code: (name, [(flow, amount), ...])}，逐日老→新；days: YYYYMMDD 老→新"""
    sectors = tmp_path / 'sectors'
    hist = sectors / 'history' / 'daily'
    hist.mkdir(parents=True)
    for i, d in enumerate(days):
        items = [_mk_item(c, n, s[i][0], s[i][1]) for c, (n, s) in boards.items()]
        (hist / f'{d}.json').write_text(
            json.dumps({'trade_date': f'{d[:4]}-{d[4:6]}-{d[6:]}', 'items': items}),
            encoding='utf-8')
    latest_day = days[-1]
    latest_items = [_mk_item(c, n, s[-1][0], s[-1][1]) for c, (n, s) in boards.items()]
    (sectors / f'industry_{latest_day}.json').write_text(
        json.dumps({'trade_date': f'{latest_day[:4]}-{latest_day[4:6]}-{latest_day[6:]}',
                    'items': latest_items}), encoding='utf-8')
    (sectors / f'concept_{latest_day}.json').write_text(
        json.dumps({'trade_date': latest_day, 'items': [
            _mk_item('BK9000', '概念样例', 1.0, 100.0, itype='概念')]}),
        encoding='utf-8')
    sr = _radar()
    monkeypatch.setattr(sr, 'SECTORS_DIR', str(sectors))
    monkeypatch.setattr(sr, 'HISTORY_DIR', str(hist))
    # 双目录回退后必须一并隔离备用路径，避免读到真实 home/data/sectors
    monkeypatch.setattr(sr, '_ALT_SECTORS_DIR', str(sectors))
    monkeypatch.setattr(sr, '_ALT_HISTORY_DIR', str(hist))
    return sr


# ── cumulative 测试数据 ──────────────────────────────────────────
# 累计主力净流入：BK0001(60) > BK0002(15) > BK0003(6)
# 末端 cum_mrs：BK0003(4) > BK0001(2) > BK0002(0.5) —— 与流量序相反
CUM_BOARDS = {
    'BK0001': ('银行龙头', [(10.0, 1000.0), (20.0, 1000.0), (30.0, 1000.0)]),
    'BK0002': ('证券先锋', [(5.0, 1000.0), (5.0, 1000.0), (5.0, 1000.0)]),
    'BK0003': ('能源基地', [(2.0, 50.0), (2.0, 50.0), (2.0, 50.0)]),
}
CUM_DAYS = ['20260916', '20260917', '20260920']

# ── 单板块详情测试数据（MRS=flow/amount*100，amount=100 → MRS=flow）────
DETAIL_DAYS = ['20260912', '20260913', '20260914', '20260915', '20260918']
DETAIL_BOARDS = {
    'BK0001': ('趋势上升', [(0.4, 100.0), (0.5, 100.0), (1.0, 100.0), (2.0, 100.0), (3.0, 100.0)]),
    'BK0002': ('趋势下降', [(3.5, 100.0), (3.0, 100.0), (2.0, 100.0), (1.0, 100.0), (0.4, 100.0)]),
    'BK0003': ('连续流入', [(2.0, 100.0)] * 5),
    'BK0004': ('连续流出', [(-2.0, 100.0)] * 5),
}


def test_cumulative_default_sort_and_topn(monkeypatch, tmp_path):
    sr = _install(monkeypatch, tmp_path, CUM_BOARDS, CUM_DAYS)
    d = sr.get_sector_radar_cumulative(tab='industry', top_n=2, limit=10)
    assert 'error' not in d
    assert [b['board_code'] for b in d['displayed']] == ['BK0001', 'BK0002']
    assert d['displayed'][0]['board_name'] == '银行龙头'
    assert all(b['board_name'] != b['board_code'] for b in d['displayed'])


def test_cumulative_sort_by_cum_mrs(monkeypatch, tmp_path):
    sr = _install(monkeypatch, tmp_path, CUM_BOARDS, CUM_DAYS)
    d = sr.get_sector_radar_cumulative(tab='industry', sort_by='cum_mrs', top_n=3, limit=10)
    assert [b['board_code'] for b in d['displayed']] == ['BK0003', 'BK0001', 'BK0002']


def test_discovery_sorts_rows_and_builds_research_hints(monkeypatch, tmp_path):
    sr = _install(monkeypatch, tmp_path, CUM_BOARDS, CUM_DAYS)

    def _cross(names, *, lead_by_name=None):
        del names, lead_by_name
        return {
            '能源基地': {
                'theme': '能源主题',
                'handoff_roles': ['新进'],
                'heat_rank': 1,
            }
        }

    monkeypatch.setattr(sr, '_theme_cross_for_boards', _cross)

    result = sr.get_sector_discovery(tab='industry', top_n=5, sort_by='mrs')

    assert [row['name'] for row in result['items']] == [
        '能源基地', '银行龙头', '证券先锋',
    ]
    energy = result['items'][0]
    assert energy['theme_cross']['theme'] == '能源主题'
    assert energy['handoff_roles'] == ['新进']
    assert energy['heat_rank'] == 1
    assert energy['research_hint']['theme'] == '能源主题'
    assert result['items'][1]['research_hint']['theme'] == '银行龙头'
    assert result['items'][1]['research_hint']['source'] == 'sector_radar'


def test_trend_accelerating(monkeypatch, tmp_path):
    sr = _install(monkeypatch, tmp_path, DETAIL_BOARDS, DETAIL_DAYS)
    d = sr.get_sector_radar(board_code='BK0001')
    assert d['mrs_trend'] == '加速'


def test_trend_decelerating(monkeypatch, tmp_path):
    sr = _install(monkeypatch, tmp_path, DETAIL_BOARDS, DETAIL_DAYS)
    d = sr.get_sector_radar(board_code='BK0002')
    assert d['mrs_trend'] == '减速'


def test_continuity_inflow(monkeypatch, tmp_path):
    sr = _install(monkeypatch, tmp_path, DETAIL_BOARDS, DETAIL_DAYS)
    d = sr.get_sector_radar(board_code='BK0003')
    assert d['continuity'] == '持续流入'


def test_continuity_outflow(monkeypatch, tmp_path):
    sr = _install(monkeypatch, tmp_path, DETAIL_BOARDS, DETAIL_DAYS)
    d = sr.get_sector_radar(board_code='BK0004')
    assert d['continuity'] == '持续流出'


def test_stats_rejects_unknown_tab(monkeypatch, tmp_path):
    sr = _install(monkeypatch, tmp_path, DETAIL_BOARDS, DETAIL_DAYS)
    with pytest.raises(ValueError):
        sr.get_sector_stats(tab='../evil')
    with pytest.raises(ValueError):
        sr.get_sector_stats(tab='foo')


def test_radar_rejects_unknown_tab(monkeypatch, tmp_path):
    sr = _install(monkeypatch, tmp_path, DETAIL_BOARDS, DETAIL_DAYS)
    with pytest.raises(ValueError):
        sr.get_sector_radar(tab='evil')


def test_stats_accepts_known_tabs(monkeypatch, tmp_path):
    sr = _install(monkeypatch, tmp_path, DETAIL_BOARDS, DETAIL_DAYS)
    d = sr.get_sector_stats(tab='industry')
    assert d['items'] and d['items'][0]['name']


def test_stats_uses_mid_plus_small_as_retail_flow(monkeypatch, tmp_path):
    sr = _install(monkeypatch, tmp_path, DETAIL_BOARDS, DETAIL_DAYS)
    _, latest_items = sr._latest_snapshot('industry')
    latest_items[0].update({
        'super_inflow': 10.0,
        'big_inflow': 5.0,
        'mid_inflow': -3.0,
        'small_inflow': -12.0,
        'amount': 100.0,
    })

    item = sr.get_sector_stats(tab='industry')['items'][0]

    assert item['main_inflow'] == 15.0
    assert item['retail_inflow'] == -15.0
    assert item['main_retail_diff'] == 30.0
    assert item['mrs'] == 30.0


def test_refresh_single_flight(monkeypatch, tmp_path):
    sr = _install(monkeypatch, tmp_path, DETAIL_BOARDS, DETAIL_DAYS)
    assert sr._REFRESH_LOCK.acquire(blocking=False)
    try:
        r = sr.refresh_sectors()
    finally:
        sr._REFRESH_LOCK.release()
    assert r.get('busy') is True and r.get('ok') is False


def test_refresh_runs_update_when_free(monkeypatch, tmp_path):
    sr = _install(monkeypatch, tmp_path, DETAIL_BOARDS, DETAIL_DAYS)

    class _R:
        returncode = 0
        stdout = 'ok'
        stderr = ''

    monkeypatch.setattr(subprocess, 'run', lambda *_a, **_k: _R())
    r = sr.refresh_sectors()
    assert r['ok'] is True and r.get('busy') is None


# ── 路由层契约（HTTP） ───────────────────────────────────────────
def _load_app(name):
    spec = importlib.util.spec_from_file_location(
        name, str(ROOT / 'deploy' / 'app_server.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def app(tmp_path, monkeypatch):
    with_auth = os.environ.pop('VIBE_AUTH_DISABLED', None)
    try:
        mod = _load_app('app_server_sr')
    finally:
        if with_auth:
            os.environ['VIBE_AUTH_DISABLED'] = with_auth
    monkeypatch.setattr(mod, 'SETTINGS_P', str(tmp_path / 'settings.json'))
    monkeypatch.setattr(mod, '_AUDIT', None)
    return mod


@pytest.fixture
def server(app):
    srv = ThreadingHTTPServer(('127.0.0.1', 0), app.H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f'http://127.0.0.1:{srv.server_address[1]}'
    srv.shutdown()


def _token():
    with (ROOT / 'deploy' / 'data' / 'auth_token.txt').open(encoding='utf-8') as fh:
        return fh.read().strip()


def test_route_history_bad_limit_400(app, server):
    del app  # Fixture loads the app used by the server fixture.
    with pytest.raises(HTTPError) as ei:
        urlopen(Request(server + '/api/sector/radar/history?limit=abc',
                        headers={'Authorization': 'Bearer ' + _token()}))
    assert ei.value.code == 400


def test_route_stats_bad_tab_400(app, server):
    del app  # Fixture loads the app used by the server fixture.
    with pytest.raises(HTTPError) as ei:
        urlopen(Request(server + '/api/sector/stats?type=../evil',
                        headers={'Authorization': 'Bearer ' + _token()}))
    assert ei.value.code == 400


# ── P1-a：error 分支键契约（防调用方 KeyError / 前端渲染错乱） ──────
# app_server 将结果原样 JSON 透传前端；error 分支若缺业务键，
# 调用方 d['continuity'] 直接 KeyError，前端 `d.board || d` 会把
# 整个 error dict 当板块渲染。契约：error 分支必须包含正常分支全部键。
DETAIL_RESULT_KEYS = {
    'trade_date', 'board', 'behavior', 'mrs_3d_avg', 'mrs_5d_avg', 'mrs_trend',
    'continuity', 'scale', 'strength', 'price_money_relation', 'history_count',
    'intent_flag', 'indicator_type',
}
CUM_RESULT_KEYS = {
    'start_date', 'end_date', 'total_boards', 'displayed', 'sort_by', 'order',
    'intent_flag', 'indicator_type',
}


def test_board_not_found_full_key_contract(monkeypatch, tmp_path):
    """P1-a：单板块'未找到'分支必须维持正常分支的完整键契约。"""
    sr = _install(monkeypatch, tmp_path, DETAIL_BOARDS, DETAIL_DAYS)
    d = sr.get_sector_radar(board_code='BK9999')
    assert d['error'] == '板块未找到'
    missing = DETAIL_RESULT_KEYS - set(d.keys())
    assert not missing, f'error 分支缺失业务键: {missing}'
    assert d['continuity'] is None
    assert d['board'] is None
    assert d['history_count'] == 0


def test_board_not_found_by_name_full_key_contract(monkeypatch, tmp_path):
    """P1-a：按名称搜不到同样维持完整键契约。"""
    sr = _install(monkeypatch, tmp_path, DETAIL_BOARDS, DETAIL_DAYS)
    d = sr.get_sector_radar(board_name='不存在的板块')
    assert d['error'] == '板块未找到'
    assert set(d.keys()) >= DETAIL_RESULT_KEYS
    assert d['mrs_trend'] is None


def test_cumulative_no_history_full_key_contract(monkeypatch, tmp_path):
    """P1-a：累计曲线无历史数据分支必须维持正常分支的完整键契约。"""
    sr = _radar()
    empty_s = tmp_path / 'no_sectors'
    empty_h = tmp_path / 'no_history'
    empty_s.mkdir(parents=True, exist_ok=True)
    empty_h.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(sr, 'SECTORS_DIR', str(empty_s))
    monkeypatch.setattr(sr, 'HISTORY_DIR', str(empty_h))
    monkeypatch.setattr(sr, '_ALT_SECTORS_DIR', str(empty_s))
    monkeypatch.setattr(sr, '_ALT_HISTORY_DIR', str(empty_h))
    d = sr.get_sector_radar_cumulative()
    assert d['error'] == '未找到历史数据'
    missing = CUM_RESULT_KEYS - set(d.keys())
    assert not missing, f'error 分支缺失业务键: {missing}'
    assert d['displayed'] == []
    assert d['total_boards'] == 0
