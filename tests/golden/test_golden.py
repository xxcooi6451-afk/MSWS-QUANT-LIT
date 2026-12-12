import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NEXT_OPEN = os.path.join(HERE, 'expected', 'next_open.json')
LEGACY = os.path.join(HERE, 'expected', 'legacy.json')
MANIFEST = os.path.join(HERE, 'golden_manifest.json')
NEXT_OPEN_KDJ = os.path.join(HERE, 'expected', 'next_open_kdj.json')
LEGACY_KDJ = os.path.join(HERE, 'expected', 'legacy_kdj.json')

sys.path.insert(0, HERE)
from run_golden import load_bars, parameter_hash  # noqa: E402


def test_golden_verify_subprocess():
    r = subprocess.run([sys.executable, os.path.join(HERE, 'run_golden.py'), 'verify'],
                       capture_output=True, text=True, cwd=os.path.dirname(os.path.dirname(HERE)))
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'GOLDEN VERIFY OK' in r.stdout


def test_both_baselines_exist():
    assert os.path.exists(LEGACY)
    assert os.path.exists(NEXT_OPEN)


def test_validation_status_labels():
    with open(LEGACY, encoding='utf-8') as f:
        legacy = json.load(f)
    with open(NEXT_OPEN, encoding='utf-8') as f:
        next_open = json.load(f)
    assert legacy['meta']['validation_status'] == 'REFERENCE_ONLY'
    assert next_open['meta']['validation_status'] == 'CORRECTNESS_BASELINE'
    assert legacy['meta']['engine_version'] == 'legacy'
    assert next_open['meta']['engine_version'] == 'next_open'


def test_next_open_timing_invariant():
    with open(NEXT_OPEN, encoding='utf-8') as f:
        payload = json.load(f)
    for t in payload['trades']:
        assert t['fill_time'] > t['signal_time']
        assert t['signal_time'] <= t['submitted_time'] < t['fill_time']


def test_golden_manifest_lists_both():
    with open(MANIFEST, encoding='utf-8') as f:
        gm = json.load(f)
    assert 'expected/legacy.json' in gm['golden_files']
    assert 'expected/next_open.json' in gm['golden_files']


def test_legacy_events_are_reconstructed():
    """F36：legacy 基线 REFERENCE_ONLY；若含任何反推事件，全部必须 source=reconstructed。"""
    with open(LEGACY, encoding='utf-8') as f:
        legacy = json.load(f)
    assert legacy['meta']['validation_status'] == 'REFERENCE_ONLY'
    for section in ('signals', 'orders', 'fills'):
        for ev in legacy.get(section) or []:
            if isinstance(ev, dict) and 'source' in ev:
                assert ev['source'] == 'reconstructed', \
                    'legacy 反推事件必须标记 source=reconstructed'
    for ev in legacy['meta'].get('reconstructed_events', []):
        assert ev.get('source') == 'reconstructed'


def test_golden_metadata_matches_manifest():
    """F37：golden_manifest 字段齐全且与内部一致。"""
    with open(MANIFEST, encoding='utf-8') as f:
        gm = json.load(f)
    for key in ('golden_id', 'dataset_file', 'dataset_checksum', 'snapshot_id',
                'strategy', 'initial_cash', 'fee', 'slippage', 'engine_version',
                'python_version', 'code_commit', 'created_at'):
        assert key in gm, f'golden_manifest 缺字段: {key}'
    assert gm['strategy'] == {'type': gm['scenario']['strategy_type'],
                              'params': gm['scenario']['params']}
    assert gm['initial_cash'] == gm['scenario']['cash']
    assert gm['fee'] == gm['scenario']['fee_rate']
    assert gm['slippage'] == gm['scenario']['slippage_rate']
    assert gm['dataset_checksum'] == gm['dataset_sha256']


def test_golden_snapshot_checksum():
    """数据集 sha256 现场重算必须等于 manifest 声明值。"""
    import hashlib
    with open(MANIFEST, encoding='utf-8') as f:
        gm = json.load(f)
    h = hashlib.sha256()
    with open(os.path.join(HERE, gm['dataset_file']), 'rb') as f:
        h.update(f.read().replace(b'\r\n', b'\n'))
    assert h.hexdigest() == gm['dataset_checksum'], '数据集 checksum 被改动!'


def test_kdj_baselines_exist():
    """P0-3c：KDJ 双基线（修复后单路径实现）必须存在。"""
    assert os.path.exists(LEGACY_KDJ), '缺 legacy_kdj.json (先跑 generate)'
    assert os.path.exists(NEXT_OPEN_KDJ), '缺 next_open_kdj.json (先跑 generate)'


def test_kdj_validation_status_labels():
    with open(LEGACY_KDJ, encoding='utf-8') as f:
        legacy = json.load(f)
    with open(NEXT_OPEN_KDJ, encoding='utf-8') as f:
        next_open = json.load(f)
    assert legacy['meta']['validation_status'] == 'REFERENCE_ONLY'
    assert next_open['meta']['validation_status'] == 'CORRECTNESS_BASELINE'
    assert legacy['meta']['engine_version'] == 'legacy'
    assert next_open['meta']['engine_version'] == 'next_open'
    assert legacy['meta']['golden_id'] == 'legacy_kdj_9_3_3_sh600519_2018'
    assert next_open['meta']['golden_id'] == 'next_open_kdj_9_3_3_sh600519_2018'


def test_kdj_payload_scenario_consistency():
    """KDJ 基线 scenario/parameter_hash 自洽；signals 长度恒等于 bars 数（P0-3）。"""
    n_bars = len(load_bars())
    for path in (LEGACY_KDJ, NEXT_OPEN_KDJ):
        with open(path, encoding='utf-8') as f:
            payload = json.load(f)
        assert payload['scenario']['strategy_type'] == 'kdj'
        assert payload['scenario']['params'] == {'n': 9, 'm1': 3, 'm2': 3}
        assert payload['meta']['parameter_hash'] == parameter_hash(payload['scenario'])
        assert len(payload['signals']) == n_bars, \
            'KDJ signals 长度必须等于 bars 数（P0-3 长度不变式）'


def test_kdj_next_open_timing_invariant():
    with open(NEXT_OPEN_KDJ, encoding='utf-8') as f:
        payload = json.load(f)
    for t in payload['trades']:
        assert t['fill_time'] > t['signal_time']
        assert t['signal_time'] <= t['submitted_time'] < t['fill_time']


def test_golden_manifest_lists_all_baselines():
    with open(MANIFEST, encoding='utf-8') as f:
        gm = json.load(f)
    for rel in ('expected/legacy.json', 'expected/next_open.json',
                'expected/legacy_kdj.json', 'expected/next_open_kdj.json'):
        assert rel in gm['golden_files'], f'golden_manifest 缺基线: {rel}'


def test_golden_manifest_scenarios():
    """manifest 必须为每个场景登记 scenario/parameter_hash/golden_files。"""
    with open(MANIFEST, encoding='utf-8') as f:
        gm = json.load(f)
    scen = {strategy: [e for e in gm['scenarios']
                  if e['scenario']['strategy_type'] == strategy]
             for strategy in {e['scenario']['strategy_type']
                                for e in gm['scenarios']}}
    assert {'ma', 'kdj'} <= set(scen), 'manifest.scenarios 必须覆盖 ma 与 kdj'
    for entry in gm['scenarios']:
        assert entry['parameter_hash'] == parameter_hash(entry['scenario'])
        assert entry['strategy'] == {'type': entry['scenario']['strategy_type'],
                                     'params': entry['scenario']['params']}
        for rel in entry['golden_files']:
            assert os.path.exists(os.path.join(HERE, rel)), f'基线文件缺失: {rel}'
    assert any(entry['scenario']['params'] == {'short': 20, 'long': 60}
               for entry in scen['ma'])
    assert any(entry['scenario']['params'] == {'n': 9, 'm1': 3, 'm2': 3}
               for entry in scen['kdj'])


def test_golden_covers_four_datasets_and_mean_reversion():
    """Golden 覆盖至少 4 个独立数据集，并覆盖均值回归风格。"""
    with open(MANIFEST, encoding='utf-8') as f:
        gm = json.load(f)

    datasets = gm['datasets']
    assert len(datasets) >= 4, 'Golden 独立数据集必须 >=4，当前仅 %d' % len(datasets)
    assert {'sh600519_2018', 'sh600519_2022_2023',
            'sz000001_2022_2023', 'bj833171_2021'} <= set(datasets)
    for entry in datasets.values():
        assert entry['provider_version']
        assert entry['price_type']
        assert os.path.exists(os.path.join(HERE, 'dataset', entry['file']))

    strategies = {entry['scenario']['strategy_type'] for entry in gm['scenarios']}
    assert 'boll' in strategies, 'Golden 必须覆盖均值回归策略'
    for entry in gm['scenarios']:
        assert entry['dataset_id'] in datasets
        assert len(entry['golden_files']) == 2


def test_price_limit_next_open_golden_blocks_one_board():
    """一字涨停日买单必须顺延到下一可成交 bar，并进入 correctness baseline。"""
    with open(MANIFEST, encoding='utf-8') as f:
        gm = json.load(f)
    entries = [entry for entry in gm['scenarios']
                  if entry['dataset_id'] == 'price_limit_synthetic_2026']
    assert entries, 'Golden 缺一字板场景'
    entry = entries[0]
    assert entry['scenario']['price_limit_policy'] == {
        'enabled': True, 'upper_limit_pct': 0.1, 'lower_limit_pct': 0.1}

    legacy_path, next_open_path = entry['golden_files']
    with open(os.path.join(HERE, legacy_path), encoding='utf-8') as f:
        legacy = json.load(f)
    with open(os.path.join(HERE, next_open_path), encoding='utf-8') as f:
        next_open = json.load(f)

    assert legacy['trades'][0]['date'] == '2026-09-03'
    assert next_open['trades'][0]['date'] == '2026-09-05'
    assert next_open['meta']['execution_semantics'] == 'next_open'
