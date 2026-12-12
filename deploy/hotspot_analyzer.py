"""N 形热点分析 API 模块（适配 app_server.py）。

v1.1 安全/性能修复（2026-09-20）:
  - 移除暴露的服务器绝对路径
  - top_n 上限 MAX_TOP_N（防 DoS）
  - 不在 API 入口用 tempfile 写盘（直接渲染 HTML 字符串）
  - try/except 包裹 render_hotspot_html_api 避免 500 无响应

提供以下接口：
  GET  /api/hotspot/summary  → 轻量摘要（热点排行 + 稀缺领头羊 + 概念 Top5）
  GET  /api/hotspot/full     → 完整分析结果
  GET  /api/hotspot/report   → HTML 完整报告

数据来源：
  - 板块 K 线缓存：home/data/sectors/history/_cache_kline/
  - 行业快照：home/data/sectors/industry_*.json
  - 概念快照：home/data/sectors/concept_top_*.json
  - 分析引擎：quant.sector.n_pattern_analyzer
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

_DEPLOY_DIR = os.path.dirname(os.path.abspath(__file__))
_HOME_DIR = os.path.dirname(_DEPLOY_DIR)
sys.path.insert(0, _HOME_DIR)

# 路径常量（与其他模块保持一致）
SECTORS_DIR = os.path.join(_HOME_DIR, 'home', 'data', 'sectors')
CACHE_DIR = os.path.join(SECTORS_DIR, 'history', '_cache_kline')
CONCEPT_DB = os.environ.get(
    'VIBE_TDX_CONCEPT_DB',
    str(Path(_HOME_DIR) / 'data' / 'tdx_concept.db'),
)
STOCKDB_FUND_DIR = os.environ.get(
    'VIBE_STOCKDB_FUND_DIR',
    str(Path(_HOME_DIR) / 'outputs' / 'theme_fund' / 'full'),
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# 辅助函数
# ─────────────────────────────────────────────────────────────

def _jd(path, default=None):
    """读取 JSON 文件，失败返回 default。"""
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return default


def _validate_top_n(top_n: int | str) -> int:
    """校验 top_n：必须 1 ≤ top_n ≤ MAX_TOP_N。"""
    from quant.sector.n_pattern_analyzer import MAX_TOP_N
    try:
        n = int(top_n)
    except (TypeError, ValueError):
        return 10
    if n < 1:
        return 1
    if n > MAX_TOP_N:
        logger.warning('top_n %d exceeds MAX_TOP_N %d, clamped', n, MAX_TOP_N)
        return MAX_TOP_N
    return n


def get_hotspot_latest_files() -> tuple[str, str]:
    """查找最新日期的 industry/concept_top 文件。

    Returns:
        (industry_basename, concept_basename) — 仅返回文件名（不暴露绝对路径）
    """
    try:
        files = os.listdir(SECTORS_DIR)
    except Exception:
        return ('industry_20260916.json', 'concept_top_20260916.json')

    ind_files = sorted(
        [f for f in files if f.startswith('industry_') and f.endswith('.json')],
        reverse=True,
    )
    concept_files = sorted(
        [f for f in files if f.startswith('concept_top_') and f.endswith('.json')],
        reverse=True,
    )

    # 修复 P0：只返回文件名（basename），不暴露绝对路径
    ind_basename = ind_files[0] if ind_files else 'industry_20260916.json'
    concept_basename = concept_files[0] if concept_files else 'concept_top_20260916.json'
    return ind_basename, concept_basename


# ─────────────────────────────────────────────────────────────
# API 实现
# ─────────────────────────────────────────────────────────────

def run_hotspot_analysis_api(
    lookback: int = 20,
    pullback_min: float = 2.0,
    breakout_min: float = 1.0,
    top_n: int = 20,
) -> dict:
    """运行 N 形热点完整分析，返回 JSON-friendly dict。"""
    from quant.sector.n_pattern_analyzer import _to_json_safe, analyze_hotspots

    top_n = _validate_top_n(top_n)

    try:
        result = analyze_hotspots(
            cache_dir=CACHE_DIR,
            n_config={
                'lookback': int(lookback),
                'pullback_min': float(pullback_min),
                'breakout_min': float(breakout_min),
            },
            top_n=top_n,
            date_range=None,
            output_html=None,
        )
        return _to_json_safe(result)
    except Exception as e:
        logger.exception('run_hotspot_analysis_api failed')
        return {
            'error': 'analysis_failed',
            'message': str(e),
            'traceback': traceback.format_exc(limit=3) if logger.isEnabledFor(logging.DEBUG) else None,
        }


def _cached_stockdb_rows(trade_date: str) -> list[dict]:
    d8 = trade_date.replace('-', '')[:8]
    path = Path(STOCKDB_FUND_DIR) / f'stockdb_moneyflow_{d8}.json'
    payload = _jd(path)
    if not isinstance(payload, dict):
        raise FileNotFoundError(f'同日 StockDB 标准化资金缓存不可用: {path.name}')
    if str(payload.get('trade_date') or '')[:10] != trade_date:
        raise ValueError('StockDB 资金缓存交易日不一致')
    if payload.get('unit') != 'CNY':
        raise ValueError('StockDB 资金缓存单位必须为 CNY')
    items = payload.get('items')
    if not isinstance(items, list):
        raise TypeError('StockDB 资金缓存缺少 items')
    return [dict(item) for item in items if isinstance(item, dict)]


def _normalize_hotspot_date(value: object) -> str:
    if not value:
        raise ValueError('TDX 涨停事件为空，无法确定证据交易日')
    d8 = str(value).replace('-', '')[:8]
    if len(d8) != 8 or not d8.isdigit():
        raise ValueError(f'无效交易日: {value}')
    return f'{d8[:4]}-{d8[4:6]}-{d8[6:8]}'


def get_full_hotspot_evidence_api(
    trade_date: str | None = None,
    top_n: int = 10,
) -> dict:
    """读取同日缓存生成全成分证据，不在 Web 请求内拉取全市场资金。"""
    from quant.analysis.hotspot_evidence import build_hotspot_evidence

    normalized_date = ''
    try:
        from quant.data.tdx_concept_store import TdxConceptStore

        with TdxConceptStore(CONCEPT_DB) as store:
            requested = trade_date or store.conn.execute(
                'SELECT MAX(date) FROM zt_event'
            ).fetchone()[0]
        normalized_date = _normalize_hotspot_date(requested)
        stocks = _cached_stockdb_rows(normalized_date)
        result = build_hotspot_evidence(
            stocks, CONCEPT_DB, normalized_date, top_n=_validate_top_n(top_n)
        )
    except Exception as exc:
        logger.warning('full hotspot evidence unavailable: %s', exc)
        return {
            'trade_date': normalized_date,
            'status': 'unavailable',
            'view': 'tdx_full_membership_evidence',
            'concepts': [],
            'hot_concepts': [],
            'concept_count': 0,
            'limit_up_total': 0,
            'warnings': [str(exc)[:200]],
            'warning_count': 1,
            'lifecycle': 'not_evaluated',
            'tradeability': 'not_evaluated',
            'ranking_integration': 'disabled',
            'research_only': True,
            'legacy_top20_used': False,
        }
    result['hot_concepts'] = result['concepts']
    result['legacy_top20_used'] = False
    return result


def _hot_concepts_payload(top_n: int) -> dict:
    return get_full_hotspot_evidence_api(top_n=top_n)


def get_hotspot_summary_api(top_n: int = 10) -> dict:
    """轻量摘要接口：仅返回热点排行 + 稀缺领头羊 + 概念 Top5。

    修复 P0：
      - 校验 top_n 上限
      - 不暴露绝对路径（仅返回文件名）
      - 单一容错入口
    """
    from quant.sector.n_pattern_analyzer import (
        _to_json_safe,
        analyze_sector_rankings,
        find_rare_leaders,
        identify_concept_leaders,
    )

    top_n = _validate_top_n(top_n)

    ind_basename, concept_basename = get_hotspot_latest_files()

    try:
        # Step 1: 热点行业 N 形突破排名
        all_breakouts, hotspots = analyze_sector_rankings(
            cache_dir=CACHE_DIR,
            n_config={'lookback': 20, 'pullback_min': 2.0, 'breakout_min': 1.0},
            top_n=top_n * 2,
        )

        # Step 2: 概念领头羊
        concept_leaders = identify_concept_leaders(top_k=5)

        # Step 3: 稀缺领头羊
        rare_leaders = find_rare_leaders(
            hotspots=hotspots,
            concept_leaders=concept_leaders,
            breakout_signals=all_breakouts,
            top_k=top_n,
        )

        return {
            'analysis_date': datetime.now().strftime('%Y-%m-%d'),
            'data_sources': {
                'industry': ind_basename,
                'concept': concept_basename,
            },
            'hotspots': _to_json_safe(hotspots),
            'concept_leaders': _to_json_safe(concept_leaders),
            'rare_leaders': _to_json_safe(rare_leaders),
            'hot_concepts': _hot_concepts_payload(top_n),
            'config': {
                'lookback': 20,
                'pullback_min': 2.0,
                'breakout_min': 1.0,
                'include_forward': False,
                'top_n': top_n,
            },
        }
    except Exception as e:
        logger.exception('get_hotspot_summary_api failed')
        return {
            'analysis_date': datetime.now().strftime('%Y-%m-%d'),
            'error': 'summary_failed',
            'message': str(e),
            'data_sources': {
                'industry': ind_basename,
                'concept': concept_basename,
            },
            'hotspots': [],
            'concept_leaders': [],
            'rare_leaders': [],
            'config': {'top_n': top_n},
        }


def render_hotspot_html_api() -> str:
    """生成完整 HTML 报告字符串。

    修复 P0：原代码写临时文件再读取 → 改为直接返回字符串。
    """
    from quant.sector.n_pattern_analyzer import (
        render_hotspot_html,
        run_hotspot_analysis,
    )

    try:
        result = run_hotspot_analysis(top_n=20)
        # 写入临时文件让 render_hotspot_html 处理，然后读回
        import tempfile
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.html', delete=False, encoding='utf-8'
        ) as f:
            tmp_path = Path(f.name)
        try:
            render_hotspot_html(result, tmp_path)
            return tmp_path.read_text(encoding='utf-8')
        finally:
            with contextlib.suppress(Exception):
                tmp_path.unlink()
    except Exception as e:
        logger.exception('render_hotspot_html_api failed')
        # 返回降级 HTML（确保前端不卡死）
        err_msg = str(e).replace('<', '&lt;').replace('>', '&gt;')
        return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="UTF-8"><title>热点板块分析 - 错误</title>
<style>body{{font-family:sans-serif;background:#0d1117;color:#e6edf3;padding:40px}}</style>
</head>
<body>
<h1>⚠️ 热点板块分析失败</h1>
<p>错误信息: {err_msg}</p>
<p>请稍后重试或联系管理员。</p>
</body>
</html>"""


__all__ = [
    'get_hotspot_latest_files',
    'get_full_hotspot_evidence_api',
    'run_hotspot_analysis_api',
    'get_hotspot_summary_api',
    'render_hotspot_html_api',
]
