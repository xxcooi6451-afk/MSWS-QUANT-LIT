"""
板块资金雷达 V2.0 — 后端 API 服务模块
=========================================

提供以下接口：
  GET  /api/sector/stats              → 原统计接口（表格数据）
  GET  /api/sector/radar             → V2.0 单日资金雷达
  GET  /api/sector/radar/history     → 历史快照列表（用于选择时间范围）
  GET  /api/sector/radar/cumulative  → 累计曲线数据（支持多板块排序/搜索）
  POST /api/sector/refresh           → 触发数据更新
  GET  /api/sector/board             → 精确查找板块信息

数据来源：
  - 当日快照：home/data/sectors/industry_*.json / concept_*.json
  - 历史快照：home/data/sectors/history/daily/YYYYMMDD.json
  - 数据供应商：东方财富 RPT_INDUSTRY_FUNDFLOW / RPT_CONCEPT_FUNDFLOW

指标说明（MRS / Main-Retail Strength）：
  MRS = (主力净流入 − 散户净流入) / 成交额 × 100
  ⚠️ 此为二次衍生指标，不代表主力真实交易意图
  ⚠️ 仅反映主力资金相对于散户的资金流向优势
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from quant.sector.fund_flow import calculate_flow_breakdown
from quant.store import resolve_lead_code

# ─────────────────────────────────────────────────────────────
# 路径设置（兼容 deploy/ 和直接 python sector_radar.py 运行）
# ─────────────────────────────────────────────────────────────

# 如果以模块方式导入，HOME_DIR = deploy 的父目录
# 如果直接运行 sector_radar.py，HOME_DIR = deploy
_DEPLOY_DIR = str(Path(__file__).resolve().parent)
_HOME_DIR = str(Path(_DEPLOY_DIR).parent)  # vibe-trading/
sys.path.insert(0, _HOME_DIR)

# 权威目录与题材雷达一致：home/data/sectors（update_sectors 落盘处）。
# 仍兼容 deploy/data/sectors 旧快照；可用 VIBE_SECTORS_DIR 覆盖。
_HOME_SECTORS = str(Path(_HOME_DIR) / 'home' / 'data' / 'sectors')
_DEPLOY_SECTORS = str(Path(_DEPLOY_DIR) / 'data' / 'sectors')
_SECTORS_DATA_DIR = os.environ.get('VIBE_SECTORS_DIR', '').strip() or _HOME_SECTORS
SECTORS_DIR = str(Path(_HOME_SECTORS).resolve())
_ALT_SECTORS_DIR = str(Path(
    _DEPLOY_SECTORS if Path(_HOME_SECTORS).resolve() == Path(SECTORS_DIR) else _HOME_SECTORS
).resolve())
HISTORY_DIR = str(Path(SECTORS_DIR) / 'history' / 'daily')
_ALT_HISTORY_DIR = str(Path(_ALT_SECTORS_DIR) / 'history' / 'daily')

_REFRESH_LOCK = threading.Lock()
_CNY_PER_YI = 100_000_000.0
# 绝对值超过该阈值视为「元」口径，归一化时换算为亿元（与 UI「亿」一致）
_YUAN_HINT = 1e5

# P-3: 进程内 TTL 缓存（行情/板块热路径统一缓存层）
try:
    from deploy.cache import get_default as _cache_default
    from deploy.cache import get_with_ttl as _cget
    _CACHE_METRICS: dict = {}
    _CACHE = _cache_default()
except Exception:
    _cget = None  # type: ignore
    _CACHE_METRICS = {}
    _CACHE = None  # type: ignore

# 板块快照缓存有效期（秒）—— 同日多次读取直接命中
_SNAPSHOT_TTL = int(os.environ.get('VIBE_SECTOR_CACHE_TTL', '60') or 60)
# 历史快照缓存有效期（秒）—— 历史数据变动少
_HISTORY_TTL = int(os.environ.get('VIBE_HISTORY_CACHE_TTL', '120') or 120)

# ─────────────────────────────────────────────────────────────
# 数据读取
# ─────────────────────────────────────────────────────────────

def _jd(path, default=None):
    try:
        with Path(path).open(encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return default


def _to_float(v, d=0.0):
    try:
        return float(v) if v not in (None, '', '-') else d
    except (ValueError, TypeError):
        return d


def _to_float_opt(v) -> float | None:
    if v in (None, '', '-'):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _snapshot_files(prefix: str) -> list[str]:
    """主目录 + 备用目录的 prefix_*.json（排除 concept_top）。"""
    files: list[str] = []
    for root in (SECTORS_DIR, _ALT_SECTORS_DIR):
        if not root or not Path(root).is_dir():
            continue
        files.extend(
            str(path) for path in Path(root).glob(f'{prefix}_*.json')
            if 'concept_top' not in path.name
        )
    # 去重保路径；按文件名日期选最新时用 basename
    return sorted(set(files))


def _file_trade_date(path: str, prefix: str, payload: dict | None = None) -> str:
    data = payload if isinstance(payload, dict) else {}
    date = str(data.get('trade_date') or '')
    if len(date) >= 8:
        digits = ''.join(ch for ch in date if ch.isdigit())
        if len(digits) >= 8:
            return f'{digits[:4]}-{digits[4:6]}-{digits[6:8]}'
    base = Path(path).name
    token = base.replace(f'{prefix}_', '').replace('.json', '')
    digits = ''.join(ch for ch in token if ch.isdigit())
    if len(digits) >= 8:
        return f'{digits[:4]}-{digits[4:6]}-{digits[6:8]}'
    return date[:10] if date else ''


def _latest_snapshot(prefix: str) -> tuple[str, list]:
    """读最新非空快照：返回 (trade_date, items)

    优先 home/data/sectors，回退 deploy/data/sectors。
    跳过空壳 items（避免 stamp 日空文件挡住真数据）。
    """
    def _do_load():
        files = _snapshot_files(prefix)
        if not files:
            return '', []
        # 按文件名日期新→旧
        ranked = sorted(
            files,
            key=lambda p: ''.join(
                ch for ch in Path(p).name if ch.isdigit()
            )[:8],
            reverse=True,
        )
        for path in ranked:
            data = _jd(path, {}) or {}
            items = data.get('items') or []
            if not items:
                continue
            date = _file_trade_date(path, prefix, data)
            return date, items
        return '', []

    if _cget is None:
        return _do_load()
    val, _hit = _cget(
        f'latest:{SECTORS_DIR}:{_ALT_SECTORS_DIR}:{prefix}',
        _do_load,
        _SNAPSHOT_TTL,
        cache=_CACHE,
        metrics=_CACHE_METRICS,
    )
    return val


def _list_history_dated_files(
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[tuple[str, str]]:
    """列出历史快照文件（主+备用目录）。结果按日期倒序；同日主目录优先。"""
    dated_map: dict[str, str] = {}
    for root in (_ALT_HISTORY_DIR, HISTORY_DIR):
        # 后写 HISTORY_DIR 覆盖同日，保证主目录优先
        if not Path(root).is_dir():
            continue
        for fp in Path(root).glob('*.json'):
            bn = fp.name
            date_str = bn.replace('.json', '')
            if len(date_str) != 8 or not date_str.isdigit():
                continue
            if start_date and date_str < start_date.replace('-', ''):
                continue
            if end_date and date_str > end_date.replace('-', ''):
                continue
            dated_map[date_str] = str(fp)
    return sorted(dated_map.items(), key=lambda x: x[0], reverse=True)


def _load_history_snapshots(
    start_date: str | None = None,
    end_date: str | None = None,
    limit: int = 60,
) -> list[dict]:
    """加载历史快照（最近N日，或指定范围）。

    文件路径列表走 TTL 缓存；JSON 内容按请求解析后立即释放，
    避免大 limit 时数百 MB 解析对象同时驻留内存。
    """
    dated = _list_history_dated_files(start_date, end_date)
    if len(dated) > limit:
        dated = dated[:limit]

    results = []
    for date_str, fp in dated:
        data = _jd(fp, {})
        items = data.get('items', [])
        # 只保留有实际数据的板块（非全零）
        items = [it for it in items if any([
            it.get('amount', 0) != 0,
            it.get('net_inflow', 0) != 0,
            it.get('super_inflow', 0) != 0,
        ])]
        results.append({
            'trade_date': f'{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}',
            'items': items,
        })
    return results


def _looks_like_yuan(*vals: float | None) -> bool:
    return any(v is not None and abs(float(v)) >= _YUAN_HINT for v in vals)


def _maybe_cny_to_yi(value: float | None, *, as_yuan: bool) -> float | None:
    if value is None:
        return None
    return (float(value) / _CNY_PER_YI) if as_yuan else float(value)


def _estimate_amount_cny(raw: dict, net_inflow: float | None) -> float:
    """成交额缺失时：用净流入 / 占比 反推（东财快照常见 amount=0）。"""
    amount = _to_float_opt(raw.get('amount'))
    if amount is not None and amount > 0:
        return amount
    ratio = _to_float_opt(raw.get('inflow_ratio'))
    if (
        net_inflow is not None
        and ratio is not None
        and abs(ratio) > 1e-9
    ):
        return abs(float(net_inflow)) / (abs(float(ratio)) / 100.0)
    # 兜底：各档绝对值之和（弱代理，仅防 MRS 全灭）
    parts = [
        _to_float_opt(raw.get(k))
        for k in ('super_inflow', 'big_inflow', 'mid_inflow', 'small_inflow')
    ]
    return sum(abs(p) for p in parts if p is not None)


def _normalize_item(raw: dict) -> dict | None:
    """标准化板块数据项。

    - 缺分单字段：返回 None（由调用方跳过），不拖垮整表
    - 东财「元」口径自动换算为亿元（UI / MainForce 一致）
    - amount=0 时用 inflow_ratio 反推成交额，避免 MRS 全 0
    """
    if not isinstance(raw, dict):
        return None
    super_inflow = _to_float_opt(raw.get('super_inflow'))
    big_inflow = _to_float_opt(raw.get('big_inflow'))
    mid_inflow = _to_float_opt(raw.get('mid_inflow'))
    small_inflow = _to_float_opt(raw.get('small_inflow'))
    if None in (super_inflow, big_inflow, mid_inflow, small_inflow):
        return None
    try:
        flows = calculate_flow_breakdown(
            super_inflow=super_inflow,
            big_inflow=big_inflow,
            mid_inflow=mid_inflow,
            small_inflow=small_inflow,
        )
    except ValueError:
        return None

    net_inflow = _to_float_opt(raw.get('net_inflow'))
    if net_inflow is None:
        net_inflow = float(flows['main_force_inflow']) + float(
            flows['retail_inflow']
        )
    amount_raw = _estimate_amount_cny(raw, net_inflow)
    as_yuan = _looks_like_yuan(
        super_inflow, big_inflow, mid_inflow, small_inflow, net_inflow, amount_raw
    )
    super_yi = _maybe_cny_to_yi(super_inflow, as_yuan=as_yuan) or 0.0
    big_yi = _maybe_cny_to_yi(big_inflow, as_yuan=as_yuan) or 0.0
    mid_yi = _maybe_cny_to_yi(mid_inflow, as_yuan=as_yuan) or 0.0
    small_yi = _maybe_cny_to_yi(small_inflow, as_yuan=as_yuan) or 0.0
    net_yi = _maybe_cny_to_yi(net_inflow, as_yuan=as_yuan) or 0.0
    amount = _maybe_cny_to_yi(amount_raw, as_yuan=as_yuan) or 0.0
    main_inflow = super_yi + big_yi
    retail_inflow = mid_yi + small_yi
    main_retail_diff = main_inflow - retail_inflow
    mrs = (main_retail_diff / amount * 100) if amount > 0 else 0.0

    return {
        'code': raw.get('code', ''),
        'name': raw.get('name', ''),
        'type': raw.get('type', '行业'),
        'pct': _to_float(raw.get('pct')),
        'amount': round(amount, 6),
        'amount_estimated': bool(
            _to_float_opt(raw.get('amount')) in (None, 0.0)
            and amount > 0
        ),
        'unit': 'yi',
        # 原始资金流（亿元）
        'super_inflow': round(super_yi, 6),
        'big_inflow': round(big_yi, 6),
        'small_inflow': round(small_yi, 6),
        'mid_inflow': round(mid_yi, 6),
        'net_inflow': round(net_yi, 6),
        # 主力计算
        'main_inflow': round(main_inflow, 6),
        'retail_inflow': round(retail_inflow, 6),
        'main_retail_diff': round(main_retail_diff, 6),
        'mrs': round(mrs, 4),
        # 规模等级
        'flow_ratio': round(main_inflow / amount * 100, 4) if amount > 0 else 0.0,
        'lead_stock': str(raw.get('lead_stock') or ''),
        'lead_pct': _to_float_opt(raw.get('lead_pct')),
    }


def _normalize_items(raw_items: list) -> list[dict]:
    out: list[dict] = []
    for it in raw_items or []:
        row = _normalize_item(it)
        if row is not None:
            out.append(row)
    return out


def _classify_behavior(mrs: float) -> str:
    """MRS 四阶段分类（V2.0 互斥区间）"""
    if mrs >= 3:
        return '抢筹'
    if mrs >= 1:
        return '建仓'
    if mrs > -1:
        return '观望'
    return '出货'


def _classify_scale(main_flow: float, amount: float) -> str:
    """主力规模等级"""
    if amount <= 0:
        return '低'
    ratio = main_flow / amount * 100
    if ratio >= 3:
        return '高'
    if ratio >= 1:
        return '中'
    return '低'


def _classify_strength(mrs: float) -> str:
    """MRS 强度等级"""
    abs_mrs = abs(mrs)
    if abs_mrs >= 3:
        return '强'
    if abs_mrs >= 1:
        return '中'
    return '弱'


# ─────────────────────────────────────────────────────────────
# API 实现
# ─────────────────────────────────────────────────────────────

def get_sector_stats(tab: str = 'industry') -> dict:
    """
    GET /api/sector/stats?type=industry|concept|concept_top
    返回原接口数据（带 MRS 计算）
    """
    if tab not in ('industry', 'concept', 'concept_top'):
        raise ValueError(f'非法的 tab 参数: {tab}')
    prefix = tab

    date_str, items = _latest_snapshot(prefix)
    normalized = _normalize_items(items)

    # 取今日日期
    cn_now = datetime.now(timezone(timedelta(hours=8)))
    today = cn_now.strftime('%Y%m%d')

    return {
        'trade_date': date_str,
        'today': today,
        'items': normalized,
        'sectors_dir': SECTORS_DIR,
        'item_raw_n': len(items or []),
        'item_ok_n': len(normalized),
    }


def _radar_prefixes(tab: str) -> list[str]:
    if tab not in ('all', 'industry', 'concept'):
        raise ValueError(f'非法的 tab 参数: {tab}')
    prefixes = []
    if tab in ('all', 'industry'):
        prefixes.append('industry')
    if tab in ('all', 'concept'):
        prefixes.append('concept')
    return prefixes


def _load_radar_items(tab: str) -> list[dict]:
    items: list[dict] = []
    for prefix in _radar_prefixes(tab):
        _, raw_items = _latest_snapshot(prefix)
        items.extend(_normalize_items(raw_items))
    return items


def _filter_radar_items(
    items: list[dict], board_code: str | None, board_name: str | None
) -> list[dict]:
    if board_code:
        return [item for item in items if item['code'] == board_code]
    if board_name:
        keyword = board_name.lower()
        return [item for item in items if keyword in item['name'].lower()]
    return items


def _radar_not_found(
    board_code: str | None, board_name: str | None
) -> dict:
    # P1-a 键契约：error 分支必须维持正常分支的完整键集合。
    return {
        'error': '板块未找到',
        'board_code': board_code,
        'board_name': board_name,
        'trade_date': _latest_snapshot('industry')[0] or '',
        'board': None,
        'behavior': None,
        'mrs_3d_avg': None,
        'mrs_5d_avg': None,
        'mrs_trend': None,
        'continuity': None,
        'scale': None,
        'strength': None,
        'price_money_relation': None,
        'history_count': 0,
        'intent_flag': 'NOT_REAL_INTENT',  # ⚠️
        'indicator_type': 'behavior_signal',
    }


def _board_history_items(board_code: str) -> list[dict]:
    """返回该板块历史观测（新→旧），每项带 trade_date。"""
    history = _load_history_snapshots(limit=10)
    items: list[dict] = []
    for snapshot in history:
        for raw_item in snapshot.get('items', []):
            if raw_item.get('code') == board_code:
                row = _normalize_item(raw_item)
                if row is not None:
                    row = dict(row)
                    row['trade_date'] = str(snapshot.get('trade_date') or '')[:10]
                    items.append(row)
                break
    return items


def _item_to_primary(item: dict, *, trade_date: str, board_type: str):
    """归一化项 → MainForce PrimaryData（亿元；中单并入散户口径）。"""
    from quant.sector.main_force_v2 import PrimaryData

    mid = float(item.get('mid_inflow') or 0.0)
    small = float(item.get('small_inflow') or 0.0)
    return PrimaryData(
        trade_date=str(trade_date or item.get('trade_date') or '')[:10],
        board_code=str(item.get('code') or ''),
        board_name=str(item.get('name') or ''),
        board_type=board_type,
        amount=float(item.get('amount') or 0.0),
        pct=float(item.get('pct') or 0.0),
        super_inflow=float(item.get('super_inflow') or 0.0),
        big_inflow=float(item.get('big_inflow') or 0.0),
        # 引擎 PrimaryData 无 mid：并入 small，保持「散户=中+小」
        small_inflow=mid + small,
        source='sector_radar',
    )


def _board_type_of(item: dict) -> str:
    t = str(item.get('type') or '')
    if '概念' in t or t.lower() == 'concept':
        return 'concept'
    return 'industry'


def _engine_enrich(item: dict, history_items: list[dict], trade_date: str) -> dict:
    """接入 MainForceEngineV2 五级解释（失败不阻断）。"""
    try:
        from quant.sector.main_force_v2 import MainForceEngineV2, to_ai_summary

        btype = _board_type_of(item)
        primary = _item_to_primary(item, trade_date=trade_date, board_type=btype)
        # history_items 新→旧；引擎要旧→新，且不含当日
        past = [
            h for h in history_items
            if str(h.get('trade_date') or '')[:10] < str(trade_date or '')[:10]
        ]
        past_asc = list(reversed(past))
        hist_primary = [
            _item_to_primary(
                h,
                trade_date=str(h.get('trade_date') or ''),
                board_type=btype,
            )
            for h in past_asc
        ]
        radar = MainForceEngineV2().compute_from_primary(primary, hist_primary or None)
        summary = to_ai_summary(radar)
        return {
            'fund_state': radar.interpretation.fund_state.value,
            'confidence': radar.interpretation.confidence.value,
            'ai_interpretation': radar.interpretation.ai_interpretation,
            'evidence': [
                {
                    'field': e.field,
                    'value': e.value,
                    'description': e.description,
                }
                for e in radar.interpretation.evidence
            ],
            'warnings': list(radar.interpretation.warnings),
            'mrs_3d_avg_engine': radar.temporal.mrs_3d_avg,
            'mrs_5d_avg_engine': radar.temporal.mrs_5d_avg,
            'mrs_trend_engine': radar.temporal.mrs_trend,
            'continuity_engine': radar.temporal.continuity,
            'price_money_relation_engine': (
                radar.relational.price_money_relation.value
            ),
            'volume_state': radar.relational.volume_state.value,
            'scale_matrix_result': radar.scale_matrix_result,
            'ai_summary': summary,
        }
    except Exception:
        logging.getLogger(__name__).exception('main_force engine enrich failed')
        return {}


def _norm_code6(code: object) -> str:
    digits = ''.join(ch for ch in str(code or '') if ch.isdigit())[-6:]
    if len(digits) != 6 or digits == '000000':
        return ''
    return digits


def _load_name_code_map() -> dict[str, str]:
    """通达信 stock 表：股票名 → 六位代码（委托 quant.store）。"""
    from quant.store import load_name_code_map
    return load_name_code_map()


def _resolve_lead_code(lead_stock: str) -> str:
    """领涨股汉字名 → 六位代码；已是代码则原样返回。"""
    return resolve_lead_code(lead_stock)


def _board_match_keys(name: str) -> list[str]:
    try:
        from quant.analysis.theme_alias import normalize_theme_label
    except Exception:
        def normalize_theme_label(x: str) -> str:  # type: ignore
            return str(x or '').strip()

    raw = str(name or '').strip()
    if not raw:
        return []
    stripped = (
        raw.replace('概念', '')
        .replace('Ⅱ', '')
        .replace('Ⅲ', '')
        .replace('I', '')
        .replace('II', '')
        .replace('III', '')
        .strip()
    )
    keys: list[str] = []
    for k in (raw, normalize_theme_label(raw), stripped, normalize_theme_label(stripped)):
        if k and k not in keys:
            keys.append(k)
    return keys


def _fuzzy_heat_hit(keys: list[str], heat: dict[str, dict]) -> dict | None:
    """精确 → 互相包含（短标签 ≥2 字）匹配题材热度。"""
    for k in keys:
        if k in heat:
            return dict(heat[k])
    for k in keys:
        if len(k) < 2:
            continue
        for hk, payload in heat.items():
            if len(hk) < 2:
                continue
            if k in hk or hk in k:
                return dict(payload)
    return None


def _concept_lead_index() -> dict[str, list[dict]]:
    """当日概念资金：lead_stock → [{name, code, ...}]，供行业板关联。"""
    _td, items = _latest_snapshot('concept')
    out: dict[str, list[dict]] = {}
    for raw in items or []:
        lead = str(raw.get('lead_stock') or '').strip()
        name = str(raw.get('name') or '').strip()
        if not lead or not name:
            continue
        out.setdefault(lead, []).append({
            'theme': name,
            'code': raw.get('code'),
            'pct': raw.get('pct'),
            'net_inflow': raw.get('net_inflow'),
            'match': 'lead_concept',
        })
    return out


def _theme_heat_indexes(radar: dict) -> tuple[dict[str, dict], dict[str, list[dict]]]:
    heat: dict[str, dict] = {}
    lead_heat: dict[str, list[dict]] = {}
    for i, theme in enumerate(radar.get('themes') or []):
        name = str(theme.get('name') or '').strip()
        if not name:
            continue
        payload = {
            'theme': name,
            'heat_rank': i + 1,
            'score': theme.get('score'),
            'pct': theme.get('pct'),
            'net_inflow': theme.get('net_inflow'),
            'rotation_tag': theme.get('rotation_tag') or theme.get('tag'),
            'continuation_verdict': theme.get('continuation_verdict'),
            'trade_date': radar.get('trade_date'),
            'match': 'heat_name',
        }
        for key in _board_match_keys(name):
            heat[key] = payload
        lead = str(theme.get('lead_stock') or '').strip()
        if lead:
            lead_heat.setdefault(lead, []).append(payload)
    return heat, lead_heat


def _related_concept_for_lead(
    lead: str,
    concept_by_lead: dict[str, list[dict]],
    heat: dict[str, dict],
) -> tuple[dict | None, dict | None]:
    if not lead or lead not in concept_by_lead:
        return None, None
    candidates = concept_by_lead[lead]
    heated = None
    for candidate in candidates:
        hit = _fuzzy_heat_hit(
            _board_match_keys(str(candidate.get('theme') or '')), heat
        )
        if hit:
            heated = hit
            heated['match'] = 'lead_concept_heat'
            heated['related_concept'] = candidate.get('theme')
            break
    return heated or dict(candidates[0]), heated


def _theme_handoff_roles(
    name: str,
    hit: dict | None,
    role_map: dict[str, list],
    normalize_label,
) -> list[str]:
    roles = []
    for role, labels in role_map.items():
        for label in labels:
            label_text = str(label or '').strip()
            normalized_label = normalize_label(label_text)
            if name == label_text or normalize_label(name) == normalized_label:
                roles.append(role)
                continue
            # 模糊：交接标签与板块名互相包含
            if len(label_text) >= 2 and (label_text in name or name in label_text):
                roles.append(role)
                continue
            if hit and str(hit.get('theme') or '') in (label_text, normalized_label):
                roles.append(role)
    return roles


def _board_heat_hit(
    name: str,
    lead: str,
    heat: dict[str, dict],
    lead_heat: dict[str, list[dict]],
) -> tuple[dict | None, str]:
    hit = _fuzzy_heat_hit(_board_match_keys(name), heat)
    if hit:
        return hit, 'heat_name'
    if lead and lead in lead_heat:
        hit = dict(lead_heat[lead][0])
        hit['match'] = 'heat_lead'
        return hit, 'heat_lead'
    return None, ''


def _concept_fallback_hit(
    related: dict | None,
    heated: dict | None,
    trade_date: str,
) -> tuple[dict | None, str]:
    if heated:
        return dict(heated), 'lead_concept_heat'
    if not related:
        return None, ''
    return {
        'theme': related.get('theme'),
        'heat_rank': None,
        'score': None,
        'pct': related.get('pct'),
        'net_inflow': related.get('net_inflow'),
        'rotation_tag': None,
        'continuation_verdict': None,
        'trade_date': trade_date,
        'match': 'lead_concept',
        'related_concept': related.get('theme'),
        'related_code': related.get('code'),
    }, 'lead_concept'


def _theme_cross_for_board(
    name: str,
    lead: str,
    heat: dict[str, dict],
    lead_heat: dict[str, list[dict]],
    concept_by_lead: dict[str, list[dict]],
    role_map: dict[str, list],
    trade_date: str,
    normalize_label,
) -> dict | None:
    hit, match_via = _board_heat_hit(name, lead, heat, lead_heat)
    related, heated = _related_concept_for_lead(lead, concept_by_lead, heat)
    if not hit:
        hit, match_via = _concept_fallback_hit(related, heated, trade_date)
    roles = _theme_handoff_roles(name, hit, role_map, normalize_label)
    if not (hit or roles or related):
        return None
    base = hit or {'theme': name, 'match': match_via or 'role_only'}
    if related and not base.get('related_concept'):
        base['related_concept'] = related.get('theme')
        base['related_code'] = related.get('code')
    base['handoff_roles'] = list(dict.fromkeys(roles))
    return base


def _theme_cross_for_boards(
    board_names: list[str],
    *,
    lead_by_name: dict[str, str] | None = None,
) -> dict[str, dict]:
    """题材交叉：板块名/领涨股 → 题材热度/交接/同领涨概念（只读，失败为空）。"""
    try:
        import deploy.theme_radar as tr
        from quant.analysis.theme_alias import normalize_theme_label
    except Exception:
        return {}
    try:
        radar = tr.get_theme_radar(top_n=40)
    except Exception:
        return {}
    heat, lead_heat = _theme_heat_indexes(radar)
    handoff = ((radar.get('rotation') or {}).get('handoff') or {})
    role_map = {
        '承接': list(handoff.get('carry') or []),
        '新进': list(handoff.get('intrude') or []),
        '掉出': list(handoff.get('drop') or []),
    }
    concept_by_lead = _concept_lead_index()
    leads = lead_by_name or {}
    out: dict[str, dict] = {}
    for raw_name in board_names:
        name = str(raw_name or '').strip()
        if not name:
            continue
        lead = str(leads.get(name) or '').strip()
        cross = _theme_cross_for_board(
            name, lead, heat, lead_heat, concept_by_lead, role_map,
            radar.get('trade_date'), normalize_theme_label,
        )
        if cross:
            out[name] = cross
    return out


def _mrs_trend(
    history_items: list[dict], current_mrs: float
) -> tuple[float, float, str]:
    mrs_list = [item['mrs'] for item in history_items[:5]]
    if len(mrs_list) < 2:
        return current_mrs, current_mrs, '单日'

    mrs_3d = sum(mrs_list[:3]) / min(3, len(mrs_list))
    mrs_5d = sum(mrs_list) / len(mrs_list)
    latest, oldest = mrs_list[0], mrs_list[-1]
    if latest > oldest + 0.5:
        return mrs_3d, mrs_5d, '加速'
    if latest < oldest - 0.5:
        return mrs_3d, mrs_5d, '减速'
    return mrs_3d, mrs_5d, '平稳'


def _mrs_continuity(history_items: list[dict]) -> str:
    mrs_list = [item['mrs'] for item in history_items[:5]]
    pos_count = sum(1 for mrs in mrs_list if mrs > 0)
    total = len(mrs_list)
    if total == 0:
        return '单日'
    if pos_count / total >= 0.7:
        return '持续流入'
    if pos_count / total <= 0.3:
        return '持续流出'
    return '反复'


def _price_money_relation(item: dict) -> str:
    mrs = item['mrs']
    pct = item['pct']
    if mrs > 1 and pct >= 3:
        return '正向共振'
    if mrs > 1 and pct >= 0:
        return '温和蓄力'
    if mrs > 1 and pct < 0:
        return '逆势承接'
    if mrs < -1 and pct <= -3:
        return '负向共振'
    if mrs < -1 and pct > 0:
        return '背离警示'
    return '观望整理'


def _board_radar_payload(item: dict) -> dict:
    history_items = _board_history_items(item['code'])
    mrs_3d, mrs_5d, trend = _mrs_trend(history_items, item['mrs'])
    trade_date = (
        _latest_snapshot('industry')[0]
        or _latest_snapshot('concept')[0]
        or str(item.get('trade_date') or '')
    )
    engine = _engine_enrich(item, history_items, trade_date)
    bname = str(item.get('name') or '')
    lead = str(item.get('lead_stock') or '')
    lead_code = _resolve_lead_code(lead)
    theme_x = _theme_cross_for_boards(
        [bname], lead_by_name={bname: lead} if bname else None
    ).get(bname, {})
    # 前端折线要旧→新；history_items 本身为新→旧
    hist_asc = list(reversed(history_items))
    history = [
        {
            'date': h.get('trade_date'),
            'trade_date': h.get('trade_date'),
            'mrs': h.get('mrs'),
            'main_inflow': h.get('main_inflow'),
            'retail_inflow': h.get('retail_inflow'),
            'main_retail_diff': h.get('main_retail_diff'),
            'pct': h.get('pct'),
            'amount': h.get('amount'),
        }
        for h in hist_asc
    ]
    board_out = dict(item)
    board_out['lead_code'] = lead_code or None
    return {
        'trade_date': trade_date,
        'board': board_out,
        'behavior': _classify_behavior(item['mrs']),
        'mrs_3d_avg': round(mrs_3d, 4),
        'mrs_5d_avg': round(mrs_5d, 4),
        'mrs_trend': trend,
        'continuity': _mrs_continuity(history_items),
        'scale': _classify_scale(item['main_inflow'], item['amount']),
        'strength': _classify_strength(item['mrs']),
        'price_money_relation': _price_money_relation(item),
        'history': history,
        'history_count': len(history_items),
        'engine': engine or None,
        'theme_cross': theme_x or None,
        'intent_flag': 'NOT_REAL_INTENT',  # ⚠️
        'indicator_type': 'behavior_signal',
    }


def _all_boards_radar_payload(items: list[dict]) -> dict:
    sorted_items = sorted(items, key=lambda item: item['mrs'], reverse=True)
    trade_date = (
        _latest_snapshot('industry')[0]
        or _latest_snapshot('concept')[0]
        or ''
    )
    return {
        'trade_date': trade_date,
        'count': len(sorted_items),
        'items': sorted_items,
        'sectors_dir': SECTORS_DIR,
        'fund_aligned': bool(trade_date),
        'intent_flag': 'NOT_REAL_INTENT',
        'indicator_type': 'behavior_signal',
    }


def get_sector_radar(
    board_code: str | None = None,
    board_name: str | None = None,
    tab: str = 'all',
) -> dict:
    """返回单板块 V2.0 雷达或当日全板块 MRS 排名列表。"""
    items = _load_radar_items(tab)
    filtered = _filter_radar_items(items, board_code, board_name)

    if board_code or board_name:
        if not filtered:
            return _radar_not_found(board_code, board_name)
        return _board_radar_payload(filtered[0])
    payload = _all_boards_radar_payload(filtered)
    # 列表附带题材交叉（热度/交接/同领涨概念），供发掘卡片展示
    lead_map = {
        str(x.get('name') or ''): str(x.get('lead_stock') or '')
        for x in filtered
        if str(x.get('name') or '')
    }
    cross = _theme_cross_for_boards(
        [str(x.get('name') or '') for x in filtered],
        lead_by_name=lead_map,
    )
    for row in payload.get('items') or []:
        hit = cross.get(str(row.get('name') or ''))
        lead = str(row.get('lead_stock') or '')
        row['lead_code'] = _resolve_lead_code(lead) or None
        if hit:
            row['theme_cross'] = hit
            row['handoff_roles'] = hit.get('handoff_roles') or []
            row['heat_rank'] = hit.get('heat_rank')
    return payload


def _sector_discovery_row(
    rank: int,
    item: dict,
    trade_date: str,
    cross: dict[str, dict],
) -> dict:
    hist = _board_history_items(str(item.get('code') or ''))
    engine = _engine_enrich(item, hist, trade_date)
    name = str(item.get('name') or '')
    tx = cross.get(name) or {}
    lead = str(item.get('lead_stock') or '')
    lead_code = _resolve_lead_code(lead)
    return {
        'rank': rank,
        'code': item.get('code'),
        'name': name,
        'type': item.get('type'),
        'mrs': item.get('mrs'),
        'main_inflow': item.get('main_inflow'),
        'retail_inflow': item.get('retail_inflow'),
        'main_retail_diff': item.get('main_retail_diff'),
        'net_inflow': item.get('net_inflow'),
        'pct': item.get('pct'),
        'amount': item.get('amount'),
        'amount_estimated': item.get('amount_estimated'),
        'behavior': _classify_behavior(float(item.get('mrs') or 0)),
        'fund_state': engine.get('fund_state'),
        'confidence': engine.get('confidence'),
        'ai_interpretation': engine.get('ai_interpretation'),
        'price_money_relation': engine.get('price_money_relation_engine')
        or _price_money_relation(item),
        'theme_cross': tx or None,
        'handoff_roles': tx.get('handoff_roles') or [],
        'heat_rank': tx.get('heat_rank'),
        'lead_stock': lead,
        'lead_code': lead_code or None,
        # 研究页跳转：优先六位代码，避免汉字无法研究
        'research_hint': {
            'theme': (tx or {}).get('theme') or name,
            'lead_stock': lead or None,
            'lead_code': lead_code or None,
            'symbol': lead_code or None,
            'source': 'sector_radar',
        },
    }


def get_sector_discovery(
    tab: str = 'concept',
    top_n: int = 20,
    sort_by: str = 'mrs',
) -> dict:
    """资金发掘榜：MRS/主力流入排序 + 引擎状态 + 题材交叉 + 研究跳转线索。"""
    top_n = max(5, min(80, int(top_n or 20)))
    sort_by = (sort_by or 'mrs').strip()
    if sort_by not in ('mrs', 'main_inflow', 'pct', 'main_retail_diff', 'net_inflow'):
        sort_by = 'mrs'
    items = _load_radar_items(tab)
    items = sorted(
        items,
        key=lambda x: float(x.get(sort_by) or 0),
        reverse=True,
    )[:top_n]
    trade_date = (
        _latest_snapshot('industry')[0]
        or _latest_snapshot('concept')[0]
        or ''
    )
    lead_map = {
        str(x.get('name') or ''): str(x.get('lead_stock') or '')
        for x in items
        if str(x.get('name') or '')
    }
    cross = _theme_cross_for_boards(
        [str(x.get('name') or '') for x in items],
        lead_by_name=lead_map,
    )
    rows = [
        _sector_discovery_row(rank, item, trade_date, cross)
        for rank, item in enumerate(items, 1)
    ]
    return {
        'ok': True,
        'trade_date': trade_date,
        'tab': tab,
        'sort_by': sort_by,
        'count': len(rows),
        'items': rows,
        'sectors_dir': SECTORS_DIR,
        'intent_flag': 'NOT_REAL_INTENT',
        'indicator_type': 'behavior_signal',
        'note': '发掘榜=资金行为信号×题材交叉；MRS 非真实主力意图',
    }


def get_sector_radar_history(limit: int = 30) -> dict:
    """
    GET /api/sector/radar/history?limit=30

    返回可用历史快照列表
    """
    limit = max(1, min(int(limit), 5000))   # 上界校验，支持完整历史日期选择
    # 前端只用 trade_date 做日期范围填充；直接从文件名提取，零 I/O 解析。
    # 如果未来需要 item_count，加 include_counts 参数并走缓存。
    snapshots = []
    history_root = Path(HISTORY_DIR)
    if history_root.is_dir():
        files = history_root.glob('*.json')
        dated = []
        for fp in files:
            bn = fp.name
            date_str = bn.replace('.json', '')
            if len(date_str) == 8 and date_str.isdigit():
                dated.append((date_str, str(fp)))
        dated.sort(key=lambda x: x[0])
        if len(dated) > limit:
            dated = dated[-limit:]
        dated = dated[::-1]
        snapshots = [{'trade_date': date_str} for date_str, _ in dated]
    return {
        'snapshots': snapshots
    }


_CUMULATIVE_SORT_KEYS = {
    'cum_main_flow': 'total_main_flow',
    'cum_main_retail_diff': 'total_main_retail_diff',
    'cum_mrs': 'total_mrs_avg',
    'total_main_flow': 'total_main_flow',
    'total_mrs_avg': 'total_mrs_avg',
    'total_mrs_max': 'total_mrs_max',
}


def _cumulative_no_history(
    start_date: str | None, end_date: str | None, sort_by: str, order: str
) -> dict:
    # P1-a 键契约：error 分支必须维持正常分支的完整键集合。
    return {
        'error': '未找到历史数据',
        'hint': '请先运行 home/update_sectors.py 采集，再执行 home/merge_daily.py --apply 合并',
        'start_date': start_date or '',
        'end_date': end_date or '',
        'total_boards': 0,
        'displayed': [],
        'sort_by': _CUMULATIVE_SORT_KEYS.get(sort_by, 'total_main_flow'),
        'order': order,
        'intent_flag': 'NOT_REAL_INTENT',
        'indicator_type': 'behavior_signal',
    }


def _normalize_cumulative_snapshots(history: list[dict]) -> list[dict]:
    normalized = []
    for snapshot in history:
        by_code: dict[str, dict] = {}
        for item in snapshot.get('items', []):
            normalized_item = _normalize_item(item)
            if normalized_item is None:
                continue
            by_code[normalized_item['code']] = normalized_item
        normalized.append({'trade_date': snapshot['trade_date'], 'items': by_code})
    return normalized


def _cumulative_search_codes(search: str) -> set[str]:
    keyword = search.lower()
    _, industry_items = _latest_snapshot('industry')
    _, concept_items = _latest_snapshot('concept')
    codes: set[str] = set()
    for item in industry_items + concept_items:
        if keyword in item.get('name', '').lower():
            codes.add(item.get('code', ''))
    return codes


def _cumulative_board_codes(
    normalized: list[dict],
    tab: str,
    board_codes: str | None,
    search: str | None,
) -> set[str]:
    codes: set[str] = set()
    for snapshot in normalized:
        codes.update(snapshot['items'].keys())

    if tab not in ('all', 'industry', 'concept'):
        raise ValueError(f'非法的 tab 参数: {tab}')
    if tab in ('industry', 'concept'):
        _, latest_items = _latest_snapshot(tab)
        codes.intersection_update({item.get('code', '') for item in latest_items})

    if board_codes:
        requested = [code.strip() for code in board_codes.split(',') if code.strip()]
        codes.intersection_update(requested[:50])  # B1: 限制数量防 DoS

    if search:
        codes.intersection_update(_cumulative_search_codes(search))
    return codes


def _cumulative_point(trade_date: str, item: dict, totals: dict) -> dict:
    observation_count = len(totals['mrs_values'])
    cum_mrs = sum(totals['mrs_values']) / observation_count
    return {
        'date': trade_date,
        'cum_main_flow': round(totals['main_flow'], 4),
        'cum_retail_flow': round(totals['retail_flow'], 4),
        'avg_amount': round(totals['amount'] / observation_count, 4),
        'cum_main_retail_diff': round(totals['diff'], 4),
        'cum_mrs': round(cum_mrs, 4),
        'daily_main_flow': round(item['main_inflow'], 4),
        'daily_mrs': round(item['mrs'], 4),
        'daily_pct': round(item['pct'], 4),
        'daily_amount': round(item['amount'], 4),
    }


def _cumulative_points(code: str, normalized: list[dict]) -> tuple[list[dict], dict]:
    totals = {
        'main_flow': 0.0,
        'retail_flow': 0.0,
        'amount': 0.0,
        'diff': 0.0,
        'mrs_values': [],
    }
    points: list[dict] = []
    for snapshot in normalized:
        item = snapshot['items'].get(code)
        if not item:
            continue
        totals['main_flow'] += item['main_inflow']
        totals['retail_flow'] += item['retail_inflow']
        totals['amount'] += item['amount']
        totals['diff'] += item['main_retail_diff']
        totals['mrs_values'].append(item['mrs'])
        points.append(_cumulative_point(snapshot['trade_date'], item, totals))
    return points, totals


def _cumulative_board_identity(
    code: str, normalized: list[dict]
) -> tuple[str, str]:
    for snapshot in reversed(normalized):
        item = snapshot['items'].get(code)
        if item:
            return item.get('name') or code, item.get('type', '行业')
    return code, '行业'


def _cumulative_board_result(code: str, normalized: list[dict]) -> dict | None:
    points, totals = _cumulative_points(code, normalized)
    if not points:
        return None

    name, board_type = _cumulative_board_identity(code, normalized)
    mrs_values = totals['mrs_values']
    total_mrs_avg = sum(mrs_values) / len(mrs_values)
    total_mrs_max = max(mrs_values)
    total_mrs_min = min(mrs_values)

    return {
        'board_code': code,
        'board_name': name,
        'board_type': board_type,
        'total_main_flow': round(totals['main_flow'], 4),
        'total_main_retail_diff': round(totals['diff'], 4),
        'total_mrs_avg': round(total_mrs_avg, 4),
        'total_mrs_max': round(total_mrs_max, 4),
        'total_mrs_min': round(total_mrs_min, 4),
        'peak_date': points[mrs_values.index(total_mrs_max)]['date'],
        'valley_date': points[mrs_values.index(total_mrs_min)]['date'],
        'point_count': len(points),
        'points': points,
    }


def _sort_cumulative_results(results: list[dict], sort_by: str, order: str) -> str:
    sort_key = _CUMULATIVE_SORT_KEYS.get(sort_by, 'total_main_flow')
    results.sort(key=lambda result: result.get(sort_key, 0), reverse=order != 'asc')
    return sort_key


def get_sector_radar_cumulative(
    start_date: str | None = None,
    end_date: str | None = None,
    tab: str = 'all',
    sort_by: str = 'cum_main_flow',
    order: str = 'desc',
    top_n: int = 20,
    search: str | None = None,
    board_codes: str | None = None,
    limit: int = 60,
) -> dict:
    """返回多板块累计曲线数据，供 GET /api/sector/radar/cumulative 使用。"""
    limit = max(1, min(int(limit), 5000))
    top_n = max(1, min(int(top_n), 100))
    history = _load_history_snapshots(start_date, end_date, limit)
    if not history:
        return _cumulative_no_history(start_date, end_date, sort_by, order)

    history.sort(key=lambda snapshot: snapshot['trade_date'])
    normalized = _normalize_cumulative_snapshots(history)
    codes = _cumulative_board_codes(normalized, tab, board_codes, search)

    results = []
    for code in codes:
        result = _cumulative_board_result(code, normalized)
        if result is not None:
            results.append(result)

    sort_key = _sort_cumulative_results(results, sort_by, order)
    return {
        'start_date': start_date or history[0]['trade_date'],
        'end_date': end_date or history[-1]['trade_date'],
        'total_boards': len(results),
        'displayed': results[:top_n],
        'sort_by': sort_key,
        'order': order,
        'intent_flag': 'NOT_REAL_INTENT',
        'indicator_type': 'behavior_signal',
    }


def board_lookup(query: str) -> dict:
    """
    GET /api/sector/board?query=能源

    精确查找板块
    """
    prefixes = ['industry', 'concept']
    all_items = []
    for prefix in prefixes:
        _, items = _latest_snapshot(prefix)
        all_items.extend([_normalize_item(it) for it in items])

    kw = query.lower()
    matches = [it for it in all_items if kw in it['name'].lower() or kw in it['code'].lower()]
    matches.sort(key=lambda x: x['mrs'], reverse=True)

    return {
        'query': query,
        'count': len(matches),
        'items': matches[:20],
    }


def refresh_sectors(*, force: bool = True, no_l3: bool = True) -> dict:
    """POST /api/sector/refresh：强制重拉板块资金（对齐题材雷达刷新闭环）。

    - 单飞互斥：占用中立即 busy
    - 默认 --no-l3（资金雷达只需 L1/L2）
    - 成功后清缓存，并回报最新 trade_date / 条数
    """
    if not _REFRESH_LOCK.acquire(blocking=False):
        return {
            'ok': False,
            'busy': True,
            'error': '已有数据更新任务在执行中，请稍后再试',
        }
    try:
        import subprocess
        import sys as _sys
        import time as _time

        script = str(Path(_HOME_DIR) / 'home' / 'update_sectors.py')
        if not Path(script).is_file():
            return {'ok': False, 'error': 'script_missing', 'message': script}
        cmd = [_sys.executable, '-u', script]
        if no_l3:
            cmd.append('--no-l3')
        t0 = _time.time()
        result = subprocess.run(
            cmd,
            cwd=_HOME_DIR,
            capture_output=True,
            text=True,
            timeout=180,
            encoding='utf-8',
            errors='replace',
        )
        if result.returncode == 0 and _CACHE is not None:
            with contextlib.suppress(Exception):
                _CACHE.clear()
        ind_date, ind_items = _latest_snapshot('industry')
        con_date, con_items = _latest_snapshot('concept')
        trade_date = ind_date or con_date or ''
        ok = result.returncode == 0 and (
            len(ind_items or []) + len(con_items or [])
        ) > 0
        return {
            'ok': ok,
            'force': bool(force),
            'trade_date': trade_date,
            'industry_n': len(ind_items or []),
            'concept_n': len(con_items or []),
            'sectors_dir': SECTORS_DIR,
            'elapsed_ms': int((_time.time() - t0) * 1000),
            'returncode': result.returncode,
            'stdout': (result.stdout or '')[-500:],
            'stderr': (result.stderr or '')[-500:],
            'message': (
                f"板块资金已更新 · {trade_date or '—'}"
                f" · 行业 {len(ind_items or [])} / 概念 {len(con_items or [])}"
                if ok
                else '板块资金更新失败或快照仍空'
            ),
        }
    except Exception as e:
        return {'ok': False, 'error': str(e)}
    finally:
        _REFRESH_LOCK.release()
