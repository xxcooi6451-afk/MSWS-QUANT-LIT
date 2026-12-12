"""板块 N 形突破分析 + 行业排名 + 领头羊识别。

N 形定义（两足）：低→高（第一足高点）→回撤→再突破更高

v1.1 安全/性能/完整性修复（2026-09-20）:
  - P0 性能: numpy 向量化窗口计算、修复 f1 逻辑、原地修改 bars 副作用
  - P0 安全: 输入长度上限、NaN/Inf 清洗、HTML 编码、路径保护
  - P0 完整性: 容错加载行业数据（最新日期）、deal_with 异常输入
"""
from __future__ import annotations

import datetime
import json
import logging
import math
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

from .hotspot_html import render_hotspot_html as _render_hotspot_html

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# 路径常量（统一管理）
# ──────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SECTORS_DIR = _PROJECT_ROOT / 'home' / 'data' / 'sectors'
DEFAULT_CACHE_DIR = SECTORS_DIR / 'history' / '_cache_kline'
DEFAULT_REPAIR_KLINES = SECTORS_DIR / 'history' / '_repair_klines.json'


def _latest_sector_file(prefix: str) -> Path | None:
    """按文件名日期取最新快照；找不到返回 None。

    不再回退到硬编码日期：读不到当日/最新数据时必须显式暴露（日志告警 +
    空返回），而不是静默拿一份几个月前的旧快照冒充当前状态。
    """
    candidates = sorted(SECTORS_DIR.glob(f'{prefix}_*.json'), reverse=True)
    return candidates[0] if candidates else None


DEFAULT_INDUSTRY_FILE = _latest_sector_file('industry')
DEFAULT_CONCEPT_FILE = _latest_sector_file('concept_top')

# ──────────────────────────────────────────────
# 安全常量
# ──────────────────────────────────────────────

MAX_INPUT_LENGTH = 1024       # 单字符串字段最大长度（防止 XSS/DoS）
MAX_BARS_PER_SECTOR = 20000   # 单板块最多 bar 数（防止异常文件 OOM）
MAX_TOP_N = 200               # API 最多返回 top_n（防 DoS）
MAX_HOTSPOT_BREAKOUTS = 50000 # 单次分析最大信号数（防 OOM）

# ──────────────────────────────────────────────
# 安全工具函数
# ──────────────────────────────────────────────

def _safe_float(v: Any, default: float = 0.0) -> float:
    """安全 float 转换：NaN/Inf 替换为 default。"""
    try:
        f = float(v)
        if not math.isfinite(f):  # NaN/Inf/-Inf
            return default
    except (TypeError, ValueError):
        return default
    else:
        return f


def _safe_str(v: Any, default: str = '', max_len: int = MAX_INPUT_LENGTH) -> str:
    """安全字符串转换：截断 + 非字符串转字符串。"""
    if v is None:
        return default
    s = str(v)
    if len(s) > max_len:
        s = s[:max_len] + '...'
    return s


def _sanitize_filename(s: str) -> str:
    """清洗文件名：只允许字母数字、点、下划线、连字符。"""
    if not s:
        return ''
    # 移除路径分隔符和特殊字符
    safe = ''.join(c if c.isalnum() or c in '._-' else '_' for c in s)
    return safe[:64]


def _to_json_safe(obj: Any) -> Any:
    """将 dataclass / list / dict 递归转换为 JSON 安全的 Python 对象。"""
    if is_dataclass(obj):
        return {k: _to_json_safe(v) for k, v in asdict(obj).items()}
    if isinstance(obj, list):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0  # NaN/Inf → 0
    return obj


# ──────────────────────────────────────────────
# 1. 板块 K 线加载器
# ──────────────────────────────────────────────

def load_sector_bars(bk_code: str, cache_dir: Path | str) -> list[dict]:
    """加载单个板块的日 K 线（按日期升序）。

    返回: [{date, pct_change, volume, turnover}]

    安全：损坏 JSON/空文件 → []（不抛异常）
    限制：单板块最多 MAX_BARS_PER_SECTOR 条
    """
    path = Path(cache_dir) / f"{_sanitize_filename(bk_code)}.json"
    if not path.exists():
        return []

    try:
        raw_str = path.read_text(encoding='utf-8').strip()
    except Exception as e:
        logger.warning('load_sector_bars read fail %s: %s', bk_code, e)
        return []

    if not raw_str:
        return []

    try:
        raw = json.loads(raw_str)
    except json.JSONDecodeError as e:
        logger.warning('load_sector_bars JSON decode fail %s: %s', bk_code, e)
        return []
    except Exception as e:
        logger.warning('load_sector_bars parse fail %s: %s', bk_code, e)
        return []

    if not isinstance(raw, dict):
        return []

    bars = []
    for date, vals in raw.items():
        if not isinstance(vals, list) or len(vals) < 3:
            continue
        try:
            bars.append({
                'date': _safe_str(date, max_len=16),
                'pct_change': _safe_float(vals[0]),
                'volume': max(0.0, _safe_float(vals[1])),  # 成交量非负
                'turnover': max(0.0, _safe_float(vals[2])),  # 换手率非负
            })
        except Exception:
            continue
        if len(bars) >= MAX_BARS_PER_SECTOR:
            logger.warning('load_sector_bars %s truncated at %d bars', bk_code, MAX_BARS_PER_SECTOR)
            break

    bars.sort(key=lambda x: x['date'])
    return bars


def load_all_sector_bars(cache_dir: Path | str) -> dict[str, list[dict]]:
    """加载所有板块 K 线（容错：单文件失败不影响整体）。"""
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        return {}
    result = {}
    for path in cache_dir.glob('*.json'):
        bk = path.stem
        try:
            result[bk] = load_sector_bars(bk, cache_dir)
        except Exception as e:
            logger.warning('load_all_sector_bars skip %s: %s', bk, e)
            continue
    return result


def load_repair_klines() -> dict[str, dict[str, list]]:
    """加载 _repair_klines.json。

    返回: {bk_code: {date: [pct, volume, turnover]}}
    """
    if not DEFAULT_REPAIR_KLINES.exists():
        return {}
    try:
        with DEFAULT_REPAIR_KLINES.open(encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
    except Exception as e:
        logger.warning('load_repair_klines fail: %s', e)
        return {}
    else:
        return data


# ──────────────────────────────────────────────
# 2. N 形突破检测
# ──────────────────────────────────────────────

@dataclass
class NPatternSignal:
    """检测到的两足 N 形突破信号。"""
    bk_code: str = ""
    date: str = ""
    leg1_high_idx: int = 0
    pullback_idx: int = 0
    breakout_idx: int = 0
    leg1_high: float = 0.0
    pullback_low: float = 0.0
    breakout_pct: float = 0.0
    pullback_depth: float = 0.0
    forward_1d: float | None = None
    forward_3d: float | None = None
    forward_5d: float | None = None


class NPatternConfig(TypedDict, total=False):
    lookback: int
    pullback_min: float
    breakout_min: float
    use_volume: bool
    volume_mult: float
    include_forward: bool


DEFAULT_N_CONFIG: NPatternConfig = {
    'lookback': 20,
    'pullback_min': 2.0,
    'breakout_min': 1.0,
    'use_volume': False,
    'volume_mult': 1.5,
    'include_forward': False,
}


def _safe_pct_sequence(bars: list[dict]) -> np.ndarray:
    """将 pct_change 列表转为 numpy 数组，清洗 NaN/Inf。"""
    return np.array(
        [_safe_float(b.get('pct_change', 0.0)) for b in bars],
        dtype=np.float64,
    )


def _cumulative_prices(bars: list[dict]) -> np.ndarray:
    pcts = _safe_pct_sequence(bars)
    prices = np.empty(len(bars) + 1, dtype=np.float64)
    prices[0] = 100.0
    prices[1:] = np.cumprod(1 + pcts / 100) * 100.0
    return prices

def _relative_window(
    cum_prices: np.ndarray, i: int, lookback: int
) -> np.ndarray | None:
    win_base = float(cum_prices[i - lookback])
    if win_base <= 0:
        return None
    win_prices = cum_prices[i - lookback + 1:i + 2]
    return (win_prices / win_base - 1) * 100

def _leg1_from_window(
    rel_cum: np.ndarray, lookback: int
) -> tuple[int, float] | None:
    search_end = max(1, int(lookback * 2 / 3))
    leg1_window = rel_cum[:search_end]
    if leg1_window.size == 0:
        return None
    local_idx = int(np.argmax(leg1_window))
    value = float(leg1_window[local_idx])
    if value <= 0:
        return None
    return local_idx, value

def _pullback_from_window(
    rel_cum: np.ndarray, leg1_local_idx: int, lookback: int
) -> tuple[int, float] | None:
    pullback_window = rel_cum[leg1_local_idx + 1:lookback]
    if pullback_window.size == 0:
        pullback_window = rel_cum[leg1_local_idx + 1:lookback + 1]
        if pullback_window.size == 0:
            return None
    local_idx = int(np.argmin(pullback_window))
    value = float(pullback_window[local_idx])
    return local_idx, value

def _forward_returns(
    bars: list[dict], i: int
) -> tuple[float | None, float | None, float | None]:
    """仅返回完整持有期标签；未成熟窗口不能使用部分区间或零。"""
    def horizon(days: int) -> float | None:
        end = i + days + 1
        if end > len(bars):
            return None
        return sum(
            _safe_float(bars[j]['pct_change'])
            for j in range(i + 1, end)
        )

    return horizon(1), horizon(3), horizon(5)


def detect_two_leg_n_pattern(
    bars: list[dict],
    config: NPatternConfig | None = None,
) -> list[NPatternSignal]:
    """检测两足 N 形突破，算法细节由窗口 helper 承担。"""
    cfg = {**DEFAULT_N_CONFIG, **(config or {})}
    if len(bars) < cfg['lookback'] + 1:
        return []

    n = len(bars)
    cum_prices = _cumulative_prices(bars)

    signals: list[NPatternSignal] = []
    lb = cfg['lookback']

    for i in range(lb, n):
        today_pct = bars[i]['pct_change']

        # 今日需上涨（潜在突破日）
        if not math.isfinite(today_pct) or today_pct <= 0:
            continue

        rel_cum = _relative_window(cum_prices, i, lb)
        if rel_cum is None:
            continue

        leg1 = _leg1_from_window(rel_cum, lb)
        if leg1 is None:
            continue
        leg1_local_idx, leg1_value = leg1
        leg1_bar_idx = (i - lb) + leg1_local_idx

        pullback = _pullback_from_window(rel_cum, leg1_local_idx, lb)
        if pullback is None:
            continue
        pb_local_idx, pullback_value = pullback
        pullback_bar_idx = (i - lb) + leg1_local_idx + 1 + pb_local_idx

        # 验证回撤
        pullback_depth = leg1_value - pullback_value
        if not math.isfinite(pullback_depth) or pullback_depth < cfg['pullback_min']:
            continue

        # 验证突破：今日突破 leg1_high
        today_rel = float(rel_cum[lb])
        breakout_amplitude = today_rel - leg1_value
        if (
            not math.isfinite(breakout_amplitude)
            or breakout_amplitude < cfg['breakout_min']
        ):
            continue

        today_bar = bars[i]
        f1, f3, f5 = (
            _forward_returns(bars, i)
            if cfg.get('include_forward', False)
            else (None, None, None)
        )

        signals.append(NPatternSignal(
            bk_code=today_bar.get('bk_code', ''),
            date=_safe_str(today_bar.get('date', ''), max_len=16),
            leg1_high_idx=leg1_bar_idx,
            pullback_idx=pullback_bar_idx,
            breakout_idx=i,
            leg1_high=leg1_value,
            pullback_low=pullback_value,
            breakout_pct=breakout_amplitude,
            pullback_depth=pullback_depth,
            forward_1d=f1,
            forward_3d=f3,
            forward_5d=f5,
        ))

        # 防止单板块信号爆炸
        if len(signals) >= 1000:
            break

    return signals


# ──────────────────────────────────────────────
# 3. 行业排名分析
# ──────────────────────────────────────────────

@dataclass
class SectorBreakout:
    """板块 N 形突破记录。"""
    bk_code: str
    name: str
    date: str
    breakout_pct: float
    pullback_depth: float
    forward_1d: float | None
    forward_3d: float | None
    forward_5d: float | None
    net_inflow: float = 0.0
    inflow_ratio: float = 0.0
    lead_stock: str = ""
    lead_pct: float = 0.0


@dataclass
class HotspotSector:
    """热点行业排名条目。"""
    rank: int = 0
    bk_code: str = ""
    name: str = ""
    breakout_count: int = 0
    avg_breakout_pct: float = 0.0
    avg_forward_3d: float | None = None
    net_inflow: float = 0.0
    inflow_ratio: float = 0.0
    lead_stock: str = ""
    lead_pct: float = 0.0
    hit_rate: float | None = None
    forward_3d_sample_count: int = 0


def _load_industry_map(
    cache_dir: Path, as_of_date: str | None = None
) -> dict[str, dict]:
    """加载行业数据用于名称和资金映射（容错 + 找不到时自动扫描最新文件）。

    修复 P0：原代码硬编码 industry_20260916.json，找不到时静默返回空 → hotspots 全无 lead_stock。
    """
    sectors_dir = cache_dir.parent.parent
    # 修复 P0：优先级 sectors_dir 最新文件（按文件名日期倒序）→ DEFAULT 兜底
    candidates = []
    as_of_key = str(as_of_date or '').replace('-', '')[:8]
    found = []
    for path in sorted(sectors_dir.glob('industry_*.json'), reverse=True):
        file_day = path.stem.removeprefix('industry_')[:8]
        if as_of_key and (not file_day.isdigit() or file_day > as_of_key):
            continue
        found.append(path)
    candidates = found.copy()
    default_day = (
        DEFAULT_INDUSTRY_FILE.stem.removeprefix('industry_')[:8]
        if DEFAULT_INDUSTRY_FILE is not None else ''
    )
    if (DEFAULT_INDUSTRY_FILE is not None
            and DEFAULT_INDUSTRY_FILE.exists()
            and DEFAULT_INDUSTRY_FILE not in candidates
            and (not as_of_key or default_day <= as_of_key)):
        candidates.append(DEFAULT_INDUSTRY_FILE)

    if not candidates:
        logger.warning('_load_industry_map 未找到 industry_*.json（%s），行业映射为空',
                       sectors_dir)
        return {}

    for path in candidates:
        try:
            with path.open(encoding='utf-8') as f:
                data = json.load(f)
            items = data.get('items', []) if isinstance(data, dict) else []
            mapping = {}
            for item in items:
                if isinstance(item, dict) and 'code' in item:
                    # 字段清洗
                    mapping[item['code']] = {
                        'name': _safe_str(item.get('name', '')),
                        'net_inflow': _safe_float(item.get('net_inflow', 0)),
                        'inflow_ratio': _safe_float(item.get('inflow_ratio', 0)),
                        'lead_stock': _safe_str(item.get('lead_stock', '')),
                        'lead_pct': _safe_float(item.get('lead_pct', 0)),
                    }
            if mapping:
                logger.debug('_load_industry_map used %s (%d items)', path, len(mapping))
                return mapping
        except Exception as e:
            logger.warning('_load_industry_map skip %s: %s', path, e)
            continue
    return {}


class SectorAggregation(TypedDict):
    name: str
    breakout_count: int
    breakout_pcts: list[float]
    forward_3ds: list[float]
    net_inflow: float
    inflow_ratio: float
    lead_stock: str
    lead_pct: float

IndustryMap = dict[str, dict[str, Any]]

def _prepare_sector_bars(
    bars: list[dict], bk_code: str, _date_range: tuple[str, str] | None
) -> list[dict]:
    # 必须先保留完整历史供 lookback 和未来标签使用，再按信号日过滤。
    return [{**bar, 'bk_code': bk_code} for bar in bars]


def _optional_safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None

def _breakout_from_signal(
    signal: NPatternSignal, industry_map: IndustryMap
) -> SectorBreakout:
    info = industry_map.get(signal.bk_code, {})
    return SectorBreakout(
        bk_code=signal.bk_code,
        name=info.get('name', signal.bk_code),
        date=signal.date,
        breakout_pct=_safe_float(signal.breakout_pct),
        pullback_depth=_safe_float(signal.pullback_depth),
        forward_1d=_optional_safe_float(signal.forward_1d),
        forward_3d=_optional_safe_float(signal.forward_3d),
        forward_5d=_optional_safe_float(signal.forward_5d),
        net_inflow=_safe_float(info.get('net_inflow', 0.0)),
        inflow_ratio=_safe_float(info.get('inflow_ratio', 0.0)),
        lead_stock=_safe_str(info.get('lead_stock', '')),
        lead_pct=_safe_float(info.get('lead_pct', 0.0)),
    )

def _collect_sector_breakouts(
    all_bars: dict[str, list[dict]],
    cfg: NPatternConfig,
    industry_map: IndustryMap | None,
    date_range: tuple[str, str] | None,
    cache_dir: Path,
) -> list[SectorBreakout]:
    breakouts: list[SectorBreakout] = []
    dated_industry_maps: dict[str, IndustryMap] = {}

    for bk_code, bars in all_bars.items():
        if not bars:
            continue

        work_bars = _prepare_sector_bars(bars, bk_code, date_range)
        if len(work_bars) < cfg['lookback'] + 5:
            continue

        signals = detect_two_leg_n_pattern(work_bars, cfg)
        if date_range is not None:
            start_date, end_date = date_range
            signals = [
                signal for signal in signals
                if start_date <= signal.date <= end_date
            ]
        for signal in signals:
            signal_industry_map = industry_map
            if date_range is not None:
                if signal.date not in dated_industry_maps:
                    dated_industry_maps[signal.date] = _load_industry_map(
                        cache_dir, as_of_date=signal.date
                    )
                signal_industry_map = dated_industry_maps[signal.date]
            breakouts.append(
                _breakout_from_signal(signal, signal_industry_map or {})
            )

        if len(breakouts) >= MAX_HOTSPOT_BREAKOUTS:
            logger.warning(
                'analyze_sector_rankings truncated at %d breakouts',
                MAX_HOTSPOT_BREAKOUTS,
            )
            break

    return breakouts

def _aggregate_breakouts(
    breakouts: list[SectorBreakout],
) -> dict[str, SectorAggregation]:
    aggregations: dict[str, SectorAggregation] = {}
    for breakout in breakouts:
        if breakout.bk_code not in aggregations:
            aggregations[breakout.bk_code] = {
                'name': breakout.name,
                'breakout_count': 0,
                'breakout_pcts': [],
                'forward_3ds': [],
                'net_inflow': breakout.net_inflow,
                'inflow_ratio': breakout.inflow_ratio,
                'lead_stock': breakout.lead_stock,
                'lead_pct': breakout.lead_pct,
            }

        aggregation = aggregations[breakout.bk_code]
        aggregation['breakout_count'] += 1
        aggregation['breakout_pcts'].append(breakout.breakout_pct)
        if breakout.forward_3d is not None:
            aggregation['forward_3ds'].append(breakout.forward_3d)

    return aggregations

def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _mean_or_none(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _positive_rate(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(1 for value in values if value > 0) / len(values)

def _ranking_score(
    item: tuple[str, SectorAggregation],
) -> tuple[int, float, float]:
    aggregation = item[1]
    return (
        aggregation['breakout_count'],
        _mean(aggregation['breakout_pcts']),
        aggregation['net_inflow'],
    )

def _hotspot_from_aggregation(
    rank: int, bk_code: str, aggregation: SectorAggregation
) -> HotspotSector:
    forward_3ds = aggregation['forward_3ds']
    return HotspotSector(
        rank=rank,
        bk_code=bk_code,
        name=aggregation['name'],
        breakout_count=aggregation['breakout_count'],
        avg_breakout_pct=_mean(aggregation['breakout_pcts']),
        avg_forward_3d=_mean_or_none(forward_3ds),
        net_inflow=aggregation['net_inflow'],
        inflow_ratio=aggregation['inflow_ratio'],
        lead_stock=aggregation['lead_stock'],
        lead_pct=aggregation['lead_pct'],
        hit_rate=_positive_rate(forward_3ds),
        forward_3d_sample_count=len(forward_3ds),
    )

def _hotspots_from_aggregates(
    aggregations: dict[str, SectorAggregation], top_n: int
) -> list[HotspotSector]:
    ranked = sorted(
        aggregations.items(), key=_ranking_score, reverse=True
    )[:top_n]
    return [
        _hotspot_from_aggregation(rank, bk_code, aggregation)
        for rank, (bk_code, aggregation) in enumerate(ranked, 1)
    ]

def analyze_sector_rankings(
    cache_dir: Path | str,
    n_config: NPatternConfig | None = None,
    top_n: int = 20,
    date_range: tuple[str, str] | None = None,
) -> tuple[list[SectorBreakout], list[HotspotSector]]:
    """分析板块 N 形突破并返回明细与热点排名。"""
    cache_path = Path(cache_dir)
    cfg = {**DEFAULT_N_CONFIG, **(n_config or {})}

    all_bars = load_all_sector_bars(cache_path)
    industry_map = None if date_range is not None else _load_industry_map(cache_path)
    breakouts = _collect_sector_breakouts(
        all_bars, cfg, industry_map, date_range, cache_path
    )
    aggregations = _aggregate_breakouts(breakouts)
    hotspots = _hotspots_from_aggregates(aggregations, top_n)

    return breakouts, hotspots


# ──────────────────────────────────────────────
# 4. 领头羊识别（概念 × 资金）
# ──────────────────────────────────────────────

@dataclass
class ConceptLeader:
    """概念领头羊。"""
    concept_code: str = ""
    concept_name: str = ""
    rank_by_inflow: int = 0
    net_inflow: float = 0.0
    inflow_ratio: float = 0.0
    top_stocks: list[dict] = field(default_factory=list)


def identify_concept_leaders(
    concept_file: Path | str | None = None,
    top_k: int = 10,
) -> list[ConceptLeader]:
    """从 concept_top 文件识别资金净流入领头羊。

    每个概念按 net_inflow 排序个股，取 top_k 作为概念内领头羊。
    全球按 net_inflow 排序概念。
    """
    if concept_file is None:
        concept_file = DEFAULT_CONCEPT_FILE

    if concept_file is None:
        logger.warning(
            'identify_concept_leaders：%s 下没有 concept_top_*.json，'
            '无法识别概念领头羊（请先运行 home/update_sectors.py）', SECTORS_DIR)
        return []

    path = Path(concept_file)
    if not path.exists():
        # 尝试在默认目录找最新 concept_top
        candidates = sorted(path.parent.glob('concept_top_*.json'), reverse=True)
        if candidates:
            path = candidates[0]
        else:
            logger.warning('identify_concept_leaders：%s 不存在，且目录内无快照', path)
            return []

    try:
        with path.open(encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        logger.warning('identify_concept_leaders read fail %s: %s', path, e)
        return []

    if not isinstance(data, dict):
        return []

    leaders: list[ConceptLeader] = []
    items = data.get('items', [])
    if not isinstance(items, list):
        return []
    if not items:
        logger.warning(
            'identify_concept_leaders：%s 内容为空（items=[]），'
            '可能是 L3 抓取降级留下的空壳文件', path)
        return []

    for item in items:
        if not isinstance(item, dict):
            continue
        stocks = item.get('stocks', [])
        if not isinstance(stocks, list):
            stocks = []
        sorted_stocks = sorted(
            stocks,
            key=lambda s: _safe_float(s.get('net_inflow', 0)) if isinstance(s, dict) else 0,
            reverse=True,
        )[:max(0, int(top_k))]

        leaders.append(ConceptLeader(
            concept_code=_safe_str(item.get('code', '')),
            concept_name=_safe_str(item.get('name', '')),
            rank_by_inflow=0,
            net_inflow=_safe_float(item.get('net_inflow', 0)),
            inflow_ratio=_safe_float(item.get('inflow_ratio', 0)),
            top_stocks=sorted_stocks,
        ))

    # 全局按 net_inflow 排序
    leaders.sort(key=lambda x: x.net_inflow, reverse=True)
    for i, leader in enumerate(leaders, 1):
        leader.rank_by_inflow = i

    return leaders


# ──────────────────────────────────────────────
# 5. 稀缺领头羊识别
# ──────────────────────────────────────────────

@dataclass
class RareLeader:
    """稀缺领头羊：热点板块 + 高资金流入 + N 形突破 + 非同质化。"""
    bk_code: str = ""
    name: str = ""
    concept: str = ""
    net_inflow: float = 0.0
    inflow_ratio: float = 0.0
    breakout_score: float = 0.0
    lead_stock: str = ""
    lead_pct: float = 0.0
    uniqueness_score: float = 0.0


def _normalize_stock(s: str) -> str:
    """标准化股票名用于匹配。"""
    if not s:
        return ''
    # 转小写、去空格去标点
    import re as _re
    return _re.sub(r'[\s\W_]+', '', str(s)).lower()


def _stock_overlap(stock1: str, stock2_name: str, stock2_code: str) -> bool:
    """判断两只股票是否可能是同一只。

    修复 P0：原代码用 `in` 子串匹配会产生误判（如 "A" ∈ "BAA"）。
    新增：要求至少 2 字匹配，或代码完全相等。
    """
    if not stock1 or not stock2_name:
        return False
    # 代码完全匹配（最高优先级）
    if stock2_code and stock1 == stock2_code:
        return True
    # 标准化后完全匹配
    n1 = _normalize_stock(stock1)
    n2 = _normalize_stock(stock2_name)
    if not n1 or not n2:
        return False
    if n1 == n2:
        return True
    # 互为子串且长度 ≥ 2（避免单字符误判）
    return bool(len(n1) >= 2 and len(n2) >= 2 and (n1 in n2 or n2 in n1))


def find_rare_leaders(
    hotspots: list[HotspotSector],
    concept_leaders: list[ConceptLeader],
    breakout_signals: list[SectorBreakout],
    top_k: int = 10,
) -> list[RareLeader]:
    """在热点板块中找到真正的稀缺领头羊。

    修复 P0：
      - 双重循环中提前 break 的逻辑错误
      - 改为收集所有匹配概念，按 net_inflow 选最大
    """
    del breakout_signals  # 当前评分使用 hotspots 与 concept_leaders，保留旧签名。
    rare: list[RareLeader] = []
    candidate_pool = hotspots[: max(0, int(top_k)) * 2]

    # 预计算：所有概念的 top_stocks 列表（展平）
    all_concept_stocks = []  # [(concept, stock_dict)]
    all_concept_stocks.extend(
        (cl, stock)
        for cl in concept_leaders
        for stock in cl.top_stocks
        if isinstance(stock, dict)
    )

    for hs in candidate_pool:
        if not hs.lead_stock:
            continue

        # 计算突破得分（NaN/Inf 安全）
        avg_pct = hs.avg_breakout_pct if math.isfinite(hs.avg_breakout_pct) else 0.0
        breakout_score = hs.breakout_count * avg_pct

        # 计算独特性 + 找所属概念
        overlap_count = 0
        matched_concepts = []  # [(concept_name, concept_inflow), ...]
        seen_concept_codes = set()

        for cl, s in all_concept_stocks:
            if (
                _stock_overlap(hs.lead_stock, s.get('name', ''), s.get('code', ''))
                and cl.concept_code not in seen_concept_codes
            ):
                seen_concept_codes.add(cl.concept_code)
                overlap_count += 1
                matched_concepts.append((cl.concept_name, cl.net_inflow))

        uniqueness_score = 1.0 / (overlap_count + 1)

        # 选 net_inflow 最大的匹配概念（修复 P0 顺序 bug）
        if matched_concepts:
            matched_concepts.sort(key=lambda x: x[1], reverse=True)
            concept_name = matched_concepts[0][0]
        else:
            concept_name = hs.name

        rare.append(RareLeader(
            bk_code=hs.bk_code,
            name=hs.name,
            concept=concept_name,
            net_inflow=hs.net_inflow,
            inflow_ratio=hs.inflow_ratio,
            breakout_score=breakout_score,
            lead_stock=hs.lead_stock,
            lead_pct=hs.lead_pct,
            uniqueness_score=uniqueness_score,
        ))

    # 综合排名
    def _rare_score(x: RareLeader) -> float:
        ir = abs(x.inflow_ratio) if math.isfinite(x.inflow_ratio) else 0.0
        return x.breakout_score * x.uniqueness_score * (1 + ir / 100)

    rare.sort(key=_rare_score, reverse=True)
    return rare[: max(0, int(top_k))]


# ──────────────────────────────────────────────
# 6. 完整分析流程
# ──────────────────────────────────────────────

@dataclass
class HotspotAnalysisResult:
    """完整热点分析结果。"""
    analysis_date: str = ""
    hotspots: list[HotspotSector] = field(default_factory=list)
    concept_leaders: list[ConceptLeader] = field(default_factory=list)
    rare_leaders: list[RareLeader] = field(default_factory=list)
    all_breakouts: list[SectorBreakout] = field(default_factory=list)
    config: dict = field(default_factory=dict)


def run_hotspot_analysis(
    cache_dir: Path | str | None = None,
    n_config: dict | None = None,
    top_n: int = 20,
    date_range: tuple[str, str] | None = None,
) -> HotspotAnalysisResult:
    """运行完整热点分析流水线。"""
    if cache_dir is None:
        cache_dir = DEFAULT_CACHE_DIR

    today = datetime.date.today().isoformat()
    cfg = {**DEFAULT_N_CONFIG, **(n_config or {})}

    # Step 1: 板块 N 形突破检测
    try:
        all_breakouts, hotspots = analyze_sector_rankings(
            cache_dir=cache_dir,
            n_config=cfg,
            top_n=top_n,
            date_range=date_range,
        )
    except Exception:
        logger.exception('run_hotspot_analysis step 1 failed')
        all_breakouts, hotspots = [], []

    # Step 2: 概念领头羊
    try:
        concept_leaders = identify_concept_leaders()
    except Exception:
        logger.exception('run_hotspot_analysis step 2 failed')
        concept_leaders = []

    # Step 3: 稀缺领头羊
    try:
        rare_leaders = find_rare_leaders(
            hotspots, concept_leaders, all_breakouts
        )
    except Exception:
        logger.exception('run_hotspot_analysis step 3 failed')
        rare_leaders = []

    return HotspotAnalysisResult(
        analysis_date=today,
        hotspots=hotspots,
        concept_leaders=concept_leaders,
        rare_leaders=rare_leaders,
        all_breakouts=all_breakouts,
        config=cfg,
    )


# ──────────────────────────────────────────────
# 7. 可视化
# ──────────────────────────────────────────────

def _fmt_inflow(v: float) -> str:
    """资金格式化（NaN/Inf 安全）。"""
    if not math.isfinite(v):
        return '-'
    if abs(v) >= 1e8:
        return f"{v / 1e8:.2f}亿"
    if abs(v) >= 1e4:
        return f"{v / 1e4:.0f}万"
    return f"{v:.0f}"


def _fmt_pct(v: float, default: str = '0.00') -> str:
    """百分比格式化（NaN/Inf 安全）。"""
    if not isinstance(v, (int, float)) or not math.isfinite(v):
        return default
    return f"{v:.2f}"


def _html_attr_safe(s: str) -> str:
    """HTML 属性值清洗（双重保险）。"""
    if s is None:
        return ''
    text = str(s)
    # 移除危险字符
    return text.replace('"', '&quot;').replace("'", '&#39;').replace('<', '&lt;').replace('>', '&gt;')


def render_hotspot_html(
    result: HotspotAnalysisResult,
    output_path: Path | str,
) -> Path:
    """生成热点分析 HTML 报告，具体渲染由 hotspot_html 模块负责。"""
    try:
        path = _render_hotspot_html(result, output_path)
    except Exception:
        logger.exception('render_hotspot_html write fail')
        raise
    logger.info(f"热点分析报告已生成: {path}")
    return path

# ──────────────────────────────────────────────
# 8. API 入口
# ──────────────────────────────────────────────

def analyze_hotspots(
    cache_dir: Path | str | None = None,
    n_config: dict | None = None,
    top_n: int = 20,
    date_range: tuple[str, str] | None = None,
    output_html: Path | str | None = None,
) -> HotspotAnalysisResult:
    """主入口：运行热点分析 + 可选输出 HTML 报告。"""
    result = run_hotspot_analysis(
        cache_dir=cache_dir,
        n_config=n_config,
        top_n=top_n,
        date_range=date_range,
    )

    if output_html:
        render_hotspot_html(result, output_html)

    return result


__all__ = [
    'load_sector_bars',
    'load_all_sector_bars',
    'load_repair_klines',
    'detect_two_leg_n_pattern',
    'NPatternSignal',
    'NPatternConfig',
    'DEFAULT_N_CONFIG',
    'analyze_sector_rankings',
    'SectorBreakout',
    'HotspotSector',
    'identify_concept_leaders',
    'ConceptLeader',
    'find_rare_leaders',
    'RareLeader',
    'run_hotspot_analysis',
    'analyze_hotspots',
    'HotspotAnalysisResult',
    'render_hotspot_html',
    'DEFAULT_CACHE_DIR',
    'DEFAULT_INDUSTRY_FILE',
    'DEFAULT_CONCEPT_FILE',
    'MAX_TOP_N',
    '_to_json_safe',
]
