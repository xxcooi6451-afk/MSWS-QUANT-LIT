"""K 线相似性查找模块。

提供纯函数、零网络的 K 线形态相似性查找能力：
- 从 OHLCV 历史序列提取标准化特征
- 用 DTW / 余弦 / 欧氏 在历史库中找最相似片段
- 返回 Top-K 结果 + 未来收益分布（用于策略研究）

输入契约：
  - bars: list[dict]  每项 {"date": str, "open": float, "close": float,
            "high": float, "low": float, "volume": float}
  - 或 pd.DataFrame (index=date, columns=[open/close/high/low/volume])，单标的
  - 缺失列抛 ConfigurationError，不静默填充
"""
from __future__ import annotations

__all__ = [
    "normalize_window",
    "dtw_distance",
    "cosine_distance",
    "euclidean_distance",
    "DISTANCE_METRICS",
    "MatchResult",
    "find_similar",
    "ForwardReturnStats",
    "forward_return_stats",
    # 新增
    "SimilarityResult",
    "KLineSimilarityAnalysis",
    "analyze_wf_similarity",
    "render_similarity_dashboard",
]

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from quant.exceptions import ConfigurationError

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MatchResult:
    """单次相似匹配结果。"""
    index: int                       # 候选片段起点索引
    start_date: str                  # 候选窗口起点
    end_date: str                    # 候选窗口终点
    distance: float                  # 距离（越大越不相似）
    similarity: float                # 1/(1+distance) ∈ (0,1]
    forward_returns: list[float]     # 候选窗口之后 N 日的日收益
    forward_cumulative: float       # 累计收益


@dataclass
class ForwardReturnStats:
    """未来收益分布统计。"""
    n_samples: int
    mean: float
    std: float
    median: float
    min: float
    max: float
    prob_positive: float         # 收益 > 0 的概率
    q25: float
    q75: float


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def _bars_to_df(bars: list[dict[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    """统一转 DataFrame（index=date, columns=[open/close/high/low/volume]）。"""
    if isinstance(bars, list):
        if not bars:
            raise ConfigurationError("bars list is empty")
        required = {"date", "open", "close", "high", "low", "volume"}
        present = set(bars[0].keys()) if bars else set()
        missing = required - present
        if missing:
            raise ConfigurationError(
                f"bars missing required columns: {sorted(missing)}"
            )
        df = pd.DataFrame(bars).set_index("date")
    elif isinstance(bars, pd.DataFrame):
        required_cols = {"open", "close", "high", "low", "volume"}
        present = set(bars.columns)
        missing = required_cols - present
        if missing:
            raise ConfigurationError(
                f"DataFrame missing required columns: {sorted(missing)}"
            )
        df = bars.copy()
    else:
        raise ConfigurationError(
            "bars must be list[dict] or pd.DataFrame"
        )
    return df


def _extract_features(df: pd.DataFrame) -> NDArray[np.float64]:
    """从 DataFrame 提取 (T, 4) 特征列=[ret, body, range, shadow]。"""
    open_ = df["open"].values.astype(np.float64)
    close = df["close"].values.astype(np.float64)
    high = df["high"].values.astype(np.float64)
    low = df["low"].values.astype(np.float64)

    # ret = close.pct_change()，首格填 0
    ret = np.empty_like(close)
    ret[0] = 0.0
    ret[1:] = (close[1:] - close[:-1]) / close[:-1]

    body = (close - open_) / open_

    range_ = (high - low) / close

    # shadow: 上影线 / 下影线 比例
    # max(open, close) = 上影线起点；min(open, close) = 下影线起点
    max_oc = np.maximum(open_, close)
    min_oc = np.minimum(open_, close)
    shadow = (high - max_oc) / close   # 上影线比例
    (min_oc - low) / close  # 下影线比例（可选）

    return np.column_stack([ret, body, range_, shadow])


def _normalize_by_zscore(feats: NDArray[np.float64]) -> NDArray[np.float64]:
    """Z-score 标准化（按列）。"""
    mean = np.mean(feats, axis=0, keepdims=True)
    std = np.std(feats, axis=0, keepdims=True)
    # std==0 → 该列全相同，返回全 0
    std = np.where(std == 0, 1.0, std)
    return (feats - mean) / std


def _normalize_by_returns(feats: NDArray[np.float64]) -> NDArray[np.float64]:
    """累积对数收益 + 振幅归一。

    将每列转为累积对数收益，再 z-score 标准化（整体幅度归一）。
    等价于：将每列视为价格序列做归一化。
    """
    # 累积 log return
    ret_col = feats[:, 0]
    log_cum = np.zeros_like(ret_col)
    log_cum[1:] = np.log1p(ret_col[1:])
    cumsum: NDArray[np.float64] = np.cumsum(log_cum)

    # 其他列直接 cumsum 再归一
    other = np.cumsum(feats[:, 1:], axis=0)
    combined = np.column_stack([cumsum, other])

    # z-score
    return _normalize_by_zscore(combined)


def _normalize_by_minmax(feats: NDArray[np.float64]) -> NDArray[np.float64]:
    """Min-max 归一化到 [0, 1]。"""
    mn = np.min(feats, axis=0, keepdims=True)
    mx = np.max(feats, axis=0, keepdims=True)
    span = mx - mn
    span = np.where(span == 0, 1.0, span)
    return (feats - mn) / span


def normalize_window(
    bars: list[dict[str, Any]] | pd.DataFrame,
    *,
    window: int = 20,
    method: str = "zscore",
) -> NDArray[np.float64]:
    """从 bars 末尾取 window 长度，按 method 标准化。

    输出: np.ndarray shape=(window, 4) 列=[ret, body, range, shadow]
      ret = close.pct_change()（首格填 0）
      body = (close-open)/open
      range = (high-low)/close
      shadow = (high - max(open,close)) / close  # 上影线比例
    缺值：bars 不足 window → raise ConfigurationError
    """
    df = _bars_to_df(bars)
    if len(df) < window:
        raise ConfigurationError(
            f"bars length {len(df)} < window {window}"
        )

    feats = _extract_features(df)
    tail = feats[-window:]

    if method == "zscore":
        return _normalize_by_zscore(tail)
    if method == "returns":
        return _normalize_by_returns(tail)
    if method == "minmax":
        return _normalize_by_minmax(tail)
    raise ConfigurationError(
        f"normalize method must be 'zscore'|'returns'|'minmax', got '{method}'"
    )


# ---------------------------------------------------------------------------
# Distance metrics
# ---------------------------------------------------------------------------


def dtw_distance(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    *,
    window: int | None = None,
) -> float:
    """动态时间规整距离（DTW）。

    - a/b: shape=(T, D) 或 (T,)
    - window: Sakoe-Chiba 带宽（None=无约束）
    - 返回标量距离（越大越不相似）
    - 迭代式 O(T²) DP（无递归栈溢出风险），T≤200 时 <50ms
    """
    import math

    # flatten to 2-D
    a = np.atleast_2d(a)
    b = np.atleast_2d(b)
    T, D = a.shape
    _T, _D = b.shape
    if D != _D:
        raise ConfigurationError(
            f"DTW dimension mismatch: a dim={D}, b dim={_D}"
        )

    # Guard: prohibit window=None for large sequences to prevent O(T²) blow-up
    max_len = max(T, _T)
    if window is None and max_len > 100:
        raise ConfigurationError(
            f"DTW with window=None and T={max_len} exceeds safe limit (100). "
            f"Set window explicitly (e.g. window=20) to use Sakoe-Chiba constraint."
        )

    # ── Bottom-up iterative DP ────────────────────────────────────────────────
    # dp[i][j] = minimal cost to align a[0..i] with b[0..j]
    # Initialize with inf
    dp = [[math.inf] * _T for _ in range(T)]
    dp[0][0] = float(np.linalg.norm(a[0] - b[0]))

    # First row: only from dp[0][j-1] + cost(0, j)
    for j in range(1, _T):
        if window is not None and j > window:
            break
        cost = float(np.linalg.norm(a[0] - b[j]))
        dp[0][j] = dp[0][j - 1] + cost

    # First column: only from dp[i-1][0] + cost(i, 0)
    for i in range(1, T):
        if window is not None and i > window:
            break
        cost = float(np.linalg.norm(a[i] - b[0]))
        dp[i][0] = dp[i - 1][0] + cost

    # Fill rest of the table
    for i in range(1, T):
        for j in range(1, _T):
            if window is not None and abs(i - j) > window:
                dp[i][j] = math.inf
                continue
            c = float(np.linalg.norm(a[i] - b[j]))
            dp[i][j] = c + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    dist = dp[T - 1][_T - 1]
    return float(dist)


def cosine_distance(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """余弦距离 = 1 - cos_sim。0=同向，1=正交，2=反向。"""
    a = np.asarray(a, dtype=np.float64).flatten()
    b = np.asarray(b, dtype=np.float64).flatten()
    if a.shape != b.shape:
        raise ConfigurationError(
            f"cosine_distance: shape mismatch a={a.shape} b={b.shape}"
        )
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        # 零向量：约定为 1（正交）
        return 1.0
    return float(1.0 - float(np.dot(a, b)) / (norm_a * norm_b))


def euclidean_distance(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """平坦欧氏距离（标准化后等价于 z-score 距离）。"""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ConfigurationError(
            f"euclidean_distance: shape mismatch a={a.shape} b={b.shape}"
        )
    return float(np.linalg.norm(a - b))


DISTANCE_METRICS = {
    "dtw": dtw_distance,
    "cosine": cosine_distance,
    "euclidean": euclidean_distance,
}


# ---------------------------------------------------------------------------
# Top-K search
# ---------------------------------------------------------------------------


def _validate_find_similar_inputs(
    bars: list[dict[str, Any]] | pd.DataFrame,
    *,
    window: int,
    horizon: int,
    metric: str,
) -> tuple[pd.DataFrame, int]:
    """Validate search inputs and return the normalized frame."""
    df = _bars_to_df(bars)
    total = len(df)
    min_required = window + horizon
    if total < min_required:
        raise ConfigurationError(
            f"bars length {total} < window({window}) + horizon({horizon}) = {min_required}"
        )

    if metric not in DISTANCE_METRICS:
        raise ConfigurationError(
            f"metric must be one of {sorted(DISTANCE_METRICS.keys())}, got '{metric}'"
        )
    return df, total


def _score_find_similar_candidates(
    ref_feats: NDArray[np.float64],
    search_feats: NDArray[np.float64],
    *,
    window: int,
    search_end: int,
    metric: str,
    normalize: str,
    dtw_window: int | None,
) -> list[tuple[int, float]]:
    """Score every candidate window without swallowing metric errors."""
    dist_fn = DISTANCE_METRICS[metric]
    candidates: list[tuple[int, float]] = []
    for start in range(search_end - window + 1):
        candidate_feats = _normalize_candidate_features(
            search_feats[start : start + window], normalize
        )
        if metric == "dtw":
            dist = dtw_distance(ref_feats, candidate_feats, window=dtw_window)
        else:
            dist = dist_fn(ref_feats, candidate_feats)
        candidates.append((start, float(dist)))
    return candidates


def find_similar(
    bars: list[dict[str, Any]] | pd.DataFrame,
    *,
    window: int = 20,
    horizon: int = 10,
    metric: str = "dtw",
    top_k: int = 5,
    normalize: str = "zscore",
    dtw_window: int | None = None,
    min_gap: int = 0,
) -> list[MatchResult]:
    """在 bars 末尾取参考窗口，在 bars[0:-horizon] 中滑动查找最相似的 top_k 个窗口。

    Args:
        bars: K 线历史
        window: 查询窗口长度
        horizon: 候选窗口后看未来多少天收益
        metric: 距离度量 'dtw' | 'cosine' | 'euclidean'
        top_k: 返回最相似的 K 个
        normalize: 标准化方法
        dtw_window: Sakoe-Chiba 带宽（仅 dtw 生效）
        min_gap: 候选窗口起点之间最小间隔（去重近似结果）

    Returns:
        按相似度降序的 MatchResult 列表
    """
    df, total = _validate_find_similar_inputs(
        bars, window=window, horizon=horizon, metric=metric
    )

    # 参考窗口（取末尾）
    ref = normalize_window(bars, window=window, method=normalize)

    # 候选窗口：只到 total - horizon（留出 horizon 看未来收益）
    search_end = total - horizon

    # O(n) FIX: extract features ONCE for the entire DataFrame, then slice
    feats_all = _extract_features(df)

    candidates = _score_find_similar_candidates(
        ref, feats_all, window=window, search_end=search_end, metric=metric,
        normalize=normalize, dtw_window=dtw_window,
    )

    selected = _select_window_candidates(
        candidates, top_k=top_k, min_gap=min_gap
    )

    dates = df.index.tolist()
    prices = df["close"].values.astype(np.float64)
    return _build_window_match_results(
        selected, dates, prices, window=window, horizon=horizon, total=total
    )


# ---------------------------------------------------------------------------
# Future return stats
# ---------------------------------------------------------------------------


def forward_return_stats(matches: list[MatchResult]) -> ForwardReturnStats:
    """汇总 matches 列表的 forward_cumulative 分布。"""
    if not matches:
        raise ConfigurationError("forward_return_stats: matches list is empty")

    vals = np.array([m.forward_cumulative for m in matches], dtype=np.float64)
    n = len(vals)

    return ForwardReturnStats(
        n_samples=n,
        mean=float(np.mean(vals)),
        std=float(np.std(vals, ddof=0)),
        median=float(np.median(vals)),
        min=float(np.min(vals)),
        max=float(np.max(vals)),
        prob_positive=float(np.sum(vals > 0) / n),
        q25=float(np.percentile(vals, 25)),
        q75=float(np.percentile(vals, 75)),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 新增：多窗口 K 线相似性分析
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class SimilarityResult:
    """完整相似性分析结果（单个 walk-forward 窗口）。"""
    window_index: int
    window_label: str                    # e.g. "WF#3 IS→OOS"
    top_matches: list[MatchResult]
    stats: ForwardReturnStats
    metric: str                          # 用的距离度量


@dataclass
class KLineSimilarityAnalysis:
    """多窗口 K 线相似性分析。"""
    config: dict[str, Any]                         # 入参 config
    results: list[SimilarityResult]      # 每窗口结果
    aggregate_stats: ForwardReturnStats   # 跨窗口汇总
    most_common_match_dates: list[str]    # 高频出现的历史日期


def analyze_wf_similarity(
    bars: list[dict[str, Any]],
    windows: Sequence[Any],
    *,
    window: int = 20,
    horizon: int = 10,
    metric: str = "dtw",
    top_k: int = 5,
    normalize: str = "zscore",
    dtw_window: int | None = None,
    min_gap: int = 5,
) -> KLineSimilarityAnalysis:
    """在 walk-forward 窗口序列上做 K 线相似性分析。

    每个窗口：
      - 用 IS 期末尾 window 天作为查询
      - 在 IS 期历史中找最相似片段
      - 看该片段之后 horizon 天的收益分布
      - 汇总跨窗口结果
    """
    config = _similarity_analysis_config(
        window, horizon, metric, top_k, normalize, dtw_window, min_gap
    )

    results: list[SimilarityResult] = []
    all_cumulative: list[float] = []
    date_counter: dict[str, int] = {}

    for wf_window in windows:
        result = _analyze_similarity_window(
            bars, wf_window,
            window=window, horizon=horizon, metric=metric,
            top_k=top_k, normalize=normalize, dtw_window=dtw_window,
            min_gap=min_gap, all_cumulative=all_cumulative,
            date_counter=date_counter,
        )
        if result is not None:
            results.append(result)

    if not results:
        return _empty_similarity_analysis(config)

    # 跨窗口聚合
    aggregate_stats = _aggregate_forward_stats(all_cumulative)

    # 高频匹配日期（按出现频次降序）
    most_common = _most_common_match_dates(date_counter)

    return KLineSimilarityAnalysis(
        config=config,
        results=results,
        aggregate_stats=aggregate_stats,
        most_common_match_dates=most_common,
    )


def _extract_is_bars(
    bars: list[dict[str, Any]],
    is_start: Any,
    is_end: Any,
) -> list[dict[str, Any]]:
    """从 bars 中提取 IS 期子集。"""
    start_str = str(is_start)
    end_str = str(is_end)
    result = []
    for b in bars:
        d = str(b.get("date", ""))[:10]
        if d >= start_str and d <= end_str:
            result.append(b)
    return result


def _find_similar_in_window(
    query_bars: list[dict[str, Any]],
    search_bars: list[dict[str, Any]],
    *,
    window: int,
    horizon: int,
    metric: str,
    top_k: int,
    normalize: str,
    dtw_window: int | None,
    min_gap: int,
) -> list[MatchResult]:
    """在 search_bars 中查找与 query_bars 最相似的片段。

    与 find_similar 的区别：query_bars 是显式传入的参考窗口，而非取 bars 末尾。
    """
    if not query_bars or not search_bars:
        return []

    query_feats = normalize_window(
        query_bars, window=len(query_bars), method=normalize
    )
    df = _bars_to_df(search_bars)
    if len(df) < window + horizon:
        return []

    feats_all = _extract_features(df)
    candidates = _collect_window_candidates(
        query_feats,
        feats_all,
        window=window,
        search_end=len(df) - horizon,
        metric=metric,
        normalize=normalize,
        dtw_window=dtw_window,
    )
    if not candidates:
        return []

    selected = _select_window_candidates(
        candidates, top_k=top_k, min_gap=min_gap
    )
    dates = df.index.tolist()
    prices = df["close"].values.astype(np.float64)
    return _build_window_match_results(
        selected, dates, prices, window=window, horizon=horizon, total=len(df)
    )


def _normalize_candidate_features(feats: NDArray[np.float64], method: str) -> NDArray[np.float64]:
    if method == "zscore":
        return _normalize_by_zscore(feats)
    if method == "returns":
        return _normalize_by_returns(feats)
    return _normalize_by_minmax(feats)


def _collect_window_candidates(
    query_feats: NDArray[np.float64],
    search_feats: NDArray[np.float64],
    *,
    window: int,
    search_end: int,
    metric: str,
    normalize: str,
    dtw_window: int | None,
) -> list[tuple[int, float]]:
    dist_fn = DISTANCE_METRICS.get(metric, dtw_distance)
    candidates: list[tuple[int, float]] = []
    for start in range(search_end - window + 1):
        cand_feats = search_feats[start : start + window]
        cand_norm = _normalize_candidate_features(cand_feats, normalize)
        kwargs: dict[str, object] = {}
        if metric == "dtw":
            kwargs["window"] = dtw_window
        try:
            dist = dist_fn(query_feats, cand_norm, **kwargs)
        except Exception:
            continue
        candidates.append((start, float(dist)))
    return candidates


def _select_window_candidates(
    candidates: list[tuple[int, float]], *, top_k: int, min_gap: int
) -> list[tuple[int, float]]:
    ranked = sorted(candidates, key=lambda item: item[1])
    if min_gap <= 0:
        return ranked[:top_k]

    selected: list[tuple[int, float]] = []
    for start, dist in ranked:
        if not selected:
            selected.append((start, dist))
            continue
        if not any(abs(start - chosen) < min_gap for chosen, _ in selected):
            selected.append((start, dist))
        if len(selected) >= top_k:
            break
    return selected


def _build_window_match_results(
    candidates: list[tuple[int, float]],
    dates: list[str],
    prices: NDArray[np.float64],
    *,
    window: int,
    horizon: int,
    total: int,
) -> list[MatchResult]:
    results: list[MatchResult] = []
    for start, dist in candidates:
        end_idx = start + window - 1
        fwd_returns: list[float] = []
        for offset in range(1, horizon + 1):
            idx = end_idx + offset
            if idx < total:
                ret = (prices[idx] - prices[idx - 1]) / prices[idx - 1]
                fwd_returns.append(float(ret))
            else:
                fwd_returns.append(0.0)
        results.append(
            MatchResult(
                index=start,
                start_date=str(dates[start]),
                end_date=str(dates[end_idx]),
                distance=dist,
                similarity=1.0 / (1.0 + dist),
                forward_returns=fwd_returns,
                forward_cumulative=float(sum(fwd_returns)),
            )
        )
    return results


def _similarity_analysis_config(
    window: int, horizon: int, metric: str, top_k: int,
    normalize: str, dtw_window: int | None, min_gap: int,
) -> dict[str, Any]:
    return {
        "window": window,
        "horizon": horizon,
        "metric": metric,
        "top_k": top_k,
        "normalize": normalize,
        "dtw_window": dtw_window,
        "min_gap": min_gap,
    }


def _empty_similarity_analysis(config: dict[str, Any]) -> KLineSimilarityAnalysis:
    empty_stats = ForwardReturnStats(
        n_samples=0, mean=0.0, std=0.0, median=0.0,
        min=0.0, max=0.0, prob_positive=0.0, q25=0.0, q75=0.0,
    )
    return KLineSimilarityAnalysis(
        config=config, results=[], aggregate_stats=empty_stats,
        most_common_match_dates=[],
    )


def _record_similarity_metrics(
    matches: list[MatchResult],
    all_cumulative: list[float],
    date_counter: dict[str, int],
) -> None:
    for match in matches:
        all_cumulative.append(match.forward_cumulative)
        date_counter[match.start_date] = date_counter.get(match.start_date, 0) + 1


def _most_common_match_dates(date_counter: dict[str, int]) -> list[str]:
    ranked = sorted(date_counter.items(), key=lambda item: -item[1])
    return [date for date, _ in ranked[:10]]


def _analyze_similarity_window(
    bars: list[dict[str, Any]],
    wf_window: Any,
    *,
    window: int,
    horizon: int,
    metric: str,
    top_k: int,
    normalize: str,
    dtw_window: int | None,
    min_gap: int,
    all_cumulative: list[float],
    date_counter: dict[str, int],
) -> SimilarityResult | None:
    import logging
    logger = logging.getLogger(__name__)
    try:
        is_bars = _extract_is_bars(bars, wf_window.train_start, wf_window.train_end)
        if len(is_bars) < window + horizon:
            logger.warning(
                "[KLineSim] window %d: IS bars=%d < window+horizon=%d, skipping",
                wf_window.index, len(is_bars), window + horizon,
            )
            return None

        query_bars = is_bars[-window:]
        search_bars = is_bars[: -horizon] if horizon > 0 else is_bars
        if len(search_bars) < window + horizon:
            logger.warning(
                "[KLineSim] window %d: search_bars=%d too short, skipping",
                wf_window.index, len(search_bars),
            )
            return None

        matches = _find_similar_in_window(
            query_bars, search_bars,
            window=window, horizon=horizon,
            metric=metric, top_k=top_k,
            normalize=normalize, dtw_window=dtw_window, min_gap=min_gap,
        )
        if not matches:
            logger.warning("[KLineSim] window %d: no matches found", wf_window.index)
            return None

        stats = forward_return_stats(matches)
        _record_similarity_metrics(matches, all_cumulative, date_counter)
        return SimilarityResult(
            window_index=wf_window.index,
            window_label=f"WF#{wf_window.index} IS→OOS",
            top_matches=matches,
            stats=stats,
            metric=metric,
        )
    except Exception as error:
        logger.warning(
            "[KLineSim] window %d similarity analysis failed: %s",
            wf_window.index, error,
        )
        return None


def _aggregate_forward_stats(cumulative_values: list[float]) -> ForwardReturnStats:
    """从累计收益列表构建 ForwardReturnStats（跨窗口聚合）。"""
    if not cumulative_values:
        return ForwardReturnStats(
            n_samples=0, mean=0.0, std=0.0, median=0.0,
            min=0.0, max=0.0, prob_positive=0.0, q25=0.0, q75=0.0
        )
    vals = np.array(cumulative_values, dtype=np.float64)
    n = len(vals)
    return ForwardReturnStats(
        n_samples=n,
        mean=float(np.mean(vals)),
        std=float(np.std(vals, ddof=0)),
        median=float(np.median(vals)),
        min=float(np.min(vals)),
        max=float(np.max(vals)),
        prob_positive=float(np.sum(vals > 0) / n),
        q25=float(np.percentile(vals, 25)),
        q75=float(np.percentile(vals, 75)),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 新增：可视化
# ─────────────────────────────────────────────────────────────────────────────

def _use_file_matplotlib_backend() -> None:
    """Force the non-interactive backend used for file rendering."""
    import matplotlib
    matplotlib.use("Agg", force=True)




def _safe_similarity_json_value(obj: object) -> object:
    """Convert non-finite floats to null for stable JSON output."""
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _write_similarity_heatmap(
    analysis: KLineSimilarityAnalysis, output_dir: Path
) -> Path | None:
    """Write the heatmap PNG, falling back to SVG when rendering fails."""
    try:
        fig = _render_heatmap_fig(analysis)
        path = output_dir / "similarity_heatmap.png"
        fig.savefig(
            path, dpi=150, bbox_inches="tight", facecolor="white", edgecolor="none"
        )
        import matplotlib.pyplot as plt

        plt.close(fig)
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning(
            "[KLineSim Viz] heatmap failed: %s", exc
        )
    else:
        return path
    try:
        svg = _render_heatmap_svg_fallback(analysis)
        path = output_dir / "similarity_heatmap.svg"
        path.write_bytes(svg.encode("utf-8"))
    except Exception:
        return None
    else:
        return path


def _write_similarity_overlay(
    analysis: KLineSimilarityAnalysis,
    output_dir: Path,
    bars: list[dict[str, Any]] | None,
) -> Path | None:
    """Write the overlay PNG, falling back to SVG when rendering fails."""
    try:
        fig = _render_overlay_fig(analysis, bars)
        path = output_dir / "similarity_overlay.png"
        fig.savefig(
            path, dpi=150, bbox_inches="tight", facecolor="white", edgecolor="none"
        )
        import matplotlib.pyplot as plt

        plt.close(fig)
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning(
            "[KLineSim Viz] overlay failed: %s", exc
        )
    else:
        return path
    try:
        svg = _render_overlay_svg_fallback(analysis)
        path = output_dir / "similarity_overlay.svg"
        path.write_bytes(svg.encode("utf-8"))
    except Exception:
        return None
    else:
        return path


def _write_similarity_selection(
    analysis: KLineSimilarityAnalysis, output_dir: Path
) -> Path | None:
    """Write selection details as stable JSON."""
    try:
        data = _build_similarity_selection(analysis)
        import json

        path = output_dir / "similarity_selection.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump(
                data, handle, ensure_ascii=False, indent=2,
                default=_safe_similarity_json_value,
            )
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning(
            "[KLineSim Viz] JSON failed: %s", exc
        )
        return None
    else:
        return path

def render_similarity_dashboard(
    analysis: KLineSimilarityAnalysis,
    output_dir: Path,
    bars: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """产出相似性可视化 PNG + JSON。

    输出文件：
      - similarity_heatmap.png  — 每窗口 top_k 相似度热力图
      - similarity_overlay.png  — 候选片段叠加图（标准化后折线）
      - similarity_selection.json — 详细数据

    复用 wf_visualizer 的风格（matplotlib PNG 输出）。
    matplotlib 失败时产出同名 .svg fallback。
    """
    output_dir = Path(output_dir)
    _use_file_matplotlib_backend()
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = (
        _write_similarity_heatmap(analysis, output_dir),
        _write_similarity_overlay(analysis, output_dir, bars),
        _write_similarity_selection(analysis, output_dir),
    )

    return {path.name: path for path in artifacts if path is not None}


def _render_heatmap_svg_fallback(analysis: KLineSimilarityAnalysis) -> str:
    """SVG fallback 热力图（无 matplotlib 时）。"""
    results = analysis.results
    if not results:
        return "<svg xmlns='http://www.w3.org/2000/svg' width='400' height='100'><text x='200' y='50' text-anchor='middle'>No Data</text></svg>"

    top_k = max((len(r.top_matches) for r in results), default=0)
    n_windows = len(results)
    w, h = max(400, n_windows * 80), max(100, top_k * 30)
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}'>"
    for col, res in enumerate(results):
        for row, match in enumerate(res.top_matches[:top_k]):
            x, y = col * 80 + 10, row * 30 + 10
            sim = match.similarity
            r = int(217 - sim * (217 - 26))
            g = int(156 - sim * 156)
            b = int(90 + sim * 66)
            color = f"#{r:02x}{g:02x}{b:02x}"
            svg += f"<rect x='{x}' y='{y}' width='70' height='25' fill='{color}'/>"
            svg += f"<text x='{x+35}' y='{y+17}' text-anchor='middle' font-size='10'>{sim:.2f}</text>"
    svg += "</svg>"
    return svg


def _render_overlay_svg_fallback(analysis: KLineSimilarityAnalysis) -> str:
    """SVG fallback 叠加图（无 matplotlib 时）。"""
    results = analysis.results
    if not results:
        return "<svg xmlns='http://www.w3.org/2000/svg' width='400' height='100'><text x='200' y='50' text-anchor='middle'>No Data</text></svg>"
    w, h = 400, 100
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}'>"
    for col, res in enumerate(results):
        y_offset = col * 30 + 10
        svg += f"<text x='10' y='{y_offset}' font-size='10'>WF#{res.window_index}</text>"
        for rank, _match in enumerate(res.top_matches[:3]):
            x = 80 + rank * 100
            svg += f"<circle cx='{x}' cy='{y_offset+10}' r='5' fill='#{rank*80:02x}9600'/>"
    svg += "</svg>"
    return svg


def _render_heatmap_fig(analysis: KLineSimilarityAnalysis) -> Any:
    """渲染相似度热力图（matplotlib）。"""
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    results = analysis.results
    if not results:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No similarity data", ha="center", va="center",
                transform=ax.transAxes, color="gray")
        ax.axis("off")
        return fig

    top_k = max((len(r.top_matches) for r in results), default=0)
    n_windows = len(results)
    if top_k == 0 or n_windows == 0:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No matches", ha="center", va="center",
                transform=ax.transAxes, color="gray")
        ax.axis("off")
        return fig

    # 矩阵：行=top_k rank，列=窗口 index
    matrix = np.full((top_k, n_windows), np.nan)
    for col, res in enumerate(results):
        for row, match in enumerate(res.top_matches[:top_k]):
            matrix[row, col] = match.similarity

    fig, ax = plt.subplots(figsize=(max(6, n_windows * 1.2), max(3, top_k * 0.8)))

    # 颜色映射：红（低/0）→ 白 → 绿（高/1）
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "rg", ["#d94040", "#ffffff", "#1a9c5a"]
    )
    vmin, vmax = 0.0, 1.0

    im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    # X 轴：窗口 label
    ax.set_xticks(range(n_windows))
    ax.set_xticklabels(
        [f"WF#{r.window_index}" for r in results],
        fontsize=9
    )
    ax.set_xlabel("Walk-Forward Window", fontsize=10)

    # Y 轴：top_k 排名
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([f"Rank {i+1}" for i in range(top_k)], fontsize=9)
    ax.set_ylabel("Match Rank", fontsize=10)

    # 色块内标注分数
    for row in range(top_k):
        for col in range(n_windows):
            val = matrix[row, col]
            if np.isnan(val):
                continue
            color = "white" if val < 0.35 or val > 0.65 else "black"
            ax.text(col, row, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold")

    ax.set_title("K-Line Similarity Heatmap\n(similarity score per window × rank)",
                 fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Similarity (0→1)", shrink=0.8)
    fig.tight_layout()
    return fig


def _render_overlay_fig(
    analysis: KLineSimilarityAnalysis,
    bars: list[dict[str, Any]] | None,
) -> Any:
    """渲染候选片段叠加图（matplotlib）。"""
    import matplotlib.pyplot as plt

    results = analysis.results
    if not results:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No similarity data", ha="center", va="center",
                transform=ax.transAxes, color="gray")
        ax.axis("off")
        return fig

    fig, ax = plt.subplots(figsize=(max(8, len(results) * 1.5), 5))

    # 配色：Rank 1 = 深蓝，Rank 2 = 绿，Rank 3+ = 黄/橙/灰
    rank_colors = [
        "#1a1a8a", "#1a9c5a", "#f0a030", "#d94040", "#6c7a8c"
    ]

    all_handles = []
    all_labels = []

    for col, res in enumerate(results):
        # 从 bars 提取候选窗口的标准化序列
        if bars is None:
            # 无 bars 数据：画简单示意
            x = np.arange(len(res.top_matches[0].forward_returns)) if res.top_matches else np.arange(10)
            for rank, match in enumerate(res.top_matches[:5]):
                sim = match.similarity
                returns = match.forward_returns or [0] * 10
                label = f"WF#{res.window_index} Rank{rank+1} (sim={sim:.2f})"
                line, = ax.plot(
                    x, np.cumsum(returns),
                    color=rank_colors[rank % len(rank_colors)],
                    linewidth=1.5, alpha=0.8,
                    label=label
                )
                if col == 0:
                    all_handles.append(line)
                    all_labels.append(label)
        else:
            # 有 bars：叠加标准化 K 线序列
            for rank, match in enumerate(res.top_matches[:3]):
                seq = _extract_window_sequence(bars, match.start_date, match.end_date)
                if seq is not None and len(seq) > 1:
                    # 标准化
                    seq = (seq - np.mean(seq)) / (np.std(seq) + 1e-9)
                    x = np.arange(len(seq))
                    label = f"WF#{res.window_index} {match.start_date[:10]} (sim={match.similarity:.2f})"
                    line, = ax.plot(
                        x, seq,
                        color=rank_colors[rank % len(rank_colors)],
                        linewidth=1.5, alpha=0.7,
                        label=label
                    )
                    if col == 0 and rank == 0:
                        all_handles.append(line)
                        all_labels.append(label)

    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Day", fontsize=10)
    ax.set_ylabel("Normalized Value (z-score)", fontsize=10)
    ax.set_title("Candidate Segment Overlay\n(candidates ranked by similarity)",
                 fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)

    if all_handles:
        ax.legend(all_handles[:6], all_labels[:6],
                  fontsize=7, loc="best", ncol=1)
    fig.tight_layout()
    return fig


def _extract_window_sequence(
    bars: list[dict[str, Any]],
    start_date: str,
    end_date: str,
) -> NDArray[np.float64] | None:
    """从 bars 提取 [start_date, end_date] 区间的 close 序列。"""
    seq = []
    for b in bars:
        d = str(b.get("date", ""))[:10]
        if d >= start_date[:10] and d <= end_date[:10]:
            seq.append(float(b.get("close", 0)))
    return np.array(seq) if seq else None


def _build_similarity_selection(analysis: KLineSimilarityAnalysis) -> dict[str, Any]:
    """构建 similarity_selection.json 数据。"""
    s = analysis.aggregate_stats
    agg = {
        "n_samples": s.n_samples,
        "mean": round(s.mean, 6),
        "std": round(s.std, 6),
        "median": round(s.median, 6),
        "min": round(s.min, 6),
        "max": round(s.max, 6),
        "prob_positive": round(s.prob_positive, 4),
    }

    windows_data = []
    for res in analysis.results:
        matches_data = [
            {
                "index": m.index,
                "start_date": m.start_date,
                "end_date": m.end_date,
                "distance": round(m.distance, 6),
                "similarity": round(m.similarity, 6),
                "forward_cumulative": round(m.forward_cumulative, 6),
                "forward_returns": [round(r, 6) for r in m.forward_returns],
            }
            for m in res.top_matches
        ]
        windows_data.append({
            "window_index": res.window_index,
            "window_label": res.window_label,
            "metric": res.metric,
            "top_matches": matches_data,
            "stats": {
                "n_samples": res.stats.n_samples,
                "mean": round(res.stats.mean, 6),
                "std": round(res.stats.std, 6),
                "median": round(res.stats.median, 6),
                "prob_positive": round(res.stats.prob_positive, 4),
            },
        })

    return {
        "config": analysis.config,
        "aggregate_stats": agg,
        "most_common_match_dates": analysis.most_common_match_dates,
        "n_windows": len(analysis.results),
        "windows": windows_data,
    }
