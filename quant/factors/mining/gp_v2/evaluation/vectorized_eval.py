"""GP v2.0 Vectorized Evaluation + LRU Cache + Ray Distributed + Redis Cache

High-performance factor evaluation with multi-level caching and optional
Ray distributed computing support.
"""

import contextlib
import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import ray

    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False
    ray = None
try:
    import redis

    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    redis = None


@dataclass
class VectorizedConfig:
    """向量化评估配置"""

    batch_size: int = 1000
    cache_size: int = 10000
    n_jobs: int = -1
    use_cache: bool = True
    cache_ttl: float = 3600.0
    min_periods: int = 20
    correlation_method: str = "spearman"
    # Ray
    use_ray: bool = False
    ray_address: str = "auto"
    ray_num_cpus: int = 0
    ray_object_store_memory: int = 0
    ray_num_evaluation_actors: int = 4
    # Redis
    use_redis: bool = False
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: str | None = None
    redis_ttl: float = 86400.0  # 24小时
    #
    use_disk_cache: bool = True
    disk_cache_dir: str = "./cache/gp_v2"


class LRUCache:
    """线程安全的 LRU 缓存"""

    def __init__(self, maxsize: int = 10000, ttl: float = 3600.0):
        self.maxsize = maxsize
        self.ttl = ttl
        self._cache = OrderedDict()
        self._timestamps = {}
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0

    def _make_key(self, *args, **kwargs) -> str:
        key_parts = [str(arg) for arg in args]
        key_parts.extend(f"{k}={v}" for k, v in sorted(kwargs.items()))
        key_str = "|".join(key_parts)
        return hashlib.md5(key_str.encode()).hexdigest()

    def get(self, key: str):
        with self._lock:
            if key not in self._cache:
                self._misses += 1
                return None
            if time.time() - self._timestamps[key] > self.ttl:
                del self._cache[key]
                del self._timestamps[key]
                self._misses += 1
                return None
            value = self._cache.pop(key)
            self._cache[key] = value
            self._hits += 1
            return value

    def set(self, key: str, value):
        with self._lock:
            if key in self._cache:
                self._cache.pop(key)
            elif len(self._cache) >= self.maxsize:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
                del self._timestamps[oldest_key]
            self._cache[key] = value
            self._timestamps[key] = time.time()

    def clear(self):
        with self._lock:
            self._cache.clear()
            self._timestamps.clear()
            self._hits = 0
            self._misses = 0

    def stats(self):
        with self._lock:
            total = self._hits + self._misses
            hit_rate = self._hits / total if total > 0 else 0.0
            return {
                "size": len(self._cache),
                "maxsize": self.maxsize,
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": hit_rate,
            }


class PersistentCache:
    """持久化缓存：内存 LRU + Redis + 磁盘"""

    def __init__(self, config: VectorizedConfig):
        self.config = config
        # get() may promote a Redis/disk hit while already holding the lock.
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        #    LRU
        self._memory_cache = OrderedDict()
        self._max_memory = config.cache_size
        self._memory_ttl = config.cache_ttl
        # Redis
        self._redis = None
        if config.use_redis and REDIS_AVAILABLE:
            try:
                self._redis = redis.Redis(
                    host=config.redis_host,
                    port=config.redis_port,
                    db=config.redis_db,
                    password=config.redis_password,
                    decode_responses=False,
                    socket_connect_timeout=5,
                    socket_timeout=5,
                )
                self._redis.ping()
            except Exception as e:
                print(f"Redis 连接失败，使用内存缓存: {e}")
                self._redis = None
        #
        self._disk_cache_dir = config.disk_cache_dir
        self._disk_index_file = f"{config.disk_cache_dir}/index.json"
        self._disk_index = {}
        if config.use_disk_cache:
            cache_dir = Path(config.disk_cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "data").mkdir(parents=True, exist_ok=True)
            self._load_disk_index()

    def _load_disk_index(self):
        try:
            with Path(self._disk_index_file).open() as f:
                self._disk_index = json.load(f)
        except Exception:
            self._disk_index = {}

    def _save_disk_index(self):
        try:
            with Path(self._disk_index_file).open("w", encoding="utf-8") as f:
                json.dump(self._disk_index, f)
        except Exception:
            pass

    def _make_key(self, *args, **kwargs) -> str:
        key_parts = [str(arg) for arg in args]
        key_parts.extend(f"{k}={v}" for k, v in sorted(kwargs.items()))
        key_str = "|".join(key_parts)
        return hashlib.sha256(key_str.encode()).hexdigest()[:32]

    def get(self, key: str):
        with self._lock:
            # 1.
            if key in self._memory_cache:
                entry = self._memory_cache.pop(key)
                if time.time() - entry["timestamp"] <= entry["ttl"]:
                    self._memory_cache[key] = entry
                    self._hits += 1
                    return entry["value"]
                #
            # 2. Redis
            if self._redis:
                try:
                    import pickle

                    data = self._redis.get(key)
                    if data is not None:
                        value = pickle.loads(data)
                        self._promote_to_memory(key, value)
                        self._hits += 1
                        return value
                except Exception:
                    pass
            # 3.
            if self.config.use_disk_cache and key in self._disk_index:
                entry = self._disk_index[key]
                if time.time() - entry["timestamp"] <= entry["ttl"]:
                    import pickle

                    path = Path(self._disk_cache_dir) / "data" / f"{key}.pkl"
                    try:
                        with path.open("rb") as f:
                            value = pickle.load(f)
                        self._promote_to_memory(key, value)
                        self._hits += 1
                    except Exception:
                        pass
                    else:
                        return value
        with self._lock:
            self._misses += 1
        return None

    def _promote_to_memory(self, key: str, value: Any):
        with self._lock:
            if len(self._memory_cache) >= self._max_memory:
                self._memory_cache.popitem(last=False)
            self._memory_cache[key] = {
                "value": value,
                "timestamp": time.time(),
                "ttl": self._memory_ttl,
            }

    def set(self, key: str, value: Any, ttl: float | None = None):
        ttl = ttl or self.config.cache_ttl
        with self._lock:
            if len(self._memory_cache) >= self._max_memory:
                self._memory_cache.popitem(last=False)
            self._memory_cache[key] = {
                "value": value,
                "timestamp": time.time(),
                "ttl": ttl,
            }
        #    Redis
        if self._redis:
            try:
                import pickle

                data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
                self._redis.setex(key, int(ttl), data)
            except Exception:
                pass
        #
        if self.config.use_disk_cache:
            try:
                import pickle

                path = Path(self._disk_cache_dir) / "data" / f"{key}.pkl"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("wb") as f:
                    pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
                self._disk_index[key] = {
                    "timestamp": time.time(),
                    "ttl": ttl,
                    "size": path.stat().st_size,
                }
                self._save_disk_index()
            except Exception:
                pass

    def clear(self):
        with self._lock:
            self._memory_cache.clear()
            self._hits = 0
            self._misses = 0
        if self._redis:
            with contextlib.suppress(Exception):
                self._redis.flushdb()
        if self.config.use_disk_cache:
            import shutil

            cache_dir = Path(self._disk_cache_dir)
            try:
                shutil.rmtree(cache_dir)
                cache_dir.mkdir(parents=True, exist_ok=True)
                (cache_dir / "data").mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
            self._disk_index = {}

    def stats(self):
        with self._lock:
            total = self._hits + self._misses
            mem_stats = {
                "entries": len(self._memory_cache),
                "max_entries": self._max_memory,
            }
            counters = {
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": self._hits / total if total else 0.0,
            }
        redis_stats = {}
        if self._redis:
            try:
                info = self._redis.info()
                redis_stats = {
                    "connected_clients": info.get("connected_clients", 0),
                    "used_memory_human": info.get("used_memory_human", "unknown"),
                    "keyspace": info.get("db0", {}).get("keys", 0),
                }
            except Exception:
                pass
        disk_stats = {}
        if self.config.use_disk_cache:
            total_size = 0
            for entry in self._disk_index.values():
                total_size += entry.get("size", 0)
            disk_stats = {
                "entries": len(self._disk_index),
                "total_size_mb": total_size / 1024 / 1024,
            }
        return {
            **counters,
            "memory": mem_stats,
            "redis": redis_stats,
            "disk": disk_stats,
        }


@dataclass
class EvaluationResult:
    factor_expr: str
    icir: float = 0.0
    stability: float = 0.0
    decay: float = 0.0
    turnover: float = 1.0
    fitness: float = 0.0
    error: str | None = None
    eval_time: float = 0.0

    def to_dict(self):
        return {
            "factor_expr": self.factor_expr,
            "icir": self.icir,
            "stability": self.stability,
            "decay": self.decay,
            "turnover": self.turnover,
            "fitness": self.fitness,
            "error": self.error,
            "eval_time": self.eval_time,
        }


if RAY_AVAILABLE:

    @ray.remote(num_cpus=1)
    class RayEvaluationActor:
        """Ray 评估 Actor：在分布式节点上运行"""

        def __init__(
            self,
            actor_id: int,
            factor_panel: pd.DataFrame,
            returns_panel: pd.DataFrame,
            config: VectorizedConfig,
        ):
            self.actor_id = actor_id
            self.config = config
            self.factor_panel = factor_panel
            self.returns_panel = returns_panel
            self._common_dates = factor_panel.index.intersection(returns_panel.index)
            self._common_assets = factor_panel.columns.intersection(
                returns_panel.columns
            )
            self._factor_values = factor_panel.loc[
                self._common_dates, self._common_assets
            ].values
            self._returns_values = returns_panel.loc[
                self._common_dates, self._common_assets
            ].values
            self.task_count = 0
            # 复用本地向量化实现：此前 actor 自带一套"逐日 Python 循环"指标
            # （每天一次 pandas.rank），实测比本地向量化路径慢约 20 倍，
            # 使 Ray 整体比单线程还慢 22 倍。这里让 actor 走同一条快路径，
            # 既保证结果逐位一致，也避免并行化被单点拖垮。
            self._inner = VectorizedEvaluator(
                replace(config, use_ray=False, use_cache=False, use_disk_cache=False)
            )
            self._inner.set_data(factor_panel, returns_panel)

        def evaluate(
            self, factor_expr: str, factor_func: Callable, params: dict
        ) -> dict:
            self.task_count += 1
            return self._inner._evaluate_single(factor_expr, factor_func, params)

        def evaluate_batch(
            self, items: list[tuple[str, Callable, dict]]
        ) -> dict[str, dict]:
            """一次远程调用评估多个因子：把 N 次 RPC 压成 1 次。

            因子单项评估成本在毫秒级，若"每个因子一次 remote 调用"，RPC 与
            序列化开销会完全盖过计算（实测 60 因子 78s vs 本地 3.5s）。
            """
            out: dict[str, dict] = {}
            for factor_expr, factor_func, params in items:
                out[factor_expr] = self.evaluate(factor_expr, factor_func, params)
            return out

        def get_stats(self):
            return {"actor_id": self.actor_id, "task_count": self.task_count}


class VectorizedEvaluator:
    """向量化因子评估器：支持多线程、Ray 分布式、Redis 持久化"""

    def __init__(self, config=None):
        self.config = config or VectorizedConfig()
        #        LRU + Redis +
        if self.config.use_redis or self.config.use_disk_cache:
            self.cache = PersistentCache(self.config)
        elif self.config.use_cache:
            self.cache = LRUCache(self.config.cache_size, self.config.cache_ttl)
        else:
            self.cache = None
        # Ray
        self._ray_backend = None
        self._ray_actors = None
        if self.config.use_ray and RAY_AVAILABLE:
            self._init_ray()
        self._factor_panel = None
        self._returns_panel = None
        self._common_dates = None
        self._common_assets = None
        self._factor_values = None
        self._returns_values = None
        self._returns_rank = None
        self._factor_cache = {}
        self._eval_count = 0
        self._cache_hits = 0

    def _init_ray(self):
        """初始化 Ray 连接。

        ``ray_address`` 为 ``"auto"`` / 空 / ``"local"`` 时**启动本机 Ray 实例**
        （即 ``ray.init()`` 不传 address）；只有显式给出地址时才连接已有集群。

        原实现把默认值 ``"auto"`` 直接透传给 ``ray.init``，而 ``address="auto"``
        的语义是"连接已存在的集群"——在没有既有集群的机器上必定抛
        ``Could not find any running Ray instance``，随后静默回退到线程路径
        （线程路径已实测为负优化）。2026-11-12 修正。
        """
        try:
            address = (self.config.ray_address or "").strip()
            if address.lower() in ("", "auto", "local", "none"):
                address = None
            ray.init(
                address=address,
                num_cpus=self.config.ray_num_cpus or None,
                object_store_memory=self.config.ray_object_store_memory or None,
                ignore_reinit_error=True,
                logging_level=30,
            )
            self._ray_backend = True
        except Exception as e:
            print(f"Ray 初始化失败，回退到多线程: {e}")
            self._ray_backend = None
            self.config.use_ray = False

    def _create_ray_actors(self):
        """创建 Ray 评估 Actor"""
        if not self._ray_backend:
            return
        self._ray_actors = [
            RayEvaluationActor.remote(
                i, self._factor_panel, self._returns_panel, self.config
            )
            for i in range(self.config.ray_num_evaluation_actors)
        ]
        #
        def warmup_func(x):
            return x.mean(axis=1).values
        ray.get(
            [
                actor.evaluate.remote("warmup", warmup_func, {})
                for actor in self._ray_actors
            ]
        )

    def set_data(self, factor_panel, returns_panel):
        self._factor_panel = factor_panel
        self._returns_panel = returns_panel
        self._common_dates = factor_panel.index.intersection(returns_panel.index)
        self._common_assets = factor_panel.columns.intersection(returns_panel.columns)
        self._factor_values = factor_panel.loc[
            self._common_dates, self._common_assets
        ].values
        self._returns_values = returns_panel.loc[
            self._common_dates, self._common_assets
        ].values
        # Rank panel is derived from the returns panel only, so it is valid
        # for every factor in the batch.  Drop the cached copy whenever the
        # underlying panel is replaced.
        self._returns_rank = None
        if self.cache:
            self.cache.clear()
        self._factor_cache.clear()
        self._cache_hits = 0
        self._eval_count = 0
        #      Ray Actors
        if self.config.use_ray and RAY_AVAILABLE:
            self._create_ray_actors()

    def _get_cache_key(self, factor_expr, params):
        params = params or {}
        param_str = "|".join(f"{k}={v}" for k, v in sorted(params.items()))
        return hashlib.md5(f"{factor_expr}|{param_str}".encode()).hexdigest()

    def evaluate_factor(self, factor_expr, factor_func, params=None):
        """评估单个因子"""
        params = params or {}
        cache_key = self._get_cache_key(factor_expr, params)
        #
        if self.cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                self._cache_hits += 1
                return cached
        #
        try:
            factor_values = factor_func(self._factor_panel, **params)
            if factor_values.shape != self._factor_values.shape:
                factor_values = factor_values.reshape(self._factor_values.shape)
        except Exception:
            factor_values = np.full_like(self._factor_values, np.nan)
        #
        if self.cache:
            self.cache.set(cache_key, factor_values)
        return factor_values

    def _get_returns_rank(self):
        """Lazily cache the row-wise rank of the forward-returns panel.

        Ranking is pure memory bandwidth; recomputing it for every metric of
        every factor was ~29% of the vectorised metric cost on a 400x150
        panel (measured 2026-11-12).  One cached copy per panel removes it.
        """
        if self._returns_rank is None:
            from quant.factors.mining.gp_v2.evaluation import fast_metrics as _fm

            self._returns_rank = _fm._rank_rows(self._returns_values)
        return self._returns_rank

    def _returns_rank_for(self, returns_values):
        """秩缓存只能用于评估器自己的收益面板。

        调用方可以显式传入**另一个**收益面板（如 ``GPUEvaluator`` 走
        ``_compute_ic_numba`` 时），此时必须现场排序；直接返回缓存会静默
        用错面板。2026-11-13 检修修复。
        """
        from quant.factors.mining.gp_v2.evaluation import fast_metrics as _fm

        if returns_values is self._returns_values:
            return self._get_returns_rank()
        return _fm._rank_rows(returns_values)

    def compute_ic_vectorized(
        self, factor_values, returns_values=None, factor_rank=None, returns_rank=None
    ):
        """Per-date rank IC (vectorized row-wise)."""
        if returns_values is None:
            returns_values = self._returns_values
        if self.config.correlation_method == "spearman" and returns_rank is None:
            returns_rank = self._returns_rank_for(returns_values)
        from quant.factors.mining.gp_v2.evaluation import fast_metrics as _fm

        return _fm.rank_ic_series(
            factor_values,
            returns_values,
            min_periods=self.config.min_periods,
            factor_rank=factor_rank,
            returns_rank=returns_rank,
        )

    def _metric_ranks(self, factor_values, returns_values, factor_rank, returns_rank):
        """Resolve the reusable rank panels for one factor evaluation."""
        from quant.factors.mining.gp_v2.evaluation import fast_metrics as _fm

        if self.config.correlation_method != "spearman":
            return None, None
        if factor_rank is None:
            factor_rank = _fm._rank_rows(factor_values)
        if returns_rank is None:
            if returns_values is None:
                returns_values = self._returns_values
            returns_rank = self._returns_rank_for(returns_values)
        return factor_rank, returns_rank

    def compute_icir_vectorized(
        self, factor_values, returns_values=None, factor_rank=None, returns_rank=None
    ):
        if returns_values is None:
            returns_values = self._returns_values
        factor_rank, returns_rank = self._metric_ranks(
            factor_values, returns_values, factor_rank, returns_rank
        )
        from quant.factors.mining.gp_v2.evaluation import fast_metrics as _fm

        return _fm.compute_icir(
            factor_values,
            returns_values,
            min_periods=self.config.min_periods,
            method=self.config.correlation_method,
            factor_rank=factor_rank,
            returns_rank=returns_rank,
        )

    def compute_stability_vectorized(
        self, factor_values, returns_values=None, factor_rank=None, returns_rank=None
    ):
        if returns_values is None:
            returns_values = self._returns_values
        factor_rank, returns_rank = self._metric_ranks(
            factor_values, returns_values, factor_rank, returns_rank
        )
        from quant.factors.mining.gp_v2.evaluation import fast_metrics as _fm

        return _fm.compute_stability(
            factor_values,
            returns_values,
            min_periods=self.config.min_periods,
            method=self.config.correlation_method,
            factor_rank=factor_rank,
            returns_rank=returns_rank,
        )

    def compute_decay_vectorized(
        self, factor_values, returns_values=None, factor_rank=None, returns_rank=None
    ):
        if returns_values is None:
            returns_values = self._returns_values
        factor_rank, returns_rank = self._metric_ranks(
            factor_values, returns_values, factor_rank, returns_rank
        )
        from quant.factors.mining.gp_v2.evaluation import fast_metrics as _fm

        return _fm.compute_decay(
            factor_values,
            returns_values,
            method=self.config.correlation_method,
            factor_rank=factor_rank,
            returns_rank=returns_rank,
        )

    def compute_turnover_vectorized(self, factor_values, factor_rank=None):
        from quant.factors.mining.gp_v2.evaluation import fast_metrics as _fm

        if self.config.correlation_method == "spearman" and factor_rank is None:
            factor_rank = _fm._rank_rows(factor_values)
        return _fm.compute_turnover(
            factor_values, min_periods=10, factor_rank=factor_rank
        )

    def _evaluate_single(self, factor_expr, factor_func, params):
        """评估单个因子（内部方法）"""
        start_time = time.time()
        factor_values = self.evaluate_factor(factor_expr, factor_func, params)
        # Rank the factor once and share it across IC/ICIR/stability/decay/
        # turnover instead of re-ranking the same panel four times.
        factor_rank, returns_rank = self._metric_ranks(factor_values, None, None, None)
        return {
            "icir": self.compute_icir_vectorized(
                factor_values, factor_rank=factor_rank, returns_rank=returns_rank
            ),
            "stability": self.compute_stability_vectorized(
                factor_values, factor_rank=factor_rank, returns_rank=returns_rank
            ),
            "decay": self.compute_decay_vectorized(
                factor_values, factor_rank=factor_rank, returns_rank=returns_rank
            ),
            "turnover": self.compute_turnover_vectorized(
                factor_values, factor_rank=factor_rank
            ),
            "factor_expr": factor_expr,
            "eval_time": time.time() - start_time,
        }

    def evaluate_batch(self, factor_exprs, factor_funcs, params_list=None):
        """批量评估因子：支持多线程、Ray 分布式"""
        params_list = params_list or [{}] * len(factor_exprs)
        results = {}
        # Ray
        if (
            self.config.use_ray
            and self._ray_backend
            and self._ray_actors
            and len(factor_exprs) > 1
        ):
            try:
                return self._evaluate_batch_ray(factor_exprs, factor_funcs, params_list)
            except Exception as e:
                print(f"Ray 评估失败，回退到多线程: {e}")
        #
        # 线程池仅在显式要求 n_jobs >= 2 时启用：实测在因子评估负载下
        # ThreadPoolExecutor 受 GIL 争用拖累，n_jobs=4 时吞吐仅为串行的 0.63x
        # （见 docs/audit/FACTOR_PERF_BENCHMARK.md）。因此 n_jobs <= 1
        # （含默认的 -1）一律走串行，避免默认配置变成负优化。
        if self.config.n_jobs >= 2 and len(factor_exprs) > 1:
            n_jobs = self.config.n_jobs if self.config.n_jobs > 0 else None
            with ThreadPoolExecutor(max_workers=n_jobs) as executor:
                futures = {
                    executor.submit(self._evaluate_single, expr, func, params): expr
                    for expr, func, params in zip(
                        factor_exprs, factor_funcs, params_list, strict=False
                    )
                }
                for future in as_completed(futures):
                    expr = futures[future]
                    try:
                        results[expr] = future.result()
                    except Exception as e:
                        results[expr] = {"error": str(e), "factor_expr": expr}
        else:
            #
            for expr, func, params in zip(factor_exprs, factor_funcs, params_list, strict=False):
                try:
                    results[expr] = self._evaluate_single(expr, func, params)
                except Exception as e:
                    results[expr] = {"error": str(e), "factor_expr": expr}
        self._eval_count += len(factor_exprs)
        return results

    def _evaluate_batch_ray(self, factor_exprs, factor_funcs, params_list):
        """Ray 分布式批量评估：**按 actor 分块**投递。

        原实现是"每个因子一次 ``actor.evaluate.remote``"，N 个因子即 N 次 RPC；
        对毫秒级的单项评估，RPC/序列化开销压倒计算（实测比本地慢约 22 倍）。
        改为每个 actor 一次远程调用、在 actor 内循环，把 N 次 RPC 压到
        ``min(N, actor 数)`` 次。
        """
        from typing import Callable
        chunks: list[list[tuple[str, Callable[..., Any], dict[str, Any]]]] = [[] for _ in self._ray_actors]
        for i, (expr, func, params) in enumerate(
            zip(factor_exprs, factor_funcs, params_list, strict=False)
        ):
            chunks[i % len(self._ray_actors)].append((expr, func, params))
        futures = [
            self._ray_actors[i].evaluate_batch.remote(chunk)
            for i, chunk in enumerate(chunks)
            if chunk
        ]
        results: dict[str, dict] = {}
        for chunk_result in ray.get(futures):
            results.update(chunk_result)
        self._eval_count += len(factor_exprs)
        return results

    def get_stats(self):
        stats = {
            "eval_count": self._eval_count,
            "cache_hits": self._cache_hits,
            "use_ray": self.config.use_ray and self._ray_backend is not None,
            "ray_actors": len(self._ray_actors) if self._ray_actors else 0,
        }
        if self.cache:
            stats["cache"] = self.cache.stats()
        return stats

    def clear_cache(self):
        if self.cache:
            self.cache.clear()
        self._factor_cache.clear()
        self._cache_hits = 0

    def shutdown(self):
        """关闭 Ray 连接"""
        if self._ray_backend and RAY_AVAILABLE:
            with contextlib.suppress(Exception):
                ray.shutdown()
            self._ray_backend = None
            self._ray_actors = None


__all__ = [
    "VectorizedConfig",
    "LRUCache",
    "PersistentCache",
    "VectorizedEvaluator",
    "EvaluationResult",
]
