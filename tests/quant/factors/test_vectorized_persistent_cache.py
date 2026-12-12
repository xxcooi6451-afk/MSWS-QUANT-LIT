"""向量化评估器持久缓存的命中统计与回填回归测试。"""

import numpy as np

from quant.factors.mining.gp_v2.evaluation.vectorized_eval import (
    PersistentCache,
    VectorizedConfig,
)


def test_disk_hit_promotes_to_memory_without_deadlock(tmp_path):
    config = VectorizedConfig(
        use_cache=True,
        use_disk_cache=True,
        disk_cache_dir=str(tmp_path / "cache"),
    )
    cache = PersistentCache(config)
    expected = np.arange(12, dtype=float).reshape(3, 4)
    cache.set("factor", expected)

    # 强制走磁盘分支；旧实现会在这里重入普通 Lock 并永久阻塞。
    cache._memory_cache.clear()
    actual = cache.get("factor")

    np.testing.assert_array_equal(actual, expected)
    assert cache.get("missing") is None
    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["hit_rate"] == 0.5


def test_clear_resets_persistent_cache_counters(tmp_path):
    cache = PersistentCache(
        VectorizedConfig(
            use_cache=True,
            use_disk_cache=True,
            disk_cache_dir=str(tmp_path / "cache"),
        )
    )
    cache.set("factor", [1, 2, 3])
    assert cache.get("factor") == [1, 2, 3]

    cache.clear()

    assert cache.stats()["hits"] == 0
    assert cache.stats()["misses"] == 0
