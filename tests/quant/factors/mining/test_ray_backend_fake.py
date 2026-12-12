"""Exercise the Ray backend dispatch logic with a module double.

``ray`` is not installed here, so ``RayBackend`` would otherwise be dead code.
The double below implements just enough of the Ray API (``remote`` decorator,
actor handles, ``get``, ``init``, ``shutdown``) to drive the real
``RayBackend`` / ``EvaluationActor`` code paths.
"""

import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

_MOD = "quant.factors.mining.gp_v2.distributed.ray_backend"


class _Future:
    def __init__(self, value):
        self._value = value

    def value(self):
        return self._value


class _ActorHandle:
    """Proxy exposing ``method.remote(...)`` like a Ray actor handle."""

    def __init__(self, instance):
        self._instance = instance

    def __getattr__(self, name):
        attr = getattr(self._instance, name)

        class _RemoteCall:
            def remote(_self, *args, **kwargs):
                return _Future(attr(*args, **kwargs))

        return _RemoteCall()


class _FakeRemoteFunction:
    """Fake ray remote function with .remote() method."""

    def __init__(self, func):
        self._func = func

    def remote(self, *args, **kwargs):
        return _Future(self._func(*args, **kwargs))

    def __call__(self, *args, **kwargs):
        return self._func(*args, **kwargs)


class _FakeActorHandle:
    """Proxy exposing ``method.remote(...)`` like a Ray actor handle."""

    def __init__(self, instance):
        self._instance = instance

    def __getattr__(self, name):
        attr = getattr(self._instance, name)

        class _RemoteCall:
            def remote(_self, *args, **kwargs):
                return _Future(attr(*args, **kwargs))

        return _RemoteCall()


class _FakeRayModule(types.ModuleType):
    def __init__(self):
        super().__init__("ray")
        self.remote = self._make_remote()
        self.actor = lambda *_a, **_k: lambda cls: cls
        self.init = lambda *_a, **_k: None
        self.shutdown = lambda *_a, **_k: None
        self.get = lambda *_a, **_k: None
        self.put = lambda *_a, **_k: None
        self.is_initialized = lambda: True  # Pretend initialized
        self.__version__ = "2.0.0"

    def _make_remote(self):
        """Support @ray.remote and parameterized forms such as num_cpus=1."""

        def remote_decorator(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                # @ray.remote
                return _FakeRemoteFunction(args[0])

            # @ray.remote(num_cpus=1) or similar
            def decorator(func):
                return _FakeRemoteFunction(func)

            return decorator

        return remote_decorator

    def actor(self, *_a, **_k):
        return lambda cls: _ActorHandle(cls())

    def init(self, *_a, **_k):
        return None

    def shutdown(self, *_a, **_k):
        return None

    def get(self, *_a, **_k):
        return None

    def put(self, *_a, **_k):
        return None

    def is_initialized(self):
        return True

        self.__version__ = "2.0.0"
        return None


@pytest.fixture(autouse=True)
def _mock_ray(monkeypatch):
    """安装 fake ray 模块，跳过真实 ray 依赖。"""
    fake = _FakeRayModule()
    monkeypatch.setitem(sys.modules, "ray", fake)
    monkeypatch.setitem(sys.modules, "ray.util", types.SimpleNamespace())


def test_ray_backend_initialize_and_batch():
    """验证 RayBackend 初始化并能批量提交任务。"""
    from quant.factors.mining.gp_v2.distributed.ray_backend import (
        RayBackend,
    )

    backend = RayBackend()
    assert backend.initialize() is True
    assert backend._initialized is True

    # Test batch submission
    def add(x, y):
        return x + y

    futures = [backend.submit(add, i, i * 2) for i in range(10)]
    results = [f.value() for f in futures]
    assert results == [i + i * 2 for i in range(10)]

    backend.shutdown()


def test_ray_backend_requires_initialize():
    """未显式初始化 Ray 时应自动初始化。"""
    from quant.factors.mining.gp_v2.distributed.ray_backend import RayBackend

    backend = RayBackend()
    # Don't explicitly initialize - should auto-initialize on submit
    result = backend.submit(lambda x: x * 2, 5)
    assert result.value() == 10
    assert backend._initialized is True

    backend.shutdown()


def test_ray_backend_without_ray_raises(monkeypatch):
    """未安装 ray 时应抛出 RuntimeError。"""
    # A missing entry only re-imports the real installed dependency.  ``None``
    # is the import-system sentinel for a blocked module and keeps this test
    # independent of which earlier test happened to import Ray.
    monkeypatch.setitem(sys.modules, "ray", None)
    # Also remove our fake
    if "quant.factors.mining.gp_v2.distributed.ray_backend" in sys.modules:
        del sys.modules["quant.factors.mining.gp_v2.distributed.ray_backend"]

    # Now importing should fail
    try:
        from quant.factors.mining.gp_v2.distributed.ray_backend import RayBackend

        backend = RayBackend()
        backend.initialize()
        raise AssertionError("Should have raised RuntimeError")
    except RuntimeError:
        pass
