"""The async mining bridge must bound how many GP runs execute at once.

Submitting N tasks used to spawn N unbounded daemon threads, so N long GP
searches fought over the same cores (and each of them could fan out into its
own BLAS thread pool).  Concurrency is now capped by the machine budget.
"""
from __future__ import annotations

import threading
import time

import pytest

from deploy import http_factor_post_routes as routes


class _FakeTask:
    def __init__(self, task_id: str):
        self.task_id = task_id
        self.stored_factors: list[str] = []
        self.metadata: dict = {}


class _ConcurrencyProbe:
    """Records how many pipelines are inside ``run_task`` at the same time."""

    def __init__(self, release: threading.Event, fail: bool = False):
        self.release = release
        self.fail = fail
        self.lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.started = 0

    def __call__(self, cfg):
        return _FakePipeline(self)


class _FakePipeline:
    def __init__(self, probe: _ConcurrencyProbe):
        self._probe = probe

    def create_task(self, panel, forward_returns, cfg):
        return _FakeTask("fake-task")

    def run_task(self, task_id):
        probe = self._probe
        with probe.lock:
            probe.active += 1
            probe.started += 1
            probe.peak = max(probe.peak, probe.active)
        try:
            probe.release.wait(timeout=10)
            if probe.fail:
                raise RuntimeError("boom")
        finally:
            with probe.lock:
                probe.active -= 1

    def close(self):
        pass


class _Handler(routes.FactorPostRouteMixin):
    def _json(self, obj, code=200):  # pragma: no cover - not used here
        pass

    def _err(self, code, msg):  # pragma: no cover - not used here
        pass


_DUMMY_PANEL = {"close": None, "volume": None}


@pytest.fixture
def _clean_slots(monkeypatch):
    """Give each test its own slot pool instead of the process-wide one."""
    monkeypatch.setattr(routes, "_mining_slots", None)


@pytest.fixture
def _no_market_data(monkeypatch):
    """Keep every test off the network."""
    monkeypatch.setattr(
        routes.FactorPostRouteMixin, "_load_mining_panel",
        staticmethod(lambda mining_request: (_DUMMY_PANEL, None, None)),
    )


def test_concurrency_defaults_to_one_interactive_task(monkeypatch):
    monkeypatch.delenv(routes._MINING_SLOTS_ENV, raising=False)
    assert routes._mining_concurrency() == 1


def test_concurrency_env_override(monkeypatch):
    monkeypatch.setenv(routes._MINING_SLOTS_ENV, "3")
    assert routes._mining_concurrency() == 3
    # Garbage or non-positive values fall back to the interactive budget.
    for bad in ("nonsense", "0", "-2", "   "):
        monkeypatch.setenv(routes._MINING_SLOTS_ENV, bad)
        assert routes._mining_concurrency() == 1


def test_async_gp_v2_mining_is_capped(_clean_slots, _no_market_data, monkeypatch):
    monkeypatch.setenv(routes._MINING_SLOTS_ENV, "2")
    release = threading.Event()
    probe = _ConcurrencyProbe(release)

    import quant.factors.mining as mining_pkg
    monkeypatch.setattr(mining_pkg, "AutoMiningPipeline", probe)

    handler = _Handler()
    try:
        for _ in range(5):
            handler._submit_gp_v2_async({"engine": "gp_v2"}, None, None)

        deadline = time.time() + 5
        while time.time() < deadline and probe.started < 2:
            time.sleep(0.01)
        assert probe.started == 2, "expected exactly two runners to start"

        # Give any third (incorrectly admitted) task time to show up.
        time.sleep(0.25)
        assert probe.peak == 2, f"concurrency exceeded the cap: {probe.peak}"
    finally:
        release.set()

    deadline = time.time() + 10
    while time.time() < deadline and probe.started < 5:
        time.sleep(0.02)
    assert probe.started == 5, "every queued task must eventually run"
    assert probe.peak == 2


def test_slot_is_released_when_a_task_fails(_clean_slots, _no_market_data, monkeypatch):
    monkeypatch.setenv(routes._MINING_SLOTS_ENV, "1")
    release = threading.Event()
    release.set()                     # do not block; fail immediately
    probe = _ConcurrencyProbe(release, fail=True)

    import quant.factors.mining as mining_pkg
    monkeypatch.setattr(mining_pkg, "AutoMiningPipeline", probe)

    handler = _Handler()
    for _ in range(3):
        handler._submit_gp_v2_async({"engine": "gp_v2"}, None, None)

    deadline = time.time() + 10
    while time.time() < deadline and probe.started < 3:
        time.sleep(0.02)
    assert probe.started == 3, "a failed task must not hold its slot forever"
    assert probe.peak == 1


def test_waiting_task_stays_pending_until_slot_is_available(
    _clean_slots, _no_market_data, monkeypatch
):
    monkeypatch.setenv(routes._MINING_SLOTS_ENV, "1")
    release = threading.Event()
    probe = _ConcurrencyProbe(release)

    import quant.factors.mining as mining_pkg
    monkeypatch.setattr(mining_pkg, "AutoMiningPipeline", probe)

    handler = _Handler()
    first_id = handler._submit_gp_v2_async({"engine": "gp_v2"}, None, None)
    second_id = handler._submit_gp_v2_async({"engine": "gp_v2"}, None, None)

    from quant.services.factor_mining import get_default_task_manager
    manager = get_default_task_manager()
    try:
        deadline = time.time() + 5
        while time.time() < deadline and probe.started < 1:
            time.sleep(0.01)
        deadline = time.time() + 5
        while time.time() < deadline:
            waiting = manager.get_task(second_id)
            if waiting and waiting.status == "pending" and waiting.stage == "queued":
                break
            time.sleep(0.01)

        first = manager.get_task(first_id)
        waiting = manager.get_task(second_id)
        assert first.status == "running"
        assert first.stage == "search"
        assert waiting.status == "pending"
        assert waiting.stage == "queued"
        assert waiting.progress == pytest.approx(0.1)
    finally:
        release.set()

    deadline = time.time() + 10
    while time.time() < deadline and probe.started < 2:
        time.sleep(0.02)
    assert probe.started == 2


def test_slot_pool_is_process_wide_singleton(_clean_slots, monkeypatch):
    monkeypatch.setenv(routes._MINING_SLOTS_ENV, "4")
    first = routes._mining_slot_pool()
    second = routes._mining_slot_pool()
    assert first is second
    assert first._value == 4  # BoundedSemaphore internal count


# --- market-data fetch happens inside the task ---------------------------

def test_submission_returns_before_the_fetch_finishes(_clean_slots, monkeypatch):
    """A slow provider must not block the HTTP submit."""
    started = threading.Event()
    unblock = threading.Event()

    def _slow_load(mining_request):
        started.set()
        unblock.wait(timeout=10)
        return _DUMMY_PANEL, None, None

    monkeypatch.setattr(routes.FactorPostRouteMixin, "_load_mining_panel",
                        staticmethod(_slow_load))
    import quant.factors.mining as mining_pkg
    monkeypatch.setattr(mining_pkg, "AutoMiningPipeline",
                        _ConcurrencyProbe(threading.Event()))

    handler = _Handler()
    try:
        began = time.monotonic()
        task_id = handler._submit_gp_v2_async({"engine": "gp_v2"})
        elapsed = time.monotonic() - began

        assert task_id
        assert elapsed < 1.0, "submit must not wait for the provider"
        assert started.wait(timeout=5), "the fetch should run inside the task"
    finally:
        unblock.set()


def test_fetch_failure_becomes_a_failed_task(_clean_slots, monkeypatch):
    monkeypatch.setattr(
        routes.FactorPostRouteMixin, "_load_mining_panel",
        staticmethod(lambda mining_request: (None, None, "行情数据不足")),
    )

    handler = _Handler()
    task_id = handler._submit_gp_v2_async({"engine": "gp_v2"})

    from quant.services.factor_mining import get_default_task_manager
    manager = get_default_task_manager()
    deadline = time.time() + 5
    task = manager.get_task(task_id)
    while time.time() < deadline and (task is None or task.status == "pending"):
        time.sleep(0.02)
        task = manager.get_task(task_id)
    assert task is not None
    assert task.status == "failed"
    assert task.error == "行情数据不足"
    assert [event["stage"] for event in task.stage_history] == [
        "queued", "data_fetch", "failed",
    ]


def test_market_data_fetch_batches_every_symbol(monkeypatch):
    """One provider + one batched call, not one provider per symbol."""
    import quant.data.providers.tencent as tencent

    calls = {"init": 0, "connect": 0, "disconnect": 0, "symbols": []}

    class _FakeProvider:
        def __init__(self):
            calls["init"] += 1

        def connect(self):
            calls["connect"] += 1

        def disconnect(self):
            calls["disconnect"] += 1

        def get_bars(self, symbols, start, end):
            calls["symbols"].append(list(symbols))
            return {}

    monkeypatch.setattr(tencent, "TencentProvider", _FakeProvider)

    mining_request = routes.FactorPostRouteMixin._validate_factor_mining_request({
        "symbols": ["000001", "600000", "000002", "600519", "000651"],
        "data_source": "tencent",
    })
    # The fake returns no frames, so the panel builder rejects it - that is
    # what we want to observe from the real fetcher too.
    with pytest.raises(ValueError):
        routes.FactorPostRouteMixin._load_mining_panel(mining_request)

    assert calls["init"] == 1, "expected a single provider for all symbols"
    assert calls["connect"] == calls["disconnect"] == 1
    assert calls["symbols"] == [mining_request["symbols"]]


# --- generation progress --------------------------------------------------

def test_generation_progress_maps_onto_the_task_range(monkeypatch):
    from quant.services.factor_mining import get_default_task_manager

    manager = get_default_task_manager()
    task_id = manager.create_task({})
    report = routes._generation_progress_reporter(manager, task_id)
    report(0, 4)
    first = manager.get_task(task_id).progress
    assert 0.3 < first < 0.5
    report(3, 4)
    assert manager.get_task(task_id).progress == pytest.approx(0.95)


def test_generation_progress_quantises_repeated_updates(monkeypatch):
    from quant.services.factor_mining import get_default_task_manager

    manager = get_default_task_manager()
    task_id = manager.create_task({})
    written: list[float] = []
    original = manager.update_task

    def _spy(*args, **kwargs):
        written.append(kwargs.get("progress"))
        return original(*args, **kwargs)

    monkeypatch.setattr(manager, "update_task", _spy)
    report = routes._generation_progress_reporter(manager, task_id)
    for generation in range(100):
        report(generation, 100)

    assert written == sorted(written), "progress must never go backwards"
    assert len(written) < 100, "identical percentages must not be rewritten"
    assert written[-1] == pytest.approx(0.95)


def test_generation_progress_survives_a_missing_total(monkeypatch):
    from quant.services.factor_mining import get_default_task_manager

    manager = get_default_task_manager()
    task_id = manager.create_task({})
    report = routes._generation_progress_reporter(manager, task_id)
    report(0, 0)          # a caller with no generation budget must not crash
    assert manager.get_task(task_id).progress == pytest.approx(0.95)
