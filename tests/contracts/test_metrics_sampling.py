from quant.common import metrics
from quant.common.metrics import Histogram


class _DeterministicRandom:
    def __init__(self, values):
        self._values = list(values)
        self._index = 0

    def randrange(self, _bound: int) -> int:
        value = self._values[self._index]
        self._index += 1
        return value


def test_histogram_keeps_all_samples_until_limit():
    histogram = Histogram(max_samples=3)

    for value in (1.0, 2.0, 3.0):
        histogram.observe(value)

    assert histogram.samples == [1.0, 2.0, 3.0]
    assert histogram.percentiles() == {"p50": 2.0, "p95": 3.0, "p99": 3.0, "count": 3}


def test_histogram_uses_reservoir_replacement_after_limit(monkeypatch):
    monkeypatch.setattr(
        metrics,
        "random",
        _DeterministicRandom([3, 0]),
    )
    histogram = Histogram(max_samples=3)

    for value in (1.0, 2.0, 3.0, 4.0, 5.0):
        histogram.observe(value)

    assert histogram.samples == [5.0, 2.0, 3.0]
    assert histogram.percentiles() == {"p50": 3.0, "p95": 5.0, "p99": 5.0, "count": 5}
