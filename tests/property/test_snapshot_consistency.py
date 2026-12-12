"""Plan 2.5: Hypothesis properties for data-snapshot integrity.

For any dataset a snapshot must be:

* verifiable right after ``create`` (``verify`` returns True);
* tamper-evident — any byte change makes ``verify`` raise ``SnapshotError``;
* immutable — re-creating an existing ``snapshot_id`` is refused.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest

hypothesis = pytest.importorskip("hypothesis", reason="pip install hypothesis")

from hypothesis import HealthCheck, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from quant.common.errors import SnapshotError  # noqa: E402
from quant.data.snapshot import SnapshotManager  # noqa: E402

_SETTINGS = settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

_WORKSPACE = Path(__file__).resolve().parent


@given(
    closes=st.lists(
        st.floats(min_value=1.0, max_value=1000.0, allow_nan=False),
        min_size=1,
        max_size=6,
    ),
    extra=st.dictionaries(
        keys=st.text(alphabet="abc", min_size=1, max_size=4),
        values=st.text(min_size=0, max_size=20),
        max_size=3,
    ),
)
@_SETTINGS
def test_snapshot_is_verifiable_tamper_evident_and_immutable(closes, extra):
    work = _WORKSPACE / f"_snap_tmp_{uuid.uuid4().hex}"
    source = work / "src"
    market = source / "market"
    market.mkdir(parents=True)
    try:
        rows = ["datetime,open,high,low,close,volume"]
        rows += [
            f"2026-11-{index + 1:02d},{close},{close},{close},{close},1000"
            for index, close in enumerate(closes)
        ]
        (market / "daily.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        for name, body in extra.items():
            (market / f"{name}.txt").write_text(body, encoding="utf-8")

        manager = SnapshotManager(root=work / "snapshots")
        manager.create("SNAP-1", source, granularity="1d")
        assert manager.verify("SNAP-1") is True

        # Tamper with a copied file -> verification must fail loudly.
        target = manager.path("SNAP-1") / "market" / "daily.csv"
        target.write_text(target.read_text(encoding="utf-8") + "x", encoding="utf-8")
        with pytest.raises(SnapshotError):
            manager.verify("SNAP-1")

        # Snapshots are immutable: the same id cannot be re-created.
        with pytest.raises(SnapshotError):
            manager.create("SNAP-1", source, granularity="1d")
    finally:
        shutil.rmtree(work, ignore_errors=True)
