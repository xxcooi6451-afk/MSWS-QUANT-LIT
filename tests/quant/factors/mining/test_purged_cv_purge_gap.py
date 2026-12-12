"""Regression: purge larger than embargo must still remove post-test rows."""
from __future__ import annotations

from quant.factors.mining.purged_cv import get_purged_kfold_indices


def test_post_test_purge_is_not_limited_by_embargo() -> None:
    n_samples = 100
    n_splits = 5
    purge = 20
    folds = get_purged_kfold_indices(
        n_samples,
        n_splits=n_splits,
        embargo_pct=0.0,
        purge_pct=purge / n_samples,
    )
    assert folds
    for train, test in folds:
        test_end = int(max(test)) + 1
        post_test_purge = set(
            range(test_end, min(n_samples, test_end + purge))
        )
        assert not ({int(i) for i in train} & post_test_purge)
