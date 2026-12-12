"""Tests for the mined-factor library -> catalog adapter."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import contextlib

from quant.factors.mining.factor_library import (
    FactorCategory,
    FactorFormula,
    FactorLineage,
    FactorMetrics,
    FactorParams,
    FactorRecord,
    FactorStorage,
)
from quant.services import factor_library_adapter as adapter

_WS_TMP = Path(__file__).resolve().parents[3] / ".test_artifacts"
_counter = {"n": 0}


def _fresh_db() -> str:
    _WS_TMP.mkdir(parents=True, exist_ok=True)
    _counter["n"] += 1
    return str(_WS_TMP / ("adapter_%d.db" % _counter["n"]))


def _cleanup(db: str):
    for suffix in ("", "-wal", "-shm"):
        p = Path(db + suffix)
        if p.exists():
            with contextlib.suppress(OSError):
                p.unlink()


def _seed(db: str, name="mined_mom", icir=0.62,
          expression="(neg (ts_mean_10 close))"):
    storage = FactorStorage(db)
    rec = FactorRecord(
        name=name,
        category=FactorCategory.MOMENTUM,
        formula=FactorFormula(
            expression=expression,
            latex=r"-\mathrm{MA}_{10}(C)",
            code="def factor_mom(data):\n    return data['close']",
        ),
        params=FactorParams(template_name="gp_v2"),
        lineage=FactorLineage(source="gp_v2"),
        metrics=FactorMetrics(icir=icir, stability=0.81, p_value=0.002,
                              decay_auc=0.7, turnover=0.25,
                              composite_score=min(abs(icir), 0.95),
                              grade="A"),
    )
    rec.update_status()
    storage.save(rec)
    storage.close()
    return rec


def test_list_mined_factors_empty_when_no_db():
    missing = str(_WS_TMP / "definitely_missing.db")
    assert adapter.list_mined_factors(db_path=missing) == []
    assert adapter.available(db_path=missing) is False


def test_list_mined_factors_catalog_format():
    db = _fresh_db()
    try:
        _seed(db)
        rows = adapter.list_mined_factors(db_path=db)
        assert len(rows) == 1
        row = rows[0]
        # Catalog-compatible keys
        for key in ["id", "name", "category", "formula", "metrics",
                    "effectiveness", "generated"]:
            assert key in row
        assert row["category"] == "mined"
        assert row["id"].startswith("gp_v2/")
        assert row["formula"] == "(neg (ts_mean_10 close))"
        assert row["metrics"]["icir"] == 0.62
        assert row["generated"] is True
    finally:
        _cleanup(db)


def test_get_mined_factor_by_full_and_bare_id():
    db = _fresh_db()
    try:
        rec = _seed(db)
        d1 = adapter.get_mined_factor("gp_v2/" + rec.factor_id, db_path=db)
        d2 = adapter.get_mined_factor(rec.factor_id, db_path=db)
        assert d1 is not None and d2 is not None
        assert d1["name"] == "mined_mom"
        assert d1["code"].startswith("def factor_mom")
        assert "metrics_detail" in d1
    finally:
        _cleanup(db)


def test_mined_leaderboard():
    db = _fresh_db()
    try:
        _seed(db, name="a", icir=0.2,
              expression="(neg (ts_mean_5 close))")
        _seed(db, name="b", icir=0.9,
              expression="(neg (ts_mean_20 close))")
        lb = adapter.mined_leaderboard(limit=10, db_path=db)
        assert lb["count"] == 2
        # Highest ICIR should rank first by composite score
        assert lb["factors"][0]["name"] == "b"
    finally:
        _cleanup(db)


def test_library_stats_available_flag():
    db = _fresh_db()
    try:
        _seed(db)
        stats = adapter.library_stats(db_path=db)
        assert stats["available"] is True
        assert stats["total"] == 1
    finally:
        _cleanup(db)


def test_catalog_service_surfaces_mined_factors():
    from quant.services import factor_catalog

    db = _fresh_db()
    try:
        _seed(db)
        # Patch the adapter's default path for this call
        orig = adapter.DEFAULT_DB_PATH
        adapter.DEFAULT_DB_PATH = db
        try:
            cat = factor_catalog.list_factor_catalog(category="mined")
            mined = [f for f in cat["factors"] if f.get("category") == "mined"]
            assert len(mined) == 1
            assert "mined" in cat["categories"]
        finally:
            adapter.DEFAULT_DB_PATH = orig
    finally:
        _cleanup(db)


def test_catalog_detail_falls_back_to_mined():
    from quant.services import factor_catalog

    db = _fresh_db()
    try:
        rec = _seed(db)
        orig = adapter.DEFAULT_DB_PATH
        adapter.DEFAULT_DB_PATH = db
        try:
            detail = factor_catalog.factor_detail("gp_v2/" + rec.factor_id)
            assert detail["name"] == "mined_mom"
        finally:
            adapter.DEFAULT_DB_PATH = orig
    finally:
        _cleanup(db)


# --- Dual-write from the legacy mining path ---

def test_mirror_factor_writes_into_library():
    db = _fresh_db()
    try:
        fid = adapter.mirror_factor(
            name="legacy_mom_20",
            formula="ts_rank(close, 20)",
            metrics={"ic_mean": 0.03, "icir": 0.42, "t_stat": 2.1,
                     "p_value": 0.03, "turnover": 0.3,
                     "composite_score": 0.55},
            code="def compute(panel): return panel.close",
            effectiveness="strong",
            source="generated",
            db_path=db,
        )
        assert fid
        rows = adapter.list_mined_factors(db_path=db)
        assert len(rows) == 1
        row = rows[0]
        assert row["name"] == "legacy_mom_20"
        assert row["formula"] == "ts_rank(close, 20)"
        assert row["status"] == "strong"
        assert row["source"] == "generated"
        assert row["metrics"]["icir"] == 0.42
    finally:
        _cleanup(db)


def test_mirror_factor_maps_effectiveness_to_status():
    db = _fresh_db()
    try:
        for label, _expected in (("watch", "weak"), ("invalid", "failed"),
                                ("strong", "strong")):
            adapter.mirror_factor(
                name="f_" + label,
                formula="ts_rank(close, %d)" % len(label),
                effectiveness=label,
                db_path=db,
            )
        rows = {r["name"]: r["status"]
                for r in adapter.list_mined_factors(db_path=db)}
        assert rows["f_watch"] == "weak"
        assert rows["f_invalid"] == "failed"
        assert rows["f_strong"] == "strong"
    finally:
        _cleanup(db)


def test_mirror_factor_respects_switch(monkeypatch):
    db = _fresh_db()
    try:
        monkeypatch.setattr(adapter, "DUAL_WRITE_ENABLED", False)
        fid = adapter.mirror_factor(
            name="disabled", formula="close", db_path=db)
        assert fid is None
    finally:
        _cleanup(db)


def test_mirror_factor_never_raises_on_bad_input():
    # Empty formula -> None, no exception
    assert adapter.mirror_factor(name="x", formula="") is None


def test_legacy_mining_save_path_invokes_mirror():
    """The legacy save routine must call mirror_factor (source-level guard)."""
    src = (Path(__file__).resolve().parents[3]
           / "quant" / "services" / "factor_mining.py").read_text(
        encoding="utf-8")
    assert "mirror_factor(" in src
    assert "factor_library_adapter" in src


def test_legacy_mining_mirror_is_scoped_to_root(tmp_path):
    """Dual-write must follow the mining root, not the global library."""
    from quant.services.factor_mining import mine_generated_factors
    from tests.contracts.test_factor_mining_service import _signal_panel

    root = tmp_path / "store"
    root.mkdir()
    panel, fwd = _signal_panel()
    mine_generated_factors(
        panel, fwd, max_factors=2, min_icir=0.15, max_pair_corr=1.0,
        window_step=20, root=str(root))

    scoped = root / "factor_library.db"
    assert scoped.exists(), "expected a root-scoped library db"
    rows = adapter.list_mined_factors(db_path=str(scoped))
    assert len(rows) >= 1
    assert all(r["source"] == "generated" for r in rows)
