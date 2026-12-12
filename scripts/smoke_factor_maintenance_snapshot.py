"""Replay two maintenance cycles from an immutable seven-field snapshot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy.http_factor_post_routes import FactorPostRouteMixin  # noqa: E402
from quant.common.reproducibility import build_manifest, save_manifest  # noqa: E402
from quant.data import snapshot as snapshot_module  # noqa: E402
from quant.factors.mining.factor_library.auto_mining import (  # noqa: E402
    AutoMiningPipeline,
    MiningConfig,
)
from quant.factors.mining.factor_library.models import (  # noqa: E402
    FactorFormula,
    FactorMetrics,
    FactorRecord,
)
from scripts.smoke_factor_mining_snapshot import SYMBOLS, create_snapshot  # noqa: E402


def _window(panel, forward_returns, start=0, stop=None):
    sliced_panel = {
        name: frame.iloc[start:stop].copy() for name, frame in panel.items()
    }
    return sliced_panel, forward_returns.iloc[start:stop].copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise SystemExit("output-dir must be empty so runs cannot be overwritten")

    as_of = create_snapshot(output)
    snapshot_module.DEFAULT_SNAPSHOT_ROOT = output / "snapshots"
    request = {
        "symbols": SYMBOLS,
        "snapshot_id": "SNAP-MINING-HTTP-V1",
        "as_of": as_of,
        "universe_id": "HTTP-SMOKE-UNIVERSE-V1",
        "days": 120,
        "forward_days": 1,
    }
    panel, forward_returns, error = FactorPostRouteMixin._load_mining_panel(request)
    if error:
        raise RuntimeError(error)
    provenance = dict(request["data_provenance"])

    pipeline = AutoMiningPipeline(
        MiningConfig(
            db_path=str(output / "maintenance.db"),
            results_dir=str(output / "results"),
            revalidate_interval_days=0,
            forward_days=1,
            extended_metrics=False,
        )
    )
    try:
        pipeline.storage.save(
            FactorRecord(
                factor_id="snapshot_maintenance",
                name="snapshot maintenance",
                formula=FactorFormula(expression="(neg (ts_mean_5 close))"),
                metrics=FactorMetrics(icir=0.6, stability=0.8, p_value=0.001),
            )
        )
        first_panel, first_forward = _window(panel, forward_returns, stop=-10)
        first = pipeline.run_maintenance(first_panel, first_forward, force=True)
        second = pipeline.run_maintenance(panel, forward_returns, force=True)
        record = pipeline.storage.get("snapshot_maintenance")
        persisted = pipeline.storage.list_metric_history("snapshot_maintenance")

        assert first.status == second.status == "completed"
        assert first.revalidated == second.revalidated == 1
        assert first.data_fingerprint != second.data_fingerprint
        assert record.validation_count == 2
        assert [row["metric_version"] for row in persisted] == [1, 2]
        assert all(
            row["provenance"]["validation_mode"] == "panel_rank_ic" for row in persisted
        )
    finally:
        pipeline.close()

    manifest = build_manifest(
        "snapshot_factor_maintenance_smoke",
        inputs={"source_data_fingerprint": provenance["data_fingerprint"]},
        params={
            "expression": "(neg (ts_mean_5 close))",
            "forward_days": 1,
            "windows": ["0:-10", "0:70"],
        },
        artifacts=["maintenance_smoke.json", "maintenance.db"],
        run_id="snapshot-maintenance-repro-v1",
    )
    save_manifest(manifest, output / "run_manifest.json")
    report = {
        "ok": True,
        "snapshot_id": request["snapshot_id"],
        "source_data_provenance": provenance,
        "first": first.to_dict(),
        "second": second.to_dict(),
        "metric_history": persisted,
        "run_manifest": str(output / "run_manifest.json"),
        "external_market_data": False,
    }
    (output / "maintenance_smoke.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "ok": True,
                "output_dir": str(output),
                "first_fingerprint": first.data_fingerprint,
                "second_fingerprint": second.data_fingerprint,
                "metric_versions": [row["metric_version"] for row in persisted],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
