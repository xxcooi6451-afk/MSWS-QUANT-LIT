"""Run and record the immutable-snapshot GP mining HTTP smoke.

The fixture is deterministic, but every downstream step is real: snapshot
checksum verification, raw panel construction, HTTP POST/GET, GP evaluation,
task persistence, and reproducibility checks. No network provider is called.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deploy import http_factor_post_routes as post_routes  # noqa: E402
from deploy import http_factor_routes as get_routes  # noqa: E402
from deploy.http_get_routes import GetRouteMixin  # noqa: E402
from deploy.http_post_routes import PostRouteMixin  # noqa: E402
from quant.common.reproducibility import build_manifest, save_manifest  # noqa: E402
from quant.data import snapshot as snapshot_module  # noqa: E402
from quant.data.snapshot import SnapshotManager  # noqa: E402
from quant.services.factor_mining import MiningTaskManager  # noqa: E402

SYMBOLS = [f"S{index:02d}" for index in range(12)]
FIELDS = ("open", "high", "low", "close", "volume", "vwap", "turnover")


def create_snapshot(root: Path) -> str:
    source = root / "source"
    (source / "market").mkdir(parents=True)
    (source / "meta").mkdir()
    dates = pd.bdate_range("2024-01-02", periods=70)
    with (source / "market" / "daily.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "code", *FIELDS])
        writer.writeheader()
        for day_index, day in enumerate(dates):
            for asset_index, symbol in enumerate(SYMBOLS):
                close = 10.0 + asset_index * 5 + day_index * 0.1
                writer.writerow(
                    {
                        "date": day.date().isoformat(),
                        "code": symbol,
                        "open": close - 0.05,
                        "high": close + 0.2,
                        "low": close - 0.2,
                        "close": close,
                        "volume": 1000 + day_index * 10 + asset_index,
                        "vwap": close + 0.03,
                        "turnover": 0.01 + asset_index * 0.001,
                    }
                )
    with (source / "meta" / "security.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["code", "name", "listing_date", "delisting_date", "exchange"],
        )
        writer.writeheader()
        for symbol in SYMBOLS:
            writer.writerow({"code": symbol, "name": symbol})
    SnapshotManager(root=root / "snapshots").create(
        snapshot_id="SNAP-MINING-HTTP-V1",
        source_dir=source,
        dataset_name="mining-http-smoke",
        dataset_version="v1",
        effective_start=dates[0].date().isoformat(),
        effective_end=dates[-1].date().isoformat(),
    )
    return dates[-1].date().isoformat()


class MiningHandler(PostRouteMixin, GetRouteMixin, BaseHTTPRequestHandler):
    def _json(self, payload, code=200):
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, message="not found"):
        self._json({"error": message}, code)

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        self._request_body = json.loads(self.rfile.read(length) or b"{}")
        self._body = lambda: self._request_body
        return self._dispatch_post_route(SimpleNamespace(), path)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/factors/mine/status":
            return self._handle_factor_mine_status(parsed)
        self._err(404)
        return None

    def log_message(self, *args):
        pass


def call(base_url: str, path: str, payload=None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        base_url + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if data is None else "POST",
    )
    with urlopen(request, timeout=180) as response:
        return json.load(response)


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
    manager = MiningTaskManager(storage_path=output / "http_tasks.json")
    post_routes.get_default_task_manager = lambda: manager
    get_routes.get_default_task_manager = lambda: manager
    original_config = PostRouteMixin._gp_v2_config
    run_ids = iter(("sync", "async"))

    def isolated_config(request):
        run_id = next(run_ids)
        config = original_config(request)
        config.db_path = str(output / f"factors_{run_id}.db")
        config.results_dir = str(output / f"results_{run_id}")
        config.enable_checkpoint = False
        config.resume = False
        config.extended_metrics = False
        return config

    PostRouteMixin._gp_v2_config = staticmethod(isolated_config)
    payload = {
        "engine": "gp_v2",
        "symbols": SYMBOLS,
        "snapshot_id": "SNAP-MINING-HTTP-V1",
        "as_of": as_of,
        "universe_id": "HTTP-SMOKE-UNIVERSE-V1",
        "days": 120,
        "forward_days": 1,
        "random_state": 17,
        "population_size": 20,
        "max_generations": 5,
        "max_depth": 2,
        "n_jobs": 1,
        "max_factors": 2,
    }

    server = ThreadingHTTPServer(("127.0.0.1", 0), MiningHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        sync_response = call(base_url, "/api/factors/mine", payload)
        submitted = call(base_url, "/api/factors/mine", {**payload, "async": True})
        task_id = submitted["task_id"]
        deadline = time.time() + 180
        while True:
            async_status = call(base_url, f"/api/factors/mine/status?id={task_id}")
            if async_status["status"] in ("completed", "failed"):
                break
            if time.time() >= deadline:
                raise TimeoutError(f"asynchronous mining timed out: {async_status}")
            time.sleep(0.05)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    if not sync_response.get("ok"):
        raise RuntimeError(f"synchronous mining failed: {sync_response}")
    if async_status["status"] != "completed":
        raise RuntimeError(f"asynchronous mining failed: {async_status}")
    async_response = async_status["result"]
    fingerprint = sync_response["data_provenance"]["data_fingerprint"]
    assert sync_response["validation_mode"] == "panel_rank_ic"
    assert async_response["validation_mode"] == "panel_rank_ic"
    assert async_response["data_provenance"]["data_fingerprint"] == fingerprint

    task_manifests = {}
    for run_id in ("sync", "async"):
        paths = list((output / f"results_{run_id}").glob("task_*.json"))
        if len(paths) != 1:
            raise RuntimeError(f"expected one {run_id} task manifest, got {paths}")
        task_manifests[run_id] = json.loads(paths[0].read_text(encoding="utf-8"))
    assert (
        task_manifests["sync"]["discovered_factors"]
        == task_manifests["async"]["discovered_factors"]
    )

    manifest = build_manifest(
        "snapshot_factor_mining_http_smoke",
        seed=payload["random_state"],
        inputs={"data_fingerprint": fingerprint},
        params=payload,
        artifacts=[
            "http_smoke.json",
            "http_tasks.json",
            "results_sync",
            "results_async",
        ],
        run_id="snapshot-http-repro-17",
    )
    save_manifest(manifest, output / "run_manifest.json")
    report = {
        "ok": True,
        "transport": "real_loopback_http",
        "base_url": base_url,
        "request": payload,
        "sync_response": sync_response,
        "async_submission": submitted,
        "async_status": async_status,
        "task_manifests": {
            key: {
                "task_id": value["task_id"],
                "status": value["status"],
                "discovered_factors": value["discovered_factors"],
                "trial_ledger": value["metadata"]["trial_ledger"],
                "data_provenance": value["metadata"]["data_provenance"],
            }
            for key, value in task_manifests.items()
        },
        "run_manifest": str(output / "run_manifest.json"),
        "reproducible": True,
        "external_market_data": False,
    }
    (output / "http_smoke.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "ok": True,
                "output_dir": str(output),
                "data_fingerprint": fingerprint,
                "sync_task_id": sync_response["task_id"],
                "async_task_id": task_id,
                "discovered_factors": task_manifests["sync"]["discovered_factors"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
