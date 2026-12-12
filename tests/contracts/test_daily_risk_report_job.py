"""Daily risk-report cron job: CLI entry, persistence and breach alerting."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from deploy.daily_risk_report import (
    build_alert_manager,
    load_returns_csv,
    main,
    run_daily_risk_job,
)
from quant.risk.daily_report import RiskDailyReport


@pytest.fixture()
def workdir():
    root = Path(__file__).resolve().parent / "_risk_job_tmp"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _returns(n: int = 300, seed: int = 5) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0003, 0.012, n))


def test_load_returns_csv_reads_named_column(workdir):
    csv = workdir / "ret.csv"
    csv.write_text("date,return\n2026-01-01,0.01\n2026-01-02,-0.02\n", encoding="utf-8")
    series = load_returns_csv(csv)
    assert list(series) == [0.01, -0.02]

    csv2 = workdir / "ret2.csv"
    csv2.write_text("date,pnl\n2026-01-01,0.01\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_returns_csv(csv2)


def test_build_alert_manager_empty_and_console():
    assert build_alert_manager(None) is None
    assert build_alert_manager([]) is None
    manager = build_alert_manager(["console"])
    assert manager is not None
    assert manager.channels[0].name == "console"


def test_build_alert_manager_unknown_channel_raises():
    with pytest.raises(ValueError, match="unknown alert channel"):
        build_alert_manager(["nope"])


def test_report_within_limit_exit_zero_and_writes_files(workdir):
    code, doc = run_daily_risk_job(
        returns=_returns(),
        portfolio_value=500_000.0,
        out_dir=workdir,
        as_of="2026-11-12",
    )
    assert code == 0
    assert doc["breaches"] == []
    assert doc["alert_dispatched"] == 0
    assert (workdir / "20261112.json").exists()
    assert (workdir / "20261112.md").exists()


def test_report_breach_exit_one_and_dispatches(workdir):
    manager = build_alert_manager(["console"])
    code, doc = run_daily_risk_job(
        returns=_returns(),
        var_limit=0.0,  # any positive VaR breaches
        out_dir=workdir,
        manager=manager,
        as_of="2026-11-12",
    )
    assert code == 1
    assert doc["breaches"]
    assert doc["alert_dispatched"] == 1
    assert manager.channels[0].sent[0].body == doc["breaches"][0]

    stored = json.loads((workdir / "20261112.json").read_text(encoding="utf-8"))
    assert stored["breaches"] == doc["breaches"]


def test_webhook_transport_is_injected_not_called(workdir):
    sent: list[dict] = []

    def fake_transport(url, payload):
        sent.append({"url": url, "payload": payload})
        return True

    manager = build_alert_manager(
        ["webhook"],
        env={"VIBE_ALERT_WEBHOOK_URL": "https://example.test/hook"},
        transport=fake_transport,
    )
    code, doc = run_daily_risk_job(
        returns=_returns(),
        var_limit=0.0,
        out_dir=workdir,
        manager=manager,
    )
    assert code == 1
    assert doc["alert_dispatched"] == 1
    assert sent[0]["url"] == "https://example.test/hook"
    assert sent[0]["payload"]["severity"] == "critical"


def test_main_end_to_end(workdir, capsys):
    csv = workdir / "ret.csv"
    pd.DataFrame({"return": _returns()}).to_csv(csv, index=False)

    code = main(
        [
            "--returns-csv", str(csv),
            "--var-limit", "0.0",
            "--out", str(workdir / "out"),
            "--alert-channel", "console",
            "--as-of", "2026-11-12",
        ]
    )
    assert code == 1
    out = capsys.readouterr().out
    assert "[risk] 2026-11-12" in out
    assert "BREACH" in out
    assert (workdir / "out" / "20261112.json").exists()


def test_run_job_requires_observations(workdir):
    with pytest.raises(ValueError):
        run_daily_risk_job(returns=pd.Series(dtype=float), out_dir=workdir)


def test_risk_report_dataclass_roundtrip():
    report = RiskDailyReport(
        as_of="2026-11-12",
        portfolio_value=1.0,
        var={"0.95": 0.02},
    )
    assert report.worst_var == 0.02
    assert report.to_dict()["as_of"] == "2026-11-12"
