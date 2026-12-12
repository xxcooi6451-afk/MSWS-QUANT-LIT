"""Offline behavior contracts for the daily sector merge pipeline."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from home import merge_daily


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _install_tree(monkeypatch, tmp_path: Path, main_csv: Path | None = None) -> Path:
    sectors = tmp_path / "sectors"
    history = sectors / "history"
    daily = history / "daily"
    daily.mkdir(parents=True, exist_ok=True)

    main_path = main_csv or history / "sector_history_all.csv"
    main_path.parent.mkdir(parents=True, exist_ok=True)
    with main_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(merge_daily.FIELDS)
        writer.writerow([
            "2026-10-04", "BK0001", "银行龙头", "行业",
            "1.20", "100.0", "2.0", "8", "2", "10.0", "0.10",
            "5.0", "0.05", "4.0", "0.04", "3.0", "0.03", "2.0", "0.02",
            "领导股", "3.21",
        ])

    _write_json(sectors / "status.json", {
        "ok": True,
        "trade_date": "2026-10-05",
        "l1_count": 2,
        "l2_count": 2,
        "l3_count": 2,
    })

    monkeypatch.setattr(merge_daily, "BASE", str(sectors))
    monkeypatch.setattr(merge_daily, "HIST", str(history))
    monkeypatch.setattr(merge_daily, "DAILY", str(daily))
    monkeypatch.setattr(merge_daily, "MAIN_CSV", str(main_path))
    monkeypatch.setattr(merge_daily, "STATUS_FP", str(sectors / "status.json"))
    monkeypatch.setattr(
        merge_daily,
        "PENDING_FP",
        str(history / "_merge_daily_pending.json"),
    )
    return sectors


def _add_download(
    sectors: Path,
    *,
    trade_date: str = "2026-10-05",
    filename_date: str = "20261005",
    items: list[dict] | None = None,
) -> None:
    _write_json(sectors / f"industry_{filename_date}.json", {
        "trade_date": trade_date,
        "items": items if items is not None else [
            {
                "code": "BK0001", "name": "银行龙头", "pct": 1.5,
                "amount": 120.0, "turnover": 2.0, "up_count": 9,
                "down_count": 1, "net_inflow": 12.0, "inflow_ratio": 0.1,
                "super_inflow": 6.0, "super_ratio": 0.05,
                "big_inflow": 5.0, "big_ratio": 0.04,
                "mid_inflow": 4.0, "mid_ratio": 0.03,
                "small_inflow": 3.0, "small_ratio": 0.02,
                "lead_stock": "领导股", "lead_pct": 4.32,
            },
            {
                "code": "BK0002", "name": "新板块", "pct": 2.5,
                "amount": 80.0, "turnover": 1.5, "up_count": 7,
                "down_count": 3, "net_inflow": 8.0, "inflow_ratio": 0.1,
                "super_inflow": 4.0, "super_ratio": 0.05,
                "big_inflow": 3.0, "big_ratio": 0.04,
                "mid_inflow": 2.0, "mid_ratio": 0.03,
                "small_inflow": 1.0, "small_ratio": 0.02,
                "lead_stock": "新股", "lead_pct": 6.5,
            },
        ],
    })


def _rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def test_dry_run_reports_gap_without_writing(monkeypatch, tmp_path, capsys):
    sectors = _install_tree(monkeypatch, tmp_path)
    _add_download(sectors)
    main_csv = Path(merge_daily.MAIN_CSV)
    before = main_csv.read_bytes()
    monkeypatch.setattr(sys, "argv", ["merge_daily.py"])

    merge_daily.main()
    output = capsys.readouterr().out

    assert "1 个交易日待写入" in output
    assert main_csv.read_bytes() == before
    assert not (Path(merge_daily.DAILY) / "20261005.json").exists()
    assert not Path(merge_daily.PENDING_FP).exists()
    assert not list(Path(merge_daily.HIST).glob("sector_history_all_backup_*.csv"))


def test_apply_appends_missing_rows_and_writes_daily(monkeypatch, tmp_path):
    sectors = _install_tree(monkeypatch, tmp_path)
    _add_download(sectors)
    monkeypatch.setattr(sys, "argv", ["merge_daily.py", "--apply", "--no-backup"])

    merge_daily.main()

    rows = _rows(Path(merge_daily.MAIN_CSV))
    assert len(rows) == 4
    assert rows[2][:4] == ["2026-10-05", "BK0001", "银行龙头", "行业"]
    assert rows[3][:4] == ["2026-10-05", "BK0002", "新板块", "行业"]
    assert not Path(merge_daily.PENDING_FP).exists()
    assert not list(Path(merge_daily.HIST).glob("sector_history_all_backup_*.csv"))

    daily = json.loads(
        (Path(merge_daily.DAILY) / "20261005.json").read_text(encoding="utf-8")
    )
    assert daily["trade_date"] == "2026-10-05"
    assert {item["code"] for item in daily["items"]} == {"BK0001", "BK0002"}
    assert daily["items"][0]["code"] == "BK0002"


def test_apply_is_idempotent_on_second_run(monkeypatch, tmp_path):
    sectors = _install_tree(monkeypatch, tmp_path)
    _add_download(sectors)
    monkeypatch.setattr(sys, "argv", ["merge_daily.py", "--apply", "--no-backup"])
    merge_daily.main()
    main_csv = Path(merge_daily.MAIN_CSV)
    daily_fp = Path(merge_daily.DAILY) / "20261005.json"
    before_csv = main_csv.read_bytes()
    before_daily = daily_fp.read_bytes()

    merge_daily.main()

    assert main_csv.read_bytes() == before_csv
    assert daily_fp.read_bytes() == before_daily
    assert not Path(merge_daily.PENDING_FP).exists()


def test_zero_guard_rejects_degraded_day_without_force(monkeypatch, tmp_path, capsys):
    sectors = _install_tree(monkeypatch, tmp_path)
    _add_download(sectors, items=[{
        "code": "BK0003", "name": "全零板块", "pct": 0.0,
        "amount": 0.0, "net_inflow": 0.0,
    }])
    main_csv = Path(merge_daily.MAIN_CSV)
    before = main_csv.read_bytes()
    monkeypatch.setattr(sys, "argv", ["merge_daily.py", "--apply", "--no-backup"])

    merge_daily.main()
    output = capsys.readouterr().out

    assert "全零护栏触发" in output
    assert "拒绝" in output
    assert main_csv.read_bytes() == before
    assert not (Path(merge_daily.DAILY) / "20261005.json").exists()
    assert not Path(merge_daily.PENDING_FP).exists()


def test_apply_rejects_malformed_main_csv(monkeypatch, tmp_path):
    sectors = _install_tree(monkeypatch, tmp_path)
    malformed = Path(merge_daily.MAIN_CSV)
    malformed.write_text(
        "date,code,name,type\n2026-10-04,BK0001,银行龙头,行业,extra\n",
        encoding="utf-8-sig",
    )
    _add_download(sectors)
    monkeypatch.setattr(sys, "argv", ["merge_daily.py", "--apply", "--no-backup"])

    with pytest.raises(SystemExit) as excinfo:
        merge_daily.main()

    assert excinfo.value.code == 1
    assert malformed.read_text(encoding="utf-8-sig").count("BK0002") == 0
    assert not Path(merge_daily.PENDING_FP).exists()


def test_delisted_boards_after_cutoff_are_excluded(monkeypatch, tmp_path):
    sectors = _install_tree(monkeypatch, tmp_path)
    _add_download(sectors, items=[
        {"code": "BK0427", "name": "已下线", "pct": 1.0, "amount": 10.0,
         "net_inflow": 1.0},
        {"code": "BK0999", "name": "有效新板块", "pct": 2.0, "amount": 20.0,
         "net_inflow": 2.0},
    ])
    monkeypatch.setattr(sys, "argv", ["merge_daily.py", "--apply", "--no-backup"])

    merge_daily.main()

    rows = _rows(Path(merge_daily.MAIN_CSV))
    appended = [row for row in rows if row[0] == "2026-10-05"]
    assert [row[1] for row in appended] == ["BK0999"]


def test_download_trade_date_overrides_filename_date(monkeypatch, tmp_path):
    sectors = _install_tree(monkeypatch, tmp_path)
    _add_download(
        sectors,
        trade_date="2026-10-05",
        filename_date="20260930",
        items=[{"code": "BK0004", "name": "按内容归并", "pct": 1.0,
                "amount": 10.0, "net_inflow": 1.0}],
    )
    monkeypatch.setattr(sys, "argv", ["merge_daily.py", "--apply", "--no-backup"])

    merge_daily.main()

    rows = _rows(Path(merge_daily.MAIN_CSV))
    assert rows[-1][0] == "2026-10-05"
    assert (Path(merge_daily.DAILY) / "20261005.json").exists()
