"""THS 板块 K 线增量刷新的数据口径契约。"""
from __future__ import annotations

import csv
import json

from home import backfill_history


def test_parse_year_file_reads_amount_from_column_six():
    payload = {"data": "20260102,10,11,9,10.2,100,123.5,ignored"}

    rows = backfill_history._parse_year_file(payload)

    assert rows == [("20260102", 10.0, 10.2, 123.5)]


def test_incremental_refresh_uses_previous_year_close(monkeypatch, tmp_path):
    year = backfill_history.CUR_YEAR
    previous_year = year - 1
    responses = {
        ("881101", str(year)): {"data": f"{year}0102,10,11,9,11,100,222"},
        ("881101", str(previous_year)): {
            "data": f"{previous_year}1231,10,11,10,10,100,111"
        },
    }
    monkeypatch.setattr(backfill_history, "KLINE_CACHE", str(tmp_path))
    monkeypatch.setattr(
        backfill_history,
        "ths_get",
        lambda code, part, timeout=15: responses[(code, part)],
    )
    cache_path = tmp_path / "881101.json"
    cache_path.write_text(
        json.dumps({f"{previous_year}-12-31": [0.0, 111.0, 0.0]}),
        encoding="utf-8",
    )

    result = backfill_history.fetch_kline_ths("881101")

    assert result[f"{year}-01-02"] == (10.0, 222.0, 0.0)


def _full_history_responses(year):
    responses = {
        ("881101", "2019"): {"data": "20191231,10,11,9,10,100,100"},
        ("881101", "2020"): {
            "data": "20200102,10,11,9,11,100,111;20200103,10,11,9,12,100,222"
        },
    }
    for value in range(2021, year + 1):
        responses[("881101", str(value))] = None
    return responses


def test_full_history_fetch_uses_pre_beg_close_and_writes_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(backfill_history, "KLINE_CACHE", str(tmp_path))
    monkeypatch.setattr(backfill_history.time, "sleep", lambda seconds: None)
    responses = _full_history_responses(backfill_history.CUR_YEAR)
    monkeypatch.setattr(
        backfill_history,
        "ths_get",
        lambda code, part, timeout=15: responses[(code, part)],
    )

    result = backfill_history.fetch_kline_ths("881101")

    assert result == {
        "2020-01-02": (10.0, 111.0, 0.0),
        "2020-01-03": (9.0909, 222.0, 0.0),
    }
    cache = json.loads((tmp_path / "881101.json").read_text(encoding="utf-8"))
    assert {date: tuple(values) for date, values in cache.items()} == result


def test_empty_cache_falls_back_to_full_history(monkeypatch, tmp_path):
    monkeypatch.setattr(backfill_history, "KLINE_CACHE", str(tmp_path))
    monkeypatch.setattr(backfill_history.time, "sleep", lambda seconds: None)
    responses = _full_history_responses(backfill_history.CUR_YEAR)
    monkeypatch.setattr(
        backfill_history,
        "ths_get",
        lambda code, part, timeout=15: responses[(code, part)],
    )
    (tmp_path / "881101.json").write_text("{}", encoding="utf-8")

    result = backfill_history.fetch_kline_ths("881101")

    assert result["2020-01-03"] == (9.0909, 222.0, 0.0)


def test_current_cache_is_returned_without_network(monkeypatch, tmp_path):
    monkeypatch.setattr(backfill_history, "KLINE_CACHE", str(tmp_path))
    today = backfill_history.datetime.now().strftime("%Y-%m-%d")
    cached = {today: (1.0, 100.0, 0.0)}
    (tmp_path / "881101.json").write_text(json.dumps(cached), encoding="utf-8")

    def fail_fetch(*args, **kwargs):
        raise AssertionError("current cache must not trigger network fetch")

    monkeypatch.setattr(backfill_history, "ths_get", fail_fetch)

    result = backfill_history.fetch_kline_ths("881101")

    assert result == cached


def test_stale_cache_is_preserved_when_current_year_fetch_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(backfill_history, "KLINE_CACHE", str(tmp_path))
    cached = {"2020-01-02": (1.0, 100.0, 0.0)}
    cache_path = tmp_path / "881101.json"
    cache_path.write_text(json.dumps(cached), encoding="utf-8")
    before = cache_path.read_bytes()
    monkeypatch.setattr(
        backfill_history, "ths_get", lambda code, part, timeout=15: None
    )

    result = backfill_history.fetch_kline_ths("881101")

    assert result == cached
    assert cache_path.read_bytes() == before


def test_build_rebuild_row_merges_kline_and_flow():
    board = {"code": "B1", "name": "测试板块", "type": "行业"}
    klines = {"B1": {"2024-01-02": (1.2, 3400.0, 5.6)}}
    flow = {"B1": {"2024-01-02": {"net_inflow": 7.8, "lead_stock": "SH600000"}}}

    row = backfill_history._build_rebuild_row(
        "2024-01-02", board, klines, flow
    )

    assert row["date"] == "2024-01-02"
    assert row["pct"] == 1.2
    assert row["amount"] == 3400.0
    assert row["turnover"] == 5.6
    assert row["net_inflow"] == 7.8
    assert row["lead_stock"] == "SH600000"
    assert row["small_inflow"] == 0.0


def test_rebuild_scale_is_valid_rejects_date_and_row_shrink(monkeypatch, tmp_path):
    dates = [f"2024-01-{day:02d}" for day in range(1, 31)] + [
        f"2024-02-{day:02d}" for day in range(1, 21)
    ]
    boards = [{"code": f"B{i}", "name": f"板块{i}", "type": "行业"} for i in range(10)]
    old_csv = tmp_path / "old.csv"
    monkeypatch.setattr(backfill_history, "_count_csv_rows", lambda path: 1000)

    assert not backfill_history._rebuild_scale_is_valid([], boards, old_csv)
    assert not backfill_history._rebuild_scale_is_valid(dates, boards, old_csv)
    monkeypatch.setattr(backfill_history, "_count_csv_rows", lambda path: 500)
    assert backfill_history._rebuild_scale_is_valid(dates, boards, old_csv)


def test_write_rebuild_outputs_writes_csv_and_snapshots(tmp_path):
    dates = ["2024-01-01", "2024-01-02"]
    boards = [
        {"code": "B1", "name": "行业一", "type": "行业"},
        {"code": "B2", "name": "概念二", "type": "概念"},
    ]
    klines = {"B1": {"2024-01-01": (1.0, 200.0, 3.0)}}
    flow = {"B2": {"2024-01-02": {"net_inflow": 9.0}}}
    csv_path = tmp_path / "sector_history_all.csv"
    daily_dir = tmp_path / "daily"
    daily_dir.mkdir()

    row_count, daily = backfill_history._write_rebuild_outputs(
        csv_path, daily_dir, dates, boards, klines, flow
    )

    assert row_count == 4
    assert list(daily) == dates
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert rows[0]["amount"] == "200.0"
    snapshot = json.loads(
        (daily_dir / "20240102.json").read_text(encoding="utf-8")
    )
    assert snapshot["trade_date"] == "2024-01-02"
    assert len(snapshot["items"]) == 2
    assert snapshot["items"][1]["net_inflow"] == 9.0


def test_rebuild_csv_uses_offline_sources_end_to_end(monkeypatch, tmp_path):
    dates = [f"2024-01-{day:02d}" for day in range(1, 31)] + [
        f"2024-02-{day:02d}" for day in range(1, 21)
    ]
    boards = [
        {"code": f"B{i:02d}", "name": f"板块{i:02d}", "type": "行业"}
        for i in range(50)
    ]
    klines = {board["code"]: dict.fromkeys(dates, (1.0, 100.0, 0.0)) for board in boards}
    flow = {"B00": {dates[0]: {"net_inflow": 12.5}}}

    monkeypatch.setattr(backfill_history, "OUT_DIR", str(tmp_path))
    monkeypatch.setattr(backfill_history, "DAILY_DIR", str(tmp_path / "daily"))
    (tmp_path / "daily").mkdir()
    monkeypatch.setattr(backfill_history, "_confirm_rebuild", lambda assume_yes: True)
    monkeypatch.setattr(
        backfill_history, "fetch_industry_flow_all", lambda: flow
    )
    monkeypatch.setattr(backfill_history, "board_list", lambda flow_codes: boards)
    monkeypatch.setattr(backfill_history, "ths_catalog", dict)
    monkeypatch.setattr(
        backfill_history,
        "build_mapping",
        lambda boards, cat: ({board["code"]: board["code"] for board in boards}, []),
    )
    monkeypatch.setattr(
        backfill_history,
        "fetch_kline_ths",
        lambda ths_code: klines[ths_code],
    )

    assert backfill_history.rebuild_csv(assume_yes=True) == 0

    csv_path = tmp_path / "sector_history_all.csv"
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2500
    assert rows[0]["net_inflow"] == "12.5"
    assert len(list((tmp_path / "daily").glob("*.json"))) == 50
