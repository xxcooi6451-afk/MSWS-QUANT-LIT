"""deploy.theme_radar：评分与天梯加载（本地临时 CSV，零网络）。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import deploy.theme_radar as tr


def test_score_theme_bounds():
    s = tr._score_theme(
        overlap_count=3,
        zt_total=10,
        seal=8,
        height=3,
        total_height=12,
        pct=4.5,
        net_inflow=2e8,
        member_count=120,
    )
    assert 0 <= s <= 99
    wide = tr._score_theme(
        overlap_count=3,
        zt_total=10,
        seal=8,
        height=3,
        total_height=12,
        pct=4.5,
        net_inflow=2e8,
        member_count=900,
    )
    assert wide < s


def test_load_stock_ladder_from_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    path = tmp_path / "lianban_ladder_20261117.csv"
    fields = [
        "date",
        "lbts",
        "code",
        "name",
        "market",
        "board",
        "limit_pct",
        "close",
        "prev_close",
        "pct_chg",
        "limit_price",
        "board_type",
        "amount_wan",
        "float_mv_yi",
        "streak_chg_pct",
        "fde",
        "first_zt_time",
        "last_zt_time",
        "break_count",
        "theme",
        "source",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-17",
                "lbts": "2",
                "code": "000521",
                "name": "长虹美菱",
                "market": "sz",
                "board": "主板",
                "limit_pct": "10",
                "close": "4.74",
                "prev_close": "4.31",
                "pct_chg": "9.97",
                "limit_price": "4.74",
                "board_type": "换手板",
                "amount_wan": "100",
                "float_mv_yi": "40",
                "streak_chg_pct": "",
                "fde": "",
                "first_zt_time": "",
                "last_zt_time": "",
                "break_count": "0",
                "theme": "家电",
                "source": "lday",
            }
        )
    rows = tr.load_stock_ladder("20261117")
    assert len(rows) == 1
    assert rows[0]["code"] == "000521"
    assert rows[0]["lbts"] == 2
    assert rows[0]["theme"] == "家电"
    # amount 100万 / (40亿 × 100) = 0.025%
    assert rows[0]["turnover_pct"] == 0.025


def test_enrich_ladder_turnover_from_tdx_shares(monkeypatch):
    monkeypatch.setattr(tr, "_load_local_float_mv_map", lambda _force=False: {})
    monkeypatch.setattr(
        tr, "_load_tdx_float_shares", lambda _force=False: {"603960": 10000.0}
    )  # 1亿股 = 10000 万股
    rows = tr.enrich_ladder_turnover_local(
        [
            {
                "code": "603960",
                "name": "克来机电",
                "close": 22.51,
                "amount_wan": 132816.32,
                "float_mv_yi": None,
                "turnover_pct": None,
            }
        ]
    )
    assert rows[0]["float_mv_source"] == "tdx_base_dbf"
    # mv = 22.51 * 10000 / 10000 = 22.51 亿
    assert abs(float(rows[0]["float_mv_yi"]) - 22.51) < 1e-6
    assert float(rows[0]["turnover_pct"]) > 0


def test_backfill_fund_display_from_hist():
    rows = tr._backfill_fund_display_from_hist(
        [
            {
                "label": "AI营销",
                "fund_hit": False,
                "net_inflow": None,
                "net_inflow_hist": [None, 1.5e8, None],
                "large_force_inflow_hist": [None, 2e7],
            },
            {
                "label": "通信设备",
                "fund_hit": True,
                "net_inflow": 9e9,
                "net_inflow_hist": [1.0],
            },
            {
                # attach 产出 large_force_hist（无 _inflow 后缀）
                "label": "NFT",
                "fund_hit": False,
                "net_inflow": None,
                "net_inflow_hist": [None, None, -9.8e8],
                "large_force_hist": [None, 3e7],
            },
        ]
    )
    assert rows[0]["fund_hit"] is True
    assert rows[0]["fund_from_hist"] is True
    assert rows[0]["net_inflow"] == 1.5e8
    assert rows[1].get("fund_from_hist") is None
    assert rows[1]["net_inflow"] == 9e9
    assert rows[2]["fund_from_hist"] is True
    assert rows[2]["net_inflow"] == -9.8e8
    assert rows[2]["large_force_inflow"] == 3e7


def test_get_lianban_view_groups(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "file")
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))
    path = tmp_path / "lianban_ladder_latest.csv"
    fields = ["date", "lbts", "code", "name", "market", "theme", "amount_wan", "source"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-17",
                "lbts": "2",
                "code": "000521",
                "name": "A",
                "market": "sz",
                "theme": "",
                "amount_wan": "1",
                "source": "t",
            }
        )
        w.writerow(
            {
                "date": "2026-11-17",
                "lbts": "1",
                "code": "000707",
                "name": "B",
                "market": "sz",
                "theme": "",
                "amount_wan": "1",
                "source": "t",
            }
        )
    view = tr.get_lianban_view()
    assert view["ok"] is True
    assert view["zt_count"] == 2
    assert view["max_lbts"] == 2
    assert view["groups"][0]["lbts"] == 2


def test_get_pipeline_v2_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "file")
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))
    fields = [
        "date",
        "lbts",
        "code",
        "name",
        "market",
        "board",
        "board_type",
        "theme",
        "amount_wan",
        "float_mv_yi",
        "source",
        "first_zt_time",
    ]

    def _write(name: str, rows: list[dict]):
        with (tmp_path / name).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow(r)

    base = {
        "market": "sz",
        "board": "主板",
        "board_type": "换手板",
        "amount_wan": "30000",
        "float_mv_yi": "20",
        "source": "t",
        "first_zt_time": "09:40:00",
        "theme": "算力",
    }
    prev = [{"date": "2026-11-25", "lbts": "1", "code": "000521", "name": "甲", **base}]
    prev += [
        {
            "date": "2026-11-25",
            "lbts": "1",
            "code": f"00070{i}",
            "name": f"F{i}",
            **base,
            "theme": "",
        }
        for i in range(5)
    ]
    prev.append(
        {
            "date": "2026-11-25",
            "lbts": "4",
            "code": "000888",
            "name": "高",
            **base,
            "float_mv_yi": "50",
        }
    )
    # pad zt for 主升
    for i in range(40):
        prev.append(
            {
                "date": "2026-11-25",
                "lbts": "1",
                "code": f"002{i:03d}",
                "name": f"P{i}",
                **base,
                "theme": "算力" if i < 3 else "",
            }
        )
    today = [
        {"date": "2026-11-26", "lbts": "2", "code": "000521", "name": "甲", **base},
        {"date": "2026-11-26", "lbts": "1", "code": "000707", "name": "新", **base},
        {
            "date": "2026-11-26",
            "lbts": "5",
            "code": "000888",
            "name": "高",
            **base,
            "float_mv_yi": "50",
        },
    ]
    today.extend(
        [
            {
                "date": "2026-11-26",
                "lbts": "1",
                "code": f"003{i:03d}",
                "name": f"T{i}",
                **base,
                "theme": "算力" if i < 3 else "",
            }
            for i in range(40)
        ]
    )
    _write("lianban_ladder_20261125.csv", prev)
    _write("lianban_ladder_20261126.csv", today)
    _write("lianban_ladder_latest.csv", today)
    out = tr.get_pipeline_v2("20261126")
    assert out["ok"] is True
    assert out["labels"]["emotion_stage"] in ("主升", "高位震荡", "低位试错")
    assert "yijiner" in out and "erjinsan" in out
    assert out["erjinsan"]["universe_n"] >= 1


def test_get_event_tree_from_reason_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "file")
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))
    ladder = tmp_path / "lianban_ladder_20261117.csv"
    fields = ["date", "lbts", "code", "name", "market", "theme", "amount_wan", "source"]
    with ladder.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-17",
                "lbts": "2",
                "code": "000521",
                "name": "A",
                "market": "sz",
                "theme": "",
                "amount_wan": "1",
                "source": "t",
            }
        )
        w.writerow(
            {
                "date": "2026-11-17",
                "lbts": "1",
                "code": "000707",
                "name": "B",
                "market": "sz",
                "theme": "",
                "amount_wan": "1",
                "source": "t",
            }
        )
    reason = tmp_path / "zt_reason_20261117.csv"
    with reason.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "code", "reason", "theme", "source"])
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-17",
                "code": "000521",
                "reason": "冰箱出口",
                "theme": "家电出海",
                "source": "file",
            }
        )
        w.writerow(
            {
                "date": "2026-11-17",
                "code": "000707",
                "reason": "算力",
                "theme": "算力",
                "source": "file",
            }
        )
    tree = tr.get_event_tree("20261117")
    assert tree["ok"] is True
    assert tree["degraded"] is False
    assert tree["reason_hit"] == 2
    assert tree["node_count"] >= 2
    labels = {n["label"] for n in tree["nodes"]}
    assert "家电出海" in labels
    assert "算力" in labels


def test_refresh_lianban_ladder_skips_same_calendar_day(monkeypatch, tmp_path):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(
        tr, "_LIANBAN_REFRESH_STATE", {"ts": 0.0, "last": None, "day": ""}
    )
    monkeypatch.setattr(tr, "_today_local_ymd", lambda: "2026-11-30")
    stamp = tmp_path / ".lianban_refresh_day"
    stamp.write_text("2026-11-30\n", encoding="utf-8")
    out = tr.refresh_lianban_ladder(force=False)
    assert out["ok"] is True
    assert out["skipped"] is True
    assert out["reason"] == "already_refreshed_today"


def test_refresh_lianban_ladder_runs_once_per_day(monkeypatch, tmp_path):
    calls = {}

    class FakeCompleted:
        returncode = 0
        stdout = "ok\n"
        stderr = ""

    def fake_run(cmd, **kwargs):
        calls["cmd"] = cmd
        calls["kwargs"] = kwargs
        return FakeCompleted()

    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(
        tr, "_LIANBAN_REFRESH_STATE", {"ts": 0.0, "last": None, "day": ""}
    )
    monkeypatch.setattr(tr, "_today_local_ymd", lambda: "2026-11-30")
    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(tr, "_resolve_ladder_date", lambda _date=None: "20261130")
    monkeypatch.setattr(tr, "invalidate_cache", lambda: None)

    first = tr.refresh_lianban_ladder(force=False, mode="auto")
    assert first["ok"] is True
    assert first["skipped"] is False
    assert first["trade_date"] == "2026-11-30"
    assert (tmp_path / ".lianban_refresh_day").read_text(
        encoding="utf-8"
    ).strip() == "2026-11-30"

    second = tr.refresh_lianban_ladder(force=False)
    assert second["skipped"] is True

    forced = tr.refresh_lianban_ladder(force=True)
    assert forced["ok"] is True
    assert forced["skipped"] is False


def test_ensure_ladder_theme_labels_skips_when_ready(monkeypatch, tmp_path):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "_resolve_ladder_date", lambda _date=None: "20261201")
    monkeypatch.setattr(
        tr,
        "_ladder_theme_fill_stats",
        lambda _d8: {"total": 40, "filled": 40},
    )
    reason = tmp_path / "zt_reason_20261201.csv"
    reason.write_text(
        "date,code,reason,theme,source\n2026-12-01,000001,算力,算力,tdx_gn\n",
        encoding="utf-8-sig",
    )
    out = tr.ensure_ladder_theme_labels("20261201", force=False)
    assert out["skipped"] is True
    assert out["reason"] == "theme_labels_ready"


def test_ensure_ladder_theme_labels_runs_when_any_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))
    monkeypatch.setattr(tr, "_resolve_ladder_date", lambda _date=None: "20261201")
    monkeypatch.setattr(
        tr,
        "_ladder_theme_fill_stats",
        lambda _d8: {"total": 40, "filled": 37},
    )
    out = tr.ensure_ladder_theme_labels("20261201", force=False)
    assert out.get("skipped") is not True
    assert out.get("error") == "concept_db_missing"


def test_refresh_theme_fund_skips_when_ready(monkeypatch):
    monkeypatch.setattr(tr, "_FUND_REFRESH_STATE", {"ts": 0.0, "last": None, "day": ""})
    monkeypatch.setattr(tr, "_today_local_ymd", lambda: "2026-12-01")
    monkeypatch.setattr(tr, "_resolve_ladder_date", lambda _date=None: "20261201")
    monkeypatch.setattr(tr, "_fund_ready_for_ymd", lambda _ymd: True)
    out = tr.refresh_theme_fund(force=False)
    assert out["ok"] is True
    assert out["skipped"] is True
    assert out["reason"] == "fund_ready"


def test_refresh_theme_fund_runs_update_sectors(monkeypatch):
    calls = {}

    class FakeCompleted:
        returncode = 0
        stdout = "ok\n"
        stderr = ""

    def fake_run(cmd, **_kwargs):
        calls["cmd"] = cmd
        return FakeCompleted()

    monkeypatch.setattr(tr, "_FUND_REFRESH_STATE", {"ts": 0.0, "last": None, "day": ""})
    monkeypatch.setattr(tr, "_today_local_ymd", lambda: "2026-12-01")
    monkeypatch.setattr(tr, "_resolve_ladder_date", lambda _date=None: "20261201")
    monkeypatch.setattr(tr, "_fund_ready_for_ymd", lambda _ymd: False)
    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(tr, "invalidate_cache", lambda: None)
    monkeypatch.setattr(
        tr,
        "_load_concept_fund_snapshot",
        lambda _date=None: ("2026-12-01", {"算力": {"pct": 1.2, "net_inflow": 1e8}}),
    )
    monkeypatch.setattr(
        tr,
        "_load_sector_fund_history",
        lambda: {"2026-12-01": {"算力": {"pct": 1.2, "net_inflow": 1e8}}},
    )

    out = tr.refresh_theme_fund(force=True)
    assert out["ok"] is True
    assert out["skipped"] is False
    assert out["item_n"] == 1
    assert "--no-l3" in calls["cmd"]


def test_load_concept_fund_snapshot_skips_empty_stub(monkeypatch, tmp_path):
    empty = tmp_path / "concept_20261201.json"
    empty.write_text('{"trade_date":"","items":[]}\n', encoding="utf-8")
    good = tmp_path / "concept_20261130.json"
    good.write_text(
        json.dumps(
            {
                "trade_date": "2026-11-30",
                "items": [{"name": "算力", "pct": 3.1, "net_inflow": 2e8}],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(tr, "_concept_fund_files", lambda: [str(empty), str(good)])
    monkeypatch.setattr(tr, "_industry_fund_files", list)
    trade_date, by_name = tr._load_concept_fund_snapshot(None)
    assert trade_date == "2026-11-30"
    assert "算力" in by_name
    assert by_name["算力"]["pct"] == 3.1


def test_event_tree_quote_fill_when_next_bar_missing():
    px, filled = tr._event_tree_quote_fill(
        {"asof_close": 10.0},
        code="000001",
        next_ymd="2026-11-30",
        quotes_by_code={
            "000001": {
                "open": 10.5,
                "price": 10.2,
                "trade_date": "2026-11-30",
            }
        },
    )
    assert filled is True
    assert px["asof_close"] == 10.0
    assert px["next_open"] == 10.5
    assert px["next_close"] == 10.2


def test_event_tree_quote_fill_rejects_stale_quote_day():
    px, filled = tr._event_tree_quote_fill(
        {"asof_close": 10.0},
        code="000001",
        next_ymd="2026-11-28",
        quotes_by_code={
            "000001": {"open": 10.5, "price": 10.2, "trade_date": "2026-11-30"}
        },
    )
    assert filled is False
    assert px.get("next_open") is None


def test_verify_event_tree_next_session_open_to_close(tmp_path, monkeypatch):
    """事件树次日开→收：注入 bars_fn，不打真实行情。"""
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "file")
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))
    # asof + next day ladders so next_trade_date resolves
    fields = ["date", "lbts", "code", "name", "market", "theme", "amount_wan", "source"]
    for d8, rows in (
        (
            "20261117",
            [
                {"lbts": "2", "code": "000521", "name": "A"},
                {"lbts": "1", "code": "000707", "name": "B"},
            ],
        ),
        (
            "20261118",
            [
                {"lbts": "1", "code": "000521", "name": "A"},
            ],
        ),
    ):
        ymd = f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"
        path = tmp_path / f"lianban_ladder_{d8}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow(
                    {
                        "date": ymd,
                        "lbts": r["lbts"],
                        "code": r["code"],
                        "name": r["name"],
                        "market": "sz",
                        "theme": "",
                        "amount_wan": "1",
                        "source": "t",
                    }
                )
    reason = tmp_path / "zt_reason_20261117.csv"
    with reason.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "code", "reason", "theme", "source"])
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-17",
                "code": "000521",
                "reason": "冰箱出口",
                "theme": "家电出海",
                "source": "file",
            }
        )
        w.writerow(
            {
                "date": "2026-11-17",
                "code": "000707",
                "reason": "算力",
                "theme": "算力",
                "source": "file",
            }
        )

    def bars_fn(code, asof_ymd, next_ymd):
        assert asof_ymd.startswith("2026-11-17")
        assert next_ymd.startswith("2026-11-18")
        if code == "000521":
            return {"asof_close": 10.0, "next_open": 10.5, "next_close": 10.2}
        return None

    out = tr.verify_event_tree_next_session(
        date="20261117",
        top_n=12,
        stocks_per_node=8,
        bars_fn=bars_fn,
    )
    assert out["ok"] is True
    assert out["next_date"] == "2026-11-18"
    assert out["summary"]["n_scored"] >= 1
    assert out["summary"]["avg_open_premium"] == 0.05
    by_label = {n["label"]: n for n in out["nodes"]}
    assert "家电出海" in by_label
    v = by_label["家电出海"]["verify"]
    assert v["n_scored"] == 1
    assert v["avg_open_to_close"] == round(10.2 / 10.5 - 1.0, 6)


def test_get_theme_rotation_window(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "file")
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))
    fields = ["date", "lbts", "code", "name", "market", "theme", "amount_wan", "source"]
    reason_fields = ["date", "code", "reason", "theme", "source"]

    def write_day(d8: str, rows: list[dict], reasons: list[dict]):
        ymd = f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"
        path = tmp_path / f"lianban_ladder_{d8}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow(
                    {
                        "date": ymd,
                        "lbts": r["lbts"],
                        "code": r["code"],
                        "name": r["name"],
                        "market": "sz",
                        "theme": "",
                        "amount_wan": "1",
                        "source": "t",
                    }
                )
        rpath = tmp_path / f"zt_reason_{d8}.csv"
        with rpath.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=reason_fields)
            w.writeheader()
            for r in reasons:
                w.writerow(
                    {
                        "date": ymd,
                        "code": r["code"],
                        "reason": r["theme"],
                        "theme": r["theme"],
                        "source": "file",
                    }
                )

    write_day(
        "20261113",
        [
            {"lbts": "2", "code": "000001", "name": "A"},
            {"lbts": "1", "code": "000002", "name": "B"},
        ],
        [
            {"code": "000001", "theme": "算力"},
            {"code": "000002", "theme": "家电"},
        ],
    )
    write_day(
        "20261114",
        [
            {"lbts": "2", "code": "000001", "name": "A"},
            {"lbts": "1", "code": "000003", "name": "C"},
        ],
        [
            {"code": "000001", "theme": "算力"},
            {"code": "000003", "theme": "机器人"},
        ],
    )
    # 故意缺 20261115 文件，窗口含 missing
    write_day(
        "20261117",
        [
            {"lbts": "3", "code": "000001", "name": "A"},
            {"lbts": "1", "code": "000003", "name": "C"},
        ],
        [
            {"code": "000001", "theme": "算力"},
            {"code": "000003", "theme": "机器人"},
        ],
    )

    rot = tr.get_theme_rotation("20261117", n=5)
    assert rot["ok"] is True
    assert rot["trade_date"] == "2026-11-17"
    # 仅 3 个有文件交易日 < 请求 n=5 → degraded
    assert rot["n"] == 3
    assert rot["degraded"] is True
    labels = {t["label"]: t["tag"] for t in rot["themes"]}
    assert "算力" in labels
    assert labels["算力"] in ("连续", "回流")


def test_get_event_tree_degraded_without_reasons(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "off")
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))
    path = tmp_path / "lianban_ladder_latest.csv"
    fields = ["date", "lbts", "code", "name", "theme"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-17",
                "lbts": "1",
                "code": "000521",
                "name": "A",
                "theme": "",
            }
        )
    tree = tr.get_event_tree()
    assert tree["ok"] is True
    assert tree["degraded"] is True
    assert tree["node_count"] == 0


def test_get_theme_radar_5d_dims(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "off")
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))
    monkeypatch.setattr(tr, "THEME_SCORE_MODE", "5d")
    monkeypatch.setattr(
        tr, "THEME_WEIGHTS_PATH", str(tmp_path / "missing_weights.json")
    )
    tr.invalidate_cache()

    ladder = tmp_path / "lianban_ladder_20261117.csv"
    with ladder.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["date", "lbts", "code", "name", "theme", "break_count"],
        )
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-17",
                "lbts": "2",
                "code": "000521",
                "name": "A",
                "theme": "家电",
                "break_count": "0",
            }
        )
    concept = tmp_path / "concept_ladder_20261117.csv"
    with concept.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "date",
                "code",
                "name",
                "seal",
                "break",
                "prev_board",
                "lbts",
                "height",
                "total_height",
                "promote_rate",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-17",
                "code": "880001",
                "name": "家电",
                "seal": "6",
                "break": "1",
                "prev_board": "2",
                "lbts": "2",
                "height": "2",
                "total_height": "8",
                "promote_rate": "50",
            }
        )

    radar = tr.get_theme_radar(top_n=10, date="20261117")
    assert radar["ok"] is True
    assert radar["score_mode"] == "5d"
    assert radar["themes"]
    t0 = radar["themes"][0]
    assert t0["dims"] is not None
    assert set(t0["dims"]) == {"msg", "fund", "seal", "resonance", "board"}
    assert 0 <= t0["score"] <= 99
    assert t0["dominant"] in t0["dims"]


def test_theme_verify_create_run_export(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "THEME_VERIFY_DIR", str(tmp_path / "verify"))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "off")
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))

    def write_ladder(d8: str, rows: list[dict]):
        ymd = f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}"
        path = tmp_path / f"lianban_ladder_{d8}.csv"
        fields = ["date", "lbts", "code", "name", "theme"]
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow(
                    {
                        "date": ymd,
                        "lbts": r["lbts"],
                        "code": r["code"],
                        "name": r.get("name", "X"),
                        "theme": r.get("theme", ""),
                    }
                )

    write_ladder(
        "20261113",
        [
            {"lbts": "1", "code": "000001", "theme": "算力"},
            {"lbts": "2", "code": "000002", "theme": "算力"},
        ],
    )
    write_ladder(
        "20261114",
        [
            {"lbts": "2", "code": "000001", "theme": "算力"},
            {"lbts": "2", "code": "000002", "theme": "算力"},
        ],
    )

    created = tr.create_theme_verify(
        asof="20261113",
        theme_name="算力",
        universe=["000001", "000002"],
        metric="promote",
        meta={"dominant": "resonance"},
    )
    assert created["ok"] is True
    hyp_id = created["hypothesis"]["id"]

    ran = tr.run_theme_verify(hyp_id=hyp_id)
    assert ran["ok"] is True
    assert ran["n"] == 1
    assert ran["ran"][0]["result"]["n_hits"] == 1
    assert "000001" in ran["ran"][0]["result"]["hit_codes"]

    stats = tr.theme_verify_stats(limit_days=20)
    assert stats["n_hypotheses"] >= 1

    exported = tr.export_theme_verify_pool(hyp_id=hyp_id)
    assert exported["ok"] is True
    assert exported["members"] == ["000001"]
    assert exported.get("sample_path")
    assert Path(exported["sample_path"]).is_file()


def test_get_theme_radar_legacy_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "off")
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))
    monkeypatch.setattr(tr, "THEME_SCORE_MODE", "legacy")
    tr.invalidate_cache()

    concept = tmp_path / "concept_ladder_20261117.csv"
    with concept.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "date",
                "code",
                "name",
                "seal",
                "break",
                "prev_board",
                "lbts",
                "height",
                "total_height",
                "promote_rate",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-17",
                "code": "880001",
                "name": "芯片",
                "seal": "5",
                "break": "0",
                "prev_board": "1",
                "lbts": "1",
                "height": "1",
                "total_height": "5",
                "promote_rate": "30",
            }
        )
    ladder = tmp_path / "lianban_ladder_20261117.csv"
    with ladder.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "lbts", "code", "name", "theme"])
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-17",
                "lbts": "1",
                "code": "000001",
                "name": "X",
                "theme": "",
            }
        )

    radar = tr.get_theme_radar(top_n=5, date="20261117")
    assert radar["score_mode"] == "legacy"
    assert radar["themes"]
    assert radar["themes"][0]["dims"] is None


def test_historical_radar_does_not_fallback_to_latest_ladders(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "off")
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))
    monkeypatch.setattr(tr, "_concept_fund_files", list)
    tr.invalidate_cache()

    with (tmp_path / "lianban_ladder_latest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=["date", "lbts", "code", "name", "theme"])
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-19",
                "lbts": "3",
                "code": "000001",
                "name": "未来股票",
                "theme": "未来题材",
            }
        )
    with (tmp_path / "concept_ladder_20261119.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=["date", "name", "seal", "height"])
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-19",
                "name": "未来题材",
                "seal": "9",
                "height": "3",
            }
        )

    radar = tr.get_theme_radar(top_n=5, date="20261117")

    assert radar["trade_date"] == "2026-11-17"
    assert radar["zt_count"] == 0
    assert radar["themes"] == []


def test_historical_radar_marks_missing_membership_snapshot_unavailable(
    tmp_path, monkeypatch
):
    from quant.data.tdx_concept_store import ConceptSnapshotNotFound

    class MissingSnapshotStore:
        def zt_concept_overlap(self, *_args, **_kwargs):
            raise ConceptSnapshotNotFound(
                "no TDX concept snapshot available at 2026-11-17"
            )

        def close(self):
            return None

    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "off")
    monkeypatch.setattr(tr, "_open_store", lambda: MissingSnapshotStore())
    monkeypatch.setattr(tr, "_concept_fund_files", list)
    tr.invalidate_cache()

    radar = tr.get_theme_radar(top_n=5, date="20261117")

    assert radar["ok"] is True
    assert radar["membership_mode"] == "point_in_time"
    assert radar["membership_status"] == "unavailable"
    assert "2026-11-17" in radar["membership_warning"]
    assert radar["themes"] == []


def test_historical_radar_exposes_point_in_time_membership_snapshot(
    tmp_path, monkeypatch
):
    class SnapshotStore:
        def zt_concept_overlap(self, *_args, **kwargs):
            assert kwargs["membership_mode"] == "point_in_time"
            return [
                {
                    "concept_id": "GN:银行",
                    "name": "银行",
                    "kind": "GN",
                    "overlap_count": 1,
                    "zt_total": 1,
                    "overlap_ratio": 1.0,
                    "member_count": 6,
                    "snapshot_id": "tdx-shared-snapshot",
                    "source_snapshot_at": "2026-11-17T15:00:00Z",
                }
            ]

        def close(self):
            return None

    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "off")
    monkeypatch.setattr(tr, "_open_store", SnapshotStore)
    monkeypatch.setattr(tr, "_concept_fund_files", list)
    tr.invalidate_cache()

    radar = tr.get_theme_radar(top_n=5, date="20261117")

    assert radar["membership_status"] == "available"
    assert radar["membership_snapshot"] == {
        "snapshot_id": "tdx-shared-snapshot",
        "source_snapshot_at": "2026-11-17T15:00:00Z",
    }


def test_historical_radar_uses_same_day_fund_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "off")
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))
    tr.invalidate_cache()

    with (tmp_path / "lianban_ladder_20261117.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=["date", "lbts", "code", "name", "theme"])
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-17",
                "lbts": "2",
                "code": "000001",
                "name": "当日股票",
                "theme": "家电",
            }
        )
    with (tmp_path / "concept_ladder_20261117.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=["date", "name", "seal", "height"])
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-17",
                "name": "家电",
                "seal": "2",
                "height": "2",
            }
        )

    snapshots = []
    for d8, net, lead in (
        ("20261117", 100_000_000, "当日龙头"),
        ("20261119", 900_000_000, "未来龙头"),
    ):
        path = tmp_path / f"concept_{d8}.json"
        path.write_text(
            json.dumps(
                {
                    "trade_date": f"{d8[:4]}-{d8[4:6]}-{d8[6:8]}",
                    "items": [{"name": "家电", "net_inflow": net, "lead_stock": lead}],
                }
            ),
            encoding="utf-8",
        )
        snapshots.append(str(path))
    monkeypatch.setattr(tr, "_concept_fund_files", lambda: snapshots)

    radar = tr.get_theme_radar(top_n=5, date="20261117")

    assert radar["fund_snapshot_date"] == "2026-11-17"
    theme = next(row for row in radar["themes"] if row["name"] == "家电")
    assert theme["net_inflow"] == 100_000_000
    assert theme["lead_stock"] == "当日龙头"


def test_explicit_lianban_date_does_not_fallback_to_latest(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "off")
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))

    with (tmp_path / "lianban_ladder_latest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=["date", "lbts", "code", "name", "theme"])
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-19",
                "lbts": "3",
                "code": "000001",
                "name": "未来股票",
                "theme": "未来题材",
            }
        )
    with (tmp_path / "concept_ladder_20261119.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=["date", "name", "seal", "height"])
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-19",
                "name": "未来题材",
                "seal": "9",
                "height": "3",
            }
        )

    view = tr.get_lianban_view("20261117")

    assert view["trade_date"] == "2026-11-17"
    assert view["stocks"] == []
    assert view["concept_ladder"] == []


def test_explicit_path_vote_date_does_not_fallback_to_latest(tmp_path, monkeypatch):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "off")
    monkeypatch.setattr(tr, "CONCEPT_DB", str(tmp_path / "missing.db"))
    monkeypatch.setattr(tr, "THEME_PATH_SIM_ENABLED", True)

    with (tmp_path / "lianban_ladder_latest.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(f, fieldnames=["date", "lbts", "code", "name", "theme"])
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-19",
                "lbts": "3",
                "code": "000001",
                "name": "未来股票",
                "theme": "未来题材",
            }
        )

    def fake_run_path_vote(zt_stocks, _theme_universe, **_kwargs):
        return {
            "ok": True,
            "zt_count": len(zt_stocks),
            "stock_codes": [row["code"] for row in zt_stocks],
        }

    monkeypatch.setattr(
        "quant.analysis.theme_path_vote.run_path_vote", fake_run_path_vote
    )

    view = tr.get_path_vote("20261117")

    assert view["trade_date"] == "2026-11-17"
    assert view["zt_count"] == 0
    assert view["stock_codes"] == []


def test_concept_ladder_built_from_stocks_when_missing(tmp_path, monkeypatch):
    """当日缺 concept_ladder 时从个股 theme 聚合，不误用过期板块文件。"""
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(tr, "ZT_REASON_SOURCE", "off")

    with (tmp_path / "lianban_ladder_20261130.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(
            f,
            fieldnames=["date", "lbts", "code", "name", "theme", "break_count"],
        )
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-30",
                "lbts": "3",
                "code": "000001",
                "name": "平安",
                "theme": "半导体+芯片",
                "break_count": "0",
            }
        )
        w.writerow(
            {
                "date": "2026-11-30",
                "lbts": "2",
                "code": "000002",
                "name": "万科",
                "theme": "半导体",
                "break_count": "1",
            }
        )
    # 故意放一份过期板块文件，验证不会被当成今日
    with (tmp_path / "concept_ladder_20261117.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        w = csv.DictWriter(
            f, fieldnames=["date", "name", "seal", "height", "total_height"]
        )
        w.writeheader()
        w.writerow(
            {
                "date": "2026-11-17",
                "name": "过期题材",
                "seal": "99",
                "height": "9",
                "total_height": "99",
            }
        )

    rows = tr.load_concept_ladder("20261130", fallback_latest=True)
    names = {r["name"] for r in rows}
    assert "半导体" in names
    assert "芯片" in names
    assert "过期题材" not in names
    assert (tmp_path / "concept_ladder_20261130.csv").is_file()
    semi = next(r for r in rows if r["name"] == "半导体")
    assert semi["seal"] == 2
    assert semi["height"] == 3


def test_backfill_theme_ladder_fields_fills_seal_height():
    merged = {
        "东数西算": {
            "name": "东数西算",
            "seal": 0,
            "height": 0,
            "total_height": 0,
            "lbts": 0,
            "overlap_count": 2,
            "zt_total": 10,
            "overlap_ratio": 0.2,
            "promote_rate": 0.0,
            "lead_stock": "",
            "lead_pct": 0.0,
        },
        "通用设备": {
            "name": "通用设备",
            "seal": 5,
            "height": 2,
            "total_height": 8,
            "lbts": 2,
            "overlap_count": 0,
            "zt_total": 10,
            "overlap_ratio": 0.0,
            "promote_rate": 40.0,
            "lead_stock": "甲",
            "lead_pct": 10.0,
        },
    }
    stocks = [
        {"code": "000001", "name": "平安", "lbts": 3, "pct_chg": 10.0},
        {"code": "000002", "name": "万科", "lbts": 1, "pct_chg": 9.0},
    ]
    overlap_rows = [
        {"concept_id": "GN:东数西算", "name": "东数西算", "overlap_count": 2},
    ]
    tr._backfill_theme_ladder_fields(
        merged,
        stock_ladder=stocks,
        overlap_rows=overlap_rows,
        codes_by_concept={"GN:东数西算": ["000001", "000002"]},
    )
    east = merged["东数西算"]
    assert east["seal"] == 2
    assert east["height"] == 3
    assert east["total_height"] == 4
    assert east["lead_stock"] == "平安"
    # ladder-only: overlap filled from seal
    assert merged["通用设备"]["overlap_count"] == 5


def test_backfill_soft_fills_seal_from_overlap_without_codes():
    merged = {
        "信创": {
            "name": "信创",
            "seal": 0,
            "height": 0,
            "total_height": 0,
            "lbts": 0,
            "overlap_count": 7,
            "zt_total": 20,
            "overlap_ratio": 0.35,
            "promote_rate": 0.0,
            "lead_stock": "",
            "lead_pct": 0.0,
        }
    }
    tr._backfill_theme_ladder_fields(
        merged,
        stock_ladder=[],
        overlap_rows=[{"concept_id": "GN:信创", "name": "信创", "overlap_count": 7}],
        codes_by_concept={},
    )
    assert merged["信创"]["seal"] == 7
    assert merged["信创"]["total_height"] == 7


def test_ladder_refresh_result_syncs_concept_and_state(monkeypatch):
    class Result:
        returncode = 0
        stdout = "ok"
        stderr = ""

    recorded = {}
    monkeypatch.setattr(tr, "invalidate_cache", lambda: None)
    monkeypatch.setattr(tr, "_ladder_stale", lambda *_args: False)
    monkeypatch.setattr(tr, "_sync_ladder_latest_to_newest", lambda: "2026-12-02")
    monkeypatch.setattr(tr, "_write_lianban_refresh_day", lambda _day: None)
    monkeypatch.setattr(tr, "_resolve_ladder_date", lambda _date=None: "20261201")
    monkeypatch.setattr(
        tr,
        "ensure_ladder_theme_labels",
        lambda *_args, **_kwargs: {
            "ok": True,
            "theme_filled": 5,
            "ladder_rows": 8,
            "concept_built": 2,
        },
    )
    monkeypatch.setattr(
        tr,
        "_record_ladder_refresh_state",
        lambda *args: recorded.setdefault("args", args),
    )

    out = tr._ladder_refresh_result(
        Result(),
        force=True,
        run_mode="auto",
        tdx="tdx",
        out_dir="out",
        today="2026-12-02",
        started="start",
        elapsed_ms=12,
        cmd=["cmd"],
        done_day="2026-12-01",
    )

    assert out["ok"] is True
    assert out["trade_date"] == "2026-12-02"
    assert out["concept_built"] == 2
    assert out["theme_ensure"]["theme_filled"] == 5
    assert "题材标签 5/8" in out["message"]
    assert "板块天梯 2 条" in out["message"]
    assert recorded["args"][0]["refresh_day"] == "2026-12-02"


def test_refresh_theme_radar_bundle_fills_and_composes(monkeypatch):
    ladder = {
        "ok": True,
        "trade_date": "2026-12-01",
        "em_fill": {},
        "theme_ensure": {},
    }
    em_fill = {
        "ok": True,
        "trade_date": "2026-12-02",
        "zt_n": 4,
        "message": "东财补窗 4 只",
    }
    monkeypatch.setattr(tr, "refresh_lianban_ladder", lambda **_kwargs: dict(ladder))
    monkeypatch.setattr(tr, "_today_local_ymd", lambda: "2026-12-02")
    monkeypatch.setattr(tr, "_ladder_stale", lambda *_args: True)
    monkeypatch.setattr(
        tr, "_ensure_em_ladder_for_calendar", lambda *_args, **_kwargs: em_fill
    )
    monkeypatch.setattr(tr, "_sync_ladder_latest_to_newest", lambda: "2026-12-02")
    monkeypatch.setattr(
        tr,
        "ensure_ladder_theme_labels",
        lambda *_args, **_kwargs: {
            "ok": True,
            "theme_filled": 2,
            "ladder_rows": 5,
        },
    )
    monkeypatch.setattr(
        tr,
        "refresh_theme_fund",
        lambda **_kwargs: {"ok": True, "fund_snapshot_date": "2026-12-02"},
    )
    monkeypatch.setattr(
        tr,
        "refresh_theme_daily_board",
        lambda **_kwargs: {"ok": True, "item_n": 9},
    )
    monkeypatch.setattr(tr, "invalidate_cache", lambda: None)

    out = tr.refresh_theme_radar_bundle(force=True)

    assert out["ok"] is True
    assert out["trade_date"] == "2026-12-02"
    assert out["em_fill"]["zt_n"] == 4
    assert out["ladder"]["em_fill"]["zt_n"] == 4
    assert out["theme_ensure"]["theme_filled"] == 2
    assert out["daily_board"]["item_n"] == 9
    assert "东财补窗 4只" in out["message"]
    assert "标签 2/5" in out["message"]


def test_em_ladder_weekend_uses_requested_date(monkeypatch):
    def fail_write(*_args, **_kwargs):
        raise AssertionError("weekend must not invoke Eastmoney")

    monkeypatch.setattr("scripts.em_zt_ladder._write_one", fail_write)

    out = tr._ensure_em_ladder_for_calendar("2026-12-05", force=True)

    assert out == {
        "ok": True,
        "skipped": True,
        "reason": "weekend",
        "trade_date": "2026-12-05",
    }


def test_sync_ladder_latest_copies_newest_dated_file(monkeypatch, tmp_path):
    monkeypatch.setattr(tr, "LIANBAN_DIR", str(tmp_path))
    monkeypatch.setattr(
        tr,
        "list_ladder_dates",
        lambda **_kwargs: ["20261201", "20261202"],
    )
    newest = tmp_path / "lianban_ladder_20261202.csv"
    newest.write_text("date,code\n2026-12-02,600001\n", encoding="utf-8")
    latest = tmp_path / "lianban_ladder_latest.csv"
    latest.write_text("date,code\n2026-12-01,600000\n", encoding="utf-8")

    result = tr._sync_ladder_latest_to_newest()

    assert result == "2026-12-02"
    assert latest.read_bytes() == newest.read_bytes()
