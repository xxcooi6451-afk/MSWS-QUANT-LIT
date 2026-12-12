"""题材明日验证：晋级/溢价/缺行情不假 PASS。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quant.analysis.theme_verify import (
    ThemeVerifyStore,
    eval_premium,
    eval_promote,
    export_hit_pool,
    next_trade_date,
    run_hypothesis,
    summarize_stats,
)


def test_store_rejects_unsafe_hypothesis_ids(tmp_path):
    store = ThemeVerifyStore(tmp_path)
    assert store.get("../../outside") is None
    with pytest.raises(ValueError, match="invalid hypothesis id"):
        store.save({"id": "../../outside"})


def test_next_trade_date():
    assert (
        next_trade_date("20261113", ["20261112", "20261113", "20261114"]) == "20261114"
    )
    assert next_trade_date("20261117", ["20261113", "20261117"]) is None


def test_eval_promote_hit_and_miss():
    hit = eval_promote(
        "000001",
        asof_row={"lbts": 1},
        next_row={"lbts": 2},
    )
    assert hit["hit"] is True
    miss = eval_promote("000001", asof_row={"lbts": 2}, next_row={"lbts": 1})
    assert miss["hit"] is False
    gone = eval_promote("000001", asof_row={"lbts": 1}, next_row=None)
    assert gone["hit"] is False and gone["missing"] is False


def test_summarize_stats_by_track():
    rows = [
        {
            "asof": "2026-11-17",
            "theme_name": "A",
            "metric": "promote",
            "meta": {"track": "persist", "source": "mainline"},
            "result": {"status": "done", "hit_rate": 0.5},
        },
        {
            "asof": "2026-11-17",
            "theme_name": "B",
            "metric": "promote",
            "meta": {"track": "path", "source": "path_vote"},
            "result": {"status": "done", "hit_rate": 1.0},
        },
        {
            "asof": "2026-11-16",
            "theme_name": "C",
            "metric": "promote",
            "meta": {"track": "heat", "source": "heat"},
            "result": {"status": "done", "hit_rate": 0.0},
        },
    ]
    all_stats = summarize_stats(rows, limit_days=20)
    assert all_stats["by_track"]["persist"]["n"] == 1
    assert all_stats["by_track"]["path"]["n"] == 1
    only_path = summarize_stats(rows, limit_days=20, track="path")
    assert only_path["n_hypotheses"] == 1
    assert only_path["overall"]["avg_hit_rate"] == 1.0


def test_eval_premium_missing_not_pass():
    out = eval_premium(
        "000001", asof_close=10.0, next_open=None, metric="next_open_premium"
    )
    assert out["missing"] is True
    assert out["hit"] is False
    ok = eval_premium(
        "000001",
        asof_close=10.0,
        next_open=10.5,
        metric="next_open_premium",
        threshold=0.02,
    )
    assert ok["hit"] is True


def test_run_hypothesis_promote_and_store(tmp_path):
    store = ThemeVerifyStore(tmp_path)
    hyp = store.create(
        asof="2026-11-13",
        theme_id="算力",
        theme_name="算力",
        universe=["000001", "000002"],
        metric="promote",
    )
    asof_ladder = [
        {"code": "000001", "lbts": 1},
        {"code": "000002", "lbts": 2},
    ]
    next_ladder = [
        {"code": "000001", "lbts": 2},
        {"code": "000002", "lbts": 2},  # 未晋级
    ]
    result = run_hypothesis(
        hyp,
        asof_ladder=asof_ladder,
        next_ladder=next_ladder,
        next_date="20261114",
    )
    assert result["ok"] is True
    assert result["n_hits"] == 1
    assert result["hit_codes"] == ["000001"]
    hyp["result"] = result
    hyp["status"] = result["status"]
    store.save(hyp)

    # 缺次日天梯 → error，非假 PASS
    err = run_hypothesis(hyp, asof_ladder=asof_ladder, next_ladder=None, next_date=None)
    assert err["ok"] is False
    assert err["status"] == "error"

    stats = summarize_stats([store.get(hyp["id"])])
    assert stats["n_hypotheses"] == 1
    exported = export_hit_pool([store.get(hyp["id"])], out_path=tmp_path / "pool.json")
    assert exported["members"] == ["000001"]
    assert (tmp_path / "pool.json").is_file()
    assert exported.get("sample_path")
    assert Path(exported["sample_path"]).is_file()
    sample = json.loads(Path(exported["sample_path"]).read_text(encoding="utf-8"))
    assert sample["portfolio"]["codes"] == ["000001"]
    assert sample["universe_id"].startswith("theme_verify_")


def test_run_hypothesis_premium_needs_bars():
    hyp = {
        "universe": ["000001"],
        "metric": "next_open_premium",
        "threshold": 0.0,
        "asof": "2026-11-13",
    }
    err = run_hypothesis(
        hyp, asof_ladder=[], next_ladder=[], next_date="20261114", bars_fn=None
    )
    assert err["ok"] is False
    assert err["error"] == "bars_provider_missing"

    def bars(*_args):
        return {"asof_close": 10.0, "next_open": 10.8, "next_close": 10.2}

    ok = run_hypothesis(
        hyp, asof_ladder=[], next_ladder=[], next_date="20261114", bars_fn=bars
    )
    assert ok["ok"] is True
    assert ok["n_hits"] == 1
