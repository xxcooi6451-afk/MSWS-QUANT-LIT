"""etf_daily_jobs 注册表单测。"""
from __future__ import annotations

from quant.analysis import etf_daily_jobs as jobs


def test_builtin_capital_flow_job_registered():
    ids = [j.id for j in jobs.list_jobs()]
    assert "capital_flow_etf" in ids
    j = jobs.get_job("capital_flow_etf")
    assert j is not None
    assert "份额" in j.description or "ETF" in j.title


def test_register_and_run_custom_job(monkeypatch):
    calls = {}

    def runner(**kwargs):
        calls["kwargs"] = kwargs
        return {"ok": True, "custom": True, "asof": kwargs.get("asof")}

    jobs.register(
        jobs.EtfDailyJob(
            id="unit_test_job",
            title="单元测试策略",
            description="仅测试",
            runner=runner,
        )
    )
    out = jobs.run_jobs(
        ["unit_test_job"],
        asof="2026-12-09",
        force=True,
        fetch_nav=False,
        rebuild_snapshot=False,
        sleep_s=0,
    )
    assert out["ok"] is True
    assert out["results"]["unit_test_job"]["custom"] is True
    assert calls["kwargs"]["asof"] == "2026-12-09"
    # 清理，避免污染其它用例
    jobs._JOBS.pop("unit_test_job", None)


def test_unknown_job_reports_error():
    out = jobs.run_jobs(["no_such_job"], asof="2026-12-09")
    assert out["ok"] is False
    assert "unknown_job:no_such_job" in (out.get("errors") or [])
