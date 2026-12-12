"""daily_scheduler 集成测试。"""
from pathlib import Path


class TestRunSkip:
    """非交易日跳过逻辑。"""

    def test_non_trading_day_skips(self, monkeypatch):
        """非交易日应快速跳过（不调用 subprocess）。"""
        from home.snapshot_worker import daily_scheduler as ds

        calls = {"subprocess": 0}
        import subprocess as _sp
        def fake_run(*_args, **_kwargs):
            calls["subprocess"] += 1
            # 返回一个看起来成功的 CompletedProcess
            from subprocess import CompletedProcess
            return CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        monkeypatch.setattr(_sp, "run", fake_run)
        monkeypatch.setattr(
            "home.snapshot_worker.daily_scheduler.is_trading_day",
            lambda: False,
        )

        exit_code = ds.run(force=False)
        assert exit_code == 0
        # 非交易日应立即返回，不调用任何 subprocess
        assert calls["subprocess"] == 0


class TestForceArg:
    """force 参数测试。"""

    def test_force_bypasses_trading_day_check(self, monkeypatch):
        """force=True 时即使非交易日也执行。"""
        from home.snapshot_worker import daily_scheduler as ds

        # Monkeypatch 所有 step 函数返回 True，避免真实执行
        monkeypatch.setattr(ds, "step1_fetch_sectors", lambda: True)
        monkeypatch.setattr(ds, "step2_merge_daily", lambda: True)
        monkeypatch.setattr(ds, "step2b_refresh_kline_cache", lambda: True)

        captured = {}
        def fake_create(date):
            del date  # 测试只记录调用，不需要真实日期。
            captured["called"] = True
            return Path("/tmp/fake_snap")
        monkeypatch.setattr(ds, "step3_create_snapshot", fake_create)
        monkeypatch.setattr(ds, "step4_register_universe", lambda _x: True)
        monkeypatch.setattr(ds, "step2c_apply_data_lifecycle", lambda: True)
        monkeypatch.setattr(
            ds, "step5_sync_klines", lambda: {"ok": [], "skip": [], "fail": []}
        )
        monkeypatch.setattr(
            ds, "step6_persist_etf_daily", lambda _d: {"ok": True, "skipped": True}
        )

        # 不在乎是不是交易日
        monkeypatch.setattr(
            "home.snapshot_worker.daily_scheduler.is_trading_day",
            lambda: False,
        )

        exit_code = ds.run(force=True)
        assert exit_code == 0
        assert captured.get("called") is True
