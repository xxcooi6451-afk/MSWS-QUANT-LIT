"""health.py 模块测试。"""

from home.snapshot_worker.health import _next_run_iso, health_status


class TestHealthStatus:
    """health_status 测试。"""

    def test_no_snapshots_returns_missing(self, tmp_path, monkeypatch):
        """无快照目录 → status=missing。"""
        # Monkeypatch ROOT 指向空目录
        from home.snapshot_worker import health
        monkeypatch.setattr(health, "ROOT", tmp_path / "fake_root")
        result = health_status()
        assert result["status"] == "missing"
        assert result["latest_snapshot"] is None
        assert result["snapshot_count"] == 0

    def test_empty_snapshots_dir(self, tmp_path, monkeypatch):
        """snapshots 目录存在但为空 → missing。"""
        from home.snapshot_worker import health
        snap_root = tmp_path / "fake_root" / "data" / "snapshots"
        snap_root.mkdir(parents=True)
        monkeypatch.setattr(health, "ROOT", tmp_path / "fake_root")
        result = health_status()
        assert result["status"] == "missing"

    def test_recent_snapshot_is_ok(self, tmp_path, monkeypatch):
        """今日快照（交易日）→ status=ok。"""
        from datetime import datetime

        from home.snapshot_worker import health
        snap_root = tmp_path / "fake_root" / "data" / "snapshots"
        snap_root.mkdir(parents=True)
        today = datetime.now().strftime("%Y%m%d")
        today_dir = snap_root / f"SNAP-{today}-001"
        today_dir.mkdir()
        (today_dir / "manifest.json").write_text("{}", encoding="utf-8")

        monkeypatch.setattr(health, "ROOT", tmp_path / "fake_root")
        # 强制当作交易日（避免周末导致测试 flaky）
        monkeypatch.setattr(health, "is_trading_day", lambda *_: True)
        result = health_status()
        assert result["status"] == "ok"
        assert result["latest_snapshot"] == f"SNAP-{today}-001"
        assert result["latest_age_days"] == 0


class TestNextRunIso:
    """_next_run_iso 测试。"""

    def test_returns_iso_format(self):
        """返回 ISO 格式字符串。"""
        result = _next_run_iso()
        # ISO 格式基本检查
        assert "T" in result or " " in result
        assert len(result) >= 16
