"""data_preparer 模块测试。"""

import pytest

from home.snapshot_worker.data_preparer import (
    count_records,
    daily_json_path,
    prepare_source_dir,
)


class TestDailyJsonPath:
    """daily JSON 路径转换。"""

    def test_format_conversion(self):
        """YYYY-MM-DD → YYYYMMDD.json。"""
        p = daily_json_path("2026-09-10")
        assert p.name == "20260910.json"
        # 路径中含 history/daily 相关目录（跨平台：兼容 Windows \ 和 Unix /）
        path_str = str(p).replace("\\", "/")
        assert "history" in path_str


class TestPrepareSourceDir:
    """prepare_source_dir 测试。"""

    def test_missing_snapshot_raises(self, tmp_path):
        """不存在的快照日期 → 抛 FileNotFoundError。"""
        with pytest.raises(FileNotFoundError):
            prepare_source_dir("2020-01-01", tmp_path)

    def test_existing_snapshot_creates_csv(self, tmp_path):
        """已存在的快照（2026-09-10）应生成 daily.csv 和 security.csv。"""
        try:
            source = prepare_source_dir("2026-09-10", tmp_path)
        except FileNotFoundError:
            pytest.skip("历史快照不存在（需先跑 backfill_history.py）")

        # 必须生成的文件
        assert (source / "market" / "daily.csv").exists()
        assert (source / "meta" / "security.csv").exists()
        assert count_records(source) > 0

    def test_daily_csv_columns(self, tmp_path):
        """daily.csv 应包含 SnapshotManager 期望的字段。"""
        try:
            source = prepare_source_dir("2026-09-10", tmp_path)
        except FileNotFoundError:
            pytest.skip("历史快照不存在")

        import csv as _csv
        with open(source / "market" / "daily.csv", encoding="utf-8") as f:
            reader = _csv.reader(f)
            header = next(reader)
        # 必备字段
        for col in ["date", "open", "close", "high", "low", "volume"]:
            assert col in header, f"daily.csv 缺少 {col} 字段"

    def test_security_csv_columns(self, tmp_path):
        """security.csv 应包含 SnapshotLoader 期望的字段。"""
        try:
            source = prepare_source_dir("2026-09-10", tmp_path)
        except FileNotFoundError:
            pytest.skip("历史快照不存在")

        import csv as _csv
        with open(source / "meta" / "security.csv", encoding="utf-8") as f:
            reader = _csv.reader(f)
            header = next(reader)
        for col in ["code", "name", "listing_date", "exchange"]:
            assert col in header, f"security.csv 缺少 {col} 字段"


class TestCountRecords:
    """count_records 测试。"""

    def test_no_file_returns_zero(self, tmp_path):
        """daily.csv 不存在 → 返回 0。"""
        assert count_records(tmp_path) == 0

    def test_counts_lines(self, tmp_path):
        """正确统计行数（不含表头）。"""
        market_dir = tmp_path / "market"
        market_dir.mkdir()
        (market_dir / "daily.csv").write_text(
            "date,close\n2026-01-01,100\n2026-01-02,101\n",
            encoding="utf-8",
        )
        assert count_records(tmp_path) == 2
