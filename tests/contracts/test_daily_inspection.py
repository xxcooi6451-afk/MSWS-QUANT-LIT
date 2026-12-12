"""P4-3 每日数据一致性巡检 契约测试。

策略：全程合成数据/注入 fake fetch，绝不触网。
覆盖 inspect_case 判定 + run_inspection 输出文件 + 退出码约定。
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deploy import daily_inspection as di


def _mk_bars(
    n: int,
    base: float = 100.0,
    noise: float = 0.0,
    start: str = "2026-08-01",
    drift: float = 1.0,
):
    """合成 n 根日线：价格按 drift 线性 + 交替 noise 扰动。"""
    bars = []
    y, m, d = int(start[:4]), int(start[5:7]), int(start[8:10])
    for i in range(n):
        day = f"{y:04d}-{m:02d}-{d:02d}"
        close = base + drift * i + (noise if i % 2 else -noise)
        bars.append(
            {
                "date": day,
                "open": close - 0.5,
                "close": close,
                "high": close + 0.5,
                "low": close - 1.0,
                "volume": 1000.0 + i,
            }
        )
        d += 1
        if d > 28:
            d, m = 1, m + 1
        if m > 12:
            m, y = 1, y + 1
    return bars


class TestDailyInspection(unittest.TestCase):
    def test_01_window_is_recent_45_days(self):
        """窗口生成：end=今天，start=今天-45天，YYYY-MM-DD 格式。"""
        start, end = di.default_window(days=45)
        from datetime import date, timedelta

        self.assertEqual(end, date.today().isoformat())
        self.assertEqual(start, (date.today() - timedelta(days=45)).isoformat())

    def test_02_cases_have_three_samples(self):
        """默认样本 3 个，code 带市场前缀，label 非空。"""
        cases = di.default_cases("2026-08-01", "2026-09-14")
        self.assertEqual(len(cases), 3)
        for c in cases:
            self.assertTrue(c.code[:2] in ("sh", "sz"))
            self.assertTrue(c.label)
            self.assertEqual(c.start, "2026-08-01")
            self.assertEqual(c.end, "2026-09-14")

    def test_03_run_all_ok_exit_0(self):
        """双侧数据一致 → 全部 OK → 退出码 0。"""
        ak = _mk_bars(30)
        tc = _mk_bars(30, noise=0.01)
        with tempfile.TemporaryDirectory() as td:
            code, out = di.run_inspection(
                out_dir=td, fetch_ak=lambda *_a: ak, fetch_tc=lambda *_a: tc, sleep_s=0
            )
            self.assertEqual(code, 0)
            self.assertEqual(len(out["cases"]), 3)
            for r in out["cases"]:
                self.assertEqual(r["status"], "OK")
            self.assertEqual(out["worst_status"], "OK")

    def test_04_error_case_makes_exit_1(self):
        """任一样本 ERROR → 退出码 1，worst_status=ERROR。"""
        good = _mk_bars(30)
        bad = _mk_bars(30, drift=-1.0)  # 反向走势 → 相关性负 → ERROR
        calls = {"n": 0}

        def fake_tc(_code, _s, _e):
            calls["n"] += 1
            return bad if calls["n"] == 2 else good

        with tempfile.TemporaryDirectory() as td:
            code, out = di.run_inspection(
                out_dir=td, fetch_ak=lambda *_a: good, fetch_tc=fake_tc, sleep_s=0
            )
            self.assertEqual(code, 1)
            self.assertEqual(out["worst_status"], "ERROR")
            statuses = [r["status"] for r in out["cases"]]
            self.assertIn("ERROR", statuses)

    def test_05_empty_data_is_error(self):
        """一侧完全拿不到数据 → ERROR 且 exit 1（真实故障也要被报出）。"""
        with tempfile.TemporaryDirectory() as td:
            code, out = di.run_inspection(
                out_dir=td,
                fetch_ak=lambda *_a: [],
                fetch_tc=lambda *_a: _mk_bars(30),
                sleep_s=0,
            )
            self.assertEqual(code, 1)
            self.assertTrue(all(r["status"] == "ERROR" for r in out["cases"]))

    def test_06_output_file_written(self):
        """报告写入 out_dir/YYYYmmdd.json，JSON 结构含窗口/摘要/明细。"""
        bars = _mk_bars(30)
        with tempfile.TemporaryDirectory() as td:
            code, out = di.run_inspection(
                out_dir=td,
                fetch_ak=lambda *_a: bars,
                fetch_tc=lambda *_a: bars,
                sleep_s=0,
            )
            self.assertEqual(code, 0)
            files = list(Path(td).glob("*.json"))
            self.assertEqual(len(files), 1)
            self.assertRegex(files[0].name, r"^\d{8}\.json$")
            doc = json.loads(files[0].read_text(encoding="utf-8"))
            for key in ("window", "cases", "worst_status", "generated_at"):
                self.assertIn(key, doc)
            self.assertEqual(doc["window"]["start"], out["window"]["start"])

    def test_07_repeated_run_overwrites_same_day(self):
        """同日重跑覆盖同名文件，不堆积。"""
        bars = _mk_bars(31)
        with tempfile.TemporaryDirectory() as td:
            for _ in range(2):
                di.run_inspection(
                    out_dir=td,
                    fetch_ak=lambda *_a: bars,
                    fetch_tc=lambda *_a: bars,
                    sleep_s=0,
                )
            self.assertEqual(len(list(Path(td).glob("*.json"))), 1)

    def test_08_probe_exception_isolated(self):
        """M-Q4：时钟探测阶段 tencent 抛异常 → 跳过该探测继续，整轮不中止。

        探测调用每个样本一次（3 次），全部抛 ConnError；随后逐 sample 抓取
        恢复正常 → 全部 OK → exit 0。
        """
        good = _mk_bars(30)
        calls = {"n": 0}

        def flaky_tc(_code, _s, _e):
            calls["n"] += 1
            if calls["n"] <= 3:  # 探测阶段 3 个样本全部异常
                raise ConnectionError("probe boom")
            return good

        with tempfile.TemporaryDirectory() as td:
            code, out = di.run_inspection(
                out_dir=td, fetch_ak=lambda *_a: good, fetch_tc=flaky_tc, sleep_s=0
            )
            self.assertEqual(code, 0)
            self.assertEqual(out["worst_status"], "OK")
            self.assertEqual(len(out["cases"]), 3)

    def test_09_case_exception_records_error_field(self):
        """M-Q4：单一样本抓取抛异常 → 该样本 ERROR 且 error 字段含异常摘要，
        其余样本照常落盘 -> 不再是"整轮不落盘、日志黑盒"。
        """
        good = _mk_bars(30)

        def boom_ak(code, _s, _e):
            if code == "sh600519":
                raise RuntimeError("akshare boom marker")
            return good

        with tempfile.TemporaryDirectory() as td:
            code, out = di.run_inspection(
                out_dir=td, fetch_ak=boom_ak, fetch_tc=lambda *_a: good, sleep_s=0
            )
            self.assertEqual(code, 1)
            by_code = {r["code"]: r for r in out["cases"]}
            self.assertEqual(by_code["sh600519"]["status"], "ERROR")
            self.assertIn("boom marker", by_code["sh600519"].get("error", ""))
            self.assertEqual(by_code["sz000001"]["status"], "OK")
            self.assertEqual(by_code["sh510300"]["status"], "OK")
            files = list(Path(td).glob("*.json"))
            self.assertEqual(len(files), 1)
            doc = json.loads(files[0].read_text(encoding="utf-8"))
            self.assertEqual(len(doc["cases"]), 3)

    def test_10_constant_series_nan_serializes_null(self):
        """常数序列（停牌）→ _pearson NaN → to_dict 输出 None 而非 NaN，
        保证落盘文件是严格合法 JSON（不出现裸 NaN literal）。"""
        flat = _mk_bars(30, drift=0.0, noise=0.0)  # 价格恒定
        with tempfile.TemporaryDirectory() as td:
            code, out = di.run_inspection(
                out_dir=td,
                fetch_ak=lambda *_a: flat,
                fetch_tc=lambda *_a: flat,
                sleep_s=0,
            )
            self.assertEqual(code, 1)  # NaN → ERROR
            for r in out["cases"]:
                self.assertIsNone(r["price_correlation"])
            text = list(Path(td).glob("*.json"))[0].read_text(encoding="utf-8")
            self.assertNotIn("NaN", text)
            json.loads(
                text,
                parse_constant=lambda _x: (_ for _ in ()).throw(
                    ValueError("non-strict JSON")
                ),
            )

    def test_11_provenance_maps_worst_status_to_cross_checked(self):
        """巡检结论 → 回测 provenance：只有 worst=OK 才算通过多源比对。"""
        ok = di.provenance_from_report({"worst_status": "OK"}, "logs/x.json")
        self.assertTrue(ok["cross_checked"])
        self.assertEqual(ok["cross_check_report"], "logs/x.json")
        self.assertEqual(ok["worst_status"], "OK")

        for status in ("WARNING", "ERROR"):
            mapped = di.provenance_from_report({"worst_status": status}, "p.json")
            self.assertFalse(mapped["cross_checked"], status)

        empty = di.provenance_from_report({}, "p.json")
        self.assertFalse(empty["cross_checked"])
        self.assertIsNone(empty["worst_status"])

    def test_12_run_inspection_report_feeds_provenance(self):
        """巡检落盘结果可直接作为 provenance 输入（端到端闭环）。"""
        ak = _mk_bars(30)
        tc = _mk_bars(30, noise=0.01)
        with tempfile.TemporaryDirectory() as td:
            code, doc = di.run_inspection(
                out_dir=td, fetch_ak=lambda *_a: ak, fetch_tc=lambda *_a: tc, sleep_s=0
            )
            report_path = str(list(Path(td).glob("*.json"))[0])
            prov = di.provenance_from_report(doc, report_path)
            self.assertEqual(prov["cross_checked"], code == 0)
            self.assertEqual(prov["cross_check_report"], report_path)

            from quant.backtest.data_provenance import collect_data_provenance

            loaded = collect_data_provenance([], inspection_report=report_path)
            self.assertEqual(loaded["cross_checked"], prov["cross_checked"])


if __name__ == "__main__":
    unittest.main()
