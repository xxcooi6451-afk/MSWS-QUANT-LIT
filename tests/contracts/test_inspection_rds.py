"""巡检 RDS 对照源契约测试。

动机(2026-09-24):eastmoney IP 软封期间 akshare 侧全空,巡检整轮 ERROR
失去信号。RDS 中继(rds/rds_promax)已在 DataFeed fallback 链中实盘可用,
纳入巡检矩阵后,akshare 被封时仍能对 RDS ↔ tencent 做一致性校验。

策略:全程合成数据/注入 fake,绝不触网。
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deploy import daily_inspection as di
from deploy import data_consistency as dc
from tests.contracts.test_daily_inspection import _mk_bars


class _FakeRdsProvider:
    """合成 RdsProvider:fetch 返回 Bar 列表(升序 date/close 字段)。"""

    def __init__(self, bars, available=True, raises=False):
        self._bars = bars
        self._available = available
        self._raises = raises

    def is_available(self):
        return self._available

    def fetch(self, code, start, end, *, period="1d", adjust="qfq"):
        if self._raises:
            raise ConnectionError("rds boom")
        return list(self._bars)


class TestRdsFetchAdapter(unittest.TestCase):

    def test_01_adapter_converts_bars(self):
        """rds_fetch 把 provider Bar 对齐成巡检 bar dict(date/close 等)。"""
        bars = _mk_bars(10)
        p = _FakeRdsProvider(bars)
        out = dc.rds_fetch("600519", "2026-08-01", "2026-09-01", provider=p)
        self.assertEqual(len(out), 10)
        self.assertEqual(out[0]["date"], bars[0]["date"])
        self.assertAlmostEqual(out[0]["close"], bars[0]["close"])

    def test_02_unavailable_returns_empty(self):
        """provider 不可用 → 返回 [](不抛,巡检按缺数据判 ERROR)。"""
        p = _FakeRdsProvider(_mk_bars(5), available=False)
        self.assertEqual(dc.rds_fetch("600519", "2026-08-01", "2026-09-01",
                                      provider=p), [])

    def test_03_exception_returns_empty(self):
        """provider 抛异常 → 返回 [](与 akshare_fetch 同契约:绝不抛)。"""
        p = _FakeRdsProvider([], raises=True)
        self.assertEqual(dc.rds_fetch("600519", "2026-08-01", "2026-09-01",
                                      provider=p), [])

    def test_04_adjust_none_raw_price(self):
        """RDS 对照源传 adjust='none' 取原始价,与 tencent 未复权口径对齐——
        否则 qfq 前复权会与 tencent 原始价产生系统性价差(平安银行实测 2.25%)。"""
        captured = {}
        bars = _mk_bars(5)

        class _Probe(_FakeRdsProvider):
            def fetch(self, code, start, end, *, period="1d", adjust="qfq"):
                captured["adjust"] = adjust
                return list(self._bars)

        out = dc.rds_fetch("600519", "2026-08-01", "2026-09-01",
                           provider=_Probe(bars))
        self.assertEqual(captured.get("adjust"), "none")
        self.assertEqual(len(out), 5)


class TestInspectionRdsPass(unittest.TestCase):

    def test_11_rds_pass_appends_cases(self):
        """注入 fetch_rds → 追加 RDS↔tencent 对照 3 例,label 带 ·RDS 后缀。"""
        good = _mk_bars(30)
        with tempfile.TemporaryDirectory() as td:
            code, out = di.run_inspection(
                out_dir=td,
                fetch_ak=lambda *a: good, fetch_tc=lambda *a: good,
                fetch_rds=lambda *a: good, sleep_s=0)
            self.assertEqual(code, 0)
            self.assertEqual(len(out["cases"]), 6)
            rds_cases = [r for r in out["cases"] if "RDS" in r["label"]]
            self.assertEqual(len(rds_cases), 3)
            self.assertTrue(all(r["status"] == "OK" for r in rds_cases))

    def test_12_no_rds_keeps_three_cases(self):
        """不注入 fetch_rds → 行为与现状完全一致(3 例,无 RDS)。"""
        good = _mk_bars(30)
        with tempfile.TemporaryDirectory() as td:
            code, out = di.run_inspection(
                out_dir=td,
                fetch_ak=lambda *a: good, fetch_tc=lambda *a: good, sleep_s=0)
            self.assertEqual(code, 0)
            self.assertEqual(len(out["cases"]), 3)
            self.assertFalse(any("RDS" in r["label"] for r in out["cases"]))

    def test_13_ak_down_but_rds_ok_exit_1(self):
        """akshare 全空(软封场景)但 RDS 对照健康 → akshare 例仍如实 ERROR,
        RDS 例 OK;exit 1(故障不被掩盖),但报告给出可用的对照信号。"""
        good = _mk_bars(30)
        with tempfile.TemporaryDirectory() as td:
            code, out = di.run_inspection(
                out_dir=td,
                fetch_ak=lambda *a: [], fetch_tc=lambda *a: good,
                fetch_rds=lambda *a: good, sleep_s=0)
            self.assertEqual(code, 1)
            by_label = {r["label"]: r for r in out["cases"]}
            self.assertEqual(by_label["贵州茅台(沪市A股)"]["status"], "ERROR")
            self.assertEqual(by_label["贵州茅台(沪市A股) ·RDS"]["status"], "OK")

    def test_14_rds_output_file_contains_both(self):
        """落盘 JSON 同时含 akshare 与 RDS 两组 cases,summary 覆盖全部。"""
        good = _mk_bars(30)
        with tempfile.TemporaryDirectory() as td:
            di.run_inspection(out_dir=td,
                              fetch_ak=lambda *a: good, fetch_tc=lambda *a: good,
                              fetch_rds=lambda *a: good, sleep_s=0)
            doc = json.loads(list(Path(td).glob("*.json"))[0]
                             .read_text(encoding="utf-8"))
            self.assertEqual(len(doc["cases"]), 6)


def _scaled(bars, factor):
    """整体缩放价格(模拟两源复权口径差):收益率序列不变,绝对价偏离。"""
    out = []
    for b in bars:
        nb = dict(b)
        for k in ("open", "close", "high", "low"):
            nb[k] = round(nb[k] * factor, 3)
        out.append(nb)
    return out


class TestRdsReturnOnlyJudgement(unittest.TestCase):
    """RDS 对照源判定:以收益率比对为主,容价格绝对值口径差。

    实测(2026-09-24 平安银行):datahubco 上游恒回原始价(忽略 adj),
    tencent 优先 qfqday 前复权价 → 同日收盘 11.60 vs 11.351,系统性偏
    ~2.25%。但 corr=1.0、方向一致率 100%——数据健康,WARNING 属误报。
    RDS 例只看收益率口径(corr/dir),价格绝对差仍记录但不参与降级。
    """

    def test_21_scaled_prices_still_ok(self):
        """RDS 侧价格整体偏移(复权口径差):corr/dir 满格 → 判 OK 而非 WARNING。"""
        tc = _mk_bars(35)
        rds = _scaled(tc, 0.9775)  # 模拟平安银行实测 ~2.25% 口径差
        with tempfile.TemporaryDirectory() as td:
            code, out = di.run_inspection(
                out_dir=td,
                fetch_ak=lambda *a: tc, fetch_tc=lambda *a: tc,
                fetch_rds=lambda *a: rds, sleep_s=0)
            rds_cases = [r for r in out["cases"] if "RDS" in r["label"]]
            self.assertEqual(len(rds_cases), 3)
            for r in rds_cases:
                self.assertEqual(r["status"], "OK",
                                 f"{r['label']} 口径差不应降级: {r}")

    def test_22_return_mismatch_still_flags(self):
        """收益率真分化(RDS 独立序列):corr 崩 → 照常降级,不放纵数据错误。"""
        tc = _mk_bars(35)
        bad = _mk_bars(35, base=43.0, noise=7.0, drift=-0.6)  # 与 tc 形态迥异
        with tempfile.TemporaryDirectory() as td:
            code, out = di.run_inspection(
                out_dir=td,
                fetch_ak=lambda *a: tc, fetch_tc=lambda *a: tc,
                fetch_rds=lambda *a: bad, sleep_s=0)
            rds_cases = [r for r in out["cases"] if "RDS" in r["label"]]
            self.assertEqual(code, 1)
            self.assertTrue(any(r["status"] in ("ERROR", "WARNING")
                                and abs(r["price_correlation"]) < 0.9
                                for r in rds_cases),
                            f"收益率分化必须被识别: {rds_cases}")

    def test_23_ak_case_thresholds_unchanged(self):
        """akshare 例判定标准不放松:同样 2.25% 口径差,ak 例仍 WARNING,
        证明放宽只作用于 RDS 对照例。"""
        tc = _mk_bars(35)
        ak_scaled = _scaled(tc, 0.9775)
        with tempfile.TemporaryDirectory() as td:
            code, out = di.run_inspection(
                out_dir=td,
                fetch_ak=lambda *a: ak_scaled, fetch_tc=lambda *a: tc,
                sleep_s=0)
            ak_cases = [r for r in out["cases"] if "RDS" not in r["label"]]
            self.assertTrue(all(r["status"] == "WARNING" for r in ak_cases),
                            f"ak 例判定不应被放宽: {ak_cases}")


if __name__ == "__main__":
    unittest.main()
