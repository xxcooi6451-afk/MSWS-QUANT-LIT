"""P4-4 性能预算报表 契约测试。

合成审计行，全程不碰真实日志目录/网络。
覆盖：百分位计算 / 按路径聚合 / 错误率 / 预算判定 / 报告文件 / 退出码。
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from deploy import perf_budget as pb


def _row(path, ms, status=200, ts=1790000000.0):
    return {"ts": ts, "method": "GET", "path": path, "status": status, "ms": ms}


class TestPerfBudget(unittest.TestCase):

    def test_01_percentile_basic(self):
        """p50/p95/max 线性插值正确。"""
        vals = [100 * i for i in range(1, 101)]  # 100..10000
        self.assertEqual(pb._pct(vals, 50), 5050)
        self.assertEqual(pb._pct(vals, 95), 9505)
        self.assertEqual(pb._pct([], 95), 0)

    def test_02_summarize_groups_by_path(self):
        """按 path 聚合：count/err_count/err_rate/p95/max。"""
        rows = [_row('/api/a', 100), _row('/api/a', 300),
                _row('/api/a', 500, status=500), _row('/api/b', 50)]
        st = pb.summarize(rows)
        self.assertEqual(set(st.keys()), {'/api/a', '/api/b'})
        a = st['/api/a']
        self.assertEqual(a['count'], 3)
        self.assertEqual(a['err_count'], 1)
        self.assertAlmostEqual(a['err_rate'], 1 / 3)
        self.assertEqual(a['max_ms'], 500)
        self.assertEqual(st['/api/b']['p50_ms'], 50)

    def test_03_budget_over_when_p95_exceeds(self):
        """p95 超预算 → OVER 且 overall worse。"""
        stats = {'/api/slow': {'count': 10, 'err_count': 0, 'err_rate': 0.0,
                               'p50_ms': 900, 'p95_ms': 2500, 'max_ms': 3000}}
        budget = {'/api/slow': 2000}
        res, worst = pb.evaluate(stats, budget)
        self.assertEqual(res['/api/slow']['status'], 'OVER')
        self.assertEqual(res['/api/slow']['budget_ms'], 2000)
        self.assertEqual(worst, 'OVER')

    def test_04_unknown_path_uses_default_budget(self):
        """无专属预算的 path 走默认预算。"""
        stats = {'/api/xyz': {'count': 1, 'err_count': 0, 'err_rate': 0.0,
                              'p50_ms': 10, 'p95_ms': 10, 'max_ms': 10}}
        res, worst = pb.evaluate(stats, {})
        self.assertEqual(res['/api/xyz']['budget_ms'], pb.DEFAULT_BUDGET_MS)
        self.assertEqual(worst, 'OK')

    def test_05_err_rate_over_budget_flags_over(self):
        """错误率超 5% 也判 OVER（性能之外的稳定性预算）。"""
        stats = {'/api/x': {'count': 10, 'err_count': 1, 'err_rate': 0.1,
                            'p50_ms': 10, 'p95_ms': 10, 'max_ms': 10}}
        res, worst = pb.evaluate(stats, {})
        self.assertEqual(res['/api/x']['status'], 'OVER')
        self.assertEqual(worst, 'OVER')

    def test_06_load_rows_reads_audit_dir(self):
        """load_rows 从审计目录读取近 N 天行，坏行容错，只含带 ms 的 /api 行。"""
        with tempfile.TemporaryDirectory() as td:
            day = pb._day_name(1790000000.0)
            lines = [json.dumps(_row('/api/a', 100, ts=1790000000.0)),
                     '{"bad json',
                     json.dumps({'ts': 1790000000.0, 'path': '/x'})]
            Path(td, f'audit-{day}.jsonl').write_text(
                '\n'.join(lines), encoding='utf-8')
            rows = pb.load_rows(td, days=2, now=1790000000.0)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['path'], '/api/a')

    def test_07_run_report_writes_file_and_exit_code(self):
        """run_report：写 logs/perf/YYYYmmdd.json；超标→exit 1，否则 0。"""
        rows_ok = [_row('/api/a', 100), _row('/api/a', 200)]
        rows_bad = [_row('/api/slow', 500) for _ in range(20)]
        with tempfile.TemporaryDirectory() as td:
            code, doc = pb.run_report(audit_dir=td, out_dir=td,
                                      rows=rows_ok, now=1790000000.0)
            self.assertEqual(code, 0)
            self.assertEqual(doc['worst'], 'OK')
            files = list(Path(td).glob('*.json'))
            self.assertEqual(len(files), 1)
            self.assertRegex(files[0].name, r'^\d{8}\.json$')
            saved = json.loads(files[0].read_text(encoding='utf-8'))
            for k in ('generated_at', 'window_days', 'rows', 'paths', 'worst'):
                self.assertIn(k, saved)

        with tempfile.TemporaryDirectory() as td:
            code, doc = pb.run_report(audit_dir=td, out_dir=td,
                                      rows=rows_bad, now=1790000000.0,
                                      budget={'/api/slow': 100})
            self.assertEqual(code, 1)
            self.assertEqual(doc['worst'], 'OVER')

    def test_08_empty_logs_all_ok(self):
        """无审计数据时不误报：exit 0，paths 为 {}。"""
        with tempfile.TemporaryDirectory() as td:
            code, doc = pb.run_report(audit_dir=td, out_dir=td,
                                      rows=None, now=1790000000.0)
            self.assertEqual(code, 0)
            self.assertEqual(doc['paths'], {})
            self.assertEqual(doc['rows'], 0)
    def test_09_401_excluded_from_err_rate(self):
        """401 属鉴权拒绝预期行为，不计入错误率。"""
        rows = [_row('/api/a', 10, status=401) for _ in range(9)]
        rows.append(_row('/api/a', 10))
        st = pb.summarize(rows)
        self.assertEqual(st['/api/a']['err_count'], 0)
        self.assertEqual(st['/api/a']['err_rate'], 0.0)


if __name__ == '__main__':
    unittest.main()
