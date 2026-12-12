"""W3.6 CLI 单元测试 + 冒烟测试。

覆盖：
  1. argparse 入口解析
  2. _load_sector_map 校验（缺失 / 非法格式）
  3. _resolve_runs_dir 路径解析
  4. format_text / format_json / format_csv 输出格式
  5. main() 多 run / 单 run / 错误 run 行为
  6. 端到端冒烟（CLI 进程）
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quant.backtest.attribution import AttributionEngine  # noqa: F401
from quant.backtest.attribution_cli import (
    _build_parser,
    _load_run_json,
    _load_sector_map,
    _resolve_runs_dir,
    format_csv,
    format_json,
    format_text,
    main,
)

# ─────────────────── argparse ───────────────────

class TestArgparse:

    def test_required_run_id(self):
        with pytest.raises(SystemExit):
            _build_parser().parse_args([])

    def test_single_run_id(self):
        args = _build_parser().parse_args(["abc123"])
        assert args.run_ids == ["abc123"]
        assert args.output == "text"
        assert args.benchmark == "sh000001"

    def test_multiple_run_ids(self):
        args = _build_parser().parse_args(["a", "b", "c"])
        assert args.run_ids == ["a", "b", "c"]

    def test_output_json(self):
        args = _build_parser().parse_args(["x", "--output", "json"])
        assert args.output == "json"

    def test_sector_map(self, tmp_path):
        sm = tmp_path / "map.json"
        sm.write_text('{"600000": "FIN"}', encoding="utf-8")
        args = _build_parser().parse_args(["x", "--sector-map", str(sm)])
        assert args.sector_map == str(sm)

    def test_runs_dir(self, tmp_path):
        args = _build_parser().parse_args(["x", "--runs-dir", str(tmp_path)])
        assert str(tmp_path) in args.runs_dir


# ─────────────────── _load_sector_map ───────────────────

class TestSectorMap:

    def test_none_returns_none(self):
        assert _load_sector_map(None) is None

    def test_valid(self, tmp_path):
        p = tmp_path / "sm.json"
        p.write_text('{"600000": "FIN", "600036": "TECH"}', encoding="utf-8")
        assert _load_sector_map(str(p)) == {"600000": "FIN", "600036": "TECH"}

    def test_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            _load_sector_map(str(tmp_path / "nope.json"))

    def test_invalid_format(self, tmp_path):
        p = tmp_path / "sm.json"
        p.write_text('["not", "a", "dict"]', encoding="utf-8")
        with pytest.raises(TypeError):
            _load_sector_map(str(p))


# ─────────────────── _resolve_runs_dir ───────────────────

class TestRunsDir:

    def test_explicit_override(self, tmp_path):
        assert _resolve_runs_dir(str(tmp_path)) == tmp_path

    def test_default_is_deploy_runs(self):
        p = _resolve_runs_dir(None)
        assert p.name == "runs"
        assert p.parent.name == "deploy"


# ─────────────────── _load_run_json ───────────────────

class TestLoadRun:

    def _make_run(self, tmp_path, run_id="r1"):
        rec = {"id": run_id, "symbol": "X", "nav": [], "trades": []}
        (tmp_path / f"{run_id}.json").write_text(json.dumps(rec), encoding="utf-8")
        return tmp_path

    def test_load_with_id(self, tmp_path):
        self._make_run(tmp_path)
        rec = _load_run_json(tmp_path, "r1")
        assert rec["id"] == "r1"

    def test_load_with_json_suffix(self, tmp_path):
        self._make_run(tmp_path)
        rec = _load_run_json(tmp_path, "r1.json")
        assert rec["id"] == "r1"

    def test_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            _load_run_json(tmp_path, "nope")


# ─────────────────── formatters ───────────────────

def _sample_result():
    return {
        "run_id": "r1", "symbol": "600000",
        "attribution": {
            "start_date": "2024-01-02", "end_date": "2024-01-31",
            "cumulative": {
                "allocation": 0.052, "selection": 0.083,
                "interaction": 0.024, "active": 0.159,
                "portfolio_return": 0.42, "benchmark_return": 0.261,
            },
            "info_ratio": 1.45, "tracking_error": 0.109,
            "sector_summary": {
                "TECH": {"allocation": 0.031, "selection": 0.058,
                         "interaction": 0.012, "total": 0.101, "avg_weight": 0.45},
                "FIN": {"allocation": 0.021, "selection": 0.025,
                        "interaction": 0.012, "total": 0.058, "avg_weight": 0.55},
            },
            "per_day": [
                {"date": "2024-01-02", "portfolio_return": 0.01,
                 "benchmark_return": 0.005, "active_return": 0.005,
                 "allocation": 0.002, "selection": 0.003, "interaction": 0.0005},
            ],
        },
    }


class TestFormatText:

    def test_basic(self):
        out = format_text(_sample_result())
        assert "Brinson-Fachler" in out or "Cumulative" in out
        assert "Allocation" in out
        assert "Selection" in out
        assert "Interaction" in out
        assert "Active" in out
        assert "TECH" in out
        assert "FIN" in out
        assert "5.20%" in out   # allocation 5.2%

    def test_error_case(self):
        err = {"run_id": "r1", "error": "run_not_found"}
        out = format_text(err)
        assert "[ERROR]" in out
        assert "r1" in out


class TestFormatJson:

    def test_basic(self):
        out = format_json(_sample_result())
        d = json.loads(out)
        assert d["run_id"] == "r1"
        assert "attribution" in d

    def test_pretty(self):
        out = format_json(_sample_result(), pretty=True)
        assert "\n" in out
        assert "  " in out  # indentation

    def test_error(self):
        err = {"run_id": "x", "error": "compute_failed"}
        out = format_json(err)
        d = json.loads(out)
        assert d["error"] == "compute_failed"


class TestFormatCsv:

    def test_basic(self):
        out = format_csv(_sample_result())
        assert "run_id,symbol,date" in out
        assert "r1" in out
        assert "600000" in out
        assert "2024-01-02" in out

    def test_error(self):
        err = {"run_id": "x", "error": "run_not_found"}
        out = format_csv(err)
        assert "error" in out.lower()


# ─────────────────── main() ───────────────────

class TestMain:

    def test_text_single_run(self, tmp_path, capsys, monkeypatch):
        """构造 mock run JSON，调用 main() 输出 text 格式。"""
        rec = {
            "id": "r1", "symbol": "600000",
            "nav": [{"date": "2024-01-02", "value": 100000},
                    {"date": "2024-01-03", "value": 100500}],
            "trades": [
                {"date": "2024-01-02", "side": "buy", "code": "600000",
                 "shares": 100, "price": 10.0, "fee": 0.3},
            ],
        }
        (tmp_path / "r1.json").write_text(json.dumps(rec), encoding="utf-8")
        monkeypatch.setattr("sys.argv", ["attribution", "r1", "--runs-dir", str(tmp_path)])

        rc = main()
        assert rc == 0
        out = capsys.readouterr().out
        assert "r1" in out
        assert "600000" in out

    def test_json_single_run(self, tmp_path, capsys, monkeypatch):
        rec = {"id": "r2", "symbol": "X",
               "nav": [{"date": "2024-01-02", "value": 100000},
                       {"date": "2024-01-03", "value": 100500}],
               "trades": []}
        (tmp_path / "r2.json").write_text(json.dumps(rec), encoding="utf-8")
        monkeypatch.setattr("sys.argv", ["attribution", "r2",
                                        "--output", "json", "--runs-dir", str(tmp_path)])
        rc = main()
        assert rc == 0
        out = capsys.readouterr().out
        d = json.loads(out)
        assert d["run_id"] == "r2"

    def test_multiple_runs_json(self, tmp_path, capsys, monkeypatch):
        for i in range(3):
            rec = {"id": f"r{i}", "symbol": "X",
                   "nav": [{"date": "2024-01-02", "value": 100000},
                           {"date": "2024-01-03", "value": 100500}],
                   "trades": []}
            (tmp_path / f"r{i}.json").write_text(json.dumps(rec), encoding="utf-8")
        monkeypatch.setattr("sys.argv", ["attribution", "r0", "r1", "r2",
                                        "--output", "json", "--runs-dir", str(tmp_path)])
        rc = main()
        assert rc == 0
        out = capsys.readouterr().out
        d = json.loads(out)
        assert "results" in d
        assert len(d["results"]) == 3

    def test_missing_run_returns_error(self, tmp_path, capsys, monkeypatch):
        del capsys
        monkeypatch.setattr("sys.argv", ["attribution", "missing_id",
                                        "--runs-dir", str(tmp_path)])
        rc = main()
        # 单个 run 缺失 → 返回非零
        assert rc == 1

    def test_sector_map_invalid(self, tmp_path, capsys, monkeypatch):
        bad = tmp_path / "bad.json"
        bad.write_text('["not", "dict"]', encoding="utf-8")
        monkeypatch.setattr("sys.argv", ["attribution", "x",
                                        "--sector-map", str(bad)])
        rc = main()
        assert rc == 2
        err = capsys.readouterr().err
        assert "ERROR" in err or "sector_map" in err.lower()


# ─────────────────── 端到端冒烟 ───────────────────

class TestE2ESmoke:

    def test_module_invocation(self, tmp_path):
        """python -m quant.backtest.attribution_cli <args> 端到端测试。"""
        rec = {"id": "smoke", "symbol": "TEST",
               "nav": [{"date": "2024-01-02", "value": 100000},
                       {"date": "2024-01-03", "value": 100500}],
               "trades": [
                   {"date": "2024-01-02", "side": "buy", "code": "TEST",
                    "shares": 100, "price": 10.0, "fee": 0.3},
               ]}
        (tmp_path / "smoke.json").write_text(json.dumps(rec), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path.cwd()) + os.pathsep + env.get("PYTHONPATH", "")

        result = subprocess.run(
            [sys.executable, "-m", "quant.backtest.attribution_cli",
             "smoke", "--output", "json", "--runs-dir", str(tmp_path)],
            capture_output=True, text=True, env=env, timeout=30,
        )
        assert result.returncode == 0, f"stderr: {result.stderr}"
        d = json.loads(result.stdout)
        assert d["run_id"] == "smoke"
        assert "attribution" in d

    def test_module_help(self):
        """--help 输出。"""
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path.cwd()) + os.pathsep + env.get("PYTHONPATH", "")
        result = subprocess.run(
            [sys.executable, "-m", "quant.backtest.attribution_cli", "--help"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=env, timeout=10,
        )
        assert result.returncode == 0
        assert "Brinson-Fachler" in result.stdout
        assert "--output" in result.stdout
        assert "--sector-map" in result.stdout
