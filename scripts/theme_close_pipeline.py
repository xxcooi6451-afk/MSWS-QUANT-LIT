"""收盘题材主线流水线：数据采集 → TDX/StockDB 证据 → 持续度页面。

用法：
  python scripts/theme_close_pipeline.py
  python scripts/theme_close_pipeline.py --skip-sectors --run-verify
  python scripts/theme_close_pipeline.py --n 22 --top-n 10
  python scripts/theme_close_pipeline.py --date 20261117 --skip-stockdb

默认保存 TDX 全成分快照、导入当日涨停事件并生成 StockDB 证据卡。
StockDB 退出码 2 表示质量拒绝，流水线保留报表并以退出码 2 失败。
本脚本不会修改生产题材评分、排名或交易信号。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import socket
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _run(cmd: list[str]) -> dict:
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(
        cmd,
        cwd=_REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out = (p.stdout or "").strip()
    err = (p.stderr or "").strip()
    if out:
        print(out)
    if err:
        print(err, file=sys.stderr)
    return {"cmd": cmd, "returncode": p.returncode, "stdout": out, "stderr": err}


def _json_result(step: dict) -> dict:
    try:
        payload = json.loads(step.get("stdout") or "")
    except (TypeError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _public_step(step: dict) -> dict:
    out = {"cmd": step.get("cmd"), "returncode": step.get("returncode")}
    result = step.get("result") or _json_result(step)
    if result:
        out["result"] = result
    return out


def _stockdb_preflight(home: str, host: str, port: str | int) -> dict:
    """Fail before external collection when the local StockDB endpoint is down."""
    result = {"ok": False, "stockdb_home": home, "host": host, "port": port}
    if not home:
        result["error"] = "stockdb-home is required before collection"
        return result
    sdk_path = Path(home) / "pybao" / "stockdb.pyd"
    result["sdk"] = str(sdk_path)
    if not sdk_path.is_file():
        result["error"] = f"StockDB SDK not found: {sdk_path}"
        return result
    try:
        port_number = int(port)
    except (TypeError, ValueError) as exc:
        result["error"] = f"invalid StockDB port: {port!r}"
        result["error_detail"] = str(exc)
        return result
    if not 1 <= port_number <= 65535:
        result["error"] = f"invalid StockDB port: {port!r}"
        return result
    result["port"] = port_number
    try:
        with socket.create_connection((host, port_number), timeout=3.0):
            pass
    except OSError as exc:
        result["error"] = (
            f"StockDB endpoint unavailable: {host}:{port_number}; "
            "start stockdb.exe before the close pipeline"
        )
        result["error_detail"] = str(exc)
        return result
    result["ok"] = True
    return result


def main(argv: list[str] | None = None) -> int:
    # Upstream decoding failures must not hide the pipeline's own JSON result
    # when the scheduled task runs under a legacy Windows console code page.
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(errors="replace")

    ap = argparse.ArgumentParser(description="题材收盘流水线")
    ap.add_argument("--skip-sectors", action="store_true", help="跳过 update_sectors")
    ap.add_argument("--skip-zt-ladder", action="store_true", help="跳过东财涨停池天梯")
    ap.add_argument(
        "--skip-fflow-hist", action="store_true", help="跳过概念资金日线回补"
    )
    ap.add_argument(
        "--skip-tdx-concepts",
        action="store_true",
        help="跳过 TDX 成分快照及当日涨停事件入库",
    )
    ap.add_argument("--skip-stockdb", action="store_true", help="跳过 StockDB 资金证据")
    ap.add_argument(
        "--skip-shadow",
        action="store_true",
        help="跳过严格 PIT 影子样本和下一交易日标签沉淀",
    )
    ap.add_argument(
        "--skip-theme-daily",
        action="store_true",
        help="跳过 theme_daily 日契约（行业日榜等）写入",
    )
    ap.add_argument(
        "--stockdb-home",
        default=os.getenv("STOCKDB_HOME", ""),
        help="StockDB 安装目录；默认读取 STOCKDB_HOME",
    )
    ap.add_argument(
        "--run-verify", action="store_true", help="跑 theme_verify/run 对账"
    )
    ap.add_argument(
        "--write-mainline", action="store_true", help="写入今日主线验证假设"
    )
    ap.add_argument("--n", type=int, default=22)
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--date", default=None)
    args = ap.parse_args(argv)

    raw_d8 = str(args.date or datetime.now().strftime("%Y%m%d")).replace("-", "")[:8]
    try:
        end = datetime.strptime(raw_d8, "%Y%m%d")
    except ValueError:
        ap.error(f"bad date: {args.date}")
    d8 = end.strftime("%Y%m%d")
    trade_date = end.strftime("%Y-%m-%d")

    steps: list[dict] = []
    py = sys.executable
    ladder_path = _REPO / "outputs" / "lianban" / f"lianban_ladder_{d8}.csv"
    stockdb_out_dir = _REPO / "outputs" / "theme_fund" / "full"
    shadow_out_dir = (
        _REPO / "outputs" / "theme_fund" / "shadow_pit" / f"through_{d8}"
    )
    tdx_snapshot_id = None
    stockdb_outputs: dict = {}
    shadow_result: dict = {}

    def artifacts() -> dict:
        return {
            "tdx_concept_db": str(_REPO / "data" / "tdx_concept.db"),
            "tdx_snapshot_id": tdx_snapshot_id,
            "lianban_ladder": str(ladder_path),
            "theme_daily": str(_REPO / "outputs" / "theme_daily" / d8),
            "stockdb_out_dir": str(stockdb_out_dir),
            "stockdb": stockdb_outputs,
            "shadow": shadow_result,
        }

    def fail(step: str, returncode: int = 1) -> int:
        print(
            json.dumps(
                {
                    "ok": False,
                    "step": step,
                    "failure_kind": "quality_gate" if returncode == 2 else "execution",
                    "trade_date": trade_date,
                    "artifacts": artifacts(),
                    "steps": steps,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return returncode

    if not args.skip_stockdb:
        preflight = _stockdb_preflight(
            args.stockdb_home,
            os.getenv("STOCKDB_HOST", "127.0.0.1") or "127.0.0.1",
            os.getenv("STOCKDB_PORT", "7899"),
        )
        steps.append({
            "cmd": ["stockdb_preflight"],
            "returncode": 0 if preflight["ok"] else 1,
            "result": preflight,
        })
        if not preflight["ok"]:
            return fail("stockdb_preflight")

    if not args.skip_sectors:
        steps.append(_run([py, str(_REPO / "home" / "update_sectors.py"), "--no-l3"]))
        if steps[-1]["returncode"] != 0:
            return fail("update_sectors")

    # 东财涨停池补天梯（TDX 日线尚未落盘时仍可对齐资金精确日）
    if not args.skip_zt_ladder:
        zt_cmd = [py, str(_REPO / "scripts" / "em_zt_ladder.py")]
        zt_cmd.extend(["--date", d8])
        steps.append(_run(zt_cmd))
        # 空池不阻断流水线（非交易日/接口空）
        if steps[-1]["returncode"] not in (0, 2):
            return fail("em_zt_ladder")

    # 先固化当时成分，再导入同日事件；后续证据卡不得回退当前成分。
    if not args.skip_tdx_concepts:
        tdx_cmd = [
            py,
            str(_REPO / "scripts" / "tdx_build_concept_db.py"),
            "--rebuild",
            "--ingest-zt",
            str(ladder_path),
            "--skip-top-concepts",
        ]
        steps.append(_run(tdx_cmd))
        if steps[-1]["returncode"] != 0:
            return fail("tdx_build_concept_db")
        match = re.search(r"(?m)^\s*snapshot=(\S+)", steps[-1].get("stdout") or "")
        if match:
            tdx_snapshot_id = match.group(1)
            steps[-1]["result"] = {"snapshot_id": tdx_snapshot_id}

    # 概念资金日线回补（填 RPT 近端无历史的断档；已存在文件默认跳过）
    if not args.skip_fflow_hist:
        start = end - timedelta(days=max(25, int(args.n) + 5))
        fflow_cmd = [
            py,
            str(_REPO / "scripts" / "em_concept_fflow_hist.py"),
            "--from",
            start.strftime("%Y%m%d"),
            "--to",
            d8,
            "--workers",
            "8",
        ]
        steps.append(_run(fflow_cmd))
        if steps[-1]["returncode"] != 0:
            return fail("em_concept_fflow_hist")

    # StockDB 在东财同日快照之后运行，确保对账读取同一历史日期。
    if not args.skip_stockdb:
        stockdb_cmd = [
            py,
            str(_REPO / "scripts" / "stockdb_theme_fund.py"),
            "--date",
            d8,
            "--out-dir",
            str(stockdb_out_dir),
        ]
        if args.stockdb_home:
            stockdb_cmd.extend(["--stockdb-home", args.stockdb_home])
        steps.append(_run(stockdb_cmd))
        stockdb_result = _json_result(steps[-1])
        stockdb_outputs = dict(stockdb_result.get("outputs") or {})
        if steps[-1]["returncode"] != 0:
            return fail("stockdb_theme_fund", int(steps[-1]["returncode"]))

    # 日契约：行业日榜等落盘（页面/API 只读，不在请求路径回补）
    if not args.skip_theme_daily:
        daily_cmd = [
            py,
            str(_REPO / "scripts" / "build_theme_daily.py"),
            "--date",
            d8,
        ]
        steps.append(_run(daily_cmd))
        if steps[-1]["returncode"] != 0:
            return fail("build_theme_daily")

    # 甘特页（只读 theme_daily + 其它已落盘数据）
    page_cmd = [
        py,
        str(_REPO / "scripts" / "theme_persistence_page.py"),
        "--n",
        str(args.n),
        "--top-n",
        str(args.top_n),
        "--calendar-days",
        "30",
        "--date",
        trade_date,
    ]
    steps.append(_run(page_cmd))
    if steps[-1]["returncode"] != 0:
        return fail("persistence_page")

    if not args.skip_shadow:
        shadow_cmd = [
            py,
            str(_REPO / "scripts" / "stockdb_theme_fund_shadow.py"),
            "--start",
            "20200101",
            "--end",
            d8,
            "--membership-mode",
            "point_in_time",
            "--out-dir",
            shadow_out_dir.as_posix(),
        ]
        steps.append(_run(shadow_cmd))
        shadow_result = _json_result(steps[-1])
        if shadow_result:
            shadow_result["dataset"] = str(
                shadow_out_dir / "stockdb_theme_shadow_dataset.json"
            )
            steps[-1]["result"] = shadow_result
        if steps[-1]["returncode"] != 0:
            return fail("stockdb_theme_fund_shadow", int(steps[-1]["returncode"]))

    import deploy.theme_radar as tr

    persist = tr.get_theme_persistence(date=trade_date, n=args.n, top_n=args.top_n)
    mainline_info = {
        "trade_date": persist.get("trade_date"),
        "label": ((persist.get("mainline") or {}).get("primary") or {}).get("label")
        or (persist.get("active_leader") or {}).get("label"),
        "lifecycle": (persist.get("mainline") or {}).get("lifecycle"),
        "leader": (persist.get("mainline") or {}).get("leader"),
        "fund": persist.get("fund"),
    }

    verify_write = None
    if args.write_mainline:
        verify_write = tr.write_mainline_verify(date=trade_date)
        steps.append(
            {
                "cmd": ["write_mainline_verify"],
                "returncode": 0 if verify_write.get("ok") else 1,
                "result": {
                    "ok": verify_write.get("ok"),
                    "id": (verify_write.get("hypothesis") or {}).get("id"),
                    "error": verify_write.get("error"),
                },
            }
        )

    verify_run = None
    if args.run_verify:
        verify_run = tr.run_theme_verify(asof=trade_date)
        steps.append(
            {
                "cmd": ["run_theme_verify"],
                "returncode": 0 if verify_run.get("ok") else 1,
                "result": {
                    "ok": verify_run.get("ok"),
                    "n": verify_run.get("n"),
                },
            }
        )

    summary = {
        "ok": True,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "trade_date": trade_date,
        "mainline": mainline_info,
        "artifacts": artifacts(),
        "verify_write": verify_write,
        "verify_run": verify_run,
        "ranking_integration": "disabled",
        "steps": [_public_step(step) for step in steps],
        "hint": (
            "日契约 outputs/theme_daily/YYYYMMDD/；"
            "甘特页 outputs/theme_path_vote/theme_persistence_month.html；"
            "雷达顶部主线卡可一键验证"
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
