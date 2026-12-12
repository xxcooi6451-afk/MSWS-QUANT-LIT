"""Inspectable, idempotent StockDB supervision for scheduled entrypoints.

The close pipeline itself remains read-only: only a scheduler may start StockDB,
and only before acquiring market data. No mid-run restart is performed on a
healthy listener. P3：端口未监听但进程仍在时，可 heal 杀残留再启。
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts import theme_close_pipeline as pipeline  # noqa: E402

# 运维日程提示（只读文案；不触发远程批量分钟）
DATA_UPDATE_SCHEDULE: dict[str, str] = {
    "daily": "交易日收盘后运行「数据更新.exe」，同步日K / 分钟 / 资金流至完成",
    "before_research": (
        "研究前：python -m scripts.stockdb_supervisor diagnose；"
        "若 process_alive 且 tcp_ok=false → heal"
    ),
    "heal": "python -m scripts.stockdb_supervisor heal --stockdb-home <HOME>",
    "avoid": "禁止远程批量分钟当默认路径；仅本机 127.0.0.1:7899",
}


def list_stockdb_pids() -> list[int]:
    """列出本机 stockdb.exe 进程 PID（失败返回空，永不抛）。"""
    pids: list[int] = []
    try:
        if os.name == "nt":
            out = subprocess.check_output(
                ["tasklist", "/FI", "IMAGENAME eq stockdb.exe", "/FO", "CSV", "/NH"],
                text=True,
                errors="replace",
                timeout=5,
            )
            for line in out.splitlines():
                line = line.strip()
                if not line or line.upper().startswith("INFO:"):
                    continue
                parts = [p.strip().strip('"') for p in line.split(",")]
                if len(parts) >= 2 and parts[0].lower() == "stockdb.exe":
                    try:
                        pids.append(int(parts[1]))
                    except ValueError:
                        continue
        else:
            out = subprocess.check_output(
                ["pgrep", "-f", "stockdb"],
                text=True,
                errors="replace",
                timeout=5,
            )
            for line in out.splitlines():
                line = line.strip()
                if line.isdigit():
                    pids.append(int(line))
    except Exception:
        return []
    # 去重保序
    seen: set[int] = set()
    uniq: list[int] = []
    for p in pids:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def kill_stockdb_processes(pids: list[int] | None = None) -> dict[str, Any]:
    """结束残留 stockdb 进程；返回 {killed, errors, attempted}。"""
    targets = list(pids) if pids is not None else list_stockdb_pids()
    killed: list[int] = []
    errors: list[str] = []
    for pid in targets:
        try:
            if os.name == "nt":
                completed = subprocess.run(
                    ["taskkill", "/PID", str(pid), "/F"],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=8,
                    check=False,
                )
                if completed.returncode == 0:
                    killed.append(pid)
                else:
                    detail = (completed.stderr or completed.stdout or "").strip()
                    errors.append(f"pid={pid}:{detail or completed.returncode}")
            else:
                os.kill(pid, signal.SIGTERM)
                killed.append(pid)
        except Exception as exc:
            errors.append(f"pid={pid}:{exc}")
    return {
        "attempted": targets,
        "killed": killed,
        "errors": errors,
        "ok": bool(killed) or not targets,
    }


def stockdb_status(home: str, host: str, port: str | int) -> dict:
    """Return SDK and endpoint health without changing process state."""
    result = pipeline._stockdb_preflight(home, host, port)
    result["status"] = "running" if result["ok"] else "unavailable"
    return result


def diagnose_stockdb(home: str, host: str, port: str | int) -> dict[str, Any]:
    """只读诊断：预检 + 进程是否存活 + stuck 判定 + 日程 hint（不杀进程）。"""
    status = stockdb_status(home, host, port)
    pids = list_stockdb_pids()
    tcp_ok = bool(status.get("ok"))
    process_alive = bool(pids)
    stuck = bool(process_alive and not tcp_ok)
    out: dict[str, Any] = {
        **status,
        "process_alive": process_alive,
        "pids": pids,
        "stuck_not_listening": stuck,
        "schedule": dict(DATA_UPDATE_SCHEDULE),
        "diagnosis": "ok" if tcp_ok else ("stuck_process" if stuck else "not_running"),
    }
    if tcp_ok:
        out["hint"] = (
            status.get("hint")
            or "StockDB 端口可达；若个股无K线请跑「数据更新.exe」"
        )
    elif stuck:
        out["hint"] = (
            "进程在但不监听端口：视为卡在 LevelDB 打开前。"
            f" 执行 heal 结束 PID {pids} 后重启；"
            "并先跑「数据更新.exe」至完成。"
        )
        out["error"] = status.get("error") or "stockdb_stuck_not_listening"
    else:
        out["hint"] = (
            status.get("error")
            or f"请启动 {home}\\stockdb.exe，确认监听 {host}:{port}；"
            "再用「数据更新.exe」同步后重试"
        )
    return out


def start_stockdb(
    home: str,
    host: str,
    port: str | int,
    *,
    wait_seconds: float = 30.0,
) -> dict:
    """Start the local executable if needed and wait for its TCP endpoint."""
    current = stockdb_status(home, host, port)
    if current["ok"]:
        return {**current, "started": False, "start_attempted": False}

    executable = Path(home) / "stockdb.exe" if home else None
    if executable is None or not executable.is_file():
        return {
            **current,
            "started": False,
            "start_attempted": False,
            "supervision_error": "executable_not_found",
            "executable": str(executable) if executable else None,
        }

    try:
        process = subprocess.Popen(
            [str(executable)],
            cwd=str(executable.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=(
                subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                if os.name == "nt"
                else 0
            ),
        )
    except OSError as exc:
        return {
            **current,
            "started": False,
            "start_attempted": True,
            "supervision_error": "start_failed",
            "supervision_detail": str(exc),
            "executable": str(executable),
        }

    deadline = time.monotonic() + max(0.0, wait_seconds)
    while True:
        process_exit = process.poll()
        if process_exit is not None:
            return {
                **current,
                "started": True,
                "start_attempted": True,
                "pid": process.pid,
                "process_exit_code": process_exit,
                "supervision_error": "process_exited_before_ready",
                "executable": str(executable),
            }

        current = stockdb_status(home, host, port)
        if current["ok"]:
            return {
                **current,
                "started": True,
                "start_attempted": True,
                "pid": process.pid,
                "executable": str(executable),
            }
        if time.monotonic() >= deadline:
            return {
                **current,
                "started": True,
                "start_attempted": True,
                "pid": process.pid,
                "supervision_error": "startup_timeout",
                "executable": str(executable),
                "hint": (
                    "启动超时仍未监听：可能卡在 LevelDB。"
                    " 先 diagnose；若 stuck → heal；再跑数据更新。"
                ),
            }
        time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))


def ensure_stockdb_running(
    home: str,
    host: str,
    port: str | int,
    *,
    wait_seconds: float = 30.0,
    heal_stuck: bool = True,
) -> dict:
    """Idempotent scheduler preflight。

    - 已监听：不重启。
    - 未监听但进程在（stuck）：默认 kill 残留再启（P3），并附 hint。
    - 无进程：直接启动。
    """
    current = stockdb_status(home, host, port)
    if current.get("ok"):
        return {
            **current,
            "started": False,
            "start_attempted": False,
            "healed_stuck": False,
        }

    killed: list[int] = []
    healed = False
    if heal_stuck:
        pids = list_stockdb_pids()
        if pids:
            kill_info = kill_stockdb_processes(pids)
            killed = list(kill_info.get("killed") or [])
            healed = bool(killed)
            if healed:
                time.sleep(0.6)

    result = start_stockdb(home, host, port, wait_seconds=wait_seconds)
    result["healed_stuck"] = healed
    if killed:
        result["killed_pids"] = killed
    if healed and not result.get("hint"):
        result["hint"] = (
            "已结束未监听的残留 stockdb 进程并尝试重启；"
            "若仍失败请先跑「数据更新.exe」"
        )
    elif healed:
        result["hint"] = (
            str(result.get("hint") or "")
            + "；已先清理 stuck 进程 "
            + str(killed)
        ).strip("；")
    return result


def heal_stockdb(
    home: str,
    host: str,
    port: str | int,
    *,
    wait_seconds: float = 30.0,
) -> dict:
    """显式自愈：诊断 →（必要时）杀残留 → 启动。"""
    before = diagnose_stockdb(home, host, port)
    if before.get("ok"):
        return {
            **before,
            "healed_stuck": False,
            "started": False,
            "start_attempted": False,
            "hint": before.get("hint") or "已在监听，无需 heal",
        }
    result = ensure_stockdb_running(
        home, host, port, wait_seconds=wait_seconds, heal_stuck=True,
    )
    result["diagnosis_before"] = before.get("diagnosis")
    result["schedule"] = dict(DATA_UPDATE_SCHEDULE)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("status", "start", "ensure-running", "diagnose", "heal"),
    )
    parser.add_argument(
        "--stockdb-home",
        default=os.getenv("STOCKDB_HOME", ""),
        help="StockDB installation directory; defaults to STOCKDB_HOME",
    )
    parser.add_argument("--host", default=os.getenv("STOCKDB_HOST", "127.0.0.1"))
    parser.add_argument("--port", default=os.getenv("STOCKDB_PORT", "7899"))
    parser.add_argument("--wait-seconds", type=float, default=30.0)
    parser.add_argument(
        "--no-heal-stuck",
        action="store_true",
        help="ensure-running 时不自动结束未监听残留进程",
    )
    args = parser.parse_args(argv)
    if args.wait_seconds < 0:
        parser.error("--wait-seconds must be non-negative")

    home = args.stockdb_home or os.getenv("STOCKDB_HOME", "")
    if args.command == "status":
        result = stockdb_status(home, args.host, args.port)
    elif args.command == "diagnose":
        result = diagnose_stockdb(home, args.host, args.port)
    elif args.command == "heal":
        result = heal_stockdb(
            home, args.host, args.port, wait_seconds=args.wait_seconds,
        )
    elif args.command == "start":
        result = start_stockdb(
            home, args.host, args.port, wait_seconds=args.wait_seconds,
        )
    else:
        result = ensure_stockdb_running(
            home,
            args.host,
            args.port,
            wait_seconds=args.wait_seconds,
            heal_stuck=not args.no_heal_stuck,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
