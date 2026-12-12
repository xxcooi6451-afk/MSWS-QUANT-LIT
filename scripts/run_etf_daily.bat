@echo off
REM ETF/资金日更（任务计划程序建议收盘后 16:30–18:00）
cd /d D:\vibe-trading
set PYTHONPATH=D:\vibe-trading
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -u scripts\run_etf_daily.py %*
) else (
  py -3 -u scripts\run_etf_daily.py %*
)
