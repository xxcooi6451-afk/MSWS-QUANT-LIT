@echo off
REM ============================================================
REM Full regression + evidence persistence (junitxml + stdout log)
REM
REM Why: long full-regression runs (~10 min) run bare via pytest
REM leave error evidence only in session memory (2026-09-23 full
REM regression 575.84s / 39 failed raw output was lost this way).
REM
REM Usage:
REM   Full regression (default): scripts\run_regression.bat
REM   Scoped:                    scripts\run_regression.bat tests\contracts\test_m2_default_switch.py
REM   Pass-through args:         scripts\run_regression.bat -m "not stress" -q
REM
REM Output:
REM   logs\pytest\regression_YYYYMMDD_HHMMSS.log   stdout+stderr
REM   logs\pytest\regression_YYYYMMDD_HHMMSS.xml   JUnit XML
REM ============================================================

setlocal EnableDelayedExpansion

REM Project root = script parent dir (no drive letter hardcode, works in CI checkout too)
for %%i in ("%~dp0..") do set "PROJECT_DIR=%%~fi"
set "REPORT_DIR=%PROJECT_DIR%\logs\pytest"
if not exist "%REPORT_DIR%" mkdir "%REPORT_DIR%"

cd /d "%PROJECT_DIR%"

REM Timestamp via PowerShell (wmic is deprecated/missing on newer Windows)
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "TS=%%i"
set "LOG_FILE=%REPORT_DIR%\regression_%TS%.log"
set "JUNIT_FILE=%REPORT_DIR%\regression_%TS%.xml"

REM Test scope: default = full (exclude stress); pass-through allowed
set "PYTEST_ARGS=%*"
if "%~1"=="" set PYTEST_ARGS=-m "not stress" -q --tb=short

echo === Full regression start %date% %time% ===
echo Report: %LOG_FILE%
echo Scope: %PYTEST_ARGS%

python -m pytest %PYTEST_ARGS% --junitxml="%JUNIT_FILE%" > "%LOG_FILE%" 2>&1
set EXIT_CODE=%errorlevel%

type "%LOG_FILE%"

echo.
echo === exit code %EXIT_CODE%, report: %JUNIT_FILE% ===

endlocal & exit /b %EXIT_CODE%
