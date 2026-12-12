<#
Run the after-close TDX/StockDB pipeline and append its output to one log.
Windows Task Scheduler should call this script at 19:30 Asia/Shanghai.
#>
param(
    [string]$TradeDate = '',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { $python = 'python' }
if (-not $env:STOCKDB_HOME) {
    # Keep this file ASCII-only: Windows PowerShell 5.1 misreads UTF-8 without BOM.
    $stockDbFolder = -join ([char[]](0x6570, 0x636e, 0x5e93))
    $env:STOCKDB_HOME = Join-Path "D:\$stockDbFolder" 'stockdb'
}
$env:PYTHONUTF8 = '1'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$logDir = Join-Path $repo 'logs\theme_close'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$pythonArgs = @(Join-Path $repo 'scripts\theme_close_daily.py')
if ($TradeDate) { $pythonArgs += @('--date', $TradeDate) }
if ($DryRun) { $pythonArgs += '--dry-run' }

$prev = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $python -u @pythonArgs 2>&1 | Tee-Object -FilePath (Join-Path $logDir 'theme_close.log') -Append
$exitCode = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($exitCode -ne 0) {
    Write-Host "FAIL: theme close exit=$exitCode"
    exit $exitCode
}
Write-Host 'OK: theme close'
exit 0
