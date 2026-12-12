<#
本机 / 计划任务：日审合规报表（P1-2）。
用法:
  powershell -ExecutionPolicy Bypass -File scripts\daily_audit.ps1
  powershell -ExecutionPolicy Bypass -File scripts\daily_audit.ps1 -AnchorSinkFile D:\backup\audit_anchor.json

失败（链篡改 / 锚点截断 / 异地导出失败 / 日志缺失）→ exit 1。
#>
param(
    [string]$Log = '',
    [string]$Anchor = '',
    [string]$Output = '',
    [string]$AnchorSinkFile = ''
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$python = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { $python = 'python' }

$runs = Join-Path $repo 'runs'
New-Item -ItemType Directory -Force $runs | Out-Null

if (-not $Log) { $Log = Join-Path $runs 'audit.jsonl' }
if (-not $Anchor) { $Anchor = Join-Path $runs 'audit_anchor.json' }
if (-not $Output) { $Output = Join-Path $runs 'audit_report.json' }

$args = @(
    (Join-Path $repo 'compliance\audit_report.py'),
    '--log', $Log,
    '--anchor', $Anchor,
    '--output', $Output,
    '--json-only'
)
if ($AnchorSinkFile) {
    $args += @('--anchor-sink-file', $AnchorSinkFile)
} elseif ($env:VIBE_ANCHOR_SINK_FILE) {
    $args += @('--anchor-sink-file', $env:VIBE_ANCHOR_SINK_FILE)
}

Write-Host "[daily_audit] log=$Log"
Write-Host "[daily_audit] anchor=$Anchor"
$prev = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $python @args 2>&1 | ForEach-Object {
    if ($_ -is [System.Management.Automation.ErrorRecord]) {
        Write-Host $_.ToString()
    } else {
        Write-Host $_
    }
}
$rc = $LASTEXITCODE
$ErrorActionPreference = $prev
if ($rc -ne 0) {
    Write-Host "FAIL: daily audit exit=$rc"
    exit $rc
}
Write-Host "OK: daily audit"
exit 0
