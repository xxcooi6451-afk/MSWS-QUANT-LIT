<#
本机日备（P3-3）：runs / backtest.db / audit / anchor。
用法:
  powershell -ExecutionPolicy Bypass -File scripts\backup_prod.ps1
  powershell -ExecutionPolicy Bypass -File scripts\backup_prod.ps1 -Dest D:\vibe-backup
#>
param(
    [string]$Dest = ''
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$ts = Get-Date -Format 'yyyyMMdd_HHmmss'
if (-not $Dest) { $Dest = Join-Path $repo "backups\$ts" }
New-Item -ItemType Directory -Force $Dest | Out-Null

$items = @(
    @{ Src = (Join-Path $repo 'runs'); Rel = 'runs' },
    @{ Src = (Join-Path $repo 'deploy\data'); Rel = 'deploy_data' },
    @{ Src = (Join-Path $repo 'deploy\runs'); Rel = 'deploy_runs' }
)

foreach ($it in $items) {
    if (-not (Test-Path $it.Src)) {
        Write-Host "SKIP missing $($it.Src)"
        continue
    }
    $target = Join-Path $Dest $it.Rel
    Write-Host "COPY $($it.Src) -> $target"
    Copy-Item -Path $it.Src -Destination $target -Recurse -Force
}

# 显式点名关键事实文件（若在 runs 根）
foreach ($name in @('audit.jsonl', 'audit_anchor.json', 'audit_report.json', 'backtest.db')) {
    $p = Join-Path $repo "runs\$name"
    if (Test-Path $p) {
        Copy-Item $p (Join-Path $Dest $name) -Force
        Write-Host "COPY $p"
    }
    $p2 = Join-Path $repo "deploy\data\$name"
    if (Test-Path $p2) {
        Copy-Item $p2 (Join-Path $Dest "deploy_data_$name") -Force
        Write-Host "COPY $p2"
    }
}

Write-Host "OK: backup at $Dest"
exit 0
