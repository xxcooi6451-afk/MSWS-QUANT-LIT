<#
Print or register the Windows Task Scheduler entry for the theme close pipeline.
No system change occurs unless -Register is supplied explicitly.
#>
param(
    [string]$TaskName = 'VibeTradingThemeClose',
    [string]$SupervisionTaskName = 'VibeTradingStockDBPreflight',
    [string]$StartTime = '19:30',
    [switch]$Register
)

$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot 'run_theme_close.ps1'
$action = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$launcher`""
$supervisionLauncher = Join-Path $PSScriptRoot 'run_stockdb_supervisor.ps1'
$supervisionAction = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$supervisionLauncher`" -Command ensure-running"
$supervisionTimes = @('18:45', '19:25')

if (-not $Register) {
    [pscustomobject]@{
        registered = $false
        task_name = $TaskName
        start_time = $StartTime
        supervision_task_name = $SupervisionTaskName
        supervision_times = $supervisionTimes
        timezone = 'Asia/Shanghai'
        action = $action
        supervision_action = $supervisionAction
    } | ConvertTo-Json
    exit 0
}

$taskAction = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$launcher`""
$trigger = New-ScheduledTaskTrigger -Daily -At $StartTime
$settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -MultipleInstances IgnoreNew `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries
Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $taskAction `
    -Trigger $trigger `
    -Settings $settings `
    -Description 'TDX/StockDB point-in-time theme evidence; research only' `
    -Force | Out-Null
Write-Host "Registered $TaskName at $StartTime; launcher=$launcher"

$supervisionTaskAction = New-ScheduledTaskAction -Execute 'powershell.exe' `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$supervisionLauncher`" -Command ensure-running"
$supervisionTriggers = @($supervisionTimes | ForEach-Object {
    New-ScheduledTaskTrigger -Daily -At $_
})
Register-ScheduledTask `
    -TaskName $SupervisionTaskName `
    -Action $supervisionTaskAction `
    -Trigger $supervisionTriggers `
    -Settings $settings `
    -Description 'Start/check StockDB before theme close; no data collection' `
    -Force | Out-Null
Write-Host "Registered $SupervisionTaskName at $($supervisionTimes -join ', '); launcher=$supervisionLauncher"
