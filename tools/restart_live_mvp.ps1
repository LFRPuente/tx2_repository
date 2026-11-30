param([string]$TaskName = "TX2 Live MVP")

$ErrorActionPreference = "Stop"
$root = [IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
Stop-ScheduledTask -TaskName $TaskName

# Task Scheduler can stop PowerShell while leaving its Python descendants alive.
$owned = Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq "python.exe" -and
    $_.CommandLine -like "*$root*" -and
    $_.CommandLine -match '(run_live_mvp_production|live_mvp_app)\.py'
}
foreach ($process in $owned) {
    $previousErrorAction = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        $killOutput = & "$env:WINDIR\System32\taskkill.exe" /PID $process.ProcessId /T /F 2>&1
    }
    finally {
        $ErrorActionPreference = $previousErrorAction
    }
    Wait-Process -Id $process.ProcessId -Timeout 10 -ErrorAction SilentlyContinue
    $remaining = Get-Process -Id $process.ProcessId -ErrorAction SilentlyContinue
    if ($remaining -and -not $remaining.HasExited) {
        throw "The verified Live process $($process.ProcessId) did not stop."
    }
}
$relayPath = Join-Path $root "outputs\media_gateway\mediamtx.exe"
Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq "mediamtx.exe" -and $_.ExecutablePath -eq $relayPath
} | ForEach-Object { Stop-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }

$deadline = (Get-Date).AddSeconds(15)
do {
    $listener = Get-NetTCPConnection -LocalPort 8767 -State Listen -ErrorAction SilentlyContinue
    if (-not $listener) { break }
    Start-Sleep -Milliseconds 250
} while ((Get-Date) -lt $deadline)
if ($listener) { throw "Port 8767 is still occupied; no unrelated process was stopped." }
Start-ScheduledTask -TaskName $TaskName
Write-Output "Live MVP restarted. Check /api/live/status and /api/health."
