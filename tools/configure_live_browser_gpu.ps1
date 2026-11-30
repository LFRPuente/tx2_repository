param(
    [ValidateRange(0, 31)]
    [int]$GpuIndex = 0,
    [switch]$Apply,
    [switch]$MaintenanceWindow,
    [string]$RestoreFrom
)

$ErrorActionPreference = "Stop"

function Assert-PendingDriverModel {
    param([string]$Pending, [string]$Expected, [string]$Current)
    if ($Pending.Trim() -ne $Expected) {
        throw "NVIDIA did not accept $Expected mode (current: $Current; pending: $Pending). The RDP policy was not modified."
    }
}

$root = Split-Path -Parent $PSScriptRoot
$policyKey = "HKLM:\SOFTWARE\Policies\Microsoft\Windows NT\Terminal Services"
$policyName = "bEnumerateHWBeforeSW"
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
$elevated = $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$smi = (Get-Command nvidia-smi -ErrorAction Stop).Source
$gpuRows = & $smi --query-gpu=index,name,driver_model.current,driver_model.pending --format=csv,noheader
if ($LASTEXITCODE -ne 0) { throw "Could not read the NVIDIA driver model." }
$gpu = $gpuRows | ConvertFrom-Csv -Header index,name,current,pending |
    Where-Object { [int]$_.index -eq $GpuIndex } | Select-Object -First 1
if (-not $gpu) { throw "GPU $GpuIndex was not found." }
$policy = Get-ItemProperty -LiteralPath $policyKey -ErrorAction SilentlyContinue
$oldValue = if ($policy) { $policy.PSObject.Properties[$policyName] } else { $null }

[pscustomobject]@{
    Computer = $env:COMPUTERNAME
    LogicalProcessors = (Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors
    GpuIndex = $GpuIndex
    GpuName = $gpu.name.Trim()
    CurrentDriverModel = $gpu.current.Trim()
    PendingDriverModel = $gpu.pending.Trim()
    Elevated = $elevated
    RdpHardwarePolicy = if ($oldValue) { $oldValue.Value } else { $null }
} | Format-List

if (-not $Apply) {
    Write-Host "Read-only check. No driver or RDP setting was changed."
    return
}
if (-not $MaintenanceWindow) {
    throw "Use -MaintenanceWindow only after approving interruption of GPU workloads and RDP."
}
if (-not $elevated) { throw "This change requires an elevated administrator session." }

$model = 0
$restore = $null
if ($RestoreFrom) {
    $restore = Get-Content -LiteralPath $RestoreFrom -Raw | ConvertFrom-Json
    if ($restore.Computer -ne $env:COMPUTERNAME -or [int]$restore.GpuIndex -ne $GpuIndex) {
        throw "The backup belongs to a different computer or GPU."
    }
    $models = @{ WDDM = 0; TCC = 1; MCDM = 2 }
    if (-not $models.ContainsKey([string]$restore.PendingDriverModel)) {
        throw "Unsupported driver model in the backup."
    }
    $model = $models[[string]$restore.PendingDriverModel]
}

$backupDir = Join-Path $root "outputs\diagnostics"
New-Item -ItemType Directory -Path $backupDir -Force | Out-Null
$backupPath = Join-Path $backupDir ("browser_gpu_before_{0}.json" -f [DateTime]::UtcNow.ToString("yyyyMMdd_HHmmss_fffZ"))
[pscustomobject]@{
    Computer = $env:COMPUTERNAME
    GpuIndex = $GpuIndex
    CurrentDriverModel = $gpu.current.Trim()
    PendingDriverModel = $gpu.pending.Trim()
    PolicyWasPresent = [bool]$oldValue
    PolicyValue = if ($oldValue) { $oldValue.Value } else { $null }
} | ConvertTo-Json | Set-Content -LiteralPath $backupPath -Encoding UTF8
Write-Host "Backup: $backupPath"
$expectedModel = @("WDDM", "TCC", "MCDM")[$model]
if ($gpu.pending.Trim() -ne $expectedModel) {
    Write-Warning "The NVIDIA driver change can restart the driver and interrupt all GPU workloads."
    & $smi -i $GpuIndex -dm $model
    if ($LASTEXITCODE -ne 0) { throw "NVIDIA rejected the driver change; the RDP policy was not modified." }
}
$confirmation = & $smi -i $GpuIndex --query-gpu=driver_model.current,driver_model.pending --format=csv,noheader
if ($LASTEXITCODE -ne 0) { throw "Could not verify the requested GPU mode; the RDP policy was not modified." }
$confirmed = $confirmation | ConvertFrom-Csv -Header current,pending
Assert-PendingDriverModel -Pending $confirmed.pending -Expected $expectedModel -Current $confirmed.current

if ($restore -and -not $restore.PolicyWasPresent) {
    if ($oldValue) {
        Remove-ItemProperty -LiteralPath $policyKey -Name $policyName -ErrorAction Stop
    }
}
else {
    $value = if ($restore) { [int]$restore.PolicyValue } else { 1 }
    New-Item -Path $policyKey -Force | Out-Null
    New-ItemProperty -LiteralPath $policyKey -Name $policyName -PropertyType DWord -Value $value -Force | Out-Null
}
$policy = Get-ItemProperty -LiteralPath $policyKey -ErrorAction SilentlyContinue
$actualPolicy = if ($policy) { $policy.PSObject.Properties[$policyName] } else { $null }
if ($restore -and -not $restore.PolicyWasPresent) {
    if ($actualPolicy) { throw "The original absent RDP policy was not restored." }
}
elseif (-not $actualPolicy -or [int]$actualPolicy.Value -ne $value) {
    throw "The RDP hardware-adapter policy did not match the requested value."
}
Write-Host "Verified driver model: $($confirmed.current.Trim()) (pending: $($confirmed.pending.Trim()))"
Write-Host "Change requested. Reconnect RDP or restart Windows as required by the driver."
Write-Host "Then verify edge://gpu and rerun tools\validate_plc_video_sync.py during real cuts."
Write-Host "This script does not restart Windows automatically."
