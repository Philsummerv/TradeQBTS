# Paper trade every strategy in paper_shortlist.json for one trading day.
# Started by the "TradeQBTS paper shortlist" scheduled task at 09:15 ET on weekdays;
# runs pre-open and after every 1h bar, then exits at 16:05 ET.
# If Python crashes (e.g. Smart App Control blocks a DLL for a while after the PC
# wakes), it is restarted every 2 minutes until the end time.
# Usage: powershell -File scripts\paper_shortlist.ps1 [-Broker sim]
param(
    [string]$Broker = "sim",
    [string]$Until = "16:05"
)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$log = Join-Path $root "paper_state\shortlist_$(Get-Date -Format yyyy-MM-dd).log"
New-Item -ItemType Directory -Force (Join-Path $root "paper_state") | Out-Null
$env:PYTHONUNBUFFERED = "1"  # write log lines as they happen, not when Python exits
$py = "$root\.venv\Scripts\python.exe"
$end = [datetime]::ParseExact($Until, "HH:mm", $null)

function Write-Log($msg) { "$(Get-Date -Format s) [paper_shortlist.ps1] $msg" | Out-File -Append -Encoding utf8 $log }

# Keep the PC from idle-sleeping while this script runs. Windows drops the request
# by itself when the script exits, so normal sleep settings apply outside trading hours.
Add-Type -Namespace TradeQBTS -Name Power -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$ES_CONTINUOUS = [uint32]"0x80000000"; $ES_SYSTEM_REQUIRED = [uint32]1
[void][TradeQBTS.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED)

Write-Log "start (keeping the PC awake until $Until)"
& $py -m qbts fetch --intervals 1d 1h 15m 5m *>&1 | Out-File -Append -Encoding utf8 $log
if ($LASTEXITCODE -ne 0) { Write-Log "fetch exited with code $LASTEXITCODE (the paper run re-downloads what it needs)" }

$code = 1
while ((Get-Date) -lt $end) {
    & $py -m qbts paper-shortlist --broker $Broker --loop --until $Until *>&1 | Out-File -Append -Encoding utf8 $log
    $code = $LASTEXITCODE
    if ($code -eq 0) { break }
    Write-Log "paper-shortlist exited with code $code, restarting in 2 minutes"
    Start-Sleep -Seconds 120
}
[void][TradeQBTS.Power]::SetThreadExecutionState($ES_CONTINUOUS)
Write-Log "end (last exit code $code)"
exit $code
