# Paper trade every strategy in paper_shortlist.json for one trading day.
# Started by the "TradeQBTS paper shortlist" scheduled task at 09:15 ET on weekdays;
# runs pre-open and after every 1h bar, then exits at 16:05 ET.
# Usage: powershell -File scripts\paper_shortlist.ps1 [-Broker sim]
param(
    [string]$Broker = "sim"
)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$log = Join-Path $root "paper_state\shortlist_$(Get-Date -Format yyyy-MM-dd).log"
New-Item -ItemType Directory -Force (Join-Path $root "paper_state") | Out-Null
& "$root\.venv\Scripts\python.exe" -m qbts fetch --intervals 1d 1h 15m 5m *>&1 | Out-File -Append -Encoding utf8 $log
& "$root\.venv\Scripts\python.exe" -m qbts paper-shortlist --broker $Broker --loop --until 16:05 *>&1 | Out-File -Append -Encoding utf8 $log
