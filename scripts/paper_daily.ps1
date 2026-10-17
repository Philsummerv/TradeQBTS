# Run once per trading day after the close (e.g. Task Scheduler at 16:10 ET).
# Strategies that trade at the open (short_offering) also need a pre-market run at 09:20 ET.
# Usage: powershell -File scripts\paper_daily.ps1 -Strategy peer_residual -Broker sim
param(
    [string]$Strategy = "peer_residual",
    [string]$Broker = "sim",
    [string]$Interval = "1d"
)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
& "$root\.venv\Scripts\python.exe" -m qbts fetch --intervals 1d 1h 15m 5m
& "$root\.venv\Scripts\python.exe" -m qbts paper $Strategy --interval $Interval --broker $Broker --best
