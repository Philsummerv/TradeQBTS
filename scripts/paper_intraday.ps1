# Start before 09:30 ET; keeps running every bar until stopped (Ctrl+C).
param(
    [string]$Strategy = "orb",
    [string]$Broker = "sim",
    [string]$Interval = "5m"
)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
& "$root\.venv\Scripts\python.exe" -m qbts paper $Strategy --interval $Interval --broker $Broker --best --loop -v
