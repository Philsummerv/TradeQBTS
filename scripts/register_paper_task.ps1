# One-time: create a Windows scheduled task that runs scripts\paper_shortlist.ps1
# at 09:15 (machine time; set for Eastern) every weekday.
# Remove later with: Unregister-ScheduledTask -TaskName "TradeQBTS paper shortlist" -Confirm:$false
$root = Split-Path -Parent $PSScriptRoot
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -File `"$root\scripts\paper_shortlist.ps1`"" -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday, Tuesday, Wednesday, Thursday, Friday -At 9:15am
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 8)
Register-ScheduledTask -TaskName "TradeQBTS paper shortlist" -Action $action -Trigger $trigger -Settings $settings `
    -Description "Paper trades paper_shortlist.json (breakout_plus, donchian) on QBTS 1h bars in sim accounts" | Out-Null
"Registered. Next run: " + (Get-ScheduledTask -TaskName "TradeQBTS paper shortlist" | Get-ScheduledTaskInfo).NextRunTime
