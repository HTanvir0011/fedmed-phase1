# Runs the Kaggle scheduler (kaggle_notebook.py run) from a Windows task, so that it keeps going when VS Code or the
# Claude app closes; it writes to results/phase1/scheduler.log as from any other start. Install once, from this folder:
#   powershell -ExecutionPolicy Bypass -File run_scheduler.ps1 -Install
# Remove: Unregister-ScheduledTask FedMed-scheduler -Confirm:$false
# Stop (e.g. to edit scheduler.json): Disable-ScheduledTask FedMed-scheduler, then end the python processes whose
# command line is "kaggle_notebook.py run" (Stop-ScheduledTask leaves them running); Enable-ScheduledTask to resume.
param([switch]$Install)
Set-Location $PSScriptRoot
if ($Install) {
    # conhost --headless: a console with no window. With -WindowStyle Hidden alone, Windows 11 hands the console to
    # Windows Terminal, which shows a window, and closing that window killed the scheduler (5 times on 11-13).
    $action = New-ScheduledTaskAction -Execute 'conhost.exe' -WorkingDirectory $PSScriptRoot `
        -Argument "--headless powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`""
    $triggers = @(
        (New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"),
        # every 15 min: starts it again if it stopped; a start while it runs is ignored (IgnoreNew, and the lock)
        (New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(10) -RepetitionInterval (New-TimeSpan -Minutes 15)))
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew `
        -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable
    Register-ScheduledTask -TaskName 'FedMed-scheduler' -Action $action -Trigger $triggers -Settings $settings -Force | Out-Null
    return
}
$env:FEDMED_ACCOUNTS_FILE = Join-Path $PSScriptRoot 'kaggle token.txt'
$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
python kaggle_notebook.py run  # stops at once if another scheduler holds results/phase1/scheduler.lock
