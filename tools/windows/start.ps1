# Starts maplebrain and keeps it loaded: put the game in front, F7 starts a hunt (the map is recognised then),
# F8 stops it, Ctrl+C quits. Weapon, keys, potions, loot and frames come from settings.json (tools\windows\gui.cmd). Reopens itself as Administrator (the game runs elevated; without admin rights
# Windows silently drops the bot's key presses). Extra arguments go to `maplebrain serve`, e.g.
#     tools\windows\start.ps1 --map 40
# Every hunt is recorded under runs\v2\<date_time> (log, ticks, every 3rd frame).

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    $extra = ($args | ForEach-Object { "`"$_`"" }) -join ' '
    Start-Process powershell -Verb RunAs -ArgumentList "-NoExit -ExecutionPolicy Bypass -File `"$PSCommandPath`" $extra"
    exit
}
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $repo
$py = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { Write-Host "Run tools\windows\setup.ps1 first." -ForegroundColor Red; exit 1 }
& $py -m maplebrain serve runs\v2 --brain v2 @args
