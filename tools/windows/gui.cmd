@echo off
rem The maplebrain settings window (weapon, keys, potions, start / stop). Asks for Administrator.
cd /d "%~dp0..\.."
start "" ".venv\Scripts\pythonw.exe" -m maplebrain.launcher
