@echo off
setlocal
cd /d "%~dp0"
title ScratchLM Training Studio
where py >nul 2>&1
if not errorlevel 1 (
  py src\scripts\run_studio.py
) else (
  python src\scripts\run_studio.py
)
if errorlevel 1 pause
endlocal
