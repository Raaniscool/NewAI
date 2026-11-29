@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title ScratchLM

echo ============================================================
echo   ScratchLM - Desktop Runner ^& Trainer
echo ============================================================
echo.

REM ---------- 1. Locate Python ----------
set "PYTHON="
where python >nul 2>&1 && set "PYTHON=python"
if not defined PYTHON where py >nul 2>&1 && set "PYTHON=py"
if not defined PYTHON goto :no_python

echo Found Python:
%PYTHON% --version
echo.

REM ---------- 2. Check Tkinter (ships with the standard python.org installer) ----------
%PYTHON% -c "import tkinter" >nul 2>&1
if errorlevel 1 goto :no_tkinter

REM ---------- 3. Install dependencies on first run ----------
%PYTHON% -c "import torch, numpy, yaml, tqdm" >nul 2>&1
if errorlevel 1 goto :install_deps
goto :launch

:install_deps
echo Installing dependencies. First run only - this can take a few minutes.
echo Please wait and do not close this window...
echo.
%PYTHON% -m pip install -r requirements.txt
if errorlevel 1 goto :install_failed
echo.
echo Dependencies installed successfully.
goto :launch

:launch
echo.
echo Launching ScratchLM... A window titled "ScratchLM - Desktop Runner ^& Trainer" should appear.
echo Keep this window open while using the app. Close it to quit the launcher.
echo.
%PYTHON% src\scripts\run_gui.py
if errorlevel 1 goto :crashed
goto :end

:no_python
echo [ERROR] Python was not found on this PC.
echo.
echo 1. Go to https://www.python.org/downloads/ and install Python 3.10 or newer.
echo 2. IMPORTANT: tick the box "Add python.exe to PATH" in the installer.
echo 3. Double-click this file again.
pause
exit /b 1

:no_tkinter
echo [ERROR] This Python installation is missing Tkinter, which the app needs.
echo.
echo Reinstall Python from https://www.python.org/downloads/ using the standard
echo installer - it includes Tkinter by default.
pause
exit /b 1

:install_failed
echo [ERROR] Dependency installation failed. See the messages above.
echo.
echo Try running this line manually and check the error:
echo     %PYTHON% -m pip install -r requirements.txt
pause
exit /b 1

:crashed
echo.
echo [ERROR] ScratchLM exited with an error. See the messages above.
pause
exit /b 1

:end
endlocal
