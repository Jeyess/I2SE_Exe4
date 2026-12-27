@echo off
rem Double-click: starts the Amazing Race web launcher in your browser.
cd /d "%~dp0"
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY where python3 >nul 2>nul && set "PY=python3"
if not defined PY (
  echo Python 3.9+ was not found. Install it from https://www.python.org/ and run this again.
  pause
  exit /b 1
)
"%PY%" src\launcher.py %*
if errorlevel 1 pause
