@echo off
title Rock Paper Scissors - Install and Run
cd /d "%~dp0"

echo Checking Python 3.11...
py -3.11 --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo Python 3.11 is not installed.
    echo Please install it from https://www.python.org/downloads/release/python-3119/
    echo and tick "Add python.exe to PATH" during install, then run this file again.
    pause
    exit /b 1
)

echo Installing required libraries (first time only, may take a few minutes)...
py -3.11 -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Installing libraries failed. Check your internet connection and try again.
    pause
    exit /b 1
)

echo.
echo Starting Rock Paper Scissors...
py -3.11 rps_game.py

echo.
echo Game closed.
pause
