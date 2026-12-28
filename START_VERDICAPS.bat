
@echo off
title VERDICAPS Launcher
cd /d "%~dp0"

echo [1] Memeriksa file...

if not exist "go2rtc_windows_amd64.exe" (
    echo go2rtc tidak ditemukan!
    pause
    exit /b
)

if not exist "web_verdicaps.py" (
    echo web_verdicaps.py tidak ditemukan!
    pause
    exit /b
)

echo [2] Menjalankan go2rtc...
start "go2rtc" /min "%~dp0go2rtc_windows_amd64.exe"

timeout /t 5 /nobreak

echo [3] Menjalankan VERDICAPS Python...
py -u "%~dp0web_verdicaps.py"

echo [4] Program berhenti.
pause
