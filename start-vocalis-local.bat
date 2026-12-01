@echo off
setlocal
cd /d "%~dp0"
echo Starting the Vocalis analysis service...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\restart_local_api.ps1"
if errorlevel 1 (
  echo Vocalis could not restart the local analysis service.
  pause
  exit /b 1
)
cd /d "%~dp0frontend"
echo Starting Vocalis locally...
echo Open http://localhost:3000 in your browser.
echo Keep this window open while using Vocalis.
call npm.cmd run dev
endlocal
