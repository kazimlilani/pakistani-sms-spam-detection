@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Running first-time setup...
  call setup_windows.bat
  if errorlevel 1 exit /b 1
)

echo Starting the Flask dashboard. The browser will open automatically.
echo Dashboard URL: http://127.0.0.1:5000/
echo Press Ctrl+C in this window to stop the server.
echo.
".venv\Scripts\python.exe" run_server.py
pause
