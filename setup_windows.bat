@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo  SMS Spam Checker - first-time Python setup
echo ============================================================
echo.

if exist ".venv\Scripts\python.exe" (
  echo Virtual environment already exists. Installing/checking packages...
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto :failed
  ".venv\Scripts\python.exe" evaluate_models.py
  if errorlevel 1 goto :failed
  echo.
  echo Setup complete. Double-click start_windows.bat next time.
  pause
  exit /b 0
)

where py >nul 2>nul
if %errorlevel%==0 (
  set "PY=py -3"
) else (
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python 3 was not found on PATH.
    echo Install Python 3.10+ and enable "Add Python to PATH".
    pause
    exit /b 1
  )
  set "PY=python"
)

echo Creating virtual environment in .venv ...
%PY% -m venv .venv
if errorlevel 1 goto :failed

echo Installing dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :failed

echo Training models and writing evaluation outputs...
".venv\Scripts\python.exe" evaluate_models.py
if errorlevel 1 goto :failed

echo.
echo Setup complete. Double-click start_windows.bat next time.
pause
exit /b 0

:failed
echo.
echo Setup failed. Read the error above.
pause
exit /b 1
