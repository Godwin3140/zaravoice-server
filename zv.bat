@echo off
rem ZaraVoice server tool: creates the virtual environment on first use, then runs zv.py.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating the Python virtual environment ^(first run only^)...
  py -3.12 -m venv .venv || exit /b 1
  ".venv\Scripts\python.exe" -m pip install --upgrade pip || exit /b 1
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
)
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" zv.py %*
