@echo off
setlocal
set "PYTHONUTF8=1"
if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" "%~dp0gate0.py" %*
) else (
  python "%~dp0gate0.py" %*
)
exit /b %errorlevel%
