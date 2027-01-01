@echo off
setlocal
set "PYTHONUTF8=1"
if exist "%~dp0.venv\Scripts\python.exe" (
  "%~dp0.venv\Scripts\python.exe" "%~dp0cohort_audit.py" %*
) else (
  python "%~dp0cohort_audit.py" %*
)
exit /b %errorlevel%
