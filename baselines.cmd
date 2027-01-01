@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONHASHSEED=20261222"
set "CUBLAS_WORKSPACE_CONFIG=:4096:8"
set "OMP_NUM_THREADS=12"
set "MKL_NUM_THREADS=12"
set "OPENBLAS_NUM_THREADS=12"
set "NUMBA_NUM_THREADS=12"
set "NUMEXPR_NUM_THREADS=12"
set "OMP_DYNAMIC=FALSE"
set "MKL_DYNAMIC=FALSE"
if not exist "%TMP%" mkdir "%TMP%"
if not exist "logs" mkdir "logs"
if not exist ".venv\Scripts\python.exe" exit /b 2
".venv\Scripts\python.exe" %*
exit /b %errorlevel%
