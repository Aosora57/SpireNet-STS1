@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "CUDA_VISIBLE_DEVICES="
set "PY=.venv\Scripts\python.exe"
set "WAIT_ON_EXIT=1"
set "REBUILD=0"
:options
if "%~1"=="" goto environment
if /i "%~1"=="--no-pause" (
    set "WAIT_ON_EXIT=0"
    shift
    goto options
)
if /i "%~1"=="--rebuild" (
    set "REBUILD=1"
    shift
    goto options
)
echo Usage: setup-windows.cmd [--no-pause] [--rebuild]
exit /b 2

:environment
echo [1/4] Checking 64-bit Python 3.12. Only .venv in this folder will be used.
where uv.exe >nul 2>nul
if errorlevel 1 goto python_launcher
if not exist "%PY%" (
    uv venv --python 3.12 .venv || goto failed
)
call :check_python || goto failed
echo [2/4] Installing the pinned Python packages with uv.
uv pip install --python "%PY%" -r requirements-windows.txt || goto failed
goto engine

:python_launcher
if exist "%PY%" goto pip
where py.exe >nul 2>nul
if errorlevel 1 (
    python -c "import sys; sys.exit(sys.version_info[:2] != (3,12))" 2>nul || goto missing
    python -m venv .venv || goto failed
) else (
    py -3.12 -m venv .venv || goto missing
)
:pip
call :check_python || goto failed
echo [2/4] Installing the pinned Python packages with pip.
"%PY%" -m pip --version >nul 2>nul || "%PY%" -m ensurepip --upgrade || goto failed
"%PY%" -m pip install -r requirements-windows.txt || goto failed

:engine
echo [3/4] Checking the native simulator and replay tools.
if "%REBUILD%"=="1" goto compile
if not exist build\sts_replay.exe goto compile
if not exist build\sts_env_check.exe goto compile
"%PY%" -c "import spire1.env" >nul 2>nul && goto policy
:compile
echo Downloading verified sources and the portable compiler. This may take several minutes.
"%PY%" -u scripts\bootstrap.py --training-only --compiler || goto failed
"%PY%" -u scripts\build_windows.py || goto failed
:policy
echo [4/4] Checking results and downloading the recommended policy. No Steam files needed.
"%PY%" scripts\verify_results.py || goto failed
"%PY%" scripts\download.py --kind policy || goto failed
echo Ready. Run SpireNet.cmd for the menu or SpireNet.cmd --json for one CPU run.
if "%WAIT_ON_EXIT%"=="1" pause
exit /b 0

:check_python
"%PY%" -c "import sys,platform; sys.exit(0 if sys.version_info[:2]==(3,12) and platform.machine().upper() in ('AMD64','X86_64') and sys.maxsize>2**32 else 1)" && exit /b 0
echo The existing .venv needs x64 CPython 3.12. Use a fresh project folder.
exit /b 1
:missing
echo Install uv or 64-bit CPython 3.12 and reopen this window.
:failed
echo Setup stopped. Check the error above, then see docs\windows.md and retry.
if "%WAIT_ON_EXIT%"=="1" pause
exit /b 1
