@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "CUDA_VISIBLE_DEVICES="
set "PY=.venv\Scripts\python.exe"
rem With arguments this launcher never pauses or silently installs dependencies.
if not "%~1"=="" goto cli
if not exist "%PY%" goto install
if not exist "build\sts_env.cp312-win_amd64.pyd" goto install
goto menu
:install
echo First run: setting up Python, the simulator and the recommended policy.
call setup-windows.cmd --no-pause
if errorlevel 1 (
    pause
    exit /b 1
)
:menu
"%PY%" -X utf8 -u scripts\play.py menu
set "STATUS=%ERRORLEVEL%"
if not "%STATUS%"=="0" echo See docs\windows.md for troubleshooting.
pause
exit /b %STATUS%
:cli
if not exist "%PY%" (
    echo Run setup-windows.cmd --no-pause first. 1>&2
    exit /b 1
)
"%PY%" -X utf8 -u scripts\play.py %*
exit /b %ERRORLEVEL%
