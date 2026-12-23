@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
if not exist ".venv19\Scripts\python.exe" (
    echo Missing local ROCm environment. See AMD19.md. 1>&2
    exit /b 1
)
".venv19\Scripts\python.exe" -X utf8 -u amd19.py %*
exit /b %errorlevel%
