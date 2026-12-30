@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
echo Running VRULE v1.0.0 zero-dependency verification on Windows...
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 -X utf8 verify_all.py
) else (
  python -X utf8 verify_all.py
)
set STATUS=%errorlevel%
echo.
echo Verification finished (exit code %STATUS%).
pause
exit /b %STATUS%
