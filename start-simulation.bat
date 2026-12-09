@echo off
setlocal
for %%I in ("%~dp0.") do set "MAISOUL_PROJECT=%%~fI"
set "PY=%MAISOUL_PROJECT%\.venv-win\Scripts\pythonw.exe"
if not defined MAISOUL_DISTRO set "MAISOUL_DISTRO=Ubuntu"
if not defined MAISOUL_DATA set "MAISOUL_DATA=%MAISOUL_PROJECT%\profiles"

if not exist "%PY%" goto setup
if exist "%MAISOUL_PROJECT%\.venv-win\.maisoul-ready" goto run

:setup
call "%MAISOUL_PROJECT%\setup-windows.bat"
if errorlevel 1 exit /b 1

:run
start "" "%PY%" -B -X utf8 "%MAISOUL_PROJECT%\simulation_assistant\overlay.py" --root "%MAISOUL_PROJECT%" --data-root "%MAISOUL_DATA%" --distro "%MAISOUL_DISTRO%" --log "%MAISOUL_PROJECT%\session.jsonl"
