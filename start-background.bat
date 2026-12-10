@echo off
setlocal
for %%I in ("%~dp0.") do set "MAISOUL_PROJECT=%%~fI"
set "PY=%MAISOUL_PROJECT%\.venv-win\Scripts\pythonw.exe"
set "PYC=%MAISOUL_PROJECT%\.venv-win\Scripts\python.exe"
if not defined MAISOUL_DISTRO set "MAISOUL_DISTRO=Ubuntu"
if not defined MAISOUL_DATA set "MAISOUL_DATA=%MAISOUL_PROJECT%\profiles"
if not defined MAISOUL_CDP_PORT set "MAISOUL_CDP_PORT=9222"
if not defined MAISOUL_URL set "MAISOUL_URL=https://game.maj-soul.com/1/"
set "EDGE_PROFILE=%MAISOUL_PROJECT%\.edge-cdp-profile"

if not exist "%PY%" goto setup
if exist "%MAISOUL_PROJECT%\.venv-win\.maisoul-ready" goto launch_browser

:setup
call "%MAISOUL_PROJECT%\setup-windows.bat"
if errorlevel 1 exit /b 1

:launch_browser
"%PYC%" -c "import socket,sys; s=socket.socket(); s.settimeout(0.4); sys.exit(0 if s.connect_ex(('127.0.0.1',int(sys.argv[1])))==0 else 1)" "%MAISOUL_CDP_PORT%" >nul 2>&1
if not errorlevel 1 goto run

set "BROWSER="
for %%B in (
    "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
    "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
    "%LocalAppData%\Microsoft\Edge\Application\msedge.exe"
    "%ProgramFiles%\Google\Chrome\Application\chrome.exe"
    "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
) do (
    if not defined BROWSER if exist %%~B set "BROWSER=%%~B"
)
if not defined BROWSER (
    echo [Maisoul] 未找到 Edge 或 Chrome 浏览器，请手动使用 --remote-debugging-port=%MAISOUL_CDP_PORT% 启动浏览器。
    pause
    exit /b 1
)

start "" "%BROWSER%" --remote-debugging-port=%MAISOUL_CDP_PORT% --user-data-dir="%EDGE_PROFILE%" --disable-backgrounding-occluded-windows --disable-renderer-backgrounding --disable-background-timer-throttling --disable-ipc-flooding-protection --window-size=1600,938 --app="%MAISOUL_URL%"

:run
start "" "%PY%" -B -X utf8 "%MAISOUL_PROJECT%\simulation_assistant\overlay.py" --root "%MAISOUL_PROJECT%" --data-root "%MAISOUL_DATA%" --distro "%MAISOUL_DISTRO%" --log "%MAISOUL_PROJECT%\session.jsonl" --cdp-port "%MAISOUL_CDP_PORT%"
