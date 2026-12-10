@echo off
setlocal
pushd "%~dp0"
if not defined MAISOUL_DISTRO set "MAISOUL_DISTRO=Ubuntu"
if defined MAISOUL_TORCH_INDEX goto check_wsl
set "MAISOUL_TORCH_INDEX=https://download.pytorch.org/whl/cpu"
nvidia-smi >nul 2>&1
if not errorlevel 1 set "MAISOUL_TORCH_INDEX=https://download.pytorch.org/whl/cu130"

:check_wsl
where py >nul 2>&1
if errorlevel 1 (
    echo Python Launcher "py" was not found. Install Windows x64 Python 3.12 from python.org.
    goto failed
)
py -3.12 -V >nul 2>&1
if errorlevel 1 (
    echo Windows x64 Python 3.12 was not found. Install Python 3.12 before running setup.
    goto failed
)
wsl.exe --distribution "%MAISOUL_DISTRO%" --exec true
if errorlevel 1 (
    echo WSL distribution "%MAISOUL_DISTRO%" is not ready. Install WSL Ubuntu or set MAISOUL_DISTRO.
    goto failed
)

if not exist ".venv-win\tmp" mkdir ".venv-win\tmp"
set "TEMP=%CD%\.venv-win\tmp"
set "TMP=%TEMP%"
set "PIP_CACHE_DIR=%CD%\.venv-win\pip-cache"
set "PY=%CD%\.venv-win\Scripts\python.exe"
if exist "%PY%" goto install
py -3.12 -m venv .venv-win
if errorlevel 1 goto failed

:install
"%PY%" -m pip --disable-pip-version-check install -r requirements-windows.txt
if errorlevel 1 goto failed
if "%MAISOUL_BUILD_ENCODER%"=="1" goto build_encoder
"%PY%" -m pip --disable-pip-version-check --retries 1 --timeout 15 install -r requirements-encoder.txt
if not errorlevel 1 goto install_torch
where cargo >nul 2>&1
if errorlevel 1 goto failed

:build_encoder
"%PY%" tools\build_encoder.py
if errorlevel 1 goto failed

:install_torch
"%PY%" -m pip --disable-pip-version-check install --index-url "%MAISOUL_TORCH_INDEX%" torch==2.14.1
if errorlevel 1 goto failed
wsl.exe --distribution "%MAISOUL_DISTRO%" --cd "%CD%" --exec sh tools/setup_vision.sh
if errorlevel 1 goto failed
type nul > .venv-win\.maisoul-ready
popd
exit /b 0

:failed
echo Maisoul setup failed. Check the command above, then run setup-windows.bat again.
pause
popd
exit /b 1
