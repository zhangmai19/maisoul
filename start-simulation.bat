@echo off
setlocal
for %%I in ("%~dp0.") do set "MAISOUL_PROJECT=%%~fI"
set "MAISOUL_DOJO_SOURCE=%MAISOUL_PROJECT%\vendor\konten-dojo"
set "MAISOUL_CAPTURE_SOURCE=%MAISOUL_PROJECT%\vendor\mahjongsoul-capture"
if exist "%MAISOUL_DOJO_SOURCE%\mortal_engine.py" if exist "%MAISOUL_CAPTURE_SOURCE%\mahjongsoul_advisor.py" goto sources_ready
call :init_sources
if errorlevel 1 exit /b 1

:sources_ready
if not defined MAISOUL_DATA (
  if exist "%MAISOUL_PROJECT%\..\majlearn\hand_labels.json" (
    set "MAISOUL_DATA=%MAISOUL_PROJECT%\..\majlearn"
  ) else (
    set "MAISOUL_DATA=%MAISOUL_PROJECT%\data"
  )
)
if not defined MAISOUL_DOJO (
  if exist "%MAISOUL_DOJO_SOURCE%\.venv\Scripts\pythonw.exe" (
    set "MAISOUL_DOJO=%MAISOUL_DOJO_SOURCE%"
  ) else (
    set "MAISOUL_DOJO=%MAISOUL_PROJECT%\..\konten-dojo"
  )
)
if not defined MAISOUL_CAPTURE (
  if exist "%MAISOUL_CAPTURE_SOURCE%\.venv\Scripts\python.exe" (
    set "MAISOUL_CAPTURE=%MAISOUL_CAPTURE_SOURCE%"
  ) else (
    set "MAISOUL_CAPTURE=%MAISOUL_DATA%\mahjongsoul-WhatShould-I-Play"
  )
)
if not defined MAISOUL_DISTRO set "MAISOUL_DISTRO=Ubuntu"
set "MODEL_PY=%MAISOUL_DOJO%\.venv\Scripts\pythonw.exe"
if not exist "%MODEL_PY%" (
  echo Could not find the Konten Dojo Python environment: "%MODEL_PY%"
  pause
  exit /b 1
)
if not exist "%MAISOUL_DATA%\hand_labels.json" (
  echo Could not find the local calibration labels: "%MAISOUL_DATA%\hand_labels.json"
  pause
  exit /b 1
)
start "" "%MODEL_PY%" -B -X utf8 "%MAISOUL_PROJECT%\simulation_assistant\overlay.py" --root "%MAISOUL_PROJECT%" --data-root "%MAISOUL_DATA%" --dojo-root "%MAISOUL_DOJO%" --capture-root "%MAISOUL_CAPTURE%" --distro "%MAISOUL_DISTRO%" --log "%MAISOUL_PROJECT%\session.jsonl"
exit /b

:init_sources
git -C "%MAISOUL_PROJECT%" submodule update --init --recursive
if errorlevel 1 (
  echo Could not initialize source dependencies. Clone maisoul with --recurse-submodules or check Git and network access.
  pause
  exit /b 1
)
exit /b 0
