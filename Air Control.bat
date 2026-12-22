@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM --- Locate Git (supports both PATH and default Git for Windows install) ---
set "GIT_EXE="
where git >nul 2>&1 && set "GIT_EXE=git"
if not defined GIT_EXE if exist "C:\Program Files\Git\cmd\git.exe" set "GIT_EXE=C:\Program Files\Git\cmd\git.exe"
if not defined GIT_EXE if exist "%LOCALAPPDATA%\Programs\Git\cmd\git.exe" set "GIT_EXE=%LOCALAPPDATA%\Programs\Git\cmd\git.exe"

if defined GIT_EXE if exist ".git" (
    echo [Air Control] Checking GitHub for updates...
    "%GIT_EXE%" -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=5 fetch --tags --prune origin >nul 2>&1
    if errorlevel 1 (
        echo [Air Control] Offline or unable to reach GitHub - launching local version.
        goto :launch
    )

    set "BRANCH="
    for /f "delims=" %%b in ('"%GIT_EXE%" rev-parse --abbrev-ref HEAD 2^>nul') do set "BRANCH=%%b"

    set "DIRTY="
    for /f "delims=" %%s in ('"%GIT_EXE%" status --porcelain 2^>nul') do set "DIRTY=1"

    if /i "!BRANCH!"=="main" (
        if not defined DIRTY (
            set "BEFORE="
            for /f "delims=" %%h in ('"%GIT_EXE%" rev-parse HEAD 2^>nul') do set "BEFORE=%%h"

            "%GIT_EXE%" pull --ff-only origin main >nul 2>&1
            if not errorlevel 1 (
                set "AFTER="
                for /f "delims=" %%h in ('"%GIT_EXE%" rev-parse HEAD 2^>nul') do set "AFTER=%%h"
                if not "!BEFORE!"=="!AFTER!" (
                    echo [Air Control] Updated to latest commit !AFTER:~0,7!.
                    "%GIT_EXE%" diff --name-only !BEFORE! !AFTER! | findstr /i /x "requirements.txt" >nul 2>&1
                    if not errorlevel 1 (
                        echo [Air Control] requirements.txt changed - updating packages...
                        "%~dp0.venv\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt"
                    )
                ) else (
                    echo [Air Control] Already up to date.
                )
            ) else (
                echo [Air Control] Local branch diverged - skipping auto-pull.
            )
        ) else (
            echo [Air Control] Uncommitted local changes detected - skipping auto-pull.
        )
    ) else (
        echo [Air Control] On branch "!BRANCH!" - skipping auto-pull.
    )
)

:launch
if /i "%~1"=="--sync-only" exit /b 0
start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0AirControl.py"
exit /b 0
