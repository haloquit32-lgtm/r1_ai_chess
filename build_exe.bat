@echo off
chcp 65001 >nul
rem ---------------------------------------------------------------------------
rem  chess-vlm 3.6 -- build the Windows .exe (live mode)
rem  Double-click this file.  Needs Python 3.10+ installed (python on PATH).
rem
rem  Result:  dist\ChessVLM\chessvlm-live.exe      <- run this
rem ---------------------------------------------------------------------------
cd /d "%~dp0"
setlocal

where python >nul 2>nul
if errorlevel 1 (
    echo [error] Python not found. Install Python 3.10+ and tick "Add python.exe to PATH".
    pause
    exit /b 1
)

echo [1/4] installing dependencies ...
python -m pip install -q -r requirements.txt
python -m pip install -q pyinstaller
python -c "import PyInstaller" 2>nul
if errorlevel 1 (
    echo [error] pyinstaller is not installed.  Run:  pip install pyinstaller
    pause
    exit /b 1
)

if not exist "bin\stockfish\stockfish-windows-x86-64-avx2.exe" (
    if not exist "bin\stockfish\stockfish-windows-x86-64-sse41-popcnt.exe" (
        echo [warn] Stockfish .exe not found in bin\stockfish.
        echo        Run first:  powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
    )
)

echo [2/4] building ...
python -m PyInstaller --noconfirm --clean chessvlm.spec
if errorlevel 1 (
    echo [error] build failed, see the output above.
    pause
    exit /b 1
)

echo [3/4] checking ...
if not exist "dist\ChessVLM\chessvlm-live.exe" (
    echo [error] dist\ChessVLM\chessvlm-live.exe was not created.
    pause
    exit /b 1
)

echo [4/4] done.
echo.
echo   Run:  dist\ChessVLM\chessvlm-live.exe
echo   (hotkey F8: press -> the mouse drags the best move once; press again -> the next move)
echo.
pause
endlocal
