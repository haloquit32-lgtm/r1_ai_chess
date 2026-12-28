@echo off
rem Double-click: start live arrows over the board.
rem The reader is the local CNN (boardvlm/data/cnn.npz) - no Ollama, no server.
rem Needs: pip install -r requirements.txt  and Stockfish in bin\stockfish\.
cd /d "%~dp0"
python live.py %*
pause
