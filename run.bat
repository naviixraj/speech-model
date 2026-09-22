@echo off
title Whisper Small STT Prototype
echo ========================================================
echo Starting Whisper Small Speech-to-Text Server...
echo Model: openai/whisper-small (Hindi and English)
echo Noise Gate: Teacher Voice Focus
echo ========================================================
echo.
start "" http://127.0.0.1:8000
python server.py
pause
