@echo off
REM Start ML Service Server on Windows

echo ================================================================================
echo Starting Tomato Disease Detection ML Service
echo ================================================================================
echo.
echo Server will start on: http://localhost:7000
echo.
echo Press Ctrl+C to stop the server
echo.
echo ================================================================================
echo.

python server.py
