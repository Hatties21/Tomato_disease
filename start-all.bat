@echo off
setlocal

set "ROOT=c:\Users\Schwa\OneDrive\Desktop\Toanproj\tomato_disease"

echo Starting Tomato Disease project...
echo.

start "ML Service (7000)" cmd /k "cd /d %ROOT%\ml_service\tomato && python server.py"
start "Backend (5000)" cmd /k "cd /d %ROOT%\backend && npm.cmd start"
start "Frontend (3000)" cmd /k "cd /d %ROOT%\frontend && npm.cmd start"

echo Services are launching in 3 terminals:
echo - ML Service: http://localhost:7000
echo - Backend:    http://localhost:5000
echo - Frontend:   http://localhost:3000
echo.
echo Keep those 3 terminal windows open while using the app.

endlocal
