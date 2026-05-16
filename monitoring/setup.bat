@echo off
REM Setup script for monitoring and logging infrastructure (Windows)
REM Validates: Requirements 18.1, 18.2, 18.3, 18.4, 18.5

echo.
echo ========================================
echo Setting up Monitoring and Logging Infrastructure
echo ========================================
echo.

REM Check prerequisites
echo Checking prerequisites...
echo.

REM Check Docker
docker --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Docker is not installed. Please install Docker Desktop first.
    exit /b 1
)
echo [OK] Docker found

REM Check Docker Compose
docker-compose --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Docker Compose is not installed. Please install Docker Compose first.
    exit /b 1
)
echo [OK] Docker Compose found

REM Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed. Please install Python 3 first.
    exit /b 1
)
echo [OK] Python found

REM Check Node.js
node --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Node.js is not installed. Please install Node.js first.
    exit /b 1
)
echo [OK] Node.js found

REM Install Python dependencies
echo.
echo Installing Python dependencies...
cd ..\ml_service
pip install structlog prometheus-client
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install Python dependencies
    exit /b 1
)
echo [OK] Python dependencies installed

REM Install Node.js dependencies
echo.
echo Installing Node.js dependencies...
cd ..\backend
call npm install winston prom-client
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install Node.js dependencies
    exit /b 1
)
echo [OK] Node.js dependencies installed

REM Create logs directory
echo.
echo Creating logs directory...
cd ..
if not exist logs mkdir logs
echo [OK] Logs directory created

REM Start monitoring stack
echo.
echo Starting monitoring stack...
cd monitoring
docker-compose up -d
if %errorlevel% neq 0 (
    echo [ERROR] Failed to start monitoring stack
    exit /b 1
)
echo [OK] Monitoring stack started

REM Wait for services to be ready
echo.
echo Waiting for services to be ready...
timeout /t 10 /nobreak >nul

REM Print summary
echo.
echo ========================================
echo Monitoring and Logging Setup Complete!
echo ========================================
echo.
echo Access Points:
echo   - Prometheus:    http://localhost:9091
echo   - Grafana:       http://localhost:3001 (admin/admin)
echo   - Alertmanager:  http://localhost:9093
echo   - Node Exporter: http://localhost:9100
echo.
echo Next Steps:
echo   1. Import Grafana dashboard from grafana/tomato_disease_dashboard.json
echo   2. Configure Alertmanager email settings in alertmanager/alertmanager.yml
echo   3. Start ML service metrics server: python ml_service/metrics_server.py
echo   4. Add metrics endpoint to backend server.js
echo.
echo Documentation: monitoring/README.md
echo.

pause
