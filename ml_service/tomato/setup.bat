@echo off
REM Setup script for Tomato Disease Detection System (Windows)
REM This script sets up the Python environment and installs dependencies

echo ==========================================
echo Tomato Disease Detection - Setup
echo ==========================================

REM Check Python version
echo Checking Python version...
python --version
if %errorlevel% neq 0 (
    echo ERROR: Python not found. Please install Python 3.8 or higher.
    exit /b 1
)

REM Create virtual environment
echo.
echo Creating virtual environment...
if exist venv (
    echo Virtual environment already exists. Skipping...
) else (
    python -m venv venv
    echo Virtual environment created successfully.
)

REM Activate virtual environment
echo.
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo.
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install dependencies
echo.
echo Installing dependencies...
pip install -r requirements.txt

REM Verify installation
echo.
echo Verifying installation...
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torchvision; print(f'TorchVision version: {torchvision.__version__}')"
python -c "import flask; print(f'Flask version: {flask.__version__}')"

REM Create necessary directories
echo.
echo Creating directories...
if not exist data\plantvillage\train mkdir data\plantvillage\train
if not exist data\plantvillage\val mkdir data\plantvillage\val
if not exist data\plantvillage\test mkdir data\plantvillage\test
if not exist models\checkpoints mkdir models\checkpoints
if not exist outputs\heatmaps mkdir outputs\heatmaps
if not exist outputs\predictions mkdir outputs\predictions
if not exist logs mkdir logs
if not exist scripts mkdir scripts
if not exist tests\unit mkdir tests\unit
if not exist tests\integration mkdir tests\integration
if not exist tests\properties mkdir tests\properties

echo.
echo ==========================================
echo Setup completed successfully!
echo ==========================================
echo.
echo Next steps:
echo 1. Activate virtual environment: venv\Scripts\activate.bat
echo 2. Download dataset: python scripts\download_dataset.py
echo 3. Train model: python scripts\train_model.py
echo 4. Start API server: python server.py
echo.

pause
