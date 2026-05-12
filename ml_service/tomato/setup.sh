#!/bin/bash

# Setup script for Tomato Disease Detection System
# This script sets up the Python environment and installs dependencies

set -e  # Exit on error

echo "=========================================="
echo "Tomato Disease Detection - Setup"
echo "=========================================="

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
if [ -d "venv" ]; then
    echo "Virtual environment already exists. Skipping..."
else
    python3 -m venv venv
    echo "Virtual environment created successfully."
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

# Verify installation
echo ""
echo "Verifying installation..."
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torchvision; print(f'TorchVision version: {torchvision.__version__}')"
python -c "import flask; print(f'Flask version: {flask.__version__}')"

# Create necessary directories
echo ""
echo "Creating directories..."
mkdir -p data/plantvillage/{train,val,test}
mkdir -p models/checkpoints
mkdir -p outputs/{heatmaps,predictions}
mkdir -p logs
mkdir -p scripts
mkdir -p tests/{unit,integration,properties}

echo ""
echo "=========================================="
echo "Setup completed successfully!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Download dataset: python scripts/download_dataset.py"
echo "3. Train model: python scripts/train_model.py"
echo "4. Start API server: python server.py"
echo ""
