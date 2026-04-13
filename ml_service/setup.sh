#!/bin/bash
# Setup script for ML Service

echo "🔧 Setting up ML Service environment..."

# Check Python version
python_version=$(python --version 2>&1 | awk '{print $2}')
echo "📍 Python version: $python_version"

# Create virtual environment (optional)
read -p "Create virtual environment? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "🌐 Creating virtual environment..."
    python -m venv venv
    
    # Activate based on OS
    if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
        source venv/Scripts/activate
    else
        source venv/bin/activate
    fi
    
    echo "✅ Virtual environment created and activated"
fi

# Upgrade pip
echo "⬆️  Upgrading pip..."
python -m pip install --upgrade pip

# Install PyTorch (with CUDA if available)
echo "🔥 Installing PyTorch..."
read -p "Do you have NVIDIA GPU? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "Installing PyTorch with CUDA support..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
else
    echo "Installing PyTorch CPU version..."
    pip install torch torchvision
fi

# Install other dependencies
echo "📦 Installing other dependencies..."
pip install -r requirements.txt

# Verify installation
echo ""
echo "🧪 Verifying installation..."
python -c "import torch; print(f'✅ PyTorch {torch.__version__}')"
python -c "import xgboost; print(f'✅ XGBoost {xgboost.__version__}')"
python -c "import numpy; print(f'✅ NumPy {numpy.__version__}')"
python -c "import pandas; print(f'✅ Pandas {pandas.__version__}')"
python -c "import h5py; print(f'✅ h5py {h5py.__version__}')"

echo ""
echo "🎉 Setup complete!"
echo ""
echo "Next steps:"
echo "1. Extract features: python scripts/extract_features.py"
echo "2. Prepare dataset: python scripts/prepare_fusion_dataset.py"
echo "3. Train model: python scripts/train_fusion_mlp.py"
