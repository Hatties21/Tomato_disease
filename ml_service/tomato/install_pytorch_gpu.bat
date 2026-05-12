@echo off
echo ================================================================================
echo INSTALLING PYTORCH WITH CUDA SUPPORT
echo ================================================================================
echo.
echo Your GPU: NVIDIA GeForce RTX 3050 Laptop
echo CUDA Version: 13.1
echo.
echo This will install PyTorch with CUDA 12.1 support
echo.
pause

cd ..\..\..
echo.
echo Uninstalling old PyTorch (CPU version)...
.venv\Scripts\pip.exe uninstall -y torch torchvision torchaudio

echo.
echo Installing PyTorch with CUDA 12.1...
.venv\Scripts\pip.exe install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo.
echo ================================================================================
echo VERIFYING INSTALLATION
echo ================================================================================
.venv\Scripts\python.exe -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

echo.
echo ================================================================================
echo DONE!
echo ================================================================================
echo.
echo If CUDA available = True, you can start training!
echo.
pause
