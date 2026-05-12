@echo off
echo ========================================
echo   TOMATO DISEASE MODEL TRAINING
echo ========================================
echo.
echo Training will take 8-12 hours on CPU
echo.
echo Press Ctrl+C to cancel within 10 seconds...
echo.

python train_local.py

echo.
echo ========================================
echo   TRAINING FINISHED!
echo ========================================
echo.
echo Check results in models/ folder:
echo   - best_model.pth
echo   - training_history.png
echo   - confusion_matrix.png
echo.
pause
