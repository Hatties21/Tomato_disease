@echo off
echo ========================================
echo   TOMATO DISEASE MODEL TRAINING
echo   (with sleep prevention)
echo ========================================
echo.
echo This will:
echo   1. Prevent Windows from sleeping
echo   2. Train model (8-12 hours)
echo   3. Allow sleep again when done
echo.
echo Press Ctrl+C to cancel within 5 seconds...
timeout /t 5
echo.

echo Starting training with sleep prevention...
echo.

REM Run training with PowerShell to prevent sleep
powershell -Command "$code = '[DllImport(\"kernel32.dll\", CharSet = CharSet.Auto, SetLastError = true)] public static extern uint SetThreadExecutionState(uint esFlags);'; $type = Add-Type -MemberDefinition $code -Name System -Namespace Win32 -PassThru; $type::SetThreadExecutionState(0x80000003) | Out-Null; Write-Host '🔒 Sleep prevention activated!'; Write-Host ''; python train_local.py; Write-Host ''; Write-Host '🔓 Allowing sleep again...'; $type::SetThreadExecutionState(0x80000000) | Out-Null"

echo.
echo ========================================
echo   TRAINING FINISHED!
echo ========================================
echo.
pause
