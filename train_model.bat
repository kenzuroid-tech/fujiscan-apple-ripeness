@echo off
echo ============================================================
echo TRAINING MODEL KNN - Apple Ripeness Classification
echo ============================================================
echo.

cd /d "%~dp0"

echo [*] Starting training with optimized settings...
echo     - Noise injection enabled (sigma=0.015)
echo     - 3-fold cross-validation
echo     - Testing K=5 and K=7
echo.

python quick_train.py

echo.
echo ============================================================
echo Training selesai! Lihat hasil di atas.
echo ============================================================
pause
