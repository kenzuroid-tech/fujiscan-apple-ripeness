@echo off
echo ============================================================
echo RETRAINING MODEL - Forcing K=7 (Baseline from Paper)
echo ============================================================
echo.
echo This ensures model uses K=7 (97.62%% accuracy)
echo instead of K=5 (100%% - suspicious overfitting)
echo.

cd /d "%~dp0"

python src\train_runner.py

echo.
echo ============================================================
echo Model updated! Please restart the web app.
echo ============================================================
pause
