@echo off
title FujiScan - Klasifikasi Kematangan Apel Fuji (KNN)
cd /d "%~dp0"

echo ======================================================================
echo    FUJISCAN - KLASIFIKASI KEMATANGAN APEL FUJI BERBASIS WARNA KNN
echo ======================================================================
echo Memeriksa Python environment...

python main.py
if errorlevel 1 (
    echo.
    echo Menjalankan dengan Anaconda Python...
    "D:\Aplikasi\anaconda3\python.exe" main.py
)

pause
